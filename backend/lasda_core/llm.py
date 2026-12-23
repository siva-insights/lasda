"""One `chat()` for every model source: local Ollama, or a cloud provider with the user's own API key.

API keys arrive with each request from the page and are never written to disk or to the run logs.
"""
import json
import platform
import re
import shutil
import subprocess
import threading

import requests

from .config import IS_MAC, IS_WINDOWS, OLLAMA_URL
from .jobs import StopRequested

PROVIDERS = {"ollama", "anthropic", "openai", "gemini", "openrouter"}
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"

KEEP_ALIVE = "30m"
# Longest reply a local model may write (tokens). Small models sometimes repeat themselves endlessly; without a cap a
# single call can run for many minutes. A plan, a code section or the report text all fit well within this.
MAX_REPLY_TOKENS = 6000
# A model that thinks first spends its tokens on thinking before the answer (Qwen3.5:9b: 4,800 on a one-line question), and both
# count against the limit: it gets room for that. Thinking that goes round in circles is stopped by looping() as well.
MAX_THINKING_TOKENS = 32000

# Suggested local models by memory: a light, accurate code model, and an interpretation model with good maths and
# statistics reasoning (it plans, reviews results and writes the interpretation; it never changes code).
# (name, download size). Users can install any Ollama model by name.
MODEL_TIERS = [
    (12, {"code": ("qwen2.5-coder:3b", "1.9 GB"), "writing": ("qwen3:4b", "2.6 GB"),
          "note": "Small models: fine for simple designs; a cloud model gives better results on this computer."}),
    (24, {"code": ("qwen2.5-coder:7b", "4.7 GB"), "writing": ("qwen3:8b", "5.2 GB"),
          "note": "Good balance of speed and quality for 16 GB computers."}),
    (48, {"code": ("qwen2.5-coder:14b", "9.0 GB"), "writing": ("qwen3:14b", "9.3 GB"),
          "note": "Higher quality; each model loads only for its own steps."}),
    (10 ** 6, {"code": ("qwen3-coder:30b", "19 GB"), "writing": ("qwen3:30b", "19 GB"),
               "note": "Best local quality; both are mixture-of-experts models, so they are also fast."}),
]
OTHER_SUGGESTIONS = ["qwen2.5-coder:7b", "qwen2.5-coder:14b", "qwen3-coder:30b", "qwen3:8b", "qwen3:14b", "qwen3:30b",
                     "gemma3:12b", "llama3.1:8b", "gpt-oss:20b"]


def memory_gb():
    try:
        if IS_MAC:
            return round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2 ** 30)
        if IS_WINDOWS:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2 ** 30)
        import os
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30)
    except Exception:
        return None


def recommended_models():
    gb = memory_gb() or 16
    tier = next(t for limit, t in MODEL_TIERS if gb < limit)
    return {"memory_gb": gb, "code": {"name": tier["code"][0], "size": tier["code"][1]},
            "writing": {"name": tier["writing"][0], "size": tier["writing"][1]}, "note": tier["note"],
            "others": OTHER_SUGGESTIONS, "machine": platform.machine()}


class LLMError(RuntimeError):
    pass


class LoopDetected(LLMError):
    """The model started repeating itself (or writing endless whitespace)."""


def looping(text):
    """True when the end of a reply is a repetition: endless whitespace, or the same chunk three times in a row."""
    if len(text) > 300 and not text[-300:].strip():
        return True
    tail = text[-1500:]
    for k in range(12, 400):
        if 3 * k > len(tail):
            break
        a = tail[-k:]
        if a.strip() and a == tail[-2 * k:-k] == tail[-3 * k:-2 * k] and len(set(a)) > 2:
            return True
    return False


class LLMConfig:
    def __init__(self, provider, model, api_key=None, num_ctx=None, think=None):
        if provider not in PROVIDERS:
            raise LLMError(f"Unknown provider: {provider}")
        if not model:
            raise LLMError("Choose a model first.")
        if provider != "ollama" and not api_key:
            raise LLMError("Enter an API key for " + provider)
        self.provider, self.model, self.api_key, self.num_ctx = provider, model, api_key, num_ctx
        self.think = think       # how much the model thinks before it answers: one of thinking()["values"]; None = its default

    @property
    def is_local(self):
        return self.provider == "ollama"

    def describe(self):
        return f"{self.model} ({'local, Ollama' if self.is_local else self.provider + ' API'})"

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(d.get("provider", "ollama"), d.get("model"), d.get("api_key"), d.get("num_ctx"), d.get("think"))


def chat(cfg: LLMConfig, system: str, user: str, want_json=False, seed=None, timeout=1800, job=None, on_progress=None,
         schema=None, temperature=0.2, quick=False):
    """Send one system + user prompt; return the reply text. temperature: local models only (at 0.2 a retry of the same
    prompt repeats the same answer, whatever the seed; repairs raise it). quick: as little thinking as the model allows.

    Local and Claude replies stream: on_progress(tokens_so_far) is called as text arrives, and a stopped job ends the
    call at once instead of waiting for the model to finish."""
    if cfg.provider == "ollama":
        try:
            return _ollama(cfg, system, user, schema or want_json, seed, timeout, job, on_progress, temperature, quick)
        except LoopDetected:
            if job:
                job.say(f"{cfg.model} started repeating itself; asking again with a different seed")
            try:   # a fresh sample nearly always gets past a loop
                return _ollama(cfg, system, user, schema or want_json, (seed or 0) + 7919, timeout, job, on_progress, temperature=0.7)
            except LoopDetected:
                raise LLMError(f"{cfg.model} kept repeating itself. Try again, or choose a larger model.")
    if cfg.provider == "anthropic":
        return _anthropic(cfg, system, user, timeout, job, on_progress)
    if job:
        job.check_stop()
    if cfg.provider in ("openai", "openrouter"):
        return _openai_style(cfg, system, user, want_json, seed, timeout)
    if cfg.provider == "gemini":
        return _gemini(cfg, system, user, want_json, timeout)
    raise LLMError("Unknown provider")


def chat_json(cfg, system, user, seed=None, retries=1, job=None, on_progress=None, schema=None):
    """chat() and parse a JSON object from the reply, asking once more if the reply is not JSON.
    With a schema, a local model is held to that exact shape (and stops when the object is complete)."""
    reply = chat(cfg, system, user, want_json=True, seed=seed, job=job, on_progress=on_progress, schema=schema)
    for attempt in range(retries + 1):
        try:
            return parse_json_object(reply), reply
        except ValueError:
            if attempt == retries:
                raise LLMError("The model did not return valid JSON. Reply started with: " + reply[:300])
            reply = chat(cfg, system, user + "\n\nYour previous reply was not valid JSON. "
                         "Reply with one JSON object only, no prose, no code fences.", want_json=True, seed=seed,
                         job=job, on_progress=on_progress, schema=schema)


def parse_json_object(text):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object")
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def _estimate_ctx(*texts):
    words = sum(len(t.split()) for t in texts)
    need = int(words * 1.6) + 6000            # prompt tokens (rough) + room for the reply
    return max(8192, min(32768, 1 << (need - 1).bit_length()))


CLAUDE_LEVELS = ["low", "medium", "high", "xhigh", "max"]
CLAUDE_WITH_LEVELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")
_THINKING = {}


def thinking(provider, model):
    """The thinking settings a model offers, least first: {"values": [False, True] or ["low", "medium", ...], "default": ...}.
    Empty when there is nothing to set. Ollama says it itself for local models."""
    none = {"values": [], "default": None}
    if provider == "anthropic":
        return {"values": CLAUDE_LEVELS, "default": "high"} if str(model).startswith(CLAUDE_WITH_LEVELS) else none
    if provider != "ollama" or not model:
        return none
    if model not in _THINKING:
        d = show(model)
        if not d:
            return none
        t = d.get("thinking") or {}
        values = t.get("values") or ([False, True] if "thinking" in (d.get("capabilities") or []) else [])
        _THINKING[model] = {"values": values if len(values) > 1 else [], "default": t.get("default", values[-1] if values else None)}
    return _THINKING[model]


_SHOWN = {}


def show(model):
    """What Ollama says about an installed model (asked once per model: on some computers each answer takes a while)."""
    if model not in _SHOWN:
        try:
            r = requests.post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=10)
            if getattr(r, "ok", True) is False:
                return {}
            _SHOWN[model] = r.json()
        except Exception:   # no answer: the details are only a help, never a reason to stop
            return {}
    return _SHOWN[model]


def models_detail(names):
    """{"sizes": {model: billions of parameters}, "thinking": {model: settings}} for the installed models, asked side by side."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(8, len(names)))) as pool:
        got = list(pool.map(lambda m: (model_size_b(m), thinking("ollama", m)), names))
    return {"sizes": {m: g[0] for m, g in zip(names, got)}, "thinking": {m: g[1] for m, g in zip(names, got)}}


_WINDOW = {}                # model -> the context window it is loaded with
FIRST_ANSWER_LIMIT = 900    # seconds without any answer before LASDA says that Ollama is stuck


def window(model, *texts):
    """One context window per model for every call. Ollama unloads and reloads a model whenever the window changes: slow at
    best, and it can hang for good. So LASDA starts with the window its code prompts need, and it never shrinks."""
    floor = 16384 if (memory_gb() or 16) >= 12 else 8192
    _WINDOW[model] = max(floor, _WINDOW.get(model, 0), _estimate_ctx(*texts))
    return _WINDOW[model]


def _post(url, body, timeout, job):
    """requests.post that the Stop button can interrupt while the model has not answered yet."""
    box = {}

    def send():
        try:
            box["r"] = requests.post(url, json=body, stream=True, timeout=(10, timeout))
            if box.get("left"):
                box["r"].close()
        except Exception as e:
            box["error"] = e
    t = threading.Thread(target=send, daemon=True)
    t.start()
    waited = 0.0
    while t.is_alive():
        t.join(0.5)
        waited += 0.5
        if job is not None and job.stop_flag and t.is_alive():
            box["left"] = True
            raise StopRequested()
        if waited > FIRST_ANSWER_LIMIT:
            box["left"] = True
            raise LLMError("Ollama has not answered for 15 minutes. Quit the Ollama app, open it again, then try once more.")
    if "error" in box:
        raise box["error"]
    return box["r"]


# ---------- Ollama ----------

def _ollama(cfg, system, user, want_json, seed, timeout, job=None, on_progress=None, temperature=0.2, quick=False):
    body = {
        "model": cfg.model, "stream": True, "keep_alive": KEEP_ALIVE,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": temperature, "num_ctx": cfg.num_ctx or window(cfg.model, system, user),
                    "num_predict": MAX_REPLY_TOKENS},   # only a safety net: loops are caught by looping() below
    }
    if seed is not None:
        body["options"]["seed"] = int(seed)
    levels = thinking("ollama", cfg.model)["values"] if quick or cfg.think is not None else []
    if levels and (quick or cfg.think in levels):
        body["think"] = levels[0] if quick else cfg.think
    known = _SHOWN.get(cfg.model, {})   # filled by the model list in Step 1; no extra call here, so Stop always works at once
    thinks = body.get("think") not in (False, None) or (body.get("think") is None and not quick and "thinking" in (known.get("capabilities") or []))
    if thinks:
        body["options"]["num_predict"] = MAX_REPLY_TOKENS + MAX_THINKING_TOKENS
    if isinstance(want_json, dict):
        body["format"] = want_json        # a JSON schema: the reply must have exactly this shape
    elif want_json:
        body["format"] = "json"
    try:
        r = _post(f"{OLLAMA_URL}/api/chat", body, timeout, job)
    except requests.ConnectionError:
        raise LLMError("Ollama is not running. Open the Ollama app and try again.")
    if r.status_code == 404:
        raise LLMError(f"Model {cfg.model} is not downloaded in Ollama.")
    if r.status_code != 200:
        raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
    parts, tokens, thinking_text, last = [], 0, [], {}
    with r:
        for line in r.iter_lines():
            if job is not None and job.stop_flag:
                raise StopRequested()   # closing the stream makes Ollama stop generating
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("error"):
                raise LLMError(msg["error"])
            piece = (msg.get("message") or {}).get("content", "")
            thought = (msg.get("message") or {}).get("thinking")
            if not piece and thought:   # it is working, though nothing is written yet
                tokens += 1
                thinking_text.append(thought)
                if on_progress and tokens % 20 == 0:
                    on_progress(tokens)
                if tokens % 50 == 0 and looping("".join(thinking_text[-400:])):
                    raise LoopDetected(cfg.model)
            if piece:
                parts.append(piece)
                tokens += 1
                if on_progress and tokens % 20 == 0:
                    on_progress(tokens)
                if tokens % 25 == 0 and looping("".join(parts[-400:])):
                    raise LoopDetected(cfg.model)   # closing the stream stops the generation in Ollama
            if msg.get("done"):
                last = msg
                break
    if not "".join(parts).strip() and last.get("done_reason") == "length":
        raise LLMError(f"{cfg.model} spent all its room on thinking and gave no answer. Turn its Thinking down or off in Step 1, or choose another model.")
    return "".join(parts)

def warm(cfg):
    """Load a local model into memory in the background, so the next call starts at once."""
    if cfg.provider != "ollama":
        return
    threading.Thread(target=lambda: requests.post(f"{OLLAMA_URL}/api/generate",
                                                  json={"model": cfg.model, "keep_alive": KEEP_ALIVE,
                                                        "options": {"num_ctx": cfg.num_ctx or window(cfg.model)}}, timeout=300),
                     daemon=True).start()


def ollama_installed():
    if shutil.which("ollama") or (IS_MAC and __import__("os").path.exists("/Applications/Ollama.app")):
        return True
    if IS_WINDOWS:
        import os
        return os.path.exists(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"))
    return False


def start_ollama():
    """Start Ollama if it is installed but not running (as the OLSEDG Helper does)."""
    if ollama_status()[0] or not ollama_installed():
        return False
    try:
        if IS_MAC:
            subprocess.Popen(["open", "-g", "-a", "Ollama"])
        elif IS_WINDOWS:
            import os
            app = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama app.exe")
            subprocess.Popen([app] if os.path.exists(app) else ["ollama", "serve"], creationflags=0x08000000)
        else:
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def ollama_models_detail():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=4)
        r.raise_for_status()
        return [{"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 1)} for m in r.json().get("models", [])]
    except Exception:
        return []


def model_size_b(model):
    """Approximate size in billions of parameters, from Ollama's details or the model name (e.g. qwen3:8b, gemma4:e2b)."""
    try:
        ps = (show(model).get("details") or {}).get("parameter_size") or ""
        m = re.match(r"([0-9.]+)\s*([BM])", ps)
        if m:
            return round(float(m.group(1)) / (1000 if m.group(2) == "M" else 1), 1)
    except Exception:
        pass
    m = re.search(r"[:\-_]e?([0-9.]+)b\b", model.lower())
    return float(m.group(1)) if m else None


def ollama_delete(model):
    r = requests.delete(f"{OLLAMA_URL}/api/delete", json={"model": model}, timeout=60)
    if r.status_code != 200:
        raise LLMError(f"Could not delete {model}: {r.text[:200]}")


def ollama_status():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=4)
        r.raise_for_status()
        return True, [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return False, []


def ollama_pull(job, model):
    job.set_stage(f"Downloading {model} through Ollama", 0.0)
    try:
        r = requests.post(f"{OLLAMA_URL}/api/pull", json={"model": model, "stream": True}, stream=True,
                          timeout=(10, 3600))
    except requests.ConnectionError:
        raise LLMError("Ollama is not running. Open the Ollama app and try again.")
    last = None
    for line in r.iter_lines():
        job.check_stop()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("error"):
            raise LLMError(msg["error"])
        status = msg.get("status", "")
        if msg.get("total"):
            job.progress = msg.get("completed", 0) / msg["total"]
            job.stage = f"{status} {job.progress:.0%}"
        elif status != last:
            job.say(status)
        last = status
    job.set_stage(f"{model} is ready", 1.0)
    return {"model": model}


# ---------- Anthropic (Claude) ----------

def _anthropic(cfg, system, user, timeout, job=None, on_progress=None):
    import anthropic
    client = anthropic.Anthropic(api_key=cfg.api_key, timeout=timeout)
    params = dict(model=cfg.model, max_tokens=64000, system=system,
                  messages=[{"role": "user", "content": user}])
    effort = cfg.think if cfg.think in CLAUDE_LEVELS else "high"
    # Server-side fallback keeps a run going if the model declines; Haiku has none.
    use_fallback = cfg.model.startswith(CLAUDE_WITH_LEVELS)
    try:
        stream = (client.beta.messages.stream(**params, output_config={"effort": effort},
                                              betas=["server-side-fallback-2026-07-01"], fallbacks="default")
                  if use_fallback else client.messages.stream(**params))
        with stream as s:
            n = 0
            for _ in s.text_stream:
                n += 1
                if job is not None and job.stop_flag:
                    raise StopRequested()
                if on_progress and n % 20 == 0:
                    on_progress(n)
            msg = s.get_final_message()
    except anthropic.AuthenticationError:
        raise LLMError("The Anthropic API key was rejected.")
    except anthropic.NotFoundError:
        raise LLMError(f"Model {cfg.model} was not found for this API key.")
    except anthropic.RateLimitError:
        raise LLMError("Anthropic rate limit reached. Wait a minute and try again.")
    except anthropic.APIStatusError as e:
        raise LLMError(f"Anthropic API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise LLMError("Could not reach the Anthropic API. Check the internet connection.")
    if msg.stop_reason == "refusal":
        raise LLMError("Claude declined this request.")
    return "".join(b.text for b in msg.content if b.type == "text")


# ---------- OpenAI / OpenRouter ----------

def _openai_style(cfg, system, user, want_json, seed, timeout):
    url = ("https://api.openai.com/v1/chat/completions" if cfg.provider == "openai"
           else "https://openrouter.ai/api/v1/chat/completions")
    body = {"model": cfg.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if want_json:
        body["response_format"] = {"type": "json_object"}
    if seed is not None and cfg.provider == "openai":
        body["seed"] = int(seed)
    headers = {"Authorization": f"Bearer {cfg.api_key}"}
    if cfg.provider == "openrouter":
        headers["X-Title"] = "LASDA"
    try:
        r = requests.post(url, json=body, headers=headers, timeout=(15, timeout))
    except requests.ConnectionError:
        raise LLMError(f"Could not reach the {cfg.provider} API.")
    if r.status_code != 200:
        raise LLMError(f"{cfg.provider} error {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"].get("content") or ""


# ---------- Gemini ----------

def _gemini(cfg, system, user, want_json, timeout):
    model = cfg.model.removeprefix("models/")
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}]}
    if want_json:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    try:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          json=body, headers={"x-goog-api-key": cfg.api_key}, timeout=(15, timeout))
    except requests.ConnectionError:
        raise LLMError("Could not reach the Gemini API.")
    if r.status_code != 200:
        raise LLMError(f"Gemini error {r.status_code}: {r.text[:300]}")
    cands = r.json().get("candidates") or []
    if not cands:
        raise LLMError("Gemini returned no answer (possibly blocked).")
    return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))


# ---------- Cloud model lists (read live, so the dropdown never goes stale) ----------

_SKIP = re.compile(r"embed|tts|whisper|dall-e|image|audio|realtime|moderation|transcribe|search|computer", re.I)


def list_cloud_models(provider, api_key):
    if provider == "anthropic":
        import anthropic
        try:
            ids = [m.id for m in anthropic.Anthropic(api_key=api_key).models.list(limit=100)]
        except anthropic.AuthenticationError:
            raise LLMError("The Anthropic API key was rejected.")
        except anthropic.APIError as e:
            raise LLMError(f"Could not list Anthropic models: {e}")
        if DEFAULT_CLAUDE_MODEL in ids:
            ids.remove(DEFAULT_CLAUDE_MODEL)
            ids.insert(0, DEFAULT_CLAUDE_MODEL)
        return {"models": ids, "default": ids[0] if ids else DEFAULT_CLAUDE_MODEL}
    if provider == "openai":
        r = requests.get("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
        if r.status_code != 200:
            raise LLMError(f"OpenAI error {r.status_code}: {r.text[:200]}")
        ids = sorted((m["id"] for m in r.json()["data"] if not _SKIP.search(m["id"])), reverse=True)
        return {"models": ids, "default": ids[0] if ids else ""}
    if provider == "gemini":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                         headers={"x-goog-api-key": api_key}, timeout=20)
        if r.status_code != 200:
            raise LLMError(f"Gemini error {r.status_code}: {r.text[:200]}")
        ids = [m["name"].removeprefix("models/") for m in r.json().get("models", [])
               if "generateContent" in m.get("supportedGenerationMethods", []) and not _SKIP.search(m["name"])]
        return {"models": ids, "default": ids[0] if ids else ""}
    if provider == "openrouter":
        r = requests.get("https://openrouter.ai/api/v1/models", timeout=20)
        r.raise_for_status()
        ids = sorted(m["id"] for m in r.json()["data"])
        default = next((i for i in ids if i.startswith("anthropic/claude-opus")), ids[0] if ids else "")
        return {"models": ids, "default": default}
    raise LLMError("Unknown provider")
