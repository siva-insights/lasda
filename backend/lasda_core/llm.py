"""One `chat()` for every model source: local Ollama, or a cloud provider with the user's own API key.

API keys arrive with each request from the page and are never written to disk or to the run logs.
"""
import json
import re

import requests

from .config import OLLAMA_URL

PROVIDERS = {"ollama", "anthropic", "openai", "gemini", "openrouter"}
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"

# Local models suggested in the dropdown (name, download size, note). Users can type any Ollama model name.
RECOMMENDED_OLLAMA_MODELS = [
    {"name": "qwen2.5-coder:7b", "size": "4.7 GB", "note": "Good code writer for 16 GB machines"},
    {"name": "qwen2.5-coder:14b", "size": "9.0 GB", "note": "Better code, needs 24 GB+ memory"},
    {"name": "qwen2.5-coder:32b", "size": "20 GB", "note": "Best local code quality, needs 48 GB+"},
    {"name": "llama3.1:8b", "size": "4.9 GB", "note": "General model, fine for writing"},
    {"name": "gemma3:12b", "size": "8.1 GB", "note": "General model"},
    {"name": "gpt-oss:20b", "size": "14 GB", "note": "Reasoning model, slower"},
]


class LLMError(RuntimeError):
    pass


class LLMConfig:
    def __init__(self, provider, model, api_key=None, num_ctx=None):
        if provider not in PROVIDERS:
            raise LLMError(f"Unknown provider: {provider}")
        if not model:
            raise LLMError("Choose a model first.")
        if provider != "ollama" and not api_key:
            raise LLMError("Enter an API key for " + provider)
        self.provider, self.model, self.api_key, self.num_ctx = provider, model, api_key, num_ctx

    @property
    def is_local(self):
        return self.provider == "ollama"

    def describe(self):
        return f"{self.model} ({'local, Ollama' if self.is_local else self.provider + ' API'})"

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(d.get("provider", "ollama"), d.get("model"), d.get("api_key"), d.get("num_ctx"))


def chat(cfg: LLMConfig, system: str, user: str, want_json=False, seed=None, timeout=1800):
    """Send one system + user prompt; return the reply text."""
    if cfg.provider == "ollama":
        return _ollama(cfg, system, user, want_json, seed, timeout)
    if cfg.provider == "anthropic":
        return _anthropic(cfg, system, user, timeout)
    if cfg.provider in ("openai", "openrouter"):
        return _openai_style(cfg, system, user, want_json, seed, timeout)
    if cfg.provider == "gemini":
        return _gemini(cfg, system, user, want_json, timeout)
    raise LLMError("Unknown provider")


def chat_json(cfg, system, user, seed=None, retries=1):
    """chat() and parse a JSON object from the reply, asking once more if the reply is not JSON."""
    reply = chat(cfg, system, user, want_json=True, seed=seed)
    for attempt in range(retries + 1):
        try:
            return parse_json_object(reply), reply
        except ValueError:
            if attempt == retries:
                raise LLMError("The model did not return valid JSON. Reply started with: " + reply[:300])
            reply = chat(cfg, system, user + "\n\nYour previous reply was not valid JSON. "
                         "Reply with one JSON object only, no prose, no code fences.", want_json=True, seed=seed)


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


# ---------- Ollama ----------

def _ollama(cfg, system, user, want_json, seed, timeout):
    body = {
        "model": cfg.model, "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.2, "num_ctx": cfg.num_ctx or _estimate_ctx(system, user)},
    }
    if seed is not None:
        body["options"]["seed"] = int(seed)
    if want_json:
        body["format"] = "json"
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=(10, timeout))
    except requests.ConnectionError:
        raise LLMError("Ollama is not running. Open the Ollama app and try again.")
    if r.status_code == 404:
        raise LLMError(f"Model {cfg.model} is not downloaded in Ollama.")
    if r.status_code != 200:
        raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
    return (r.json().get("message") or {}).get("content", "")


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

def _anthropic(cfg, system, user, timeout):
    import anthropic
    client = anthropic.Anthropic(api_key=cfg.api_key, timeout=timeout)
    params = dict(model=cfg.model, max_tokens=64000, system=system,
                  messages=[{"role": "user", "content": user}])
    # Server-side fallback keeps a run going if the model declines; Haiku has none.
    use_fallback = any(cfg.model.startswith(p) for p in ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5"))
    try:
        if use_fallback:
            with client.beta.messages.stream(**params, output_config={"effort": "high"},
                                             betas=["server-side-fallback-2026-07-01"], fallbacks="default") as s:
                msg = s.get_final_message()
        else:
            with client.messages.stream(**params) as s:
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
