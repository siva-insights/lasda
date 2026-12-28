"""Bunny, the help chat on the page: answers questions about LASDA from LASDA's own documentation and code.

For each question it picks the most relevant parts of the sources (README, HOW_IT_WORKS, the page, the helper window,
the Python code and the statistics library) by word overlap (BM25), and gives them to the interpretation model with
the question. With a local model nothing leaves the computer."""
import html
import math
import re
import sys
import threading
from collections import Counter
from pathlib import Path

from .llm import chat

NAME = "Bunny"   # the chat's name on the page (the page's chat labels say it too)

SYSTEM = f"""You are {NAME}, the friendly help chat inside LASDA (LLM Assisted Systematic Data Analysis), a tool that turns a
researcher's data and questions into a checked analysis, a Word report and an interactive dashboard. You answer
questions about using LASDA and about how it works, using ONLY the excerpts of LASDA's own documentation and code
given below. "The LASDA Helper" is the desktop app the page works through, not you. Rules:
- Answer for a researcher, in plain words: name the step, the part (e.g. 5.5) and the button to use. Mention files,
  functions or code only when the user asks how something is built.
- Be correct and specific; if the excerpts do not answer the question, say so plainly and suggest raising an issue
  (the Community link at the top right of the page). Never invent buttons, options or behaviour.
- When the page state shows an error, explain its likely cause first, then the fix.
- Keep answers short (under 180 words) unless the user asks for detail. Plain text; "- " for lists."""

_lock = threading.Lock()
_index = {}


def _root():
    """Where the sources are: the repository when run from source, the bundled copy in the app."""
    if getattr(sys, "_MEIPASS", None):
        base = Path(sys._MEIPASS)
        return {"docs": base / "source", "page": base, "code": base / "source", "library": base / "lasda_core" / "library"}
    repo = Path(__file__).resolve().parents[2]
    return {"docs": repo, "page": repo, "code": repo / "backend", "library": repo / "backend" / "lasda_core" / "library"}


def _files():
    r = _root()
    out = [(r["docs"] / "README.md", "doc"), (r["docs"] / "HOW_IT_WORKS.md", "doc"), (r["page"] / "index.html", "page"),
           (r["page"] / "helper.html", "page"), (r["code"] / "app.py", "code")]
    out += [(p, "code") for p in sorted((r["code"] / "lasda_core").glob("*.py"))]
    out += [(p, "code") for p in sorted(r["library"].glob("*.py"))] + [(p, "code") for p in sorted(r["library"].glob("*.R"))]
    return [(p, kind) for p, kind in out if p.exists()]


def _pieces(text, size=1400):
    """Paragraph-sized pieces of at most about `size` characters."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n|\n(?=\d+\. |- )", text):
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + para).strip()
    return out + ([cur] if cur else [])


def _chunks_md(name, text):
    out = []
    for p in re.split(r"\n(?=#{1,4} )", text):
        if p.strip():
            head = p.splitlines()[0].lstrip("# ").strip()
            # an entry that starts with a bold question or problem ("- **A button answers ...**") stands alone
            for entry in re.split(r"\n(?=- \*\*)", p):
                sub = re.match(r"- \*\*(.+?)\*\*", entry)
                label = f"{name}: {head}" + (f" / {sub.group(1)[:80]}" if sub else "")
                out += [(label, piece) for piece in _pieces(entry)]
    return out


def _chunks_py(name, text):
    parts = re.split(r"\n(?=(?:def |class |async def |@app\.)|[A-Z_]{3,} = )", text)
    out = []
    for p in parts:
        head = p.strip().splitlines()[0][:80] if p.strip() else ""
        for k in range(0, len(p), 3500):   # long functions in pieces
            out.append((f"{name}: {head}", p[k:k + 3500]))
    return out


def _chunks_html(name, text):
    out = []
    body = re.sub(r"<style.*?</style>", " ", text, flags=re.S)
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", body, re.S)
    page = re.sub(r"<script.*?</script>", " ", body, flags=re.S)
    # every help bubble on its own, under its question ("What is descriptive analysis?")
    for m in re.finditer(r'aria-label="([^"]*\?)"[^>]*>\?<span class="tooltip-text"[^>]*>(.*?)</span></span>', page, re.S):
        tip = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(2)))).strip()
        out.append((f"{name} (help text): {html.unescape(m.group(1))}", f"{html.unescape(m.group(1))} {tip}"))
    # the words a user sees: by step, and within a step by part (its numbered heading), help bubbles included
    plain = lambda h: html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))).strip()
    for sec in re.split(r"(?=<section )", page):
        title = re.search(r"<h2[^>]*>(.*?)</h2>", sec, re.S)
        step = html.unescape(re.sub(r"<[^>]+>", "", title.group(1))).strip() if title else "page"
        for part in re.split(r'(?=<h3 class="sub-title")', sec):
            words = plain(part)
            if len(words) <= 40:
                continue
            sub = re.match(r'<h3 class="sub-title"[^>]*>(.*?)</h3>', part, re.S)
            label = f"{step} / {plain(sub.group(1))}" if sub else step
            for k in range(0, len(words), 1400):
                out.append((f"{name} (what the page shows): {label}", (f"{step}: " if sub else "") + words[k:k + 1400]))
    # the page's behaviour: by function
    for js in scripts:
        for part in re.split(r"\n(?=\s*(?:async )?function |\s*// ---------- )", js):
            if len(part.strip()) > 60:
                head = part.strip().splitlines()[0][:80]
                for k in range(0, len(part), 3000):
                    out.append((f"{name} (page code): {head}", part[k:k + 3000]))
    return out


def _stem(w):
    """A light stem, so "started", "starting" and "starts" meet "start"."""
    for end in ("ing", "ed", "es", "s"):
        if len(w) > len(end) + 3 and w.endswith(end) and not w.endswith("ss"):
            return w[:-len(end)]
    return w


def _words(text):
    # part numbers (two numbers joined by a dot) are words too
    return [_stem(w) for w in re.findall(r"\d+\.\d+(?![\d.])|[a-z0-9_]+", text.lower()) if len(w) > 1]


def _build():
    chunks = []
    for path, kind in _files():
        text = path.read_text(encoding="utf-8", errors="replace")
        name = path.name
        parts = (_chunks_md(name, text) if path.suffix == ".md" else _chunks_html(name, text) if path.suffix == ".html"
                 else _chunks_py(name, text))
        # the chat's own page code would match every question about the chat's starters: left out
        parts = [(label, t) for label, t in parts if not (path.suffix == ".html" and re.search(r"\bchat[A-Z]\w*\(|\bCHAT\.", t))]
        chunks += [{"label": label, "text": t, "kind": kind, "words": Counter(_words(label + " " + t)),
                    "low": re.sub(r"\s+", " ", (label + " " + t).lower()),
                    "head": set(_words(label.split(":", 1)[-1]))} for label, t in parts]
    df = Counter()
    for c in chunks:
        df.update(set(c["words"]))
    avg = sum(sum(c["words"].values()) for c in chunks) / max(len(chunks), 1)
    overview = next((c["text"] for c in chunks if c["label"].startswith("HOW_IT_WORKS.md")), "")
    return {"chunks": chunks, "df": df, "n": len(chunks), "avg": avg, "overview": overview[:3000]}


def index():
    with _lock:
        if not _index:
            _index.update(_build())
        return _index


STOP = set("the a an and or of to in on for is are was be it this that with how what why do does can i my me we you "
           "your use using lasda there which when where from at by as not no get if".split())


def search(question, k=8, budget=14000):
    """The k most relevant excerpts (BM25), the user-facing docs and page text slightly preferred."""
    ix = index()
    terms = [w for w in _words(question) if w not in STOP]
    # exact wording counts too: a quoted message ('not found') and word pairs from the question ("report template")
    raw = _words(question)
    pairs = {f"{a} {b}" for a, b in zip(raw, raw[1:]) if a not in STOP or b not in STOP}
    quoted = {q.strip().lower() for q in re.findall(r"[\"'\u2018\u201c]([^\"'\u2019\u201d]{3,80})[\"'\u2019\u201d]", question)}
    scored = []
    for c in ix["chunks"]:
        length = sum(c["words"].values())
        s = 0.0
        for t in set(terms):
            f = c["words"].get(t, 0)
            if f:
                idf = math.log(1 + (ix["n"] - ix["df"][t] + 0.5) / (ix["df"][t] + 0.5))
                s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * length / ix["avg"]))
                if t in c["head"]:   # a word of the heading ("Getting started", "5.7 Results") counts extra
                    s += idf
        if s:
            s += 1.5 * sum(1 for ph in pairs if ph in c["low"])
            s *= 2 ** sum(1 for q in quoted if q in c["low"])   # the message the user saw, word for word
            scored.append((s * (1.6 if c["kind"] in ("doc", "page") else 1.0), c))
    scored.sort(key=lambda x: -x[0])
    picked, used = [], 0
    for _, c in scored:
        if len(picked) >= k or used + len(c["text"]) > budget:
            continue
        picked.append(c)
        used += len(c["text"])
    return picked


def answer(job, cfg, question, history=(), page_state="", reply_language=""):
    """One answer: the question, the conversation so far, the page state and the relevant excerpts."""
    question = question.strip()
    if not question:
        raise RuntimeError("Type a question first.")
    job.define_steps([("find", "Looking up LASDA's documentation and code"), ("answer", f"Answering ({cfg.describe()})")])
    job.step("find", "running")
    # a short follow-up ("and in R?") is searched together with the question before it
    last = [m.get("content", "") for m in list(history) if m.get("role") == "user"][-1:]
    short = len([w for w in _words(question) if w not in STOP]) < 5
    found = search(question + (" " + last[0] if short and last else ""))
    job.step("find", "done", f"{len(found)} excerpts")
    convo = "\n".join(f"{'User' if m.get('role') == 'user' else NAME}: {str(m.get('content', ''))[:1500]}"
                      for m in list(history)[-6:])
    excerpts = "\n\n".join(f"### {c['label']}\n{c['text']}" for c in found)
    user = f"""## Overview of LASDA (HOW_IT_WORKS.md)
{index()['overview']}

## Excerpts most relevant to the question
{excerpts or "(none found)"}

## What the user's page shows now
{page_state.strip() or "(not given)"}

## The conversation so far
{convo or "(this is the first question)"}

## The question
{question}"""
    job.step("answer", "running")
    from .languages import instruction
    rule = instruction(reply_language)   # the reader's language; LASDA's button and step names stay as on the page (English)
    system = SYSTEM + (f"\n{rule} Keep LASDA's button and step names in English, as the page shows them." if rule else "")
    reply = chat(cfg, system, user, job=job, on_progress=lambda n: job.step("answer", detail=f"{n} tokens"))
    job.step("answer", "done")
    return {"answer": reply.strip(), "sources": list(dict.fromkeys(c["label"].split(":")[0].split(" (")[0] for c in found))}
