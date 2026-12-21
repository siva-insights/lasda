"""Text analysis in Step 4 (themes, sentiment, coding of open answers): when the researcher asks for it, which column,
which method. Rules, no model: small models forget the method or invent themes, so what the researcher wrote decides.

Methods: "llm" (a language model on this computer drafts a codebook and codes every text), "classifier" (a RoBERTa model),
"topics" (word patterns) run through LASDA's tested library (lasda_text); "custom" is anything else the researcher names
(BERTopic, VADER, word clouds, ...): the code model writes it. Texts never leave the computer."""
import re

from . import llm

ASKS = re.compile(r"\b(themes?|thematic\w*|theming|topics?|topic model\w*|qualitativ\w*|sentiments?|content analysis|text (?:analy\w+|mining|classif\w+)|"
                  r"open[- ]?(?:ended|answers?|text)|free[- ]?text|codebook|(?:cod(?:e|ing)|classify\w*|categori[sz]e|label|summari[sz]e) (?:\w+ ){0,3}"
                  r"(?:texts?|comments?|reviews?|answers?|responses?|feedback|posts?|tweets?|transcripts?|interviews?))\b", re.I)
CUSTOM = re.compile(r"\b(bertopic|lda|latent dirichlet|vader|textblob|spacy|gensim|word2vec|lexicon|n-?grams?|word ?clouds?|named entit\w+|"
                    r"readability|summari[sz]\w+|code written for this request)\b", re.I)
METHODS = (("classifier", re.compile(r"\b(\w*bert\w*|transformers?|classifiers?|zero[- ]?shot|hugging ?face)\b", re.I)),
           ("llm", re.compile(r"\b(llms?|language models?|gpt\S*|claude|gemma\S*|qwen\S*|llama\S*|mistral\S*|ollama|ai)\b", re.I)),
           ("topics", re.compile(r"\b(topic model\w*|nmf|tf-?idf|key ?words?|word patterns?)\b", re.I)))
MODEL_ID = re.compile(r"(?<![\w/.])([A-Za-z0-9][\w.-]*/[A-Za-z][\w.-]*)(?![\w/])")
NUMBERS = {w: i for i, w in enumerate("two three four five six seven eight nine ten eleven twelve".split(), start=2)}
SENTIMENT = ["positive", "neutral", "negative"]
LABEL = {"llm": "a language model on this computer", "classifier": "a RoBERTa classifier", "topics": "word patterns (topic model)",
         "custom": "code written for this request"}


def asked(words):
    return any(ASKS.search(s) for s in sentences(words))


def sentences(words):
    return [s for s in re.split(r"\n|(?<=[.?!;])\s", words or "") if s.strip()]


def columns(prof):
    """Columns that hold sentences (open answers, comments): [(dataset, name)], the most text-like first."""
    out = []
    for d in prof.get("datasets", []):
        for c in d.get("columns", []):
            tops = [str(t) for t in (c.get("top_values") or {})]
            size = sum(len(t) for t in tops) / len(tops) if tops else 0
            spaces = sum(" " in t for t in tops) / len(tops) if tops else 0
            if c.get("kind") in ("text", "categorical") and size >= 12 and spaces >= 0.5 and not c["name"].endswith("_id"):
                out.append((c["kind"] != "text", -size, d.get("dataset", ""), c["name"]))
    return [(d, n) for _, _, d, n in sorted(out)]


def normalize(raw):
    out = []
    for i, x in enumerate([x for x in raw or [] if isinstance(x, dict)], start=1):
        themes = x.get("themes") or []
        themes = [str(t).strip() for t in (themes if isinstance(themes, list) else re.split(r"[;\n]", str(themes))) if str(t).strip()]
        vs = x.get("variables") or x.get("text") or []
        vs = [str(v).strip().strip("`") for v in (vs if isinstance(vs, list) else str(vs).split(",")) if str(v).strip()]
        group = str(x.get("group_by") or "").strip()
        try:
            n = int(float(x.get("n_themes") or 0))
        except (TypeError, ValueError):
            n = 0
        suggested = bool(x.get("suggested", False))
        out.append({"id": str(x.get("id") or f"T{i}").strip().replace(" ", ""), "question": str(x.get("question") or "").strip(),
                    "variables": vs[:1], "method": x["method"] if x.get("method") in LABEL else "", "themes": themes[:30],
                    "n_themes": n if 2 <= n <= 30 else None, "group_by": "" if group.lower() in ("none", "empty", "null") else group,
                    "several": x.get("several") is not False and str(x.get("several", "")).lower() != "no", "model": str(x.get("model") or "").strip(),
                    "suggested": suggested, "enabled": bool(x.get("enabled", not suggested)), "why": str(x.get("why") or "").strip(),
                    "data": str(x.get("data") or "").strip().strip("`"),
                    "waiting": [str(w) for w in x.get("waiting") or []] if isinstance(x.get("waiting"), list) else []})
    return out


def _method(words):
    if CUSTOM.search(words):
        return "custom"
    first = [(m.start(), name) for name, pat in METHODS for m in [pat.search(words)] if m]
    return min(first)[1] if first else ""


def _themes(words):
    """Themes the researcher lists: "themes: price, delivery and staff"."""
    m = re.search(r"\b(?:themes?|categories|codes|labels)\b(?:\s+(?:are|like|such as|namely))?\s*:\s*([^\n]+)|\b(?:themes?|categories|codes)\s+(?:such as|like|namely)\s+([^\n.]+)",
                  words, re.I)
    if not m:
        return []
    text = re.sub(r"\.\s.*$|\.$", "", (m.group(1) or m.group(2)).strip())
    parts = re.split(r"\s*;\s*" if ";" in text else r"\s*,\s*(?:and\s+)?|\s+and\s+", text)
    return [p.strip(" \"'") for p in parts if 1 < len(p.strip()) <= 200]


def _in(name, words):
    """Do the researcher's words mention this column or theme ("customer_plan" by "plan")? Endings may differ."""
    have = re.findall(r"[a-z]+", words.lower())
    want = [w for w in re.findall(r"[a-z]+", name.lower()) if len(w) > 2]
    return bool(want) and (name.lower() in words.lower() or any(w[:5] == h[:5] for w in want for h in have if len(h) > 2))


_NO_THEME = {"main", "key", "major", "theme", "themes", "topic", "topics", "category", "categories", "sentiment", "text", "texts", "comments"}


def _really_named(themes, words, columns):
    """The model's list of themes, only if the researcher wrote every one of them (a small model fills in "main themes")."""
    have = {w[:5] for w in re.findall(r"[a-z]+", words.lower())}
    skip = _NO_THEME | {w for c in columns for w in re.findall(r"[a-z]+", str(c).lower())}
    real = [t for t in themes if (w := [w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2]) and not set(w) <= skip and all(x[:5] in have for x in w)]
    return real if len(real) > 1 and len(real) == len(themes) else []


def settle(plan, prof, words, model="", authoritative=False):
    """Complete the text items of a plan from the researcher's own words. model: the local model that can code texts, or "".
    Returns warnings."""
    items, cols, warnings = plan.setdefault("text", []), columns(prof), []
    wants = asked(words)
    if wants and not items:
        items.append(normalize([{"id": "T1"}])[0])
    if not wants and not authoritative:
        for x in items:   # an idea of the model
            x.update(suggested=True, enabled=False)
    if wants and not cols:
        warnings.append("Text analysis needs a column with free text (comments, open answers), and LASDA found none in the data.")
    asking = "\n".join(s for s in sentences(words) if ASKS.search(s) or _method(s)) or (words or "")
    for n, x in enumerate(items):
        if n and not authoritative and not x["suggested"] and x["variables"] == items[0]["variables"]:   # the same request twice
            x.update(suggested=True, enabled=False)
        mine = next((s for s in (words or "").splitlines() if s.strip().startswith(x["id"] + ".")), "") or asking
        names = [c for _, c in cols]
        said = [c for c in names if c.lower() in mine.lower() or c.lower().replace("_", " ") in mine.lower()]
        if said or not x["variables"] or x["variables"][0] not in names:
            x["variables"] = (said or [c for c in names if _in(c, mine)] or names)[:1]
        x["method"] = _method(mine) or ""
        hf = [m for m in MODEL_ID.findall(mine) if not re.search(r"\.(csv|xlsx?|sav|dta|txt|zip)\b", m, re.I)]
        if hf and x["method"] in ("", "classifier"):
            x["method"], x["model"] = "classifier", hf[0]
        elif x["method"] != "llm":
            x["model"] = ""
        listed = _themes(mine)
        x["themes"] = listed or _really_named(x["themes"], words or "", x["variables"] + [x["group_by"]])
        if re.search(r"\bsentiments?\b", mine, re.I) and not listed:
            x.update(themes=list(SENTIMENT), several=False)
            x["method"] = x["method"] or "classifier"
        m = re.search(r"\b(\d{1,2}|" + "|".join(NUMBERS) + r")\s+(?:main |key |major |broad )?(?:themes|topics|categories)\b", mine, re.I)
        x["n_themes"] = (int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1).lower()]) if m else None
        if re.search(r"\b(one|single) (theme|topic|category|label|code) (per|for each)\b", mine, re.I):
            x["several"] = False
        facts = {c["name"]: c for d in prof.get("datasets", []) for c in d.get("columns", [])}
        if x["group_by"] and (x["group_by"] not in facts or x["group_by"] in x["variables"] or not _in(x["group_by"], words or "")):
            x["group_by"] = ""
        if not x["group_by"]:
            m = re.search(r"\b(?:by|across|between|compare\w*|per|for each)\b(.*)", mine, re.I)
            x["group_by"] = next((c for c in facts if m and c not in x["variables"] and re.search(rf"\b{re.escape(c)}s?\b|\b{re.escape(c.replace('_', ' '))}s?\b", m.group(1), re.I)), "")
        if x["method"] == "llm" or not x["method"]:
            if model:
                x.update(method="llm", model=model)
            else:
                if x["method"] == "llm":
                    plan.setdefault("corrections", []).append({
                        "asked": f"{x['id']}: coding by a language model", "done": LABEL["classifier" if x["themes"] else "topics"],
                        "why": "Texts are only read on this computer, and no local model is installed. Install one in the LASDA Helper (LLM Models)."})
                x.update(method="classifier" if x["themes"] else "topics", model="")
        if not x["question"] or "in plain words" in x["question"].lower():
            x["question"] = (f"How positive or negative are the texts in {', '.join(x['variables'])}?" if x["themes"] == SENTIMENT else
                             f"Which themes are there in {', '.join(x['variables'])}?")
        named = CUSTOM.search(mine)
        if x["method"] == "custom" and named and named.group(0).lower() not in x["question"].lower() and "code written" not in named.group(0).lower():
            x["question"] = f"{x['question'].rstrip('.')}{'' if x['question'].rstrip().endswith('?') else '.'} Use {named.group(0)}."   # the code model must know the technique
    plan["text"] = [x for x in items if x["variables"]]
    return warnings


def coder(cfg):
    """The local model that reads texts: the interpretation (or planning) model if it is local, else an installed one."""
    if cfg.provider == "ollama":
        return cfg.model
    try:
        names = [m["name"] for m in llm.requests.get(f"{llm.OLLAMA_URL}/api/tags", timeout=3).json().get("models", [])]
    except Exception:
        return ""
    return next((n for n in names if not re.search(r"cod(er|e)|embed|cloud", n, re.I)), "")


def call(x):
    """The LASDA library call for one text item (Python)."""
    more = ""
    if x["method"] == "llm":
        levels = llm.thinking("ollama", x["model"])["values"]
        options = {"num_ctx": llm.window(x["model"]), **({"think": levels[0]} if levels else {})}
        more = f", model={x['model']!r}, options={options!r}"
    elif x.get("model"):
        more = f", model={x['model']!r}"
    return (f"lasda_text({x['id']!r}, {x.get('data') or 'analysis_data'}, {x['variables'][0]!r}, method={x['method']!r}, question={x['question']!r}, "
            f"themes={x['themes']!r}, n_themes={x['n_themes']!r}, group_by={x['group_by'] or None!r}, several={x['several']!r}{more})")


SCHEMA = """  "text": [
    {"id": "T1", "question": "what to find in the texts, in plain words", "variables": ["exact name of the ONE column with free text"],
     "themes": ["only themes the researcher names; else empty"], "group_by": "exact variable name to compare themes by, or empty",
     "suggested": false, "why": "one sentence"}
  ],
"""
RULE = """- Themes, topics, sentiment or coding of free text (comments, open answers, reviews) go into "text", in no other list: LASDA has its
  own text analysis. Do not invent themes.
"""


def table_for_model(name, plan, local):
    """May this result table go to the model that writes the report? Texts and quotes only to a model on this computer."""
    x = next((x for x in plan.get("text") or [] if name.lower().startswith(x["id"].lower() + "_")), None)
    if local or not x:
        return True
    mine = name[len(x["id"]) + 1:]      # code the model wrote may put real texts into any table
    return x.get("method") != "custom" and (mine in ("themes", "checks") or mine.startswith("by_"))


