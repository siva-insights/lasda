"""Text analysis in Step 4 (themes, sentiment, coding of open answers): when the researcher asks for it, which column,
which method. Rules, no model: small models forget the method or invent themes, so what the researcher wrote decides.

Methods: "llm" (a language model on this computer drafts a codebook and codes every text), "classifier" (a RoBERTa model),
"topics" (word patterns) run through LASDA's tested library (lasda_text); "custom" is anything else the researcher names
(BERTopic, VADER, word clouds, ...): the code model writes it. The language model is the interpretation model chosen in Step 1:
local, the texts stay on the computer; cloud, they are sent to that provider, and the refined instruction (4.5) says so."""
import re

from . import llm

ASKS = re.compile(r"\b(themes?|thematic\w*|theming|topics?|topic model\w*|qualitativ\w*|sentiments?|content analysis|text (?:analy\w+|mining|classif\w+)|"
                  r"open[- ]?(?:ended|answers?|text)|free[- ]?text|codebook|(?:cod(?:e|ing)|classify\w*|categori[sz]e|label|summari[sz]e) (?:\w+ ){0,3}"
                  r"(?:texts?|comments?|reviews?|answers?|responses?|feedback|posts?|tweets?|transcripts?|interviews?))\b", re.I)
CUSTOM = re.compile(r"\b(bertopic|vader|textblob|spacy|gensim|word2vec|lexicon|n-?grams?|word ?clouds?|named entit\w+|"
                    r"readability|summari[sz]\w+|code written for this request)\b", re.I)
METHODS = (("classifier", re.compile(r"\b(\w*bert\w*|transformers?|classifiers?|zero[- ]?shot|hugging ?face)\b", re.I)),
           ("llm", re.compile(r"\b(llms?|language models?|gpt\S*|claude|gemma\S*|qwen\S*|llama\S*|mistral\S*|ollama|ai)\b", re.I)),
           ("lda", re.compile(r"\b(lda|latent dirichlet\w*( allocation)?)\b", re.I)),
           ("topics", re.compile(r"\b(topic model\w*|nmf|tf-?idf|key ?words?|word patterns?)\b", re.I)))
LOCAL = re.compile(r"\b(local(ly)?|offline|ollama|on (my|this|the) (own )?(computer|laptop|machine|pc|mac))\b", re.I)
MODEL_ID = re.compile(r"(?<![\w/.])([A-Za-z0-9][\w.-]*/[A-Za-z][\w.-]*)(?![\w/])")
NUMBERS = {w: i for i, w in enumerate("two three four five six seven eight nine ten eleven twelve".split(), start=2)}
SENTIMENT = ["positive", "neutral", "negative"]
LABEL = {"llm": "a language model", "classifier": "a RoBERTa classifier", "topics": "word patterns (topic model)", "lda": "an LDA topic model",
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
                    "several": x.get("several") is not False and str(x.get("several", "")).lower() != "no", "model": str(x.get("model") or "").strip(), "provider": str(x.get("provider") or "").strip(),
                    "suggested": suggested, "enabled": bool(x.get("enabled", not suggested)), "why": str(x.get("why") or "").strip(),
                    "data": str(x.get("data") or "").strip().strip("`"),
                    "waiting": [str(w) for w in x.get("waiting") or []] if isinstance(x.get("waiting"), list) else []})
    return out


def _method(words):
    if CUSTOM.search(words):
        return "custom"
    first = [(m.start(), name) for name, pat in METHODS for m in [pat.search(words)] if m]
    return min(first)[1] if first else ""


def _all_methods(words):
    """Every way of coding the researcher names, in their order: [(method, name)]. "an LDA topic model" is one (LDA)."""
    found = [(m.start(), "custom", m.group(0)) for m in CUSTOM.finditer(words) if "code written" not in m.group(0).lower()]
    spans = [(m.start(), m.end()) for m in CUSTOM.finditer(words)]
    found += [(m.start(), name, "") for name, pat in METHODS for m in pat.finditer(words)          # "BERTopic" is not also "BERT"
              if not (name == "topics" and (found or METHODS[2][1].search(words))) and not any(a <= m.start() < b or m.start() <= a < m.end() for a, b in spans)]
    seen, out = set(), []
    for _, method, name in sorted(found):
        if (method, name.lower()) not in seen:
            seen.add((method, name.lower()))
            out.append((method, name))
    return out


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


def settle(plan, prof, words, cfg, authoritative=False):
    """Complete the text items of a plan from the researcher's own words. cfg: the interpretation model, which can code texts.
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
    several_ways = _all_methods(asking) if not authoritative else []
    if len(several_ways) > 1:   # "with LDA, and also with an LLM": one analysis per way, side by side
        base = items[0] if items else normalize([{"id": "T1"}])[0]
        items[:] = [dict(items[n] if n < len(items) else dict(base, question=""), id=f"T{n + 1}", _way=way, suggested=False, enabled=True)
                    for n, way in enumerate(several_ways)]
        for x in items:   # a question that names another way belongs to that one
            if any(name and name.lower() in x["question"].lower() for m, name in several_ways if (m, name) != x["_way"]):
                x["question"] = ""
    for n, x in enumerate(items):
        way = x.pop("_way", None)
        if n and not way and not authoritative and not x["suggested"] and x["variables"] == items[0]["variables"]:   # the same request twice
            x.update(suggested=True, enabled=False)
        mine = next((s for s in (words or "").splitlines() if s.strip().startswith(x["id"] + ".")), "") or asking
        names = [c for _, c in cols]
        said = [c for c in names if c.lower() in mine.lower() or c.lower().replace("_", " ") in mine.lower()]
        if said or not x["variables"] or x["variables"][0] not in names:
            x["variables"] = (said or [c for c in names if _in(c, mine)] or names)[:1]
        x["method"] = way[0] if way else _method(mine) or ""
        hf = [m for m in MODEL_ID.findall(mine) if not re.search(r"\.(csv|xlsx?|sav|dta|txt|zip)\b", m, re.I)]
        if hf and x["method"] in ("", "classifier"):
            x["method"], x["model"] = "classifier", hf[0]
        elif x["method"] != "llm":
            x["model"] = ""
        x["provider"] = ""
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
        if x["method"] in ("", "llm"):
            x.update(method="llm", model=cfg.model, provider=cfg.provider)
            # "LLM" means the model chosen in Step 1 (cloud in cloud mode). A model on this computer only when the researcher says
            # so ("a local LLM", "on my computer") or names an installed one ("gemma4:e2b", "qwen3").
            asks_local = cfg.provider != "ollama" and LOCAL.search(mine)
            if asks_local or re.search(r"[\w.-]+:[\w.-]+|\b(gemma|qwen|llama|mistral|phi|deepseek|gpt-oss)\w*", mine, re.I):
                running, names = llm.ollama_status()
                said = [n for n in names if re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-]|\.\w)|(?<![\w.-]){re.escape(n.split(':')[0])}(?![\w:-]|\.\w)", mine, re.I)]
                local = said[0] if said else next((n for n in names if not re.search(r"cod(er|e)|embed|cloud", n, re.I)), "") if asks_local else ""
                wanted = re.search(r"(?<![\w/.-])([a-z][\w.-]*:[\w.-]*\w|(?:gemma|qwen|llama|mistral|phi|deepseek|gpt-oss)[\w.-]*\d[\w.-]*)", mine, re.I)
                if wanted and not said:   # a model named that is not on this computer: say so, never swap it silently
                    plan.setdefault("corrections", []).append({
                        "asked": f"{x['id']}: coding by {wanted.group(1)}", "done": f"coded by {local or cfg.model}",
                        "why": f"{wanted.group(1)} is not installed on this computer. Install it in the LASDA Helper (LLM Models), then refine again."})
                if local:
                    x.update(model=local, provider="ollama")
                elif asks_local:
                    plan.setdefault("corrections", []).append({
                        "asked": f"{x['id']}: coding by a local language model", "done": LABEL["topics"],
                        "why": "No local model is installed" + ("" if running else " or Ollama is not running")
                               + ". Install one in the LASDA Helper (LLM Models); your texts are not sent to the cloud model instead."})
                    x.update(method="topics", model="", provider="")
        if not x["question"] or "in plain words" in x["question"].lower():
            x["question"] = (f"How positive or negative are the texts in {', '.join(x['variables'])}?" if x["themes"] == SENTIMENT else
                             f"Which themes are there in {', '.join(x['variables'])}?")
        named = way[1] if way else (CUSTOM.search(mine).group(0) if CUSTOM.search(mine) else "")
        if x["method"] == "custom" and named and named.lower() not in x["question"].lower() and "code written" not in named.lower():
            x["question"] = f"{x['question'].rstrip('.')}{'' if x['question'].rstrip().endswith('?') else '.'} Use {named}."   # the code model must know the technique
    plan["text"] = [x for x in items if x["variables"]]
    return warnings


def call(x):
    """The LASDA library call for one text item (Python)."""
    more = ""
    if x["method"] == "llm":
        if (x.get("provider") or "ollama") == "ollama":
            levels = llm.thinking("ollama", x["model"])["values"]
            options = {"num_ctx": llm.window(x["model"]), **({"think": levels[0]} if levels else {})}
        else:   # coding is a simple task: little thinking keeps it quick and cheap
            options = {"provider": x["provider"], **({"effort": "low"} if llm.thinking(x["provider"], x["model"])["values"] else {})}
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


def cloud(x):
    """Does this item send its texts to a cloud model?"""
    return x.get("method") == "llm" and (x.get("provider") or "ollama") != "ollama"


def table_for_model(name, plan, writer):
    """May this result table go to the model that writes the report? Texts and quotes go to a cloud model only when it has read
    the texts anyway, because the researcher let it code them."""
    x = next((x for x in plan.get("text") or [] if name.lower().startswith(x["id"].lower() + "_")), None)
    if writer.is_local or not x or (cloud(x) and x["provider"] == writer.provider):
        return True
    mine = name[len(x["id"]) + 1:]      # code the model wrote may put real texts into any table
    return x.get("method") != "custom" and (mine in ("themes", "checks") or mine.startswith("by_"))


