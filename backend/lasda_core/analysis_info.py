"""The config file (Word): every input of an analysis so far, readable by people and loadable by LASDA.

Download Config (Steps 4 to 7) writes it, and every report comes with one (Analysis Info); Load Config (Step 3) reads it
back, also after the user edits it in Word. Only what the user has entered or generated is in it. The layout is plain
headings and "Key: value" lines, so it survives editing. API keys are never written.
"""
import re
from datetime import datetime

from docx import Document
from docx.shared import Pt, RGBColor

from .config import LASDA_VERSION

LANGS = {"python": "Python", "r": "R", "stata": "Stata", "spss": "SPSS"}
PROVIDERS = {"ollama": "Local (Ollama)", "anthropic": "Anthropic (Claude)", "openai": "OpenAI", "gemini": "Google Gemini",
             "openrouter": "OpenRouter"}
HYP_ROLES = (("Moderator", "moderator"), ("Mediator", "mediator"), ("Grouped by", "cluster_variable"), ("Second measure", "paired_with"),
             ("Reference group", "reference_group"), ("One group vs the rest", "one_vs_rest"), ("Only these groups", "only_groups"), ("Second moderator", "moderator2"),
             ("Mediator order", "mediator_order"), ("Mediator links", "mediator_links"), ("Paths the moderator changes", "moderator_paths"),
             ("Paths the second moderator changes", "moderator2_paths"))
DASH_CHART = (("Title", "title"), ("Type", "type"), ("Across (x)", "x"), ("Up (y)", "y"), ("Colour by", "color"), ("Summary", "agg"),
              ("Description", "description"))
DIRECTIONS = ("positive", "negative", "difference", "none")


def safe_name(name):
    """A file-name-safe version of the analysis name (letters, digits, - and _)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip()).strip("_")[:40]
    return s or "Untitled"


def stamp(dt=None):
    return (dt or datetime.now()).strftime("%Y-%m-%d_%H%M")


def file_names(analysis_name, dt=None):
    n, t = safe_name(analysis_name), stamp(dt)
    return {"report": f"LASDA_{n}_Analysis_{t}.docx", "info": f"LASDA_{n}_Analysis_Info_{t}.docx",
            "config": f"LASDA_{n}_Config_{t}.docx",
            "zip": f"LASDA_{n}_Replication_{t}", "folder": f"{n}_{(dt or datetime.now()).strftime('%Y-%m-%d_%H%M%S')}"}


# ---------- Writing ----------

def _h(doc, text, level):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0x23, 0x46, 0xC4)


def _kv(doc, key, value):
    p = doc.add_paragraph()
    p.add_run(f"{key}: ").bold = True
    p.add_run(str(value if value is not None else ""))


def _lines(doc, text):
    """Text exactly as entered: one paragraph per line, blank lines kept."""
    for line in str(text or "").split("\n"):
        p = doc.add_paragraph(line)
        for r in p.runs:
            r.font.size = Pt(10.5)


def build(path, cfg):
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    def section(title, text):   # only what was entered: an empty box gets no heading
        if str(text or "").strip():
            _h(doc, title, 1)
            _lines(doc, text)

    def changes(title, items):
        section(title, "\n".join(f"{c.get('asked', '')} \u2192 {c.get('done', '')}" + (f" | Why: {c['why']}" if c.get("why") else "") for c in items or []))

    def prompts_of(keys):   # the full code prompts the researcher edited (4.5, 5.5)
        for k in keys:
            p = (cfg.get("edited_prompts") or {}).get(k) or {}
            section(f"Edited system prompt ({k})", p.get("system"))
            section(f"Edited code prompt ({k})", p.get("prompt"))
    edited = list(cfg.get("edited_prompts") or {})

    _h(doc, "LASDA Config", 0)
    doc.add_paragraph(f"Saved {datetime.now().strftime('%Y-%m-%d %H:%M')} with LASDA {LASDA_VERSION}. To restore this "
                      "analysis, use Load Config in Step 3 of LASDA. You may edit the text in Word first; keep "
                      "the headings and the words before each colon.").runs[0].italic = True

    _h(doc, "Analysis", 1)
    _kv(doc, "Analysis name", cfg.get("analysis_name", ""))

    _h(doc, "LLM setup", 1)
    provider = cfg.get("provider", "ollama")
    _kv(doc, "Model source", PROVIDERS.get(provider, provider))
    _kv(doc, "Code model", cfg.get("model", ""))
    _kv(doc, "Writing model", cfg.get("writing_model") or cfg.get("model", ""))
    for key, k in (("Code model thinking", "code_think"), ("Writing model thinking", "writer_think")):
        if cfg.get(k) not in (None, ""):
            _kv(doc, key, {True: "on", False: "off"}.get(cfg[k], cfg[k]))
    _kv(doc, "Preparation language", LANGS.get(cfg.get("prep_language") or "python", cfg.get("prep_language", "")))
    _kv(doc, "Analysis language", LANGS.get(cfg.get("language", "python"), cfg.get("language", "")))
    if cfg.get("stata_path"):
        _kv(doc, "Stata path", cfg["stata_path"])
    doc.add_paragraph("API keys are never saved in this file.").runs[0].italic = True

    _h(doc, "Data", 1)
    _kv(doc, "Data folder", cfg.get("folder", ""))
    _kv(doc, "Data files", "; ".join(cfg.get("files") or []))
    _kv(doc, "Example rows shared with the model", "yes" if cfg.get("include_samples") else "no")
    if cfg.get("data_ready"):
        _kv(doc, "Ready to analyse", {"ready": "yes", "prep": "no, needs preprocessing"}.get(cfg["data_ready"], cfg["data_ready"]))

    _h(doc, "Settings", 1)
    _kv(doc, "Significance level", cfg.get("alpha", 0.05))
    _kv(doc, "Random seed", cfg.get("seed", 42))
    _kv(doc, "Repair attempts per section", cfg.get("max_attempts", 4))
    _kv(doc, "Robustness checks", "; ".join(cfg.get("robustness") or []))
    if cfg.get("use_library") is False:
        _kv(doc, "LASDA library", "off: the code model writes every part")
    _kv(doc, "Insights", "; ".join(cfg.get("insights") or []))

    _kv(doc, "Cleaning", "; ".join(cfg.get("cleaning") or []))
    section("Hypotheses", cfg.get("hypotheses"))

    section("Data preparation instructions", cfg.get("prep_instructions"))
    changes("What the model changed (preprocessing)", cfg.get("prep_corrections"))
    section("Refined preprocessing instruction", cfg.get("prep_instruction"))
    prompts_of([k for k in edited if k == "prepare"])
    prep = cfg.get("prep") if not (cfg.get("prep_instruction") or "").strip() else None   # the refined text says it all
    if prep:
        _h(doc, "Approved data preparation plan", 1)
        _kv(doc, "Combine", prep.get("combine", ""))
        for title, key in (("Preparation steps", "steps"), ("New variables", "new_variables"), ("Exclusions", "exclusions"),
                           ("Exploratory checks", "checks")):
            _h(doc, title, 2)
            _lines(doc, "\n".join(prep.get(key) or []))
    section("Instructions for the analysis", cfg.get("analysis_instructions"))
    section("Charts you want", cfg.get("charts"))   # older pages had a separate chart list
    changes("What the model changed (analysis)", cfg.get("corrections"))
    section("Refined analysis instruction", cfg.get("instruction"))
    prompts_of([k for k in edited if k != "prepare"])
    section("Analysis prompt template", cfg.get("template"))
    section("Report instructions", cfg.get("instructions"))
    outline = cfg.get("report_template") or {}
    if outline.get("sections"):
        _h(doc, "Report template", 1)
        _kv(doc, "File", outline.get("file", ""))
        _kv(doc, "Title", outline.get("title", ""))
        for i, x in enumerate(outline["sections"], start=1):
            _h(doc, f"Template section {i}, level {x.get('level', 1)}: {x.get('heading', '')}", 1)
            _lines(doc, x.get("guidance", ""))
    section("Dashboard instruction", cfg.get("dash_instruction"))
    dash = cfg.get("dash_plan")
    if dash:
        _h(doc, "Dashboard plan", 1)
        for key, k in (("Title", "title"), ("Description", "description"), ("Dataset", "data")):
            _kv(doc, key, dash.get(k, ""))
        _kv(doc, "Filters", ", ".join(dash.get("filters") or []))
        for x in dash.get("kpis") or []:
            _kv(doc, "Key number", f"{x.get('label', '')} = {x.get('agg', 'count')}" + (f" of {x['column']}" if x.get("column") else ""))
        for i, x in enumerate(dash.get("charts") or [], start=1):
            _h(doc, f"Dashboard chart {i}", 1)
            for key, k in DASH_CHART:
                _kv(doc, key, x.get(k, ""))

    plan = cfg.get("plan")
    def more(x):
        if x.get("data"):
            _kv(doc, "Dataset", x["data"])
        if x.get("suggested"):
            _kv(doc, "Suggested by the model", "yes")
    if plan:
        _h(doc, "Approved analysis plan", 1)
        if cfg.get("approved_at"):
            _kv(doc, "Approved at", cfg["approved_at"])
        _kv(doc, "Report title", plan.get("title", ""))
        if plan.get("notes"):
            _h(doc, "Other instructions", 2)
            _lines(doc, "\n".join(plan["notes"]))
        _h(doc, "Data preparation", 2)
        _lines(doc, plan.get("data_preparation", ""))
        _h(doc, "Descriptive statistics", 2)
        _lines(doc, plan.get("descriptives", ""))
        _h(doc, "Figures", 2)
        _lines(doc, "\n".join(plan.get("figures") or []))
        for x in plan.get("descriptive", []):
            _h(doc, f"Descriptive {x['id']}", 2)
            _kv(doc, "Question", x.get("question", ""))
            _kv(doc, "Variables", ", ".join(x.get("variables") or []))
            _kv(doc, "Group by", x.get("group_by", ""))
            _kv(doc, "Time variable", x.get("time_var", ""))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
            more(x)
        for x in plan.get("explore", []):
            _h(doc, f"Explore {x['id']}", 2)
            _kv(doc, "Question", x.get("question", ""))
            _kv(doc, "Kind", x.get("kind", ""))
            _kv(doc, "Variables", ", ".join(x.get("variables") or []))
            _kv(doc, "Outcome", x.get("outcome", ""))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
            more(x)
        for x in plan.get("predictive", []):
            _h(doc, f"Predictive {x['id']}", 2)
            _kv(doc, "Question", x.get("question", ""))
            _kv(doc, "Outcome", x.get("outcome", ""))
            _kv(doc, "Kind", x.get("kind", "predict"))
            _kv(doc, "Predictors", ", ".join(x.get("variables") or []))
            _kv(doc, "Time variable", x.get("time_var", ""))
            _kv(doc, "Horizon", str(x.get("horizon") or ""))
            _kv(doc, "Per period", x.get("agg", "sum"))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
            more(x)
        for x in plan.get("prescriptive", []):
            _h(doc, f"Prescriptive {x['id']}", 2)
            _kv(doc, "Question", x.get("question", ""))
            _kv(doc, "Outcome", x.get("outcome", ""))
            _kv(doc, "Goal", "lower" if x.get("goal") == "min" else "raise")
            _kv(doc, "Levers", ", ".join(x.get("variables") or []))
            _kv(doc, "Controls", ", ".join(x.get("controls") or []))
            _kv(doc, "Scenarios", " | ".join(f"{sc['name']}: " + ", ".join(f"{k} {v}" for k, v in sc["changes"].items())
                                             for sc in x.get("scenarios") or []))
            _kv(doc, "Cost per unit", "; ".join(f"{k}: {v:g}" for k, v in (x.get("costs") or {}).items()))
            _kv(doc, "Allowed change", "; ".join(f"{k}: {b[0]:g} to {b[1]:g}" for k, b in (x.get("bounds") or {}).items()))
            _kv(doc, "Budget", "" if x.get("budget") is None else f"{x['budget']:g}")
            _kv(doc, "Causal assumption accepted", "yes" if x.get("assumption_accepted") else "no")
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
            more(x)
        for x in plan.get("text", []):
            _h(doc, f"Text analysis {x['id']}", 2)
            for key, v in (("Question", x.get("question", "")), ("Text column", ", ".join(x.get("variables") or [])), ("Method", x.get("method", "")),
                           ("Text model", x.get("model", "")), ("Text model provider", x.get("provider", "")), ("Themes", "; ".join(x.get("themes") or [])), ("Number of themes", x.get("n_themes") or ""),
                           ("Group by", x.get("group_by", "")), ("Several themes per text", "yes" if x.get("several", True) else "no"),
                           ("Included", "yes" if x.get("enabled", True) else "no")):
                _kv(doc, key, v)
            more(x)
        for x in plan.get("charts", []):
            _h(doc, f"Chart {x['id']}", 2)
            _kv(doc, "Chart", x.get("question", ""))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
            more(x)
        for h in plan.get("hypotheses", []):
            _h(doc, f"Hypothesis {h.get('id', '')}", 2)
            _kv(doc, "Included", "yes" if h.get("enabled", True) else "no")
            _kv(doc, "Model", h.get("model", ""))
            _kv(doc, "Statement", h.get("statement", ""))
            _kv(doc, "Outcome", h.get("dependent_variable", ""))
            _kv(doc, "Predictors", ", ".join(h.get("independent_variables") or []))
            _kv(doc, "Controls", ", ".join(h.get("controls") or []))
            _kv(doc, "Test or model", h.get("test", ""))
            _kv(doc, "Expected direction", h.get("expected_direction", ""))
            _kv(doc, "Key quantity", h.get("key_quantity", ""))
            _kv(doc, "Assumption checks", h.get("assumption_checks", ""))
            for key, k in HYP_ROLES:
                if h.get(k):
                    _kv(doc, key, h[k])
            if h.get("squared"):
                _kv(doc, "Curved effect (squared term)", ", ".join(h["squared"]))
            if len(h.get("mediators") or []) > 1:
                _kv(doc, "Mediators", ", ".join(h["mediators"]))
            if h.get("moderators_interact"):
                _kv(doc, "Moderators interact", "yes")
            more(h)
    doc.save(path)


# ---------- Reading ----------

def _sections(doc):
    """[(level, heading, [paragraph texts])] in document order."""
    out, cur = [], None
    for p in doc.paragraphs:
        style = p.style.name if p.style is not None else ""
        m = re.match(r"Heading (\d)", style)
        if style == "Title":
            continue
        if m:
            cur = (int(m.group(1)), p.text.strip(), [])
            out.append(cur)
        elif cur is not None:
            cur[2].append(p.text)
    return out


def _kv_of(lines):
    d = {}
    for line in lines:
        if ": " in line:
            k, v = line.split(": ", 1)
            d[k.strip().lower()] = v.strip()
        elif line.strip().endswith(":"):
            d[line.strip()[:-1].strip().lower()] = ""
    return d


def _text(lines):
    return "\n".join(lines)


def _change(line):
    what, _, why = line.partition(" | Why: ")
    asked, _, done = what.partition(" \u2192 ")
    return {"asked": asked.strip(), "done": done.strip(), "why": why.strip()}


def _split(v):
    return [x.strip() for x in re.split(r"[;,]", v or "") if x.strip()]


def parse(path):
    doc = Document(path)
    secs = _sections(doc)
    if not any(h.lower() == "llm setup" for _, h, _ in secs):
        raise ValueError("This is not a LASDA config file (no LLM setup heading).")
    cfg = {"plan": None}
    plan = None
    for level, head, lines in secs:
        key = head.lower()
        kv = _kv_of(lines)
        if level == 1 and key == "analysis":
            cfg["analysis_name"] = kv.get("analysis name", "")
        elif level == 1 and key == "llm setup":
            src = kv.get("model source", "")
            cfg["provider"] = next((k for k, v in PROVIDERS.items() if v.lower() == src.lower() or k == src.lower()), "ollama")
            cfg["mode"] = "local" if cfg["provider"] == "ollama" else "cloud"
            cfg["model"] = kv.get("code model") or kv.get("model", "")
            cfg["writing_model"] = kv.get("writing model") or cfg["model"]
            lang = kv.get("analysis language", "Python")
            cfg["language"] = next((k for k, v in LANGS.items() if v.lower() == lang.lower()), "python")
            plang = kv.get("preparation language", "Python")
            cfg["prep_language"] = next((k for k, v in LANGS.items() if v.lower() == plang.lower()), "python")
            cfg["stata_path"] = kv.get("stata path", "")
            for k, name in (("code_think", "code model thinking"), ("writer_think", "writing model thinking")):
                v = kv.get(name, "").lower()
                cfg[k] = {"on": True, "off": False, "": None}.get(v, v)
        elif level == 1 and key == "data":
            cfg["folder"] = kv.get("data folder", "")
            cfg["files"] = [f.strip() for f in kv.get("data files", "").split(";") if f.strip()]
            cfg["include_samples"] = kv.get("example rows shared with the model", "no").lower().startswith("y")
            ready = kv.get("ready to analyse", "")
            cfg["data_ready"] = "ready" if ready.lower().startswith("y") else "prep" if ready.lower().startswith("no") else ready
        elif level == 1 and key == "settings":
            cfg["alpha"] = _num(kv.get("significance level"), 0.05)
            cfg["seed"] = int(_num(kv.get("random seed"), 42))
            cfg["max_attempts"] = int(_num(kv.get("repair attempts per section"), 4))
            cfg["robustness"] = [x.strip() for x in kv.get("robustness checks", "").split(";") if x.strip()]
            cfg["use_library"] = not kv.get("lasda library", "").startswith("off")
            cfg["cleaning"] = [x.strip() for x in kv.get("cleaning", "").split(";") if x.strip()]
            cfg["insights"] = [x.strip() for x in kv.get("insights", "").split(";") if x.strip()]
        elif level == 1 and key in ("what the model changed (preprocessing)", "what the model changed (analysis)"):
            cfg["prep_corrections" if "pre" in key else "corrections"] = [_change(x) for x in lines if x.strip()]
        elif level == 1 and key == "refined preprocessing instruction":
            cfg["prep_instruction"] = _text(lines)
        elif level == 1 and (m := re.match(r"edited (system|code) prompt \((.+)\)$", head, re.I)):
            cfg.setdefault("edited_prompts", {}).setdefault(m.group(2), {"system": "", "prompt": ""})[
                "system" if m.group(1).lower() == "system" else "prompt"] = _text(lines)
        elif level == 1 and key == "report template":
            cfg["report_template"] = {"file": kv.get("file", ""), "title": kv.get("title", ""), "sections": []}
        elif level == 1 and cfg.get("report_template") and (m := re.match(r"template section \d+, level (\d): (.*)$", head, re.I)):
            cfg["report_template"]["sections"].append({"heading": m.group(2), "level": int(m.group(1)), "guidance": _text(lines).strip()})
        elif level == 1 and key == "dashboard instruction":
            cfg["dash_instruction"] = _text(lines)
        elif level == 1 and key == "dashboard plan":
            kpis = [re.match(r"key number:\s*(.*?)\s*=\s*(\w+)(?:\s+of\s+(\S+))?\s*$", x, re.I) for x in lines]
            cfg["dash_plan"] = {"title": kv.get("title", ""), "description": kv.get("description", ""), "data": kv.get("dataset", ""),
                                "filters": _split(kv.get("filters")), "charts": [],
                                "kpis": [{"label": m.group(1), "agg": m.group(2).lower(), "column": m.group(3) or ""} for m in kpis if m]}
        elif level == 1 and cfg.get("dash_plan") and key.startswith("dashboard chart "):
            cfg["dash_plan"]["charts"].append({k: kv.get(name.lower(), "") for name, k in DASH_CHART})
        elif level == 1 and key == "data preparation instructions":
            cfg["prep_instructions"] = _text(lines)
        elif level == 1 and key == "approved data preparation plan":
            cfg["prep"] = {"combine": kv.get("combine", ""), "steps": [], "new_variables": [], "exclusions": [], "checks": []}
        elif level == 2 and cfg.get("prep") is not None and plan is None and key in (
                "preparation steps", "new variables", "exclusions", "exploratory checks"):
            cfg["prep"][{"preparation steps": "steps", "new variables": "new_variables", "exclusions": "exclusions",
                         "exploratory checks": "checks"}[key]] = [x for x in lines if x.strip()]
        elif level == 1 and key == "hypotheses":
            cfg["hypotheses"] = _text(lines)
        elif level == 1 and key in ("general instructions", "report instructions"):
            cfg["instructions"] = _text(lines)
        elif level == 1 and key == "instructions for the analysis":
            cfg["analysis_instructions"] = _text(lines)
        elif level == 1 and key == "refined analysis instruction":
            cfg["instruction"] = _text(lines)
        elif level == 1 and key == "charts you want":
            cfg["charts"] = _text(lines)
        elif level == 1 and key == "analysis prompt template":
            cfg["template"] = _text(lines)
        elif level == 1 and key == "approved analysis plan":
            plan = {"title": kv.get("report title", ""), "data_preparation": "", "descriptives": "", "figures": [],
                    "hypotheses": []}
            cfg["approved_at"] = kv.get("approved at") or None
        elif level == 2 and plan is not None:
            if key == "other instructions":
                plan["notes"] = [x for x in lines if x.strip()]
            elif key == "data preparation":
                plan["data_preparation"] = _text(lines).strip("\n")
            elif key == "descriptive statistics":
                plan["descriptives"] = _text(lines).strip("\n")
            elif key == "figures":
                plan["figures"] = [x for x in lines if x.strip()]
            elif key.startswith("chart "):
                plan.setdefault("charts", []).append({"id": head.split(" ", 1)[1].strip(), "question": kv.get("chart", ""),
                                                      "enabled": kv.get("included", "yes").startswith("y")})
            elif key.startswith("text analysis "):
                plan.setdefault("text", []).append({
                    "id": head.split(" ", 2)[2].strip(), "question": kv.get("question", ""), "variables": _split(kv.get("text column")),
                    "method": kv.get("method", ""), "model": kv.get("text model", ""), "provider": kv.get("text model provider", ""), "themes": [t.strip() for t in kv.get("themes", "").split(";") if t.strip()],
                    "n_themes": kv.get("number of themes") or None, "group_by": kv.get("group by", ""), "several": not kv.get("several themes per text", "yes").startswith("n"),
                    "enabled": kv.get("included", "yes").startswith("y")})
            elif key.startswith("prescriptive "):
                plan.setdefault("prescriptive", []).append({
                    "id": head.split(" ", 1)[1].strip(), "question": kv.get("question", ""), "outcome": kv.get("outcome", ""),
                    "goal": "min" if kv.get("goal", "").lower().startswith("lower") else "max",
                    "levers": _split(kv.get("levers")), "controls": _split(kv.get("controls")),
                    "scenarios": [x for x in kv.get("scenarios", "").split(" | ") if x.strip()],
                    "costs": kv.get("cost per unit", "").replace("; ", "\n"),
                    "bounds": kv.get("allowed change", "").replace("; ", "\n"), "budget": kv.get("budget") or None,
                    "assumption_accepted": kv.get("causal assumption accepted", "no").startswith("y"),
                    "enabled": kv.get("included", "yes").startswith("y")})
            elif key.startswith(("descriptive ", "explore ", "predictive ")):
                item = {"id": head.split(" ", 1)[1].strip(), "question": kv.get("question", ""),
                        "variables": _split(kv.get("variables") or kv.get("predictors")),
                        "enabled": kv.get("included", "yes").startswith("y")}
                if key.startswith("predictive "):
                    item.update(outcome=kv.get("outcome", ""), time_var=kv.get("time variable", ""),
                                kind=kv.get("kind", "predict"), horizon=kv.get("horizon") or None, agg=kv.get("per period", "sum"))
                    plan.setdefault("predictive", []).append(item)
                elif key.startswith("descriptive "):
                    item.update(group_by=kv.get("group by", ""), time_var=kv.get("time variable", ""))
                    plan.setdefault("descriptive", []).append(item)
                else:
                    item.update(kind=kv.get("kind", "associations"), outcome=kv.get("outcome", ""))
                    plan.setdefault("explore", []).append(item)
            elif key.startswith("hypothesis "):
                direction = kv.get("expected direction", "difference").lower()
                plan["hypotheses"].append({
                    "id": head.split(" ", 1)[1].strip(), "statement": kv.get("statement", ""),
                    "dependent_variable": kv.get("outcome", ""), "independent_variables": _split(kv.get("predictors")),
                    "controls": _split(kv.get("controls")), "test": kv.get("test or model", ""),
                    "expected_direction": direction if direction in DIRECTIONS else "difference",
                    "key_quantity": kv.get("key quantity", ""), "assumption_checks": kv.get("assumption checks", ""),
                    "rationale": "", "enabled": kv.get("included", "yes").startswith("y"),
                    **{k: kv.get(name.lower(), "") for name, k in HYP_ROLES},
                    "squared": [x.strip() for x in kv.get("curved effect (squared term)", "").split(",") if x.strip()],
                    "mediators": [x.strip() for x in (kv.get("mediators") or kv.get("mediator", "")).split(",") if x.strip()],
                    "moderators_interact": kv.get("moderators interact", "").startswith("y"),
                    **({"model": kv["model"], "model_locked": True} if kv.get("model") else {})})
            new = [plan[k][-1] for k in ("text", "charts", "prescriptive", "predictive", "descriptive", "explore", "hypotheses") if plan.get(k)
                   and plan[k][-1]["id"] == head.split(" ")[-1].strip()]
            for x in new[:1]:
                x.update(data=kv.get("dataset", ""), suggested=kv.get("suggested by the model", "").startswith("y"))
    if plan and (plan["hypotheses"] or plan.get("descriptive") or plan.get("explore") or plan.get("predictive")
                 or plan.get("prescriptive") or plan.get("charts") or plan.get("text")):
        cfg["plan"] = plan
    return cfg


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default
