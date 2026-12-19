"""The "Analysis Info" Word file: every input of an analysis, readable by people and loadable by LASDA.

Download Analysis Info writes it; Load Analysis Config reads it back (also after the user edits it in Word).
The layout is plain headings and "Key: value" lines, so it survives editing. API keys are never written.
"""
import re
from datetime import datetime

from docx import Document
from docx.shared import Pt, RGBColor

from .config import LASDA_VERSION

LANGS = {"python": "Python", "r": "R", "stata": "Stata", "spss": "SPSS"}
PROVIDERS = {"ollama": "Local (Ollama)", "anthropic": "Anthropic (Claude)", "openai": "OpenAI", "gemini": "Google Gemini",
             "openrouter": "OpenRouter"}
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
    _h(doc, "LASDA Analysis Info", 0)
    doc.add_paragraph(f"Saved {datetime.now().strftime('%Y-%m-%d %H:%M')} with LASDA {LASDA_VERSION}. To restore this "
                      "analysis, use Load Analysis Config in Step 2 of LASDA. You may edit the text in Word first; keep "
                      "the headings and the words before each colon.").runs[0].italic = True

    _h(doc, "Analysis", 1)
    _kv(doc, "Analysis name", cfg.get("analysis_name", ""))

    _h(doc, "LLM setup", 1)
    provider = cfg.get("provider", "ollama")
    _kv(doc, "Model source", PROVIDERS.get(provider, provider))
    _kv(doc, "Code model", cfg.get("model", ""))
    _kv(doc, "Writing model", cfg.get("writing_model") or cfg.get("model", ""))
    _kv(doc, "Preparation language", LANGS.get(cfg.get("prep_language") or "python", cfg.get("prep_language", "")))
    _kv(doc, "Analysis language", LANGS.get(cfg.get("language", "python"), cfg.get("language", "")))
    if cfg.get("stata_path"):
        _kv(doc, "Stata path", cfg["stata_path"])
    doc.add_paragraph("API keys are never saved in this file.").runs[0].italic = True

    _h(doc, "Data", 1)
    _kv(doc, "Data folder", cfg.get("folder", ""))
    _kv(doc, "Data files", "; ".join(cfg.get("files") or []))
    _kv(doc, "Example rows shared with the model", "yes" if cfg.get("include_samples") else "no")

    _h(doc, "Settings", 1)
    _kv(doc, "Significance level", cfg.get("alpha", 0.05))
    _kv(doc, "Random seed", cfg.get("seed", 42))
    _kv(doc, "Repair attempts per section", cfg.get("max_attempts", 4))
    _kv(doc, "Robustness checks", "; ".join(cfg.get("robustness") or []))
    _kv(doc, "Insights", "; ".join(cfg.get("insights") or []))

    _kv(doc, "Cleaning", "; ".join(cfg.get("cleaning") or []))
    _h(doc, "Hypotheses", 1)
    _lines(doc, cfg.get("hypotheses", ""))
    _h(doc, "Instructions for the analysis", 1)
    _lines(doc, cfg.get("analysis_instructions", ""))
    _h(doc, "Report instructions", 1)
    _lines(doc, cfg.get("instructions", ""))
    if (cfg.get("charts") or "").strip():   # older pages had a separate chart list
        _h(doc, "Charts you want", 1)
        _lines(doc, cfg.get("charts", ""))
    if (cfg.get("instruction") or "").strip():
        _h(doc, "Refined analysis instruction", 1)
        _lines(doc, cfg.get("instruction", ""))

    _h(doc, "Data preparation instructions", 1)
    _lines(doc, cfg.get("prep_instructions", ""))
    prep = cfg.get("prep")
    if prep:
        _h(doc, "Approved data preparation plan", 1)
        _kv(doc, "Combine", prep.get("combine", ""))
        for title, key in (("Preparation steps", "steps"), ("New variables", "new_variables"), ("Exclusions", "exclusions"),
                           ("Exploratory checks", "checks")):
            _h(doc, title, 2)
            _lines(doc, "\n".join(prep.get(key) or []))
    if cfg.get("template"):
        _h(doc, "Analysis prompt template", 1)
        _lines(doc, cfg["template"])

    plan = cfg.get("plan")
    if plan:
        _h(doc, "Approved analysis plan", 1)
        if cfg.get("approved_at"):
            _kv(doc, "Approved at", cfg["approved_at"])
        _kv(doc, "Report title", plan.get("title", ""))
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
        for x in plan.get("explore", []):
            _h(doc, f"Explore {x['id']}", 2)
            _kv(doc, "Question", x.get("question", ""))
            _kv(doc, "Kind", x.get("kind", ""))
            _kv(doc, "Variables", ", ".join(x.get("variables") or []))
            _kv(doc, "Outcome", x.get("outcome", ""))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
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
        for x in plan.get("charts", []):
            _h(doc, f"Chart {x['id']}", 2)
            _kv(doc, "Chart", x.get("question", ""))
            _kv(doc, "Included", "yes" if x.get("enabled", True) else "no")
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


def _split(v):
    return [x.strip() for x in re.split(r"[;,]", v or "") if x.strip()]


def parse(path):
    doc = Document(path)
    secs = _sections(doc)
    if not any(h.lower() == "hypotheses" for _, h, _ in secs):
        raise ValueError("This is not a LASDA Analysis Info file (no Hypotheses heading).")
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
        elif level == 1 and key == "data":
            cfg["folder"] = kv.get("data folder", "")
            cfg["files"] = [f.strip() for f in kv.get("data files", "").split(";") if f.strip()]
            cfg["include_samples"] = kv.get("example rows shared with the model", "no").lower().startswith("y")
        elif level == 1 and key == "settings":
            cfg["alpha"] = _num(kv.get("significance level"), 0.05)
            cfg["seed"] = int(_num(kv.get("random seed"), 42))
            cfg["max_attempts"] = int(_num(kv.get("repair attempts per section"), 4))
            cfg["robustness"] = [x.strip() for x in kv.get("robustness checks", "").split(";") if x.strip()]
            cfg["cleaning"] = [x.strip() for x in kv.get("cleaning", "").split(";") if x.strip()]
            cfg["insights"] = [x.strip() for x in kv.get("insights", "").split(";") if x.strip()]
        elif level == 1 and key == "data":
            pass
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
            if key == "data preparation":
                plan["data_preparation"] = _text(lines).strip("\n")
            elif key == "descriptive statistics":
                plan["descriptives"] = _text(lines).strip("\n")
            elif key == "figures":
                plan["figures"] = [x for x in lines if x.strip()]
            elif key.startswith("chart "):
                plan.setdefault("charts", []).append({"id": head.split(" ", 1)[1].strip(), "question": kv.get("chart", ""),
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
                    **({"model": kv["model"], "model_locked": True} if kv.get("model") else {})})
    if plan and (plan["hypotheses"] or plan.get("descriptive") or plan.get("explore") or plan.get("predictive")
                 or plan.get("prescriptive") or plan.get("charts")):
        cfg["plan"] = plan
    return cfg


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default
