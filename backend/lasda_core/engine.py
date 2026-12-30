"""A LASDA run: plan -> (user approves) -> write code -> run -> repair until it works -> report + replication package."""
import ast
import json
import math
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import analysis_info, assumptions, bigdata, codegen, combine, formats, languages, packages, process_models, prompts, repair, selection, texts, wording
from . import spss as spss_syntax
from .config import ANALYSIS_PACKAGES, LASDA_VERSION
from . import env_manager
from .env_manager import analysis_python, rscript_path, stata_path
from .jobs import StopRequested
from .llm import LLMConfig, chat, chat_json, warm
from . import profiler
from .profiler import all_column_names, profile_for_prompt
from .report import build_report

DIRECTIONS = {"positive", "negative", "difference", "none"}


# ---------- Plan ----------

def _as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [s.strip() for s in re.split(r"[,;]", v) if s.strip() and s.strip().lower() not in ("none", "n/a")]
    return [str(s).strip() for s in v if str(s).strip()]


def _as_text_list(v):
    if isinstance(v, str):
        v = v.splitlines()
    return [str(x).strip(" -") for x in (v or []) if str(x).strip(" -")]


def _words(text):
    return re.findall(r"[a-z]+", str(text).lower())


def _same_word(w, x):
    """The same word, allowing for typos and endings ("churnd" = "churned", "spending" = "spend")."""
    from difflib import SequenceMatcher
    return w == x or (len(w) >= 5 and w[:5] == x[:5]) or SequenceMatcher(None, w, x).ratio() >= 0.85


_FILLER = {"analysis", "analyse", "analyze", "show", "data", "please", "with", "from", "that", "this", "their", "them", "what", "which",
           "does", "have", "each", "between", "using", "want", "would", "like", "more", "most", "than", "into", "also", "test"}


def _asked_for(plan, own_words):
    """The planned items the researcher's own words (3.2 and 5.4) ask for. Small models mark their own ideas as asked for, so
    each sentence counts once: those a hypothesis answers are used up, and another item needs one that is left."""
    def text(x):
        parts = [x.get(k) for k in ("statement", "question", "group_by", "time_var", "outcome", "dependent_variable")]
        return _words(" ".join(str(p or "") for p in parts + x.get("variables", []) + x.get("independent_variables", []) + x.get("controls", [])))

    def answers(sentence, x):
        have = text(x)
        return sum(any(_same_word(w, h) for h in have) for w in sentence) >= 0.6 * len(sentence)
    sentences = [s for s in re.split(r"[\n;]|[.?!](?:\s|$)", own_words or "")      # a sentence asking for a chart is the chart's, for themes the text analysis's
                 if not re.search(r"\b(charts?|plots?|graphs?|histograms?|figures?|bars?)\b", s, re.I) and not texts.asked(s)]
    left = [[w for w in _words(re.sub(r"^\s*[HQ]\d+\s*[:.)]", "", s)) if len(w) > 3 and w not in _FILLER] for s in sentences]
    left = [s for s in left if s]
    asked = []
    for x in plan["hypotheses"] + [x for k in ITEM_KEYS if k not in ("charts", "text") for x in plan.get(k, [])]:
        hit = [s for s in left if answers(s, x)]
        if hit:
            asked.append(id(x))
            left = [s for s in left if s not in hit]
    return asked


_NUMBERED = re.compile(r"^\s*((?:R?Q|H)\d+[a-z]?)\s*[:.)\-]\s*(.+)", re.I)


def _unplanned(plan, own_words):
    """Numbered hypotheses and questions in the researcher's words (H1: ..., Q1: ...) that no item of the plan answers:
    the model left them out, so the researcher is told before approving (it is not added for them: the model's reading of
    a question is not LASDA's to guess)."""
    def text(x):
        parts = [x.get(k) for k in ("statement", "question", "group_by", "time_var", "outcome", "dependent_variable")]
        return _words(" ".join(str(p or "") for p in parts + x.get("variables", []) + x.get("independent_variables", []) + x.get("controls", [])))
    items = [x for x in plan["hypotheses"] + plan_items(plan) if x.get("enabled", True)]
    have = [text(x) for x in items]
    out = []
    for line in re.split(r"\n|;", own_words or ""):
        m = _NUMBERED.match(line)
        if not m:
            continue
        words = [w for w in _words(m.group(2)) if len(w) > 3 and w not in _FILLER]
        if words and not any(sum(any(_same_word(w, x) for x in h) for w in words) >= 0.6 * len(words) for h in have):
            out.append(f"{m.group(1).upper()} (\"{m.group(2).strip()[:120]}\") is not in the plan. Add it, or say it again in your "
                       "words and draft the plan again.")
    return out


def _rewording(asked, done):
    """True when "done" only respells or rewords "asked" (every asked word is in done, allowing typos): not a change."""
    a, d = [w for w in _words(asked) if len(w) > 2], _words(done)
    return bool(a) and all(any(_same_word(w, x) for x in d) for w in a)


def _corrections(v):
    """What the model (or LASDA's rules) changed from the researcher's request, and why: shown apart from the
    refined instruction, never part of it. Spelling fixes and rewording are left out: they are not changes."""
    out = []
    for c in v or []:
        if isinstance(c, dict) and (c.get("asked") or c.get("done")):
            c = {k: str(c.get(k) or "").strip() for k in ("asked", "done", "why")}
            if not _rewording(c["asked"], c["done"]):
                out.append(c)
        elif isinstance(c, str) and c.strip():
            out.append({"asked": "", "done": c.strip(), "why": ""})
    return out


_COMMENTARY = re.compile(r"\b(the (researcher'?s? )?request|requested|is addressed|are addressed|as asked|as instructed|"
                         r"assumes?|is applied|are applied|this plan|the plan|the analysis (focuses|will|is)|focus(es)? on)\b", re.I)


def _notes(v):
    """Other requests for the analysis, as clear instructions; the model's comments on its own plan are dropped
    (they would reach the code model as if the researcher had asked for them)."""
    return [n for n in _as_text_list(v) if not _COMMENTARY.search(n)]


def _asked_notes(notes, own_words):
    """Only requests the researcher made: small models add their own ("Use a chi-square test for ...") as if asked for."""
    have = _words(own_words)

    def theirs(note):
        w = [x for x in _words(note) if len(x) > 3 and x not in _FILLER]
        return bool(w) and sum(any(_same_word(x, h) for h in have) for x in w) >= 0.6 * len(w)
    return [n for n in notes if theirs(n) and not texts.asked(n)]


def _process_fields(h):
    """Mediation and moderation fields of one hypothesis (the old single "mediator" becomes a list of one)."""
    meds = _as_list(_join(h.get("mediators"))) or ([_role(h.get("mediator"))] if _role(h.get("mediator")) else [])
    order = str(h.get("mediator_order") or "").strip().lower()
    order = next((o for o in process_models.ORDERS if order.startswith(o[:4])), "serial" if "series" in order else "parallel")
    n = re.search(r"\d+", str(h.get("process_model") or ""))
    n = int(n.group()) if n and int(n.group()) in process_models.PROCESS_MODELS else ""
    out = {"mediators": meds, "mediator": meds[0] if meds else "", "mediator_order": order if len(meds) > 1 else "",
           "mediator_links": _join(h.get("mediator_links")), "moderator2": _role(h.get("moderator2")),
           "moderator_paths": " ".join(process_models.codes(_join(h.get("moderator_paths")))),
           "moderator2_paths": " ".join(process_models.codes(_join(h.get("moderator2_paths")))),
           "moderators_interact": str(h.get("moderators_interact", "")).strip().lower() in ("true", "yes", "1"),
           "process_model": n}
    if n:   # a model number the researcher named decides the paths (the page sends no number back, so edits there stay)
        process_models.from_number(n, out)
        if len(meds) < 2:
            out["mediator_order"] = ""
    if not _role(h.get("moderator")):   # paths without a moderator mean nothing
        out["moderator_paths"] = ""
    if not out["moderator2"]:
        out["moderator2_paths"] = ""
    return out


def normalize_plan(plan, exploratory=False):
    hyps = []
    for i, h in enumerate(plan.get("hypotheses") or [], start=1):
        if not isinstance(h, dict):
            continue
        hid = str(h.get("id") or f"{'Q' if exploratory else 'H'}{i}").strip().replace(" ", "")
        direction = str(h.get("expected_direction", "difference")).strip().lower()
        hyps.append({
            "id": hid,
            "statement": str(h.get("statement", "")).strip(),
            "dependent_variable": str(h.get("dependent_variable", "")).strip(),
            "independent_variables": _as_list(h.get("independent_variables")),
            "controls": _as_list(h.get("controls")),
            "test": str(h.get("test", "")).strip(),
            "expected_direction": direction if direction in DIRECTIONS else "difference",
            "key_quantity": _join(h.get("key_quantity")),
            "assumption_checks": _join(h.get("assumption_checks")),
            "rationale": _join(h.get("rationale")),
            **{k: _role(h.get(k)) for k in ("moderator", "cluster_variable", "paired_with")},
            "squared": _as_list(_join(h.get("squared"))),
            **_process_fields(h),
            **{k: selection.pair_text(_join(h.get(k)), (_as_list(h.get("independent_variables")) or [""])[0])
               for k in ("reference_group", "one_vs_rest")},
            "only_groups": selection.groups_text(_join(h.get("only_groups")), (_as_list(h.get("independent_variables")) or [""])[0]),
            **{k: h[k] for k in ("model", "model_label", "model_reason", "model_alternatives", "llm_test", "model_flag",
                                 "model_locked") if k in h},
        })
    for h in hyps:  # a variable listed as both predictor and control enters the model twice
        h["controls"] = [c for c in h["controls"] if c not in h["independent_variables"]]
    for h, raw in zip(hyps, [x for x in (plan.get("hypotheses") or []) if isinstance(x, dict)]):
        h["suggested"] = bool(raw.get("suggested", False))
        h["enabled"] = bool(raw.get("enabled", not h["suggested"]))
        h["why"] = _join(raw.get("why"))
    descriptive = []
    for i, d in enumerate([x for x in (plan.get("descriptive") or []) if isinstance(x, dict)], start=1):
        sug = bool(d.get("suggested", False))
        descriptive.append({"id": str(d.get("id") or f"D{i}").strip().replace(" ", ""), "question": _join(d.get("question")),
                            "variables": _as_list(d.get("variables")), "group_by": _role(d.get("group_by")),
                            "time_var": _role(d.get("time_var")), "suggested": sug,
                            "enabled": bool(d.get("enabled", not sug)), "why": _join(d.get("why"))})
    explore = []
    for i, e in enumerate([x for x in (plan.get("explore") or []) if isinstance(x, dict)], start=1):
        sug = bool(e.get("suggested", False))
        kind = str(e.get("kind", "associations")).strip().lower()
        explore.append({"id": str(e.get("id") or f"E{i}").strip().replace(" ", ""), "question": _join(e.get("question")),
                        "kind": kind if kind in ("associations", "segments", "anomalies", "drivers") else "associations",
                        "variables": _as_list(e.get("variables")), "outcome": _role(e.get("outcome")), "suggested": sug,
                        "enabled": bool(e.get("enabled", not sug)), "why": _join(e.get("why"))})
    predictive = []
    for i, x in enumerate([x for x in (plan.get("predictive") or []) if isinstance(x, dict)], start=1):
        sug = bool(x.get("suggested", False))
        kind = "forecast" if str(x.get("kind", "")).strip().lower().startswith("forecast") else "predict"
        try:
            horizon = int(float(x.get("horizon") or 0))
        except (TypeError, ValueError):
            horizon = 0
        horizon = min(horizon, 120) if horizon > 0 else None   # empty: LASDA picks one season (or 4 periods)
        predictive.append({"id": str(x.get("id") or f"P{i}").strip().replace(" ", ""), "question": _join(x.get("question")),
                           "kind": kind, "outcome": _role(x.get("outcome")),
                           "variables": [] if kind == "forecast" else _as_list(x.get("predictors") or x.get("variables")),
                           "time_var": _role(x.get("time_var")), "horizon": horizon,
                           "agg": "mean" if str(x.get("agg", "")).strip().lower() == "mean" else "sum", "suggested": sug,
                           "enabled": bool(x.get("enabled", not sug)), "why": _join(x.get("why"))})
    prescriptive = []
    for i, x in enumerate([x for x in (plan.get("prescriptive") or []) if isinstance(x, dict)], start=1):
        sug = bool(x.get("suggested", False))
        levers = _as_list(x.get("levers") or x.get("variables"))
        outcome = _role(x.get("outcome"))
        try:
            budget = float(x["budget"]) if str(x.get("budget", "")).strip() not in ("", "None", "null") else None
        except (TypeError, ValueError):
            budget = None
        question = _join(x.get("question"))
        if not question or "in plain words" in question.lower() or question.rstrip().endswith("changed ?"):
            question = ""   # filled in below from the outcome and levers
        prescriptive.append({
            "id": str(x.get("id") or f"R{i}").strip().replace(" ", ""), "question": question,
            "outcome": outcome, "variables": [v for v in levers if v != outcome],
            "controls": [c for c in _as_list(x.get("controls")) if c not in levers and c != outcome],
            "goal": "min" if str(x.get("goal", "")).strip().lower().startswith("min") else "max",
            "scenarios": parse_scenarios(x.get("scenarios")), "costs": _parse_numbers(x.get("costs")),
            "bounds": _parse_bounds(x.get("bounds")), "budget": budget,
            "assumption_accepted": bool(x.get("assumption_accepted", False)), "suggested": sug,
            "enabled": bool(x.get("enabled", not sug)), "why": _join(x.get("why"))})
    charts = []
    for i, x in enumerate([x for x in (plan.get("charts") or []) if isinstance(x, dict)], start=1):
        sug = bool(x.get("suggested", False))
        q = _join(x.get("question") or x.get("request"))
        if q:
            charts.append({"id": str(x.get("id") or f"C{i}").strip().replace(" ", ""), "question": q,
                           "variables": _as_list(x.get("variables")), "suggested": sug,
                           "enabled": bool(x.get("enabled", not sug)), "why": _join(x.get("why"))})
    for x in prescriptive:
        if not x["question"] and x["outcome"] and x["variables"]:
            x["question"] = f"What would happen to {x['outcome']} if we changed {', '.join(x['variables'])}?"
    figures = plan.get("figures") or []
    if isinstance(figures, str):
        figures = [figures]
    for key, done in (("hypotheses", hyps), ("descriptive", descriptive), ("explore", explore), ("predictive", predictive),
                      ("prescriptive", prescriptive)):   # several files: the table each analysis uses
        for x, raw in zip(done, [r for r in plan.get(key) or [] if isinstance(r, dict)]):
            x["data"] = str(raw.get("data") or "").strip().strip("`")
            x["waiting"] = _as_list(raw.get("waiting"))
    for x in charts:
        raw = next(r for r in plan["charts"] if isinstance(r, dict) and _join(r.get("question") or r.get("request")) == x["question"])
        x["data"], x["waiting"] = str(raw.get("data") or "").strip().strip("`"), _as_list(raw.get("waiting"))
    return {
        "combined": combine.clean_wishes(plan.get("combined")),
        "descriptive": descriptive,
        "explore": explore,
        "predictive": predictive,
        "prescriptive": prescriptive,
        "text": texts.normalize(plan.get("text")),
        "charts": charts,
        "title": str(plan.get("title") or "Data analysis report").strip(),
        "data_preparation": _text(plan.get("data_preparation")),
        "descriptives": _text(plan.get("descriptives")),
        "hypotheses": hyps,
        "figures": [str(f) for f in figures],
        "notes": _notes(plan.get("instruction_notes") or plan.get("notes")),
        "corrections": _corrections(plan.get("corrections")),
    }


ITEM_KEYS = ("descriptive", "explore", "predictive", "prescriptive", "text", "charts")   # plan lists besides the hypotheses
ITEM_LABEL = {"text": "Text analysis", "descriptive": "Descriptive", "explore": "Explore", "predictive": "Predictive", "prescriptive": "Prescriptive",
              "charts": "Chart"}
_SPEC = re.compile(r"^(=-?|[+-]?)\d+(\.\d+)?%?$")


def parse_scenarios(v):
    """What-if scenarios as [{"name", "changes": {lever: spec}}]; also from lines like 'Cut price: price -10%, ads +5'."""
    out = []
    items = v if isinstance(v, list) else str(v or "").splitlines()
    for i, x in enumerate(items, start=1):
        if isinstance(x, dict):
            name = str(x.get("name") or f"Scenario {i}").strip()
            changes = x.get("changes") or {}
            if isinstance(changes, str):
                changes = parse_scenarios([f"{name}: {changes}"])[0]["changes"] if changes.strip() else {}
        else:
            text = str(x).strip(" -")
            if not text:
                continue
            name, _, rest = text.rpartition(":") if ":" in text else (f"Scenario {i}", "", text)
            changes = {}
            for part in re.split(r"[,;]| and ", rest):
                bits = part.strip().split()
                if len(bits) >= 2:
                    changes[bits[0]] = "".join(bits[1:])
        changes = {str(k).strip(): str(c).strip().replace(" ", "") for k, c in changes.items()
                   if _SPEC.match(str(c).strip().replace(" ", ""))}
        if changes:
            out.append({"name": name.strip() or f"Scenario {i}", "changes": changes})
    return out


def _parse_numbers(v):
    """{lever: number} from a dict or lines like 'price: 2.5'."""
    pairs = v.items() if isinstance(v, dict) else [ln.split(":", 1) for ln in str(v or "").splitlines() if ":" in ln]
    out = {}
    for k, n in pairs:
        try:
            out[str(k).strip()] = float(str(n).strip())
        except ValueError:
            pass
    return out


def _parse_bounds(v):
    """{lever: [min change, max change]} from a dict or lines like 'price: -2 to 0' / 'staff: 0..3'."""
    pairs = v.items() if isinstance(v, dict) else [ln.split(":", 1) for ln in str(v or "").splitlines() if ":" in ln]
    out = {}
    for k, b in pairs:
        nums = b if isinstance(b, (list, tuple)) else re.findall(r"-?\d+(?:\.\d+)?", str(b))
        try:
            lo, hi = float(nums[0]), float(nums[1])
            out[str(k).strip()] = [min(lo, hi), max(lo, hi)]
        except (IndexError, ValueError, TypeError):
            pass
    return out


def plan_items(plan, enabled_only=False):
    """Descriptive, explore and predictive items of a plan, in that order."""
    return [x for k in ITEM_KEYS for x in plan.get(k, []) if not enabled_only or x.get("enabled", True)]


def _role(v):
    v = _join(v)
    return "" if v.lower() in ("", "none", "null", "n/a", "empty", "-") else v.split(",")[0].strip()


def _join(v):
    if isinstance(v, str) and v.strip().startswith("[") and v.strip().endswith("]"):
        try:  # a list the model wrote as text, e.g. "['Normality', 'Linearity']"
            v = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            pass
    if isinstance(v, (list, tuple)):
        return "; ".join(str(s).strip() for s in v if str(s).strip())
    return str(v or "").strip()


def _text(v):
    if isinstance(v, list):   # small models sometimes write objects here: keep their words, not their braces
        def words(x):
            if isinstance(x, dict):
                main = x.get("question") or x.get("description") or x.get("text") or x.get("name") or ""
                vs = x.get("variables")
                return (str(main) + (f" ({', '.join(map(str, vs))})" if isinstance(vs, list) and vs else "")).strip() or \
                    "; ".join(f"{k}: {w}" for k, w in x.items() if w not in ("", None, [], False))
            return str(x)
        return "\n".join(f"{i}. {words(s)}" for i, s in enumerate(v, 1))
    return str(v or "").strip()


def _ensure_insights(plan, prof, insights, own_hypotheses=False, own_words=""):
    """Every kind of insight the researcher asked for gets at least one item (LASDA adds a sensible default if the
    model left it empty), and items of asked-for kinds are never mere suggestions. Hypotheses they wrote themselves are
    tested whatever kinds they chose, and so is anything else their own words ask for; the rest is a suggestion."""
    if own_hypotheses and plan["hypotheses"] and all(h.get("suggested") for h in plan["hypotheses"]):
        for h in plan["hypotheses"]:
            h["suggested"], h["enabled"] = False, True
    asked = _asked_for(plan, own_words)
    for kind, key in (("descriptive", "descriptive"), ("explore", "explore"), ("predictive", "predictive"),
                      ("prescriptive", "prescriptive"), ("diagnostic", "hypotheses")):
        for x in plan.get(key, []):
            if kind in insights and x.get("suggested"):
                x["suggested"], x["enabled"] = False, True
            elif kind not in insights and not x.get("suggested") and not (kind == "diagnostic" and own_hypotheses) and id(x) not in asked:   # a kind nobody asked for is only ever a suggestion
                x["suggested"], x["enabled"] = True, False
                x["why"] = x.get("why") or "Suggested by the model; you did not ask for this kind of insight."
    for x in plan_items(plan):   # small models copy the example text of the schema instead of writing a question
        if not x.get("question") or "in plain words" in x["question"].lower():
            x["question"] = (f"What would happen to {x.get('outcome')} if we changed {', '.join(x['variables'])}?"
                             if x in plan.get("prescriptive", []) else
                             f"What will {x.get('outcome')} be in the coming periods?" if x.get("kind") == "forecast"
                             else f"How well can {x.get('outcome')} be predicted for new cases?" if x in plan.get("predictive", [])
                             else f"What drives {x.get('outcome')}?" if x.get("kind") == "drivers"
                             else {"associations": "Which variables are most strongly associated?",
                                   "segments": "Are there distinct segments of cases?",
                                   "anomalies": "Which cases are unusual?"}.get(x.get("kind"),
                                                                               "Overview of " + ", ".join(x["variables"][:5])))
    cols = [c["name"] for d in prof.get("datasets", []) for c in d.get("columns", [])
            if not c["name"].endswith("_outlier") and not (c["name"].endswith("_id") or c["name"] == "id")]
    used = [v for h in plan["hypotheses"] for v in [h["dependent_variable"], *h["independent_variables"], *h["controls"]] if v in cols]
    why = "Added by LASDA because you asked for {} insights and none were proposed."
    if "descriptive" in insights and not plan.get("descriptive"):
        plan["descriptive"] = [{"id": "D1", "question": "Overview of the analysis variables", "variables": list(dict.fromkeys(used)) or cols[:10],
                                "group_by": "", "time_var": "", "suggested": False, "enabled": True, "why": why.format("descriptive")}]
    if "explore" in insights and not plan.get("explore"):
        plan["explore"] = [
            {"id": "E1", "question": "Which variables are most strongly associated?", "kind": "associations", "variables": cols[:12],
             "outcome": "", "suggested": False, "enabled": True, "why": why.format("exploratory")},
            {"id": "E2", "question": "Are there distinct segments of cases?", "kind": "segments", "variables": cols[:8],
             "outcome": "", "suggested": False, "enabled": True, "why": why.format("exploratory")}]
    if "predictive" in insights and not plan.get("predictive"):
        dvs = [h["dependent_variable"] for h in plan["hypotheses"] if h["dependent_variable"] in cols]
        if dvs:   # without a named outcome there is nothing sensible to predict: the plan warns instead
            plan["predictive"] = [{"id": "P1", "question": f"How well can {dvs[0]} be predicted for new cases?",
                                   "outcome": dvs[0], "variables": [c for c in cols if c != dvs[0]][:15], "time_var": "",
                                   "suggested": False, "enabled": True, "why": why.format("predictive")}]
    numeric = {c["name"] for d in prof.get("datasets", []) for c in d.get("columns", []) if c.get("mean") is not None}
    for x in plan.get("prescriptive", []):   # small models put a lever in the outcome or leave the levers empty
        if x["variables"]:
            continue
        h = next((h for h in plan["hypotheses"] if x["outcome"] in (h["dependent_variable"], *h["independent_variables"])), None)
        if h:
            x["outcome"] = h["dependent_variable"]
            x["variables"] = [v for v in h["independent_variables"] if v in numeric]
            x["controls"] = [c for c in (x["controls"] or h["controls"]) if c not in x["variables"] and c != x["outcome"]]
        if x["variables"] and not x["scenarios"]:
            x["scenarios"] = [{"name": f"{v} +10%", "changes": {v: "+10%"}} for v in x["variables"]]
        if x["outcome"] and x["variables"]:
            x["question"] = f"What would happen to {x['outcome']} if we changed {', '.join(x['variables'])}?"
    if "prescriptive" in insights and not plan.get("prescriptive"):
        for h in plan["hypotheses"]:
            levers = [v for v in h["independent_variables"] if v in numeric]
            if h["dependent_variable"] in cols and levers:
                plan["prescriptive"] = [{
                    "id": "R1", "question": f"What would happen to {h['dependent_variable']} if we changed {', '.join(levers)}?",
                    "outcome": h["dependent_variable"], "variables": levers, "controls": list(h["controls"]),
                    "goal": "max", "scenarios": [{"name": f"{l} +10%", "changes": {l: "+10%"}} for l in levers],
                    "costs": {}, "bounds": {}, "budget": None, "assumption_accepted": False, "suggested": False,
                    "enabled": True, "why": why.format("prescriptive")}]
                break
    return plan


NAME_WHY = "That is the exact name of the column in your data."


def _datasets(prof):
    """[(dataset, [columns])]: what the repair prompts and name checks work from."""
    return [(d.get("dataset") or d.get("file"), [c["name"] for c in d.get("columns", [])]) for d in prof["datasets"] if not d.get("error")]


def fix_prep_names(prep, prof):
    """Wrong column names in a preprocessing plan replaced by the real ones (e.g. a name the file cuts off at 32
    letters, which a model likes to complete). Returns (prep, {wrong: right})."""
    names = all_column_names(prof) | {str(d.get("dataset")) for d in prof["datasets"]}
    new = {x.split(":", 1)[0].strip() for x in prep.get("new_variables", [])}
    found = {}

    def fix(text):
        text, hits = repair.fix_names(text, names, keep=new)
        found.update(hits)
        return text
    out = {**prep, "combine": fix(prep.get("combine", ""))}
    for k in ("steps", "new_variables", "exclusions"):
        out[k] = [fix(x) for x in prep.get(k, [])]
    return out, found


def plan_warnings(plan, prof):
    """Variables the plan names that are not in the data: put right when it is clear which column is meant (and listed
    in the plan's corrections), otherwise a warning."""
    names = all_column_names(prof) | combine.extra_names(prof)
    warnings = []

    def here(x):   # several files: the columns of the table this analysis uses (any file while it waits for a merge)
        if x.get("waiting"):
            return names
        return all_column_names(combine.only(prof, x["data"])) if x.get("data") else names

    def exact(v):
        right = repair.resolve_name(v, names)
        if right and right.lower() != v.lower() and not any(c["asked"] == v for c in plan.setdefault("corrections", [])):
            plan["corrections"].append({"asked": v, "done": right, "why": NAME_WHY})
        return right or v
    for h in plan["hypotheses"]:
        for field in ("dependent_variable", "independent_variables", "controls", "moderator", "moderator2", "mediators", "cluster_variable",
                      "paired_with"):
            if field not in h:
                continue
            vals = h[field] if isinstance(h[field], list) else [h[field]]
            fixed = []
            for v in vals:
                v = exact(v) if v else v
                fixed.append(v)
                if v and v not in here(h):
                    warnings.append(f"{h['id']}: \"{v}\" is not a column in the data. Edit it before approving.")
            h[field] = fixed if isinstance(h[field], list) else fixed[0]
        if "mediators" in h:
            h["mediator"] = h["mediators"][0] if h["mediators"] else ""
        if process_models.uses_process(h) or h.get("moderator"):
            try:
                process_models.spec(h)
            except ValueError as e:
                warnings.append(f"{h['id']}: {e}. Fix the mediators or the paths the moderator changes.")
        h["squared"] = [exact(v) for v in h.get("squared") or []]
        for v in h["squared"]:
            if v not in here(h):
                warnings.append(f"{h['id']}: \"{v}\" (curved effect) is not a column in the data.")
            elif v not in h["independent_variables"] + h["controls"]:
                warnings.append(f"{h['id']}: {v} has a curved effect but is not in the test; add it as a predictor or control.")
        x = (h.get("independent_variables") or [""])[0]
        only = selection.groups(h.get("only_groups"), x)
        if only:
            var = exact(only[0])
            h["only_groups"] = f"{var}={','.join(only[1])}"
            if var not in here(h):
                warnings.append(f"{h['id']}: \"{var}\" (only these groups) is not a column in the data.")
            else:
                have = [str(k) for d in prof.get("datasets", []) for c in d.get("columns", []) if c["name"] == var
                        for k in (c.get("top_values") or {})]
                missing = [g for g in only[1] if have and g.strip().lower() not in {x.strip().lower() for x in have}]
                if missing:
                    warnings.append(f"{h['id']}: {var} has no group {', '.join(missing)}; its groups are {', '.join(have[:12])}.")
        for k, what in (("reference_group", "reference group"), ("one_vs_rest", "one group vs the rest")):
            pr = selection.pair(h.get(k), x)
            if not pr:
                continue
            var = exact(pr[0])
            h[k] = f"{var}={pr[1]}"
            if var not in here(h):
                warnings.append(f"{h['id']}: \"{var}\" ({what}) is not a column in the data.")
                continue
            col = next((c for d in prof.get("datasets", []) for c in d.get("columns", []) if c["name"] == var), {})
            groups = [str(g) for g in (col.get("top_values") or {})]
            if groups and (col.get("n_unique") or 99) <= len(groups) and pr[1].strip().lower() not in [g.strip().lower() for g in groups]:
                warnings.append(f"{h['id']}: {var} has no group \"{pr[1]}\" ({what}); its groups are {', '.join(groups[:12])}.")
    for item in plan_items(plan):
        item["variables"] = [exact(v) for v in item["variables"]]
        for k in ("group_by", "time_var", "outcome"):
            if item.get(k):
                item[k] = exact(item[k])
        for v in item["variables"] + [item.get(k) for k in ("group_by", "time_var", "outcome") if item.get(k)]:
            if v and v not in here(item):
                warnings.append(f"{item['id']}: \"{v}\" is not a column in the data.")
    for item in plan.get("predictive", []):
        if not item.get("outcome"):
            warnings.append(f"{item['id']}: name the outcome to predict.")
            continue
        if item.get("kind") == "forecast" and not item.get("time_var"):
            warnings.append(f"{item['id']}: a forecast needs the date or time variable.")
        item["variables"] = [v for v in item["variables"] if v != item["outcome"]]
        stem = item["outcome"].lower()
        like = [v for v in item["variables"] if len(stem) >= 3 and stem in v.lower()]
        if like:
            warnings.append(f"{item['id']}: {', '.join(like)} may be the outcome under another name or computed from it "
                            f"(leakage: the prediction would look perfect). Remove it unless it is known before {item['outcome']}.")
    numeric = {c["name"] for d in prof.get("datasets", []) for c in d.get("columns", []) if c.get("mean") is not None}
    for item in plan.get("prescriptive", []):
        if not item.get("enabled", True):
            continue
        if not item.get("outcome"):
            warnings.append(f"{item['id']}: name the outcome to improve.")
        if not item["variables"]:
            warnings.append(f"{item['id']}: name at least one lever (a number the organisation can change).")
        cats = [v for v in item["variables"] if v in names and v not in numeric]
        if cats:
            warnings.append(f"{item['id']}: levers must be numbers; {', '.join(cats)} are categories (use them as controls).")
        for v in item["controls"]:
            if v not in here(item):
                warnings.append(f"{item['id']}: \"{v}\" is not a column in the data.")
        for sc in item["scenarios"]:
            other = [v for v in sc["changes"] if v not in item["variables"]]
            if other:
                warnings.append(f"{item['id']}: scenario '{sc['name']}' changes {', '.join(other)}, which is not a lever.")
        if item.get("budget") is not None and not item.get("costs"):
            warnings.append(f"{item['id']}: a budget needs the cost per unit of each lever.")
        if not item["scenarios"] and item.get("budget") is None:
            warnings.append(f"{item['id']}: add a what-if scenario or a budget.")
        if not item.get("assumption_accepted"):
            warnings.append(f"{item['id']}: the causal assumption is not accepted, so the results will be reported as "
                            "associations. Tick it only if the controls cover the other causes of the outcome.")
    if not any(x.get("enabled", True) or x.get("waiting") for x in plan["hypotheses"] + plan_items(plan)):
        warnings.append("No analysis is included. Tick at least one item before approving.")
    return warnings


# The researcher's own words asking LASDA to look beyond their hypotheses ("explore other patterns in the data")
EXPLORE_WORDS = re.compile(r"\b(explor\w*|data[- ]driven|what else|anything else|(?:other|any|interesting|hidden|new|more|further|"
                           r"unexpected)\s+(?:patterns?|relationships?|associations?|insights?|trends?|findings?)|"
                           r"patterns? in the data|find (?:patterns?|relationships?)|discover\w*)\b", re.I)


def _whole_data(plan, prof, words):
    """"Explore other patterns in the data", naming no variable: the search for associations covers every study variable
    (small models narrow it to one pair they picked). Words that name variables keep the model's choice."""
    cols = [c["name"] for d in prof.get("datasets", []) for c in d.get("columns", [])
            if not c["name"].endswith("_outlier") and not (c["name"].endswith("_id") or c["name"] == "id")]
    if any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", words or "", re.I) or re.search(rf"\b{re.escape(c.replace('_', ' '))}\b", words or "", re.I)
           for c in cols):
        return
    for x in plan.get("explore", []):
        if x.get("kind") == "associations" and set(x.get("variables") or []) != set(cols):
            x["variables"] = list(cols)
            x["why"] = "You asked to explore other patterns in the data: every study variable is included."


def make_plan(job, cfg: LLMConfig, prof, analysis_prompt, language, alpha, seed, include_samples, exploratory=False,
              insights=("descriptive", "diagnostic"), charts="", authoritative=False, own_hypotheses=False, own_words="", run_dir=None,
              merge_words="", hyp_words="", general_words=""):
    """The writing model drafts the plan (statistical reasoning in plain words) from the researcher's analysis prompt.
    With several data files, LASDA then finds the file of each analysis; it merges files only where the researcher said so."""
    several = bool(run_dir) and combine.several(prof)
    open_explore = "explore" not in insights and not authoritative and bool(EXPLORE_WORDS.search(general_words or ""))
    if open_explore:
        insights = (*insights, "explore")   # they asked for it in their words: carried out, not a suggestion
    if several:   # the files themselves, not what an earlier draft combined
        prof = {**prof, "datasets": list(combine.tables(prof).values())}
    data_text = profile_for_prompt(prof, include_samples, hide_flags=True)
    job.define_steps([("plan", f"Drafting the analysis plan with {cfg.describe()}")]
                     + ([("combine", "Finding the file each analysis needs")] if several else []))
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(cfg, prompts.PLAN_SYSTEM, prompts.plan_prompt(data_text, analysis_prompt, language, alpha, insights,
                                                                     authoritative, several, bool(texts.columns(prof)) or texts.asked(own_words)),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    plan = normalize_plan(raw, exploratory=exploratory)
    plan["notes"] = _asked_notes(plan["notes"], merge_words if authoritative else own_words) if own_words or authoritative else plan["notes"]
    wanted = prompts.chart_lines(charts)
    if wanted:   # charts from a separate chart list (older pages and saved configs), in the researcher's words
        plan["charts"] = [{"id": f"C{i}", "question": q, "variables": [], "suggested": False, "enabled": True, "why": ""}
                          for i, q in enumerate(wanted, start=1)]
    text_notes = texts.settle(plan, prof, merge_words if authoritative else own_words, cfg, authoritative)
    if language == "r" and any(x["enabled"] for x in plan["text"]):
        text_notes.append(f"{', '.join(x['id'] for x in plan['text'] if x['enabled'])}: text analysis runs in Python. Choose Python (or SPSS) in 4.2.")
    if own_words and not wanted and not authoritative and not re.search(
            r"\b(charts?|plots?|graphs?|histograms?|figures?|bars?|pies?|maps?|heatmaps?|diagrams?|scatter\w*|draw|visuali[sz]\w*|show\w*)\b", own_words, re.I):
        for x in plan["charts"]:         # a chart nobody asked for is the model's idea
            x.update(suggested=True, enabled=False)
    if authoritative:   # the researcher's own edited instruction: nothing is only suggested
        for x in plan["hypotheses"] + plan_items(plan):
            x.update(suggested=False, enabled=True)
    else:
        _ensure_insights(plan, _main_table(plan, prof) if several else prof, insights, own_hypotheses, own_words)
        if open_explore:
            _whole_data(plan, _main_table(plan, prof) if several else prof, general_words)
    if exploratory and texts.asked(own_words) and not own_hypotheses and "diagnostic" not in insights:   # "find the themes" is no hypothesis
        plan["hypotheses"] = [h for h in plan["hypotheses"] if h.get("suggested")]
    links, prepared = [], None
    if several:
        job.step("plan", "done", "")
        job.step("combine", "running")
        combine.resolve(plan, prof)
        plan_warnings(plan, prof)        # puts near-miss names right first; its warnings come from the final tables below
        links, prepared = combine_files(job, run_dir, plan, prof, merge_words)
        prof = prepared
        job.step("combine", "done", "files merged as you asked" if plan["combined"] else "")
    warnings = _unplanned(plan, merge_words if authoritative else own_words) + text_notes + links + plan_warnings(plan, prof)
    # the test must answer what the hypothesis says (curved, one group vs the rest, a reference group, controls per hypothesis)
    warnings += wording.check(plan, prof, "" if authoritative else hyp_words, general_words, fix=True)
    selection.apply(plan, prof, fresh=True)   # LASDA's rule table chooses each model; each method's assumptions from its fixed list
    warnings += wording.after_models(plan)
    for h in plan["hypotheses"]:         # where the rule overrode the model's test, say so (shown apart from the instruction)
        if h.get("model_flag") and h.get("llm_test"):
            plan["corrections"].append({"asked": f"{h['id']}: {h['llm_test']}", "done": h.get("model_label") or h.get("test", ""),
                                        "why": h.get("model_reason") or "LASDA's rule for this kind of outcome and predictors."})
    job.step("plan", "done", "")
    return {"plan": plan, "warnings": warnings, **({"prepared": prepared} if prepared else {})}


def _main_table(plan, prof):
    """Several files: the one most of the planned variables are in (what LASDA adds itself describes that one)."""
    used = [v for x in combine.every_item(plan) for v in combine.variables(x)]
    best = max(combine.tables(prof).values(), key=lambda d: sum(v in {c["name"] for c in d["columns"]} for v in used))
    return {**prof, "datasets": [best]}


def check_tables(job, run_dir, plan, prof, words=""):
    """5.5, after the researcher edited the plan, and on approval: the tables again, then names and models. No model is asked."""
    job.define_steps([("combine", "Checking the data each analysis needs")])
    job.step("combine", "running")
    prof = {**prof, "datasets": list(combine.tables(prof).values())}
    combine.resolve(plan, prof)
    plan_warnings(plan, prof)
    warnings, prepared = combine_files(job, run_dir, plan, prof, words)
    warnings += plan_warnings(plan, prepared) + wording.check(plan, prepared, fix=False)
    selection.apply(plan, prepared)
    warnings += wording.after_models(plan)
    job.step("combine", "done")
    return {"plan": plan, "warnings": warnings, "prepared": prepared, "models": selection.MODELS}


def without_waiting(plan):
    """Analyses that need a merge the researcher did not ask for are left out of the code."""
    for x in plan["hypotheses"] + plan_items(plan):
        if x.get("waiting"):
            x["enabled"] = False
    return plan


def combine_files(job, run_dir, plan, prof, words=""):
    """Give every analysis its table and make the merged tables the researcher asked for (in prepare_data.py, run again).
    Returns (warnings, the description of all tables)."""
    prep_dir = Path(run_dir) / PREP_DIR
    state = _load_state(prep_dir / "lasda_log" / "prepare.json")
    before = state.get("combined", [])
    combined, warnings = combine.arrange(plan, prof, prep_dir / "output", words)
    if json.dumps(combined) != json.dumps(before):   # also when a merge is no longer wanted
        text = _files_script(_load_state(prep_dir / "data_profile_raw.json"), state["tables"], combined, state.get("seed", 42))
        (prep_dir / "prepare_data.py").write_text(text, encoding="utf-8")
        state.update(combined=combined, generated_sha=_sha(text))
        ran, log_text = codegen.run_script(job, "python", prep_dir / "prepare_data.py", _tool("python", None), 1800)
        if not ran:
            raise RuntimeError("The files could not be merged.\n\nEnd of the run log:\n" + _tail(log_text, 15))
        _save_state(prep_dir / "lasda_log" / "prepare.json", state)
        for f in set((prep_dir / "output").glob("*.csv")) - set(data_files(prep_dir)):   # a merge taken back
            f.unlink()
    prepared = _prepared_profile(prep_dir)
    state["prepared_rows"] = max([d["rows"] for d in prepared["datasets"]] or [0])
    _save_state(prep_dir / "lasda_log" / "prepare.json", state)
    return warnings, prepared


def _files_script(raw, names, combined, seed):
    """prepare_data.py for several files used as they are: clean column names, and the combined tables."""
    lines = [codegen.header("python", raw, "no model (fixed code)", seed, 0.05), "# ---- Data preparation ----",
             "# Summary: Uses the files as they are; only the column names are cleaned."
             + (" Then merges files, as the researcher asked." if combined else "")]
    for n in names:
        lines += [f"save_analysis_data({n}, {n!r})"] + ([f'{n} = pd.read_csv(OUT / "{n}.csv", low_memory=False)'] if combined else [])
    for s in combined:
        lines += combine.python_code(s) + [f"save_analysis_data({s['name']}, {s['name']!r})"]
    return "\n".join(lines) + "\n"


# ---------- Run ----------

PREP_DIR, ANALYSIS_DIR = "data_preparation", "analysis"   # the two code packages of a LASDA analysis folder


def _run_dir(folder, sub):
    for root in (Path(folder) / "LASDA_outputs", Path.home() / "Documents" / "LASDA" / Path(folder).name):
        try:
            d = root / sub
            (d / PREP_DIR / "lasda_log").mkdir(parents=True)
            return d
        except OSError:
            continue
    raise RuntimeError("Could not create an output folder next to the data or in Documents/LASDA.")


def _tool(language, stata_user_path):
    if language == "spss":
        tool = codegen.spss_python()
        if not tool:
            raise RuntimeError("SPSS Statistics was not found on this computer, so LASDA cannot run SPSS syntax. Run "
                               "prepare_data.sps in SPSS yourself, then choose 'My data is already clean' with the file "
                               "it saved (output/analysis_data.csv).")
        return tool
    tool = {"python": analysis_python, "r": rscript_path}.get(language, lambda: stata_path(stata_user_path))()
    if not tool:
        raise RuntimeError(f"{codegen.LANG_LABEL[language]} is not set up on this computer. Install it from the LASDA "
                           "Helper (Components), or choose another language.")
    return tool


class _Conversation:
    """Every prompt and reply of the run, saved with the replication package (no API keys)."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def add(self, step, system, user, reply):
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "step": step,
                                "system": system, "prompt": user, "reply": reply}) + "\n")


def _models(cfg, writer):
    return cfg.describe() if writer.describe() == cfg.describe() else f"{cfg.describe()} for code and {writer.describe()} for writing"


def _profile_without_rows(prof):
    """The data description saved with the code: no example rows, so no data values leave the data folder."""
    return {"folder": prof["folder"], "datasets": [{k: v for k, v in d.items() if k != "sample_rows"} for d in prof["datasets"]]}


def _load_state(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_state(path, state):
    Path(path).write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def _sha(text):
    import hashlib
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def normalize_prep(prep):
    def lst(v):
        if isinstance(v, str):
            return [x.strip(" -") for x in v.splitlines() if x.strip(" -")]
        return [str(x).strip() for x in (v or []) if str(x).strip()]
    tail = re.compile(r",?\s*(as (instructed|requested|asked)( by the researcher)?|as the researcher asked|"
                      r"to ensure [^,]*|because the (researcher'?s? )?instruction.*)\.?$", re.I)

    def lst2(v):   # tidy each item, and keep only the first of items that say the same thing
        out = []
        for x in lst(v):
            x = tail.sub("", x).strip() or x
            if not any(_rewording(x, y) or _rewording(y, x) for y in out):
                out.append(x)
        return out
    new, excl = lst2(prep.get("new_variables")), lst2(prep.get("exclusions"))
    # each action once: a step that only repeats a row removal or a new variable is dropped
    steps = [x for x in lst2(prep.get("steps")) if not any(_rewording(y, x) for y in new + excl)]
    return {"combine": _join(prep.get("combine")) or "One file, nothing to combine.", "steps": steps,
            "new_variables": new, "exclusions": excl, "corrections": _corrections(prep.get("corrections"))}


def make_prep_plan(job, interp: LLMConfig, prof, hypotheses, prep_instructions, cleaning, seed, include_samples=False):
    """4.4: the interpretation model turns the researcher's words into a preparation plan for them to review (4.5)."""
    job.define_steps([("plan", f"Drafting the preprocessing plan ({interp.describe()})")])
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(interp, prompts.PREP_PLAN_SYSTEM,
                       prompts.prep_plan_prompt(profile_for_prompt(prof, include_samples), hypotheses, prep_instructions, cleaning),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    job.step("plan", "done")
    prep, renamed = fix_prep_names(normalize_prep(raw), prof)
    prep["corrections"] += [{"asked": a, "done": b, "why": NAME_WHY} for a, b in renamed.items()]
    return {"prep": prep}


def generate_prep_code(job, cfg: LLMConfig, interp: LLMConfig, prof, language, prep_instructions, cleaning, hypotheses,
                       seed, include_samples=False, stata_user_path=None, max_attempts=4, timeout=1800, info_config=None,
                       prep=None, reuse_dir=None, prompt_override=None):
    """Step 4a: the interpretation model plans the preparation from the researcher's words; the code model writes the
    preparation code, and LASDA test-runs and repairs it until it builds the cleaned dataset. Nothing is analysed."""
    info_config = info_config or {}
    closed = [d["file"] for d in prof["datasets"] if not d.get("error") and language not in formats.languages(d["file"])]
    if closed:
        raise RuntimeError(f"{codegen.LANG_LABEL[language]} cannot open {', '.join(closed)} directly. Choose Python in 4.2: the "
                           "preprocessed data is a CSV file, so Step 5 can still use any language.")
    tool = codegen.spss_python() if language == "spss" else _tool(language, stata_user_path)   # SPSS: None = untested
    names = analysis_info.file_names(info_config.get("analysis_name"))
    if reuse_dir and (Path(reuse_dir) / PREP_DIR / "lasda_log" / "prepare.json").exists():
        # "Overwrite outputs" is on: the same folder; the old preparation and the analysis built on it are replaced
        run_dir = Path(reuse_dir)
        for sub in (PREP_DIR, ANALYSIS_DIR):
            shutil.rmtree(run_dir / sub, ignore_errors=True)
        (run_dir / PREP_DIR / "lasda_log").mkdir(parents=True)
    else:
        run_dir = _run_dir(prof["folder"], names["folder"])
    prep_dir = run_dir / PREP_DIR
    log_dir = prep_dir / "lasda_log"
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    models = _models(cfg, interp)
    job.say(f"Output folder: {run_dir}")
    job.define_steps(([] if prep else [("plan", f"Planning the preprocessing ({interp.describe()})")])
                     + [("prepare_model", f"Loading {cfg.describe()}"),
                        ("prepare", "Writing and test-running the preprocessing code" if tool else
                         "Writing the SPSS syntax (not tested: SPSS was not found on this computer)"),
                        ("save", "Saving the code")])
    if prep is None:   # no approved plan given: draft one first
        job.step("plan", "running", "waiting for the model")
        raw, reply = chat_json(interp, prompts.PREP_PLAN_SYSTEM,
                               prompts.prep_plan_prompt(profile_for_prompt(prof, include_samples), hypotheses,
                                                        prep_instructions, cleaning),
                               seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
        convo.add("prep_plan", prompts.PREP_PLAN_SYSTEM, "data preparation plan", reply)
    prep, renamed = fix_prep_names(normalize_prep(prep if prep is not None else raw), prof)
    for a, b in renamed.items():
        job.say(f'Column name put right: "{a}" is "{b}" in the data')
    prep_text = prompts.prep_plan_text(prep)
    (prep_dir / "data_preparation_plan.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")
    (prep_dir / "data_profile_raw.json").write_text(json.dumps(_profile_without_rows(prof), indent=1), encoding="utf-8")
    if any(st["id"] == "plan" for st in job.steps):
        job.step("plan", "done")

    _large_prep_ok(prof, language, prep_dir)
    job.step("prepare_model", "running")
    if cfg.provider == "ollama":
        chat(cfg, "Reply with OK.", "OK", job=job, quick=True)
    job.step("prepare_model", "done")
    head = codegen.header(language, prof, models, seed, 0.05)
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": {}, "alpha": 0.05, "seed": seed,
           "log_dir": log_dir, "tool": tool, "timeout": timeout, "convo": convo, "max_attempts": max_attempts,
           "analysis_prompt": "", "robustness": (), "overrides": {"prepare": prompt_override} if prompt_override else {},
           "datasets": _datasets(prof), "words": f"{prep_instructions}\n{prep_text}"}   # names packages the researcher wants
    sec = _prep_section(prof, prep)
    if tool:
        code, ok, problem, attempts = _section(ctx, sec, "")
        if not ok:   # keep it: the page shows the code, the error and "Fix this error"
            code = _banner(language, sec["title"]) + code
    else:
        code, attempts, problem = _untested_section(ctx, sec), 1, ""

    job.step("save", "running")
    script = prep_dir / f"prepare_data.{codegen.EXT[language]}"
    text = head + code
    script.write_text(text, encoding="utf-8")
    codegen.install_library(prep_dir, language)
    _save_state(log_dir / "prepare.json", {
        "language": language, "stata_path": stata_user_path, "seed": seed, "models": models, "local": cfg.is_local,
        "attempts": attempts, "prep": prep, "prep_text": prep_text, "names": names, "info_config": info_config,
        "tested": bool(tool), "prep_instructions": prep_instructions, "cleaning": cleaning, "skipped": False,
        "summary": codegen.extract_summary(code), "generated_sha": _sha(text), "generated_at": _now(), "failed": problem})
    job.step("save", "done", "kept, so you can fix it" if problem else "")
    return {"run_dir": str(run_dir), "script": str(script), "code": text, "prep": prep, "language": language,
            "tested": bool(tool), "attempts": attempts, "failed": problem}


TRY_ROWS = 200_000   # large data: the rows the code is checked on while it is written (Apply uses every row)


def _large_prep_ok(prof, language, prep_dir):
    """Large raw files are prepared in Python with DuckDB; the disk must hold the cleaned copy and DuckDB's spill files."""
    large = [d for d in prof.get("datasets", []) if d.get("large") and not d.get("error")]
    if not large:
        return
    if language != "python":
        names = ", ".join(f"{d['file']} ({bigdata.gb(d.get('bytes', 0))})" for d in large)
        raise RuntimeError(f"{names}: too large to load whole, so LASDA prepares it in Python with DuckDB, which reads it piece "
                           "by piece and uses every row. Choose Python for the preprocessing in 4.2 (the analysis can follow in Python or SPSS).")
    bigdata.check_disk(prep_dir, int(sum(d.get("bytes", 0) for d in large) * 2), "Preparing the large data")


def _prep_section(prof, prep):
    raw_cols = sorted({c["name"] for d in prof["datasets"] if not d.get("error") for c in d["columns"]})
    return {"key": "prepare", "title": "Data preparation", "kind": "prepare", "prep_text": prompts.prep_plan_text(prep),
            "raw_cols": raw_cols, "large": [d["dataset"] for d in prof["datasets"] if d.get("large") and not d.get("error")]}


# ---------- The exact code prompts, shown before any code is written (4.5, 5.5) ----------
# Built with the same calls generate_prep_code and generate_code make, so what the page shows is what is sent.
PRIOR_NOT_YET = "(the code written just before for this hypothesis's main test: it is put here once it has been written)"


def prep_code_prompt(cfg, interp, prof, language, prep, seed):
    """4.5: the one prompt the code model gets for the preprocessing code."""
    prep, _ = fix_prep_names(normalize_prep(prep or {}), prof)
    head = codegen.header(language, prof, _models(cfg, interp), seed, 0.05)
    return {"system": prompts.CODE_SYSTEM,
            "prompt": prompts.section_prompt(language, head, "", {}, _prep_section(prof, prep), 0.05, "", ())}


_PLAN_KEYS = ("dependent_variable", "independent_variables", "controls", "moderator", "moderator2", "mediator", "mediators",
              "cluster_variable", "paired_with", "squared", "variables", "outcome", "group_by", "time_var", "column", "data_column")


def plan_columns(plan, columns):
    """The columns a plan uses (its variables, and any column its questions name): a large table loads only these."""
    names, found = set(columns), set()
    for x in plan.get("hypotheses", []) + plan_items(plan):
        if not x.get("enabled", True):
            continue
        for k in _PLAN_KEYS:
            v = x.get(k)
            for item in (v if isinstance(v, list) else [v]):
                if isinstance(item, str) and item in names:
                    found.add(item)
        for k in ("reference_group", "one_vs_rest", "only_groups"):
            p = selection.pair(x.get(k), (x.get("independent_variables") or [""])[0])
            if p and p[0] in names:
                found.add(p[0])
        text = " ".join(str(x.get(k) or "") for k in ("statement", "question"))
        found |= {c for c in names if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text)}
    return [c for c in columns if c in found]


def _for_large(prepared, plan, language):
    """A large cleaned table: Step 5 loads all its rows but only the columns the plan uses (in Python)."""
    for d in prepared.get("datasets", []):
        if d.get("large") and not d.get("error"):
            if language not in ("python", "spss"):
                raise RuntimeError(f"The cleaned data is large ({bigdata.gb(d.get('bytes', 0))}, {d.get('rows', 0):,} rows). LASDA analyses "
                                   "large data in Python, loading only the columns the plan uses: choose Python (or SPSS) in 5.2.")
            d["load_columns"] = plan_columns(plan, [c["name"] for c in d["columns"]])
            if not d["load_columns"]:
                d["load_columns"] = [c["name"] for c in d["columns"]]
    return prepared


def analysis_code_prompts(cfg, writer, plan, language, run_dir, alpha, seed, analysis_prompt, robustness, use_library=True):
    """5.5: every prompt the code model gets for this plan. Before any code exists each part starts from LASDA's header
    alone (hypotheses and charts are written side by side); a robustness part also gets its main test's code."""
    prepared = _for_large(_prepared_profile(Path(run_dir) / PREP_DIR), plan, language)
    head = codegen.header(language, prepared, _models(cfg, writer), seed, alpha)
    out = []
    model = lambda key, title, sec, prior="", robust=(), note="": out.append({   # noqa: E731
        "key": key, "title": title, "by": "model", "note": note, "system": prompts.CODE_SYSTEM,
        "prompt": prompts.section_prompt(language, head, prior, plan, sec, alpha, analysis_prompt, robust)})
    for h in [h for h in plan["hypotheses"] if h.get("enabled", True)]:
        title = f"Hypothesis {h['id']}"
        if use_library and language in ("python", "r") and h.get("model") in selection.MODELS and h["model"] != "custom":
            out.append({"key": h["id"], "title": title, "by": "library", "code": library_call(h, language, robustness).strip(),
                        "note": "LASDA's tested statistics library runs this part, robustness checks included; no model is "
                                "asked. Only if the library call fails does the code model write it, with the prompt below "
                                "for a hand-written test."})
            continue
        model(h["id"], title, {"key": h["id"], "title": title, "hyp": h})
        if [k for k in robustness if k != "multiple_testing"]:
            rsec = {"key": h["id"] + "_robust", "step": h["id"], "title": f"{title}: robustness checks", "hyp": h, "robust_only": True}
            model(rsec["key"], rsec["title"], rsec, PRIOR_NOT_YET, robustness,
                  "Sent after the main test works; the code of the main test goes where the prompt says so.")
    for kind, x in [(k, x) for k in ITEM_KEYS for x in plan.get(k, []) if x.get("enabled", True)]:
        title = f"{ITEM_LABEL[kind]} {x['id']}"
        if kind == "charts":
            model(x["id"], title, {"key": x["id"], "title": title, "chart": x})
        elif kind == "text" and x["method"] == "custom" and language == "python":
            model(x["id"], title, {"key": x["id"], "title": title, "text": x})
        elif kind == "text" and language != "python":
            out.append({"key": x["id"], "title": title, "by": "skipped", "note": NOT_TEXT})
        elif not use_library:
            model(x["id"], title, {"key": x["id"], "title": title, "item": x, "kind_name": kind})
        elif language not in ("python", "r"):
            out.append({"key": x["id"], "title": title, "by": "skipped", "note": "Not available for Stata yet."})
        else:
            out.append({"key": x["id"], "title": title, "by": "library", "code": _item_body(kind, x, language).strip(),
                        "note": "LASDA's tested library runs this part from the plan; no model is asked."})
    return {"sections": out}


NOT_TEXT = "Text analysis runs in Python: choose Python (or SPSS) in 4.2."
TEXT_TIMEOUT = 6 * 3600   # coding thousands of texts takes a while; the codes are saved as it goes


def _untested_section(ctx, sec):
    """SPSS without SPSS on this computer: the syntax is written once and cannot be run here."""
    job, lang = ctx["job"], ctx["language"]
    job.step("prepare", "running", "writing the syntax")
    system, user = prompts.CODE_SYSTEM, prompts.section_prompt(lang, ctx["head"], "", {}, sec, ctx["alpha"], "", ())
    edited = (ctx.get("overrides") or {}).get(sec["key"])
    if edited and str(edited.get("prompt") or "").strip():   # the researcher's edited full prompt
        system, user = str(edited.get("system") or "").strip() or prompts.CODE_SYSTEM, str(edited["prompt"])
    reply = chat(ctx["cfg"], system, user, seed=ctx["seed"], job=job,
                 on_progress=lambda n: job.step("prepare", detail=f"writing the syntax ({n} tokens)"))
    ctx["convo"].add("prepare_code", system, user, reply)
    body = _with_dataset_guard(_clean_body(codegen.extract_code(reply), lang), lang)
    bad = codegen.forbidden_calls(lang, body)
    if bad:
        body = "\n".join(("* LASDA removed: " + x) if any(b in x for b in bad) else x for x in body.splitlines()) + "\n"
    job.step("prepare", "done", "not tested: SPSS was not found on this computer")
    return _banner(lang, sec["title"]) + _with_summary(body, sec, lang)


def use_data_as_is(job, prof, file, seed=42, info_config=None):
    """Step 4, skipped: the chosen file (or each of several) is a cleaned dataset. LASDA writes the (fixed) code that
    saves it with clean column names, so the analysis reads it like any prepared dataset."""
    info_config = info_config or {}
    files = [file] if isinstance(file, str) else list(file)
    ds = [next((x for x in prof["datasets"] if x["file"] == f and not x.get("error")), None) for f in files]
    if not files or None in ds:
        raise RuntimeError(f"{', '.join(f for f, x in zip(files, ds) if x is None) or 'This'} is not one of the loaded data files.")
    d, file = ds[0], ", ".join(files)
    names = analysis_info.file_names(info_config.get("analysis_name"))
    run_dir = _run_dir(prof["folder"], names["folder"])
    prep_dir = run_dir / PREP_DIR
    one = {"folder": prof["folder"], "datasets": ds}
    (prep_dir / "data_profile_raw.json").write_text(json.dumps(_profile_without_rows(one), indent=1), encoding="utf-8")
    names_ = [x["dataset"] for x in ds]
    text = _files_script(one, names_, [], seed) if len(ds) > 1 else (codegen.header("python", one, "no model (fixed code)", seed, 0.05)
            + f"\n# ---- Data preparation ----\n# Summary: Uses {file} as it is; only the column names are cleaned.\n"
            + (f"analysis_data = con.sql(\"SELECT * FROM {d['dataset']}\")   # large: written piece by piece, every row\n" if d.get("large")
               else f"analysis_data = {d['dataset']}\n") + "analysis_data = save_analysis_data(analysis_data)\n")
    (prep_dir / "prepare_data.py").write_text(text, encoding="utf-8")
    prep = {"combine": f"{file} {'were' if len(ds) > 1 else 'was'} used as {'they are' if len(ds) > 1 else 'it is'}; LASDA only gave the columns clean names.", "steps": [],
            "new_variables": [], "exclusions": []}
    _save_state(prep_dir / "lasda_log" / "prepare.json", {
        "language": "python", "seed": seed, "models": "", "local": True, "attempts": 0, "prep": prep,
        "prep_text": prompts.prep_plan_text(prep), "names": names, "info_config": info_config, "tested": True,
        "skipped": True, "source_file": file, **({"tables": names_, "combined": []} if len(ds) > 1 else {}),
        "summary": f"Uses {file} as {'they are' if len(ds) > 1 else 'it is'}.", "generated_sha": _sha(text)})
    return apply_prep_code(job, run_dir, None)


def apply_prep_code(job, run_dir, code=None, timeout=1800):
    """Step 4b: run the preparation code (as generated, or as the researcher edited it) from a clean start and save
    the cleaned dataset. LASDA checks it with fixed rules; nothing is analysed."""
    run_dir = Path(run_dir)
    prep_dir = run_dir / PREP_DIR
    log_dir = prep_dir / "lasda_log"
    state = _load_state(log_dir / "prepare.json")
    if not state:
        raise RuntimeError("Generate the preprocessing code first.")
    language = state["language"]
    tool = _tool(language, state.get("stata_path"))
    job.define_steps([("run", "Running the preprocessing code from a clean start"), ("check", "Checking the cleaned data")])
    script = prep_dir / f"prepare_data.{codegen.EXT[language]}"
    if code is not None:
        script.write_text(code.replace("\r\n", "\n"), encoding="utf-8")
    text = script.read_text(encoding="utf-8")
    bad = codegen.script_forbidden_calls(language, text)
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ".")
    codegen.install_library(prep_dir, language)
    job.step("run", "running")
    problem = packages.ensure(job, language, text, text, lambda t: job.step("run", detail=t))   # the researcher approved this code
    if problem:
        raise RuntimeError(problem)
    _large_prep_ok(_load_state(prep_dir / "data_profile_raw.json"), language, prep_dir)
    shutil.rmtree(prep_dir / "output", ignore_errors=True)
    ran, log_text = codegen.run_script(job, language, script, tool, timeout)
    (log_dir / "apply_run_log.txt").write_text(log_text, encoding="utf-8")
    problems = _prepared_problems(prep_dir) if ran else ["The preprocessing code stopped with an error."]
    if problems:
        job.step("run", "failed")
        raise RuntimeError(" ".join(problems) + "\n\nEnd of the run log:\n" + _tail(log_text, 25))
    job.step("run", "done")

    job.step("check", "running")
    raw = _load_state(prep_dir / "data_profile_raw.json")
    prepared = _prepared_profile(prep_dir)
    flags = _blanked_flags(raw, prepared) + _recode_kept(prep_dir) + _collapsed_flags(raw, prepared) + _codes_left(prepared)
    flags += _profile_flags(prepared, skip={f.split(":", 1)[0] for f in flags})
    prep_log = next((t["rows"] for t in _read_tables(prep_dir) if t["name"] == "prep_log"), [])
    state.update(prepared_rows=max([d["rows"] for d in prepared["datasets"]] or [0]),
                 raw_rows=sum(d.get("rows", 0) for d in raw.get("datasets", []) if not d.get("error")),
                 data_flags=flags, prep_log=prep_log[:41], applied_at=_now(), code_edited=_sha(text) != state.get("generated_sha"), failed="")
    _save_state(log_dir / "prepare.json", state)
    job.step("check", "done", f"{len(flags)} thing(s) to look at" if flags else "nothing to fix")
    data_file = data_files(prep_dir)[0]
    return {"run_dir": str(run_dir), "script": str(script), "code": text, "data": str(data_file),
            "preview": _csv_preview(data_file), "data_flags": flags, "prep_log": prep_log, "prepared": prepared,
            "prepared_rows": state["prepared_rows"], "raw_rows": state["raw_rows"], "language": language,
            "skipped": state.get("skipped", False), "code_edited": state["code_edited"]}


def data_files(prep_dir):
    """The prepared data: analysis_data.csv, or one file per table when several were used as they are."""
    state = _load_state(Path(prep_dir) / "lasda_log" / "prepare.json")
    names = [*state["tables"], *[s["name"] for s in state.get("combined", [])]] if state.get("tables") else ["analysis_data"]
    return [Path(prep_dir) / "output" / f"{n}.csv" for n in names]


def has_data(run_dir):
    return all(f.exists() for f in data_files(Path(run_dir) / PREP_DIR))


def _need_prepared(run_dir):
    if not has_data(run_dir):
        raise RuntimeError("The preprocessed data is missing. Click Apply the preprocessing code (4.7) first, then fix this error.")


def repair_code(job, cfg: LLMConfig, run_dir, stage, code, max_tries=4, timeout=1800):
    """"Fix this error" for a whole script (preprocessing or analysis): run it, and have the code model fix only the
    statement that fails, until it runs. If it cannot, the code comes back with the fixes that did work."""
    run_dir = Path(run_dir)
    folder = run_dir / (PREP_DIR if stage == "prep" else ANALYSIS_DIR)
    state_file = folder / "lasda_log" / ("prepare.json" if stage == "prep" else "generation.json")
    state = _load_state(state_file)
    if not state:
        raise RuntimeError("Generate the code first.")
    language = state["language"]
    tool = _tool(language, state.get("stata_path"))
    if stage != "prep":
        _need_prepared(run_dir)
    prof = _load_state(folder / ("data_profile_raw.json" if stage == "prep" else "data_profile.json"))
    work = folder / "lasda_log" / "work" / "repair"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    codegen.install_library(work, language)
    script = work / f"{'prepare_data' if stage == 'prep' else 'analysis'}.{codegen.EXT[language]}"
    job.define_steps([("fix", f"Fixing the error ({cfg.describe()})")])
    job.step("fix", "running")
    words = (f"{state.get('prep_instructions', '')}\n{state.get('prep_text', '')}" if stage == "prep" else
             (folder / "analysis_prompt.txt").read_text(encoding="utf-8") if (folder / "analysis_prompt.txt").exists() else "")
    purpose = ("It prepares the data: it must end with the cleaned dataset saved as output/analysis_data.csv."
               if stage == "prep" else "It runs the approved analysis and writes the results to output/.")

    def check(text):
        bad = codegen.script_forbidden_calls(language, text)
        if bad:
            return "The code uses calls LASDA does not run: " + ", ".join(bad) + ". Remove them."
        return packages.ensure(job, language, text, words, lambda t: job.step("fix", detail=t))

    def run(text, attempt):
        script.write_text(text, encoding="utf-8")
        shutil.rmtree(work / "output", ignore_errors=True)
        if (folder / "text_coding").exists():   # texts already coded are not coded again
            shutil.copytree(folder / "text_coding", work / "text_coding", dirs_exist_ok=True)
        ran, log_text = codegen.run_script(job, language, script, tool, TEXT_TIMEOUT if "\nlasda_text(" in text else timeout, _coder_key(text, cfg)[0])
        return ran, log_text, _prepared_problems(work) if ran and stage == "prep" else [], 0

    ctx = {"job": job, "cfg": cfg, "language": language, "max_attempts": max_tries, "seed": state.get("seed", 42) + 11,
           "convo": _Conversation(folder / "lasda_log" / "prompts_and_replies.jsonl"),
           "datasets": _datasets(prof) if prof else []}
    new, ok, problem, attempts = _until_it_runs(
        ctx, code.replace("\r\n", "\n"), run, step="fix", key=f"{stage}_fix", script=script.name, check=check,
        full=lambda text, why, log: prompts.script_repair_prompt(language, text, why + "\n\nEnd of the run log:\n" + _tail(log, 25), purpose),
        clean=lambda reply: codegen.extract_code(reply).replace("\r\n", "\n").strip("\n") + "\n")
    job.step("fix", "done" if ok else "failed", "" if ok else "not fixed yet")
    if stage == "prep" and state.get("failed"):   # 4.6: the code that never ran is replaced by the repaired one
        (folder / f"prepare_data.{codegen.EXT[language]}").write_text(new, encoding="utf-8")
        _save_state(state_file, {**state, "failed": problem, "summary": codegen.extract_summary(new), "generated_sha": _sha(new)})
    more = {"run_dir": str(run_dir), "script": str(folder / script.name), "language": language, "prep": state.get("prep") or {},
            "tested": True} if stage == "prep" else {}
    return {**more, "code": new, "attempts": attempts, "failed": problem}


def earlier_prepared(folder):
    """Cleaned datasets from earlier LASDA analyses of this data folder, newest first (Step 5 can reuse them)."""
    out = []
    for root in (Path(folder) / "LASDA_outputs", Path.home() / "Documents" / "LASDA" / Path(folder).name):
        for d in root.glob("*/data_preparation/lasda_log/prepare.json") if root.exists() else []:
            run = d.parents[2]
            ps = _load_state(d)
            if ps.get("applied_at") and has_data(run):
                out.append({"run_dir": str(run), "name": (ps.get("info_config") or {}).get("analysis_name") or run.name,
                            "date": ps["applied_at"], "rows": ps.get("prepared_rows"), "skipped": ps.get("skipped", False),
                            "source": ps.get("source_file"), "language": ps.get("language")})
    return sorted(out, key=lambda x: x["date"], reverse=True)[:20]


def resume(run_dir):
    """Everything the page needs to continue an analysis after a reload, read from its folder (nothing is run)."""
    run_dir = Path(run_dir)
    prep_dir, rep = run_dir / PREP_DIR, run_dir / ANALYSIS_DIR
    ps = _load_state(prep_dir / "lasda_log" / "prepare.json")
    if not ps:
        raise RuntimeError("This folder has no LASDA preprocessing.")
    out = {"run_dir": str(run_dir), "name": (ps.get("info_config") or {}).get("analysis_name") or run_dir.name,
           "prep_gen": None, "prep": None, "plan": None, "gen": None, "applied": None}
    script = next(iter(sorted(prep_dir.glob("prepare_data.*"))), None)
    code = script.read_text(encoding="utf-8") if script else ""
    if not ps.get("skipped"):
        out["prep_gen"] = {"run_dir": str(run_dir), "script": str(script), "code": code, "prep": ps.get("prep") or {},
                           "language": ps.get("language", "python"), "tested": ps.get("tested", True),
                           "attempts": ps.get("attempts", 0), "failed": ps.get("failed", "")}
    data_file = data_files(prep_dir)[0]
    if ps.get("applied_at") and has_data(run_dir):
        out["prep"] = {"run_dir": str(run_dir), "script": str(script), "code": code, "data": str(data_file),
                       "preview": _csv_preview(data_file), "data_flags": ps.get("data_flags", []),
                       "prep_log": ps.get("prep_log", []), "prepared": _prepared_profile(prep_dir),
                       "prepared_rows": ps.get("prepared_rows", 0), "raw_rows": ps.get("raw_rows", 0),
                       "language": ps.get("language", "python"), "skipped": ps.get("skipped", False),
                       "source": ps.get("source_file"), "code_edited": ps.get("code_edited", False)}
    gs = _load_state(rep / "lasda_log" / "generation.json")
    if (rep / "analysis_plan.json").exists():
        out["plan"] = json.loads((rep / "analysis_plan.json").read_text(encoding="utf-8"))
        out["brief"] = gs.get("brief") or {}
        if (rep / "analysis_prompt.txt").exists():   # the refined instruction as approved in 5.5
            out["instruction"] = prompts.approved_instruction_of((rep / "analysis_prompt.txt").read_text(encoding="utf-8"))
    if gs:
        ascript = rep / f"analysis.{codegen.EXT[gs['language']]}"
        names = gs.get("names") or {}
        zip_ = run_dir / names.get("zip", "").replace("_Replication_", "_Code_")
        out["gen"] = {"run_dir": str(run_dir), "replication_dir": str(rep), "script": str(ascript),
                      "code_zip": str(zip_) + ".zip" if names else "", "code": ascript.read_text(encoding="utf-8") if ascript.exists() else "",
                      "sections": gs.get("sections", []), "failed": gs.get("failed", {}), "attempts": gs.get("attempts", 0),
                      "language": gs.get("spss") and "spss" or gs["language"]}
        if gs.get("applied_at") and (rep / "output").exists():
            out["applied"] = {"run_dir": str(run_dir), "results_dir": str(rep / "output"), **_collect_results(run_dir, rep, gs),
                              "code_zip": out["gen"]["code_zip"] if out["gen"]["code_zip"] and Path(out["gen"]["code_zip"]).exists() else ""}
    return out


def _csv_preview(path, n=20):
    """The first rows of the prepared dataset, for the page's preview table."""
    import csv
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            columns = next(reader, [])
            rows, count = [], 0
            for row in reader:
                if count < n:
                    rows.append(row)
                count += 1
            return {"columns": columns, "rows": rows, "n_rows": count}
    except OSError:
        return {"columns": [], "rows": [], "n_rows": 0}


def _collapsed_flags(raw, prepared):
    """A variable that varied in the data files but has one value after preparation was almost always recoded wrongly
    (e.g. 'yes'/'no' mapped to 0 for every row)."""
    before = {}
    for d in raw.get("datasets", []):
        for c in d.get("columns", []):
            before[c["name"]] = max(before.get(c["name"], 0), c.get("n_unique") or 0)
    out = []
    for d in prepared.get("datasets", []):
        for c in d.get("columns", []):
            if c.get("n_unique") == 1 and before.get(c["name"], 0) > 1:
                out.append(f"{c['name']}: had {before[c['name']]} different values in the data files but only one after "
                           "preprocessing. The preprocessing probably recoded it wrongly; fix the preprocessing plan and run it again.")
    return out


def _blanked_flags(raw, prepared):
    """A column that had a value in a row before preparation but is blank after it, in many more rows than codes for a
    missing answer (-99) explain, was recoded with a list that left out some of its values (other spellings such as
    "female" next to "F"). The values it had are listed, so the researcher can say how each one should be recoded."""
    before = {}
    for d in raw.get("datasets", []):
        for c in d.get("columns", []):
            codes = sum(v for x in c.get("issues") or [] if x.get("type") == "missing_codes" for v in x.get("codes", {}).values())
            rows = d.get("rows") or 0
            if rows and c["name"] not in before:
                before[c["name"]] = (c.get("missing_pct") or 0, 100 * codes / rows, c)
    out = []
    for d in prepared.get("datasets", []):
        for c in d.get("columns", []):
            if c["name"] not in before or c["name"].endswith("_outlier"):
                continue
            was, coded, old = before[c["name"]]
            now = c.get("missing_pct") or 0
            if now - was - coded >= 5:
                values = ", ".join(f"{k} ({v})" for k, v in (old.get("top_values") or {}).items())
                out.append(f"{c['name']}: blank in {was:g}% of rows in the data files but {now:g}% after preprocessing. The "
                           "recoding probably left out some of its values (other spellings or labels)"
                           + (f"; in the data files it has: {values}" + (" and more" if (old.get("n_unique") or 0) > len(old.get("top_values") or {}) else "") if values else "")
                           + ". Say in the instructions what each value should become, or fix the code, and apply again.")
    return out


def _recode_kept(prep_dir):
    """Values lasda_recode kept as they were because the mapping did not name them (other spellings, or values the model
    was not shown): listed per variable, so the researcher can say what each should become."""
    rows = next((t["rows"] for t in _read_tables(prep_dir) if t["name"] == "lasda_recode_kept"), [])
    if len(rows) < 2:
        return []
    head, by = rows[0], {}
    for r in rows[1:]:
        x = dict(zip(head, r))
        item = f"{x.get('value', '')} ({x.get('rows', '')})"
        if item not in by.setdefault(str(x.get("variable", "")), []):   # the same column recoded twice: once
            by[str(x.get("variable", ""))].append(item)
    return [f"{v}: these values were not in the recoding, so they were kept as they were: {', '.join(vals[:15])}"
            + (f" and {len(vals) - 15} more" if len(vals) > 15 else "")
            + ". Say in the instructions what each should become, or fix the code, and apply again." for v, vals in by.items()]


def _codes_left(prepared):
    """Codes for a missing answer (-99, 99 on a 1-5 scale) still in the cleaned data: counted as real values."""
    out = []
    for d in prepared.get("datasets", []):
        for c in d.get("columns", []):
            for x in c.get("issues") or []:
                if x.get("type") == "missing_codes":
                    codes = ", ".join(f"{k} ({v} rows)" for k, v in x.get("codes", {}).items())
                    out.append(f"{c['name']}: {codes} still in the cleaned data; it looks like a code for a missing answer "
                               "and would be counted as a real value. If it is one, say so in the instructions and apply again.")
    return out


def _profile_flags(prepared, skip=()):
    """Fixed checks of the cleaned dataset (no model, no extra code): things to look at before the analysis."""
    flags = []
    for d in prepared.get("datasets", []):
        n = d.get("rows", 0)
        for c in d.get("columns", []):
            name = c["name"]
            if name in skip or name.endswith("_outlier"):
                continue
            if c.get("n_unique") == 1 and n > 1:
                flags.append(f"{name}: has one value for every row.")
            if (c.get("missing_pct") or 0) > 20:
                flags.append(f"{name}: {c['missing_pct']}% missing.")
            tops = [str(k) for k in (c.get("top_values") or {})]
            norm = {}
            for x in tops:
                norm.setdefault(x.strip().lower(), []).append(x)
            dup = ["/".join(v) for v in norm.values() if len(v) > 1]
            if dup:
                flags.append(f"{name}: labels that look like the same category ({', '.join(dup[:4])}).")
            mean, sd, lo, hi = (_num(c.get(k)) for k in ("mean", "sd", "min", "max"))
            if None not in (mean, sd, lo, hi) and sd > 0 and (c.get("n_unique") or 0) > 10:
                far = max((hi - mean) / sd, (mean - lo) / sd)
                if far > 4:
                    flags.append(f"{name}: extreme values ({far:.1f} standard deviations from the mean).")
    return flags


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _prepared_profile(rep):
    files = data_files(rep)
    made = {s["name"]: s for s in _load_state(Path(rep) / "lasda_log" / "prepare.json").get("combined") or []}
    prepared = profiler.profile(rep / "output", [f.name for f in files])
    for d, f in zip(prepared["datasets"], files):   # the code refers to it by this name, whatever the file is called
        d["dataset"], d["prepared"] = f.stem, True
        if f.stem in made:
            d["combined"] = made[f.stem]
    return prepared


def generate_code(job, cfg: LLMConfig, writer: LLMConfig, plan, language, alpha, seed, brief, analysis_prompt,
                  robustness, stata_user_path=None, max_attempts=4, timeout=1800, info_config=None, run_dir=None,
                  spss=False, new_folder=False, prompt_overrides=None, use_library=True):
    """Step 5a: write and test-run the analysis code. use_library: LASDA's tested library writes what it can (else the code model writes all). It reads the cleaned dataset Step 4 saved, so the analysis
    language can differ from the preparation language."""
    tool = _tool(language, stata_user_path)
    run_dir = Path(run_dir)
    prep_dir = run_dir / PREP_DIR
    prep_state = _load_state(prep_dir / "lasda_log" / "prepare.json")
    if not prep_state.get("applied_at"):
        raise RuntimeError("Apply the preprocessing in Step 4 first (or use the data as it is).")
    if new_folder:   # "Overwrite outputs" is off: this generation gets its own folder, with a copy of the prepared data
        raw = _load_state(prep_dir / "data_profile_raw.json")
        new = _run_dir(raw.get("folder") or str(run_dir.parent.parent),
                       analysis_info.file_names((prep_state.get("info_config") or {}).get("analysis_name"))["folder"])
        shutil.copytree(prep_dir, new / PREP_DIR, dirs_exist_ok=True)
        run_dir, prep_dir = new, new / PREP_DIR
        job.say(f"New output folder for this generation: {run_dir}")
    rep = run_dir / ANALYSIS_DIR
    log_dir = rep / "lasda_log"
    shutil.rmtree(log_dir / "work", ignore_errors=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    info_config = {**(prep_state.get("info_config") or {}), **(info_config or {})}
    names = prep_state["names"]
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    models = _models(cfg, writer)
    prepared = _for_large(_prepared_profile(prep_dir), plan, language)
    (rep / "analysis_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (rep / "analysis_prompt.txt").write_text(analysis_prompt, encoding="utf-8")
    (rep / "data_profile.json").write_text(json.dumps(_profile_without_rows(prepared), indent=1), encoding="utf-8")
    if (prep_dir / "data_profile_raw.json").exists():
        shutil.copy2(prep_dir / "data_profile_raw.json", rep / "data_profile_raw.json")
    # The researcher's own words, exactly as entered, with the approval time: they go into the report verbatim
    (rep / "researcher_brief.json").write_text(json.dumps({
        "hypotheses_as_entered": brief.get("hypotheses", ""), "general_instructions_as_entered": brief.get("instructions", ""),
        "analysis_instructions_as_entered": brief.get("analysis_instructions", ""),
        "plan_approved_at": brief.get("approved_at"), "model": models,
        "analysis_language": codegen.LANG_LABEL["spss" if spss else language], "significance_level": alpha, "seed": seed,
        "example_rows_shared_with_model": bool(brief.get("include_samples")),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    hyps = [h for h in plan["hypotheses"] if h.get("enabled", True)]
    items = [(k, x) for k in ITEM_KEYS for x in plan.get(k, []) if x.get("enabled", True)]
    job.define_steps([("prepare", f"Loading {cfg.describe()}")]
                     + [(x["id"], f"{ITEM_LABEL[k]} {x['id']}") for k, x in items]
                     + [(h["id"], f"Hypothesis {h['id']}") for h in hyps]
                     + [("check", f"Checking the code against the plan ({writer.describe()})"),
                        ("package", "Saving the code")])
    job.step("prepare", "running")
    if cfg.provider == "ollama":
        chat(cfg, "Reply with OK.", "OK", job=job, quick=True)
    if writer.describe() != cfg.describe() and not any(d.get("load_columns") for d in prepared["datasets"]):
        warm(writer)   # not with large data: the test runs need that memory
    job.step("prepare", "done")

    head = codegen.header(language, prepared, models, seed, alpha)   # loads the cleaned dataset as analysis_data
    script = rep / f"analysis.{codegen.EXT[language]}"
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": plan, "alpha": alpha, "seed": seed,
           "log_dir": log_dir, "tool": tool, "timeout": timeout, "convo": convo, "max_attempts": max_attempts,
           "analysis_prompt": analysis_prompt, "robustness": robustness, "overrides": prompt_overrides or {},
           "datasets": _datasets(prepared), "coder": writer}
    setup_code, attempts, sections = "", 0, []

    # Hypotheses: independent of each other, so they are written, run and repaired in parallel
    workers = 1 if language == "stata" else (2 if cfg.is_local else 4)
    accepted, failed, failed_code = {}, {}, {}   # failed_code: the code of a part that stopped, for "Fix this error"
    robust_failed = {}

    def one(h):
        sec = {"key": h["id"], "title": f"Hypothesis {h['id']}", "hyp": h}
        try:
            if use_library and language in ("python", "r") and h.get("model") in selection.MODELS and h["model"] != "custom":
                code, ok, problem = _library_section(ctx, sec, setup_code, robustness)
                if ok:
                    return h["id"], (code, True, "", 1)
                if "Cannot be tested:" in problem:   # the data cannot answer it: no other test is written in its place
                    why = problem.split("Cannot be tested:", 1)[1].strip().splitlines()[0]
                    job.step(h["id"], "failed", "cannot be tested with these data")
                    return h["id"], (code, False, "Cannot be tested: " + why, 1)
                job.say(f"{sec['title']}: the library call failed ({problem.splitlines()[0][:120]}); the code model writes it instead")
            code, ok, problem, tries = _section(ctx, sec, setup_code)
            if not ok or not [k for k in robustness if k != "multiple_testing"]:
                return h["id"], (code, ok, problem, tries)
            # The robustness checks are a separate sub-section: if they cannot be made to work, the main test stays
            rsec = {"key": h["id"] + "_robust", "step": h["id"], "title": f"Hypothesis {h['id']}: robustness checks",
                    "hyp": h, "robust_only": True}
            rcode, rok, rproblem, rtries = _section(ctx, rsec, setup_code + code)
            if rok:
                return h["id"], (code + rcode, True, "", tries + rtries)
            robust_failed[h["id"]] = rproblem
            job.step(h["id"], "done", "main test done; the robustness checks could not be run")
            return h["id"], (code, True, "", tries + rtries)
        except StopRequested:
            raise
        except Exception as e:  # e.g. the model stopped answering: report it for this hypothesis, finish the others
            job.step(h["id"], "failed", str(e)[:160])
            return h["id"], ("", False, str(e), 0)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for hid, (code, ok, problem, tries) in pool.map(one, hyps):
            attempts += tries
            if ok:
                accepted[hid] = code
            else:
                failed[hid], failed_code[hid] = problem, code
    job.check_stop()
    # Descriptive, explore and predictive items: LASDA library calls built from the approved plan (no model involved)
    item_code, item_sections = "", []
    if use_library and any(k == "predictive" and x.get("kind") != "forecast" for k, x in items):   # installed once, on first use
        {"python": env_manager.ensure_predict_support, "r": env_manager.ensure_r_predict_support}.get(language, lambda: None)()
    for kind, x in items:
        sec = {"key": x["id"], "title": f"{ITEM_LABEL[kind]} {x['id']}", "item": x}
        if kind == "text" and language != "python":
            job.step(x["id"], "skipped", NOT_TEXT)
            item_sections.append({"key": x["id"], "title": sec["title"], "summary": "", "status": "failed", "problem": NOT_TEXT})
            continue
        by_model = kind == "charts" or (kind == "text" and x["method"] == "custom") or not use_library
        if by_model:   # written by the code model, test-run like a hypothesis
            what = {"chart": x} if kind == "charts" else {"text": x} if kind == "text" and x["method"] == "custom" else {"item": x, "kind_name": kind}
            try:
                code, ok, problem, tries = _section(ctx, {"key": x["id"], "title": sec["title"], **what}, setup_code)
            except StopRequested:
                raise
            except Exception as e:
                code, ok, problem, tries = "", False, str(e), 0
            attempts += tries
            if ok:
                item_code += code
            item_sections.append({"key": x["id"], "title": sec["title"], "summary": codegen.extract_summary(code) if ok else "",
                                  "status": "ok" if ok else "failed", "problem": "" if ok else problem, "code": code if ok else "",
                                  "failed_code": "" if ok else code})
            if not ok:
                failed[x["id"]] = problem
            continue
        unavailable = "Not available for Stata yet: switch off Use the LASDA library (5.4) to have the code model write it." if language not in ("python", "r") else ""
        if unavailable:
            job.step(x["id"], "skipped", unavailable)
            item_sections.append({"key": x["id"], "title": sec["title"], "summary": "", "status": "failed", "problem": unavailable})
            continue
        if kind == "text" and x["method"] == "llm" and not x["model"]:   # added by hand in 5.5
            x.update(model=writer.model, provider=writer.provider)
        code, ok, problem = _fixed_section(ctx, sec, setup_code, _item_body(kind, x, language))
        if ok:
            item_code += code
        else:
            job.step(x["id"], "failed", problem.splitlines()[-1][:120] if problem else "")
        item_sections.append({"key": x["id"], "title": sec["title"], "summary": codegen.extract_summary(code) if ok else "",
                              "status": "ok" if ok else "failed", "problem": "" if ok else problem, "code": code if ok else ""})
    if hyps and all(h["id"] in failed for h in hyps) and not item_code and not any(failed_code.values()):   # e.g. no model answered
        first = next(iter(failed.values()), "")
        raise RuntimeError(f"No hypothesis could be tested automatically ({first.splitlines()[0] if first else 'unknown'}). "
                           f"Every attempt and its log are in {log_dir}. Try a stronger code model.")

    # The writing model checks each hypothesis section against the approved plan
    job.step("check", "running")
    for h in hyps:
        sec = {"key": h["id"], "title": f"Hypothesis {h['id']}", "summary": "", "status": "failed", "code": "",
               "plan_check": None}
        if h["id"] in accepted and "lasda_test(" in accepted[h["id"]]:
            code = accepted[h["id"]]
            sec.update(status="ok", code=code, summary=codegen.extract_summary(code), robustness_failed=False,
                       plan_check={"matches": True, "issue": "", "by": "LASDA library (built from the approved plan)"})
        elif h["id"] in accepted:
            code = accepted[h["id"]]
            sec.update(status="ok", code=code, summary=codegen.extract_summary(code),
                       robustness_failed=h["id"] in robust_failed)
            job.step("check", detail=f"{h['id']}")
            try:
                verdict, reply = chat_json(writer, prompts.CHECK_SYSTEM, prompts.plan_check_prompt(language, h, code),
                                           seed=seed, job=job, schema=prompts.CHECK_SCHEMA)
                convo.add(f"{h['id']}_plan_check", prompts.CHECK_SYSTEM, h["id"], reply)
                sec["plan_check"] = {"matches": bool(verdict.get("matches", True)), "issue": str(verdict.get("issue") or "")}
            except StopRequested:
                raise
            except Exception as e:
                sec["plan_check"] = {"matches": None, "issue": f"The check could not run ({e})."}
        else:
            sec.update(problem=failed.get(h["id"], ""), failed_code=failed_code.get(h["id"], ""))
        sections.append(sec)
    sections += item_sections
    mismatches = sum(1 for x in sections if (x.get("plan_check") or {}).get("matches") is False)
    job.step("check", "done", f"{mismatches} section(s) to review" if mismatches else "all sections match the plan")

    # The finished script, a README for running it yourself, and a zip
    job.step("package", "running")
    text = head + item_code + "".join(accepted[h["id"]] for h in hyps if h["id"] in accepted)
    script.write_text(text, encoding="utf-8")
    codegen.install_library(rep, language)
    if language == "python":
        _write_requirements(rep, tool)
    if spss:   # the same analyses as standard SPSS commands, written from the approved plan by rules
        (rep / "analysis.sps").write_text(spss_syntax.syntax(plan, prepared, alpha, seed,
                                                             data_dir=str(prep_dir / "output")),
                                          encoding="utf-8")
    _write_code_readme(run_dir, prep_state, language, script.name, spss)
    state = {"language": language, "spss": spss, "stata_path": stata_user_path, "alpha": alpha, "seed": seed, "models": models,
             "local": cfg.is_local, "attempts": attempts, "failed": failed, "robustness": robustness, "use_library": use_library,
             "sections": [{k: v for k, v in x.items() if k != "code"} for x in sections], "names": names,
             "info_config": info_config, "brief": brief, "generated_sha": _sha(text), "generated_at": _now()}
    _save_state(log_dir / "generation.json", state)
    code_zip = _zip_code(run_dir, run_dir / names["zip"].replace("_Replication_", "_Code_"))
    job.step("package", "done")
    return {"run_dir": str(run_dir), "replication_dir": str(rep), "script": str(script), "code_zip": str(code_zip),
            "code": text, "sections": sections, "failed": failed, "attempts": attempts, "language": language}


_BANNER = re.compile(r"\n(?:#|\*) ---- (.+?) ----\.?\n")


def _split_sections(text):
    """The script as [(title, text)]: LASDA's header first (title "", up to and including its "Analysis" marker),
    then one entry per section banner."""
    head_end = next((m.end() for m in _BANNER.finditer(text) if m.group(1) == "Analysis"), 0)
    marks = list(_BANNER.finditer(text, max(head_end - 1, 0)))
    out = [("", text[:marks[0].start()] if marks else text)]
    for i, m in enumerate(marks):
        out.append((m.group(1), text[m.start():marks[i + 1].start() if i + 1 < len(marks) else len(text)]))
    return out


def fix_section(job, cfg: LLMConfig, run_dir, key, code=None, note="", max_attempts=4, timeout=1800):
    """5.6 "Fix this error" / "Fix this part": the code model repairs one section (one hypothesis) until it runs; every
    other part of the analysis code stays exactly as it is. Without a note the part is run first, so the model fixes
    the error it really has. Library items are simply rebuilt from the plan."""
    run_dir = Path(run_dir)
    rep = run_dir / ANALYSIS_DIR
    log_dir = rep / "lasda_log"
    state = _load_state(log_dir / "generation.json")
    if not state:
        raise RuntimeError("Generate the analysis code first.")
    _need_prepared(run_dir)
    language = state["language"]
    tool = _tool(language, state.get("stata_path"))
    plan = normalize_plan(json.loads((rep / "analysis_plan.json").read_text(encoding="utf-8")))
    script = rep / f"analysis.{codegen.EXT[language]}"
    text = (code if code is not None else script.read_text(encoding="utf-8")).replace("\r\n", "\n")
    h = next((x for x in plan["hypotheses"] if x["id"] == key), None)
    item = next(((k, x) for k in ITEM_KEYS for x in plan.get(k, []) if x["id"] == key), None)
    if not h and not item:
        raise RuntimeError(f"{key} is not in the approved plan.")
    title = f"Hypothesis {key}" if h else f"{ITEM_LABEL[item[0]]} {key}"
    parts = _split_sections(text)
    mine = [t for name, t in parts if name == title or name.startswith(title + ":")]
    current = "".join(mine)
    current_main = next((t for name, t in parts if name == title), "")
    body = current_main.split("\n", 2)[2] if current_main.count("\n") >= 2 else ""
    saved = next((x for x in state.get("sections", []) if x.get("key") == key), {})
    body = body if body.strip() else saved.get("failed_code") or ""      # a part that never worked is not in the script
    run_first = not note.strip()
    problem = note.strip() or saved.get("problem") or "This part does not work: find the error and fix it."
    head = parts[0][1]
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": plan, "alpha": state.get("alpha", 0.05),
           "seed": state.get("seed", 42) + 7, "log_dir": log_dir, "tool": tool, "timeout": timeout,
           "convo": _Conversation(log_dir / "prompts_and_replies.jsonl"), "max_attempts": max_attempts,
           "analysis_prompt": (rep / "analysis_prompt.txt").read_text(encoding="utf-8") if (rep / "analysis_prompt.txt").exists() else "",
           "robustness": state.get("robustness", []), "coder": cfg,
           "datasets": _datasets(_load_state(rep / "data_profile.json") or {"datasets": []})}
    job.define_steps([(key, f"Fixing {title} ({cfg.describe()})")])
    if h:
        sec = {"key": key, "title": title, "hyp": h}
        if body.strip():
            call = next((ln.strip() for ln in body.splitlines() if ln.strip().startswith("lasda_test(")), "") if state.get("use_library", True) else ""
            planned = library_call(h, language, ctx["robustness"]).strip() if h.get("model") else ""
            if call and call == planned:   # LASDA's tested call, as the plan made it: keep it, change only what is asked
                sec["keep"] = call
                problem += ("\n\nThis part calls LASDA's tested library. Keep this line exactly as it is:\n" + call +
                            "\nAdd or change only what is asked, after that line (e.g. an extra table with save_table). "
                            "Do not rewrite the test itself.")
            sec.update(start_body=body, start_problem=problem, run_first=run_first)
        new, ok, last, _ = _section(ctx, sec, "")
        if ok and not current_main and [k for k in ctx["robustness"] if k != "multiple_testing"]:
            rsec = {"key": key + "_robust", "step": key, "title": f"{title}: robustness checks", "hyp": h, "robust_only": True}
            rcode, rok, _, _ = _section(ctx, rsec, new)
            new += rcode if rok else ""
        elif ok and current != current_main:   # the robustness checks that were there stay
            new += current[len(current_main):] if current.startswith(current_main) else ""
    elif item[0] == "charts" or (item[0] == "text" and item[1]["method"] == "custom") or not state.get("use_library", True):
        sec = {"key": key, "title": title, **({"chart": item[1]} if item[0] == "charts" else {"text": item[1]} if item[0] == "text" and item[1]["method"] == "custom"
                                              else {"item": item[1], "kind_name": item[0]})}
        if body.strip():
            sec.update(start_body=body, start_problem=problem, run_first=run_first)
        new, ok, last, _ = _section(ctx, sec, "")
    else:
        new, ok, last = _fixed_section(ctx, {"key": key, "title": title, "item": item[1]}, "", _item_body(item[0], item[1], language))
    if not ok:   # what did get fixed is kept, so the next try goes on from there
        if not current_main and saved:
            saved.update(failed_code=new, problem=last)
            _save_state(log_dir / "generation.json", state)
        raise RuntimeError(f"{title} is not fixed yet.\n{last}")
    kept = "".join(t for name, t in parts if not (name == title or name.startswith(title + ":")))
    text = kept.rstrip("\n") + "\n" + new
    script.write_text(text, encoding="utf-8")
    state.setdefault("failed", {}).pop(key, None)
    summary = codegen.extract_summary(new)
    for x in state.get("sections", []):
        if x.get("key") == key:
            x.update(status="ok", summary=summary, problem="", failed_code="")
    state["generated_sha"] = _sha(text)
    _save_state(log_dir / "generation.json", state)
    return {"code": text, "key": key, "section": {"key": key, "title": title, "summary": summary, "status": "ok",
                                                  "problem": "", "code": new}}


def _write_code_readme(run_dir, prep_state, language, script_name, spss=False):
    run = {"python": "python " + script_name + "   (install the packages in requirements.txt first)",
           "r": "Rscript " + script_name + "   (needs the readxl and haven packages; glmnet and ranger for predictive items)",
           "stata": "do " + script_name + "   (Stata 16 or newer)"}[language]
    plang = prep_state.get("language", "python")
    prun = {"python": "python prepare_data.py", "r": "Rscript prepare_data.R", "stata": "do prepare_data.do",
            "spss": "open prepare_data.sps in SPSS Statistics and Run All"}[plang]
    (Path(run_dir) / "README.md").write_text(f"""# LASDA analysis code

Two steps, each in its own folder; the cleaned dataset links them, so each can be in a different language.

1. `data_preparation/`: set `DATA_DIR` at the top of the script to the folder with the original data files (or set
   the environment variable `LASDA_DATA_DIR`), then from that folder run: `{prun}`.
   It writes the cleaned data to `data_preparation/output/` (analysis_data.csv, or one file per data file used as it is).
2. `analysis/`: set `DATA_DIR` at the top of `{script_name}` to `data_preparation/output`, then from that folder run:
   `{run}`. The results are written to `analysis/output/` (hypothesis_results.csv, tables/, figures/).
3. For the LASDA Word report, open LASDA, go to Step 6 (Report) and choose **Use a results folder**, then pick this folder.
4. The interactive dashboard (if you built one in Step 7): open `dashboard/dashboard.html` in a browser;
   `python dashboard/dashboard.py` rebuilds it.

{SPSS_NOTE if spss else ""}`analysis/analysis_plan.json` is the approved plan, `analysis/analysis_prompt.txt` the analysis prompt the code was
written from, and `analysis/data_profile.json` the data description the model saw. The code was written by a language
model and checked only by running it. Review it before relying on the results.
""", encoding="utf-8")


SPSS_NOTE = """SPSS: `analysis/analysis.sps` runs the same analyses as standard SPSS commands (written by LASDA from the approved
plan, not run by LASDA). It reads the cleaned data in `data_preparation/output/`. The numbers in the
LASDA report come from `analysis.py`.

"""


def _package_files(run_dir):
    """The code package: both folders and the README, without the data, run outputs or LASDA's scratch folders."""
    run_dir = Path(run_dir)
    out = [run_dir / "README.md"] if (run_dir / "README.md").exists() else []
    for sub in (PREP_DIR, ANALYSIS_DIR, "dashboard"):   # dashboard: Step 7 (dashboard.py and dashboard.html)
        for f in sorted((run_dir / sub).rglob("*")):
            rel = f.relative_to(run_dir).as_posix()
            is_data = f.name == "analysis_data.csv" or f.name.endswith("_coded_texts.csv") or (f.suffix == ".csv" and f.parent == run_dir / PREP_DIR / "output")
            if (f.is_file() and "/lasda_log/work/" not in rel and not is_data and f.suffix != ".zip"
                    and f.name != "dashboard_log.txt" and "/chart_work/" not in rel):
                out.append(f)
    return out


def _zip_code(run_dir, dest_stem, with_outputs=False):
    import zipfile
    run_dir = Path(run_dir)
    dest = Path(str(dest_stem) + ".zip")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in _package_files(run_dir):
            rel = f.relative_to(run_dir).as_posix()
            if with_outputs or "/output/" not in rel:
                z.write(f, rel)
    return dest


def _find_rep(folder):
    """The analysis folder inside a LASDA analysis folder (also: the analysis folder itself, or an older layout)."""
    p = Path(folder).expanduser()
    for cand in (p / ANALYSIS_DIR, p, p / "replication"):
        if (cand / "analysis_plan.json").exists():
            return cand
    raise RuntimeError("This folder is not a LASDA analysis folder (analysis_plan.json is missing). Choose the folder "
                       "LASDA made in LASDA_outputs, or the one you unzipped the LASDA code into.")


def apply_analysis(job, run_dir, code=None, timeout=1800, coder=None, show_assumptions=True):
    """Step 5b: run the analysis code (as generated, or as the researcher edited it) from a clean start, compare the
    robustness checks and store the results: tables/*.csv, figures/*.png, results.json (the index Steps 6 and 7 read),
    results_summary.csv and results.xlsx."""
    run_dir = Path(run_dir)
    rep = run_dir / ANALYSIS_DIR
    log_dir = rep / "lasda_log"
    state = _load_state(log_dir / "generation.json")
    if not state:
        raise RuntimeError("Generate the analysis code first.")
    language = state["language"]
    tool = _tool(language, state.get("stata_path"))
    job.define_steps([("run", "Running the analysis code from a clean start"), ("results", "Collecting the results")])
    script = rep / f"analysis.{codegen.EXT[language]}"
    if code is not None:
        script.write_text(code.replace("\r\n", "\n"), encoding="utf-8")
    text = script.read_text(encoding="utf-8")
    bad = codegen.script_forbidden_calls(language, text)
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ".")
    codegen.install_library(rep, language)
    job.step("run", "running")
    problem = packages.ensure(job, language, text, text, lambda t: job.step("run", detail=t))   # the researcher approved this code
    if problem:
        raise RuntimeError(problem)
    shutil.rmtree(rep / "output", ignore_errors=True)
    ran, log_text = codegen.run_script(job, language, script, tool, TEXT_TIMEOUT if "\nlasda_text(" in text else timeout,
                                       _coder_key(text, coder)[0])   # without a key the saved codes are used
    (log_dir / "apply_run_log.txt").write_text(log_text, encoding="utf-8")
    if not ran:
        job.step("run", "failed")
        raise RuntimeError("The analysis code stopped with an error.\n\nEnd of the run log:\n" + _tail(log_text, 25))
    job.step("run", "done")
    job.step("results", "running")
    state.update(applied_at=_now(), code_edited=_sha(text) != state.get("generated_sha"), show_assumptions=bool(show_assumptions))
    _save_state(log_dir / "generation.json", state)
    out = _collect_results(run_dir, rep, state)
    names = state.get("names") or analysis_info.file_names("Analysis")
    out["code_zip"] = str(_zip_code(run_dir, run_dir / names["zip"].replace("_Replication_", "_Code_")))   # the code as run
    job.step("results", "done", f"{len(out['items'])} analyses, {len(out['tables'])} tables, {len(out['figures'])} figures")
    return {"run_dir": str(run_dir), "results_dir": str(rep / "output"), **out}


def _collect_results(run_dir, rep, state):
    """Read what the code wrote, decide each hypothesis, run LASDA's fixed checks and write the results index."""
    plan = normalize_plan(json.loads((rep / "analysis_plan.json").read_text(encoding="utf-8")))
    for k in ("hypotheses",) + ITEM_KEYS:
        plan[k] = [x for x in plan.get(k, []) if x.get("enabled", True)]
    failed = state.get("failed", {})
    results = codegen.read_results(rep)
    if results is None and plan["hypotheses"] and not {h["id"] for h in plan["hypotheses"]} <= set(failed):
        raise RuntimeError("No results found: output/hypothesis_results.csv is missing. The code must call record_result.")
    results = results or []
    tables = _read_tables(rep)
    figures = sorted((rep / "output" / "figures").glob("*.png"))
    alpha = state.get("alpha", 0.05)
    decisions = decide(plan, results, alpha, failed, holm="multiple_testing" in state.get("robustness", []),
                       prof=_load_state(rep / "data_profile.json"))
    prep_state = _load_state(Path(run_dir) / PREP_DIR / "lasda_log" / "prepare.json") or state.get("prep") or {}
    show = state.get("show_assumptions", True)   # the hidden study switch: off shows only the analysis and its result
    concerns = _sanity_flags(decisions, prep_state.get("prepared_rows")) + _check_flags(
        tables, decisions if show else [], plan.get("predictive", []) + plan.get("prescriptive", []) + plan.get("text", []))
    by_name = {t["name"]: t for t in tables}
    model_of = {h["id"]: h.get("model", "") for h in plan["hypotheses"]}
    tnames, fnames = [t["name"] for t in tables], [f.stem for f in figures]

    def own(i):
        p = i.lower() + "_"
        return [n for n in tnames if n.startswith(p)], [f for f in fnames if f.startswith(p)]

    items = []
    for d in decisions:
        t, f = own(d["id"])
        items.append({"id": d["id"], "kind": "Hypothesis", "question": d["statement"], "test": d["test"],
                      "estimate": d["estimate"], "ci_lower": d["ci_lower"], "ci_upper": d["ci_upper"],
                      "p_value": d["p_value"], "n": d["n"], "decision": d["decision"],
                      "rows_total": d.get("rows_total"), "rows_note": d.get("rows_note", ""),
                      "robustness": f"{d['robust_holds']} of {d['robust_total']} hold" if d["robust_total"] else "",
                      "assumptions": assumptions.section(model_of.get(d["id"], ""), by_name.get(f"{d['id'].lower()}_checks"))
                      if show and not d["decision"].startswith("Not analysed") else [],
                      "tables": [n for n in t if show or not n.endswith("_checks")], "figures": f,
                      "concerns": [c["issue"] for c in concerns if c.get("hypothesis") == d["id"]]})
    for k in ITEM_KEYS:
        for x in plan.get(k, []):
            t, f = own(x["id"])
            status = "Not run (failed)" if x["id"] in failed else ("Done" if t or f else "No output")
            items.append({"id": x["id"], "kind": ITEM_LABEL[k] if k != "predictive" or x.get("kind") != "forecast" else "Forecast",
                          "question": x.get("question", ""), "test": "", "estimate": None, "ci_lower": None,
                          "ci_upper": None, "p_value": None, "n": None, "decision": status, "robustness": "",
                          "tables": t, "figures": f,
                          "concerns": [c["issue"] for c in concerns if c.get("hypothesis") == x["id"]]})
    index = {"lasda_version": LASDA_VERSION, "created": _now(), "language": state.get("language"),
             "significance_level": alpha, "prepared_rows": prep_state.get("prepared_rows"),
             "items": items, "tables": [f"tables/{n}.csv" for n in tnames], "figures": [f"figures/{n}.png" for n in fnames],
             "concerns": concerns, "hypothesis_results": "hypothesis_results.csv" if results else None,
             **({} if show else {"assumption_info": "hidden"})}
    out_dir = rep / "output"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(index, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    import csv
    with open(out_dir / "results_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "question", "test", "estimate", "ci_lower", "ci_upper", "p_value", "n", "decision",
                    "robustness", "tables", "figures"])
        for x in items:
            w.writerow([x["id"], x["kind"], x["question"], x["test"], x["estimate"], x["ci_lower"], x["ci_upper"],
                        x["p_value"], x["n"], x["decision"], x["robustness"], "; ".join(x["tables"]), "; ".join(x["figures"])])
    xlsx = _results_xlsx(out_dir)
    return {"items": items, "decisions": decisions, "concerns": concerns, "tables": tnames, "figures": fnames,
            "results_json": str(out_dir / "results.json"), "results_xlsx": str(xlsx) if xlsx else ""}


def _results_xlsx(out_dir):
    """All result tables in one workbook (summary first), written with LASDA's Python (pandas + openpyxl)."""
    py = analysis_python()
    if not py:
        return None
    code = (
        "import sys, pandas as pd\nfrom pathlib import Path\n"
        "out = Path(sys.argv[1])\nused = set()\n"
        "with pd.ExcelWriter(out / 'results.xlsx') as w:\n"
        "    for f in [out / 'results_summary.csv'] + sorted((out / 'tables').glob('*.csv')):\n"
        "        name = ('summary' if f.stem == 'results_summary' else f.stem)[:31]\n"
        "        i = 2\n"
        "        while name.lower() in used:\n"
        "            name = f'{name[:28]}_{i}'; i += 1\n"
        "        used.add(name.lower())\n"
        "        try:\n"
        "            pd.read_csv(f).to_excel(w, sheet_name=name, index=False)\n"
        "        except pd.errors.EmptyDataError:\n"
        "            pd.DataFrame().to_excel(w, sheet_name=name, index=False)\n"
        "    figs = sorted((out / 'figures').glob('*.png'))\n"
        "    if figs:   # every figure as a picture, with its name above it\n"
        "        from openpyxl.drawing.image import Image\n"
        "        from openpyxl.styles import Font\n"
        "        pd.DataFrame().to_excel(w, sheet_name='figures', index=False)\n"
        "        ws = w.sheets['figures']\n"
        "        row = 1\n"
        "        for f in figs:\n"
        "            ws.cell(row=row, column=1, value=f.stem.replace('_', ' ')).font = Font(bold=True)\n"
        "            img = Image(str(f))\n"
        "            scale = min(1.0, 640 / img.width)\n"
        "            img.width, img.height = int(img.width * scale), int(img.height * scale)\n"
        "            ws.add_image(img, f'A{row + 1}')\n"
        "            row += int(img.height / 20) + 4\n")
    try:
        r = subprocess.run([py, "-I", "-c", code, str(out_dir)], capture_output=True, text=True, timeout=300)
        return out_dir / "results.xlsx" if r.returncode == 0 and (out_dir / "results.xlsx").exists() else None
    except Exception:
        return None


def report_from_folder(job, writer: LLMConfig, folder, run_code=False, timeout=1800, instructions=None, template=None,
                       reply_language="", show_assumptions=None):
    """Step 6: the interpretation model reads the results Step 5 produced (or results the researcher produced by
    running the code themselves), flags concerns, interprets them, and LASDA builds the Word report and the
    replication package. run_code=True first runs the analysis script from a clean start."""
    rep = _find_rep(folder)
    out_dir = rep.parent if rep.name in (ANALYSIS_DIR, "replication") else rep
    log_dir = rep / "lasda_log"
    log_dir.mkdir(exist_ok=True)
    state = _load_state(log_dir / "generation.json")
    plan = normalize_plan(json.loads((rep / "analysis_plan.json").read_text(encoding="utf-8")))
    for k in ("hypotheses",) + ITEM_KEYS:
        plan[k] = [x for x in plan.get(k, []) if x.get("enabled", True)]
    brief_saved = _load_state(rep / "researcher_brief.json")
    prof = _load_state(rep / "data_profile.json") or {"folder": "", "datasets": []}
    analysis_prompt = (rep / "analysis_prompt.txt").read_text(encoding="utf-8") if (rep / "analysis_prompt.txt").exists() else ""
    language = state.get("language") or {"Python": "python", "R": "r", "Stata": "stata"}.get(brief_saved.get("analysis_language"), "python")
    state.setdefault("language", language)
    alpha = state.get("alpha", brief_saved.get("significance_level", 0.05))
    seed = state.get("seed", brief_saved.get("seed", 42))
    robustness = state.get("robustness", [])
    failed = state.get("failed", {})
    names = state.get("names") or analysis_info.file_names("Analysis")
    brief = state.get("brief") or {"hypotheses": brief_saved.get("hypotheses_as_entered", ""),
                                   "instructions": brief_saved.get("general_instructions_as_entered", ""),
                                   "analysis_instructions": brief_saved.get("analysis_instructions_as_entered", ""),
                                   "approved_at": brief_saved.get("plan_approved_at"),
                                   "include_samples": brief_saved.get("example_rows_shared_with_model")}
    if instructions is not None:   # report instructions given in Step 6, for the interpretation model
        brief = {**brief, "instructions": instructions}
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    script = next((rep / f"analysis.{e}" for e in ("py", "R", "do") if (rep / f"analysis.{e}").exists()), None)
    if script is None:
        raise RuntimeError("No analysis script (analysis.py, analysis.R or analysis.do) was found in this folder.")
    prep_state = _load_state(out_dir / PREP_DIR / "lasda_log" / "prepare.json") or state.get("prep") or {}

    job.define_steps([("run", "Running the analysis code from a clean start" if run_code else "Reading the results"),
                      ("review", f"Reviewing the results ({writer.describe()}; it flags, never changes code)"),
                      ("text", f"Interpreting the results ({writer.describe()})"),
                      ("report", "Writing the Word report and the replication package")])
    tool = None
    job.step("run", "running")
    if run_code:
        tool = _tool(language, state.get("stata_path"))
        if writer.provider == "ollama" and not bigdata.script_need(script.read_text(encoding="utf-8", errors="replace")):
            warm(writer)   # load the writing model while the script runs (not with large data: the run needs that memory)
        shutil.rmtree(rep / "output", ignore_errors=True)
        ran, log_text = codegen.run_script(job, language, script, tool, timeout)
        (log_dir / "final_run_log.txt").write_text(log_text, encoding="utf-8")
        if not ran:
            job.step("run", "failed")
            raise RuntimeError("The script failed on its clean run. See " + str(log_dir / "final_run_log.txt"))
    elif writer.provider == "ollama":
        warm(writer)
    if not (rep / "output").exists():
        job.step("run", "failed")
        raise RuntimeError("No results in this folder yet (the output folder is missing). Apply the analysis code in "
                           "Step 5, or run the code yourself first.")
    if show_assumptions is not None:
        state["show_assumptions"] = bool(show_assumptions)
    show = state.get("show_assumptions", True)
    collected = _collect_results(out_dir, rep, state)
    decisions, concerns = collected["decisions"], list(collected["concerns"])
    results = codegen.read_results(rep) or []
    tables = _read_tables(rep)
    shown = [t for t in tables if texts.table_for_model(t["name"], plan, writer)   # texts and quotes only where they may go
             and (show or not _hyp_checks(t["name"], plan))]
    job.step("run", "done", f"{len(collected['items'])} analyses")

    # Results review: fixed checks by LASDA (above), then the interpretation model; both only flag, nothing is changed
    job.step("review", "running")
    summaries = "\n".join(f"- {x['title']}: {x.get('summary', '')}" for x in state.get("sections", []) if x.get("summary"))
    try:
        review, reply = chat_json(writer, prompts.REVIEW_SYSTEM,
                                  prompts.results_review_prompt(_results_text(plan, decisions), summaries,
                                                                "\n".join(prep_state.get("data_flags") or [])),
                                  seed=seed, job=job, schema=prompts.REVIEW_SCHEMA)
        convo.add("results_review", prompts.REVIEW_SYSTEM, "review", reply)
        for c in review.get("concerns") or []:
            if isinstance(c, dict) and str(c.get("issue", "")).strip():
                concerns.append({"hypothesis": str(c.get("hypothesis", "general")), "issue": str(c["issue"]), "by": "reviewing model"})
        job.step("review", "done", f"{len(concerns)} concern(s) flagged" if concerns else "no concerns")
    except StopRequested:
        raise
    except Exception as e:
        job.step("review", "failed", str(e)[:120])

    job.step("text", "running")
    results_text = _results_text(plan, decisions)
    tables_text = "\n\n".join(f"Table {t['name']}:\n" + _table_text(t["rows"][:16]) for t in shown[:12])
    data_summary = profile_for_prompt(prof, include_samples=False, max_cols=60)
    rule = languages.instruction(reply_language)
    text_system = prompts.NARRATIVE_SYSTEM + (f"\n{rule} Keep the JSON keys in English." if rule else "")
    if template and template.get("sections"):   # the researcher's template: its structure, section by section
        (rep / "report_template.json").write_text(json.dumps(template, indent=1, ensure_ascii=False), encoding="utf-8")
        written = _write_template_sections(job, writer, convo, template, results_text, tables_text, shown, rep, plan,
                                           data_summary, brief.get("instructions", ""), seed, system=text_system)
    else:
        narrative = _write_narrative(job, writer, convo, plan, decisions, results_text, tables_text, data_summary,
                                     brief.get("instructions", ""), alpha, seed, shown, system=text_system)

    job.step("report", "running")
    allowed = _allowed_numbers(results, tables, prof, alpha, seed) | {d["holm_p"] for d in decisions if d["holm_p"] is not None} | {
        float(x.replace(",", "")) for d in decisions for x in re.findall(r"\d[\d,]*", d.get("rows_note") or "")}
    sections = state.get("sections", [])
    models = state.get("models", brief_saved.get("model", ""))
    lang_label = codegen.LANG_LABEL[language] + (" (SPSS chosen: LASDA's Python library; SPSS syntax in analysis.sps)"
                                                 if state.get("spss") else "")
    if prep_state.get("language") and prep_state.get("language") != language and not prep_state.get("skipped"):
        lang_label += f"; data preprocessed in {codegen.LANG_LABEL[prep_state['language']]}"
    meta = {"model": models + (f"; report text by {writer.describe()}" if writer.describe() not in models else ""),
            "language": lang_label, "versions": codegen.runtime_versions(language, tool) if tool else "",
            "alpha": alpha, "seed": seed, "attempts": state.get("attempts", 0) + prep_state.get("attempts", 0),
            "lasda_version": LASDA_VERSION,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "folder": prof.get("folder", ""), "script": script.name,
            "prep_script": next((p.name for p in sorted((out_dir / PREP_DIR).glob("prepare_data.*"))), ""),
            "local": state.get("local", writer.is_local), "brief": brief, "include_samples": brief.get("include_samples"),
            "analysis_name": (state.get("info_config") or {}).get("analysis_name", ""), "analysis_prompt": analysis_prompt,
            "sections": sections, "robustness": robustness, "ran_by_user": not state.get("applied_at"), "prep": prep_state,
            "text": plan.get("text", []), "descriptive": plan.get("descriptive", []), "explore": plan.get("explore", []),
            "predictive": plan.get("predictive", []), "prescriptive": plan.get("prescriptive", []), "concerns": concerns, "code_edited": state.get("code_edited"),
            "raw_profile": _load_state(rep / "data_profile_raw.json") or None, "charts": plan.get("charts", []),
            "assumptions": {x["id"]: x.get("assumptions") or [] for x in collected["items"] if x["kind"] == "Hypothesis"}
            if show else None}
    report_path = out_dir / names["report"]
    figures = sorted((rep / "output" / "figures").glob("*.png"))
    if template and template.get("sections"):
        from .report import build_template_report
        unverified = build_template_report(report_path, template, written, plan, decisions, tables, figures, meta, allowed)
    else:
        unverified = build_report(report_path, plan, prof, decisions, tables, figures, narrative, meta, allowed)
    _write_readme(out_dir, language, meta, decisions)
    info_path = out_dir / names["info"]
    analysis_info.build(info_path, {**(state.get("info_config") or {}), "plan": plan, "approved_at": brief.get("approved_at"),
                                    "robustness": robustness, "template": analysis_prompt,
                                    "prep_language": prep_state.get("language", ""),
                                    "language": "spss" if state.get("spss") else language})
    zip_path = _zip_replication(out_dir, out_dir / names["zip"], info_path)
    job.step("report", "done")
    return {"run_dir": str(out_dir), "report": str(report_path), "replication_dir": str(rep), "info": str(info_path),
            "replication_zip": str(zip_path), "script": str(script), "attempts": meta["attempts"],
            "decisions": decisions, "unverified_numbers": unverified, "failed": failed, "concerns": concerns}


def _hyp_checks(name, plan):
    """A hypothesis's assumption-check table (hidden with the study switch off)."""
    return any(name.lower() == f"{h['id'].lower()}_checks" for h in plan.get("hypotheses", []))


def _check_flags(tables, decisions, items=()):
    """Each model check that failed (hypothesis tests and predictive items) becomes a flagged concern with its
    advice (no model involved)."""
    out = []
    for d in list(decisions) + [{"id": x["id"]} for x in items]:
        t = next((x for x in tables if x["name"] == f"{d['id'].lower()}_checks"), None)
        if not t:
            continue
        head = t["rows"][0]
        for r in t["rows"][1:]:
            row = dict(zip(head, r))
            if row.get("result") == "Check":
                out.append({"hypothesis": d["id"], "issue": f"{row.get('check')}: {row.get('advice')}", "by": "LASDA model check"})
    return out


def _write_narrative(job, writer, convo, plan, decisions, results_text, tables_text, data_summary, instructions, alpha, seed,
                     tables=(), system=prompts.NARRATIVE_SYSTEM):
    """The report text in short parts (overview, one per hypothesis in parallel, closing), each held to a JSON schema.
    A part that fails leaves only that paragraph out; the tables and numbers never depend on it."""
    parts = [("overview", None, prompts.OVERVIEW_SCHEMA)] + [("hypothesis", d["id"], prompts.HYPOTHESIS_TEXT_SCHEMA)
                                                            for d in decisions if not d["decision"].startswith("Not analysed")] \
        + [("item", x["id"], prompts.HYPOTHESIS_TEXT_SCHEMA) for x in plan_items(plan)
           if any(t["name"].startswith(x["id"].lower() + "_") for t in tables)] \
        + [("closing", None, prompts.CLOSING_SCHEMA)]
    item_tables = {x["id"]: "\n\n".join(f"Table {t['name']}:\n" + _table_text(t["rows"][:15]) for t in tables
                                          if t["name"].startswith(x["id"].lower() + "_"))
                   for x in plan_items(plan)}
    done_count = [0]

    def write(item):
        part, hid, sch = item
        user = (prompts.item_text_prompt(next(x for x in plan_items(plan) if x["id"] == hid),
                                         next(k for k in ITEM_KEYS for x in plan.get(k, []) if x["id"] == hid),
                                         item_tables.get(hid, ""), instructions)
                if part == "item" else
                prompts.narrative_part_prompt(part, plan, results_text, tables_text, data_summary, instructions, alpha, hid))
        try:
            out, reply = chat_json(writer, system, user, seed=seed, job=job, schema=sch)
            convo.add(f"text_{hid or part}", system, user, reply)
            return part, hid, out
        except StopRequested:
            raise
        except Exception as e:
            job.say(f"Report text, {hid or part}: {e}")
            return part, hid, {}
        finally:
            done_count[0] += 1
            job.step("text", detail=f"{done_count[0]} of {len(parts)} parts written")

    narrative = {"hypotheses": {}, "items": {}}
    with ThreadPoolExecutor(max_workers=2 if writer.is_local else 4) as pool:
        for part, hid, out in pool.map(write, parts):
            if part == "item":
                if out.get("interpretation"):
                    narrative["items"][hid] = str(out["interpretation"])
            elif part == "hypothesis":
                if out.get("interpretation"):
                    narrative["hypotheses"][hid] = str(out["interpretation"])
            else:
                narrative.update({k: str(v) for k, v in out.items() if v})
    missing = len(parts) - (len([k for k in ("executive_summary", "discussion") if narrative.get(k)])
                            + len(narrative["hypotheses"]) + len(narrative["items"]))
    job.step("text", "done" if narrative.get("executive_summary") or narrative["hypotheses"] else "failed",
             "" if missing <= 0 else "some paragraphs could not be written; the tables are complete")
    return narrative


def _write_template_sections(job, writer, convo, template, results_text, tables_text, tables, rep, plan, data_summary,
                             instructions, seed, system=prompts.NARRATIVE_SYSTEM):
    """One model call per template section (in parallel when the model is not local): the text and which figures and
    tables belong there. A section that fails is left with a note; the tables and figures still appear."""
    owners = {x["id"].lower(): x.get("question") or x.get("statement") or "" for x in plan["hypotheses"] + plan_items(plan)}
    figures = []
    for f in sorted((rep / "output" / "figures").glob("*.png")):
        figures.append((f.stem, owners.get(f.stem.split("_")[0], f.stem.replace("_", " "))))
    sch = prompts.schema(text="text", figures="texts", tables="texts")
    names_t, names_f = {t["name"] for t in tables}, {f for f, _ in figures}
    done_count = [0]

    def write(sec):
        user = prompts.template_section_prompt(sec, results_text, tables_text, figures, data_summary, instructions)
        try:
            out, reply = chat_json(writer, system, user, seed=seed, job=job, schema=sch)
            convo.add(f"template_{sec['heading'][:40]}", system, user, reply)
            return {"text": str(out.get("text") or ""), "figures": [x for x in out.get("figures") or [] if x in names_f],
                    "tables": [x for x in out.get("tables") or [] if x in names_t]}
        except StopRequested:
            raise
        except Exception as e:
            job.say(f"Template section {sec['heading']}: {e}")
            return {"text": "(This section could not be written; see the tables and figures of the analysis.)",
                    "figures": [], "tables": []}
        finally:
            done_count[0] += 1
            job.step("text", detail=f"{done_count[0]} of {len(template['sections'])} template sections written")

    with ThreadPoolExecutor(max_workers=2 if writer.is_local else 4) as pool:
        written = list(pool.map(write, template["sections"]))
    job.step("text", "done")
    return written


def _sanity_flags(decisions, prepared_rows):
    """Fixed checks of the reported numbers (no model involved)."""
    out = []
    for d in decisions:
        est, lo, hi, p, n = d["estimate"], d["ci_lower"], d["ci_upper"], d["p_value"], d["n"]
        if p is not None and est is not None and lo is not None and hi is not None and not (min(lo, hi) - 1e-9 <= est <= max(lo, hi) + 1e-9):
            out.append({"hypothesis": d["id"], "issue": f"The estimate {fmt(est)} lies outside its confidence interval "
                        f"[{fmt(lo)}, {fmt(hi)}].", "by": "LASDA check"})
        if p is not None and not 0 <= p <= 1:
            out.append({"hypothesis": d["id"], "issue": f"The p-value {p} is not between 0 and 1.", "by": "LASDA check"})
        if n is not None and prepared_rows and n > prepared_rows:
            out.append({"hypothesis": d["id"], "issue": f"The test used n = {fmt(n)}, more than the {prepared_rows} rows "
                        "of the prepared data (duplicated rows after a merge?).", "by": "LASDA check"})
        for r in d["all_rows"] + d["robustness"]:
            bad = [k for k in ("estimate", "statistic", "std_error", "effect_size", "p_value")
                   if isinstance(r.get(k), float) and not math.isfinite(r[k])]
            if bad:
                out.append({"hypothesis": d["id"], "issue": f"{r.get('test') or r.get('check') or 'A result'} has a non-finite "
                            f"{', '.join(bad)} (infinite or undefined): too few cases in a group, or a calculation error.",
                            "by": "LASDA check"})
        if d["std_error"] is not None and d["std_error"] <= 0:
            out.append({"hypothesis": d["id"], "issue": "The standard error is zero or negative.", "by": "LASDA check"})
    return out


def _zip_replication(run_dir, dest_stem, info_path=None):
    """Both code folders with their results (never the data), the README and the Analysis Info file."""
    import zipfile
    dest = _zip_code(run_dir, dest_stem, with_outputs=True)
    if info_path and Path(info_path).exists():
        with zipfile.ZipFile(dest, "a", zipfile.ZIP_DEFLATED) as z:
            z.write(info_path, Path(info_path).name)
    return dest


def _tail(text, n=60):
    return "\n".join(text.splitlines()[-n:]) if text else "(no output)"


def _banner(language, title):
    mark = prompts.SUMMARY_MARK[language]
    return f"\n{mark} ---- {title} ----{'.' if language == 'spss' else ''}\n"


def _clean_body(body, language):
    """Small models often repeat the header; keep only what follows its last marker."""
    marker = {"stata": "* ---- Analysis ----", "spss": "* ---- Data preparation ----."}.get(language, "# ---- Analysis ----")
    if marker in body:
        body = body.rsplit(marker, 1)[1]
    if language == "python":   # pandas 3: df['x'].replace(..., inplace=True) changes nothing; written so that it does
        body = repair.fix_map(repair.fix_inplace(body)[0])[0]   # .map({...}) blanks every value it leaves out: LASDA's recode keeps them
    if language == "spss":   # an SPSS comment runs on to the next period: end every comment line with one
        body = "\n".join(x + "." if x.lstrip().startswith("*") and not x.rstrip().endswith(".") else x
                         for x in body.splitlines())
    return body.strip("\n") + "\n"


def _prepared_problems(folder):
    """The cleaned dataset exists, has rows, and has clean column names."""
    files = data_files(folder)
    if len(files) > 1:
        bad = [f.name for f in files if not f.exists() or len(codegen.read_csv_rows(f, max_rows=2)) < 2]
        return [f"These tables were not saved or have no rows: {', '.join(bad)}."] if bad else []
    f = files[0]
    if not f.exists():
        return ["The cleaned dataset was not saved: call save_analysis_data(analysis_data) (Stata: export delimited "
                "using \"output/analysis_data.csv\", replace; SPSS: the dataset must be named analysis_data)."]
    rows = codegen.read_csv_rows(f, max_rows=2)
    if len(rows) < 2:
        return ["The cleaned dataset analysis_data has no rows: a filter or merge removed everything."]
    bad = [c for c in rows[0] if not re.fullmatch(r"[a-z][a-z0-9_]*", c)]
    if bad:
        return ["Rename these columns of analysis_data to snake_case (lowercase letters, digits, _): " + ", ".join(bad[:8])]
    return []


def _section_problems(rep, sec):
    if sec.get("kind") == "prepare":
        first = _prepared_problems(rep)
        if first:
            return first
        rows = codegen.read_csv_rows(rep / "output" / "analysis_data.csv", max_rows=2)
        plan_text = sec.get("prep_text", "").lower()
        dropped = [c for c in sec.get("raw_cols", []) if c not in rows[0] and not any(
            c in line and re.search(r"\b(drop|remove|exclude|delete)", line) for line in plan_text.splitlines())]
        if dropped:
            return ["These columns were dropped from analysis_data although the plan does not say to drop them: "
                    + ", ".join(dropped[:10]) + ". Keep every column unless the plan says to drop it."]
        return []
    if sec.get("kind") == "eda_extra":
        return []
    if sec.get("kind") == "eda":
        if not (rep / "output" / "tables" / "descriptives.csv").exists():
            return ['The table "descriptives" was not saved (save_table(describe_vars(analysis_data, [...]), "descriptives")).']
        return []
    if sec.get("robust_only"):
        return []   # a check that does not apply may be skipped; running cleanly is enough
    if sec.get("chart"):
        figs = list((rep / "output" / "figures").glob(f"{sec['chart']['id'].lower()}_*.png"))
        return [] if figs else [f'The chart was not saved: call save_figure with the name "{sec["chart"]["id"].lower()}_chart".']
    if sec.get("text") or sec.get("item"):
        key = (sec.get("text") or sec["item"])["id"].lower()
        return [] if list((rep / "output" / "tables").glob(f"{key}_*.csv")) else [f'No result was saved: call save_table with a name that starts with "{key}_".']
    if not sec.get("hyp"):
        if not (rep / "output" / "tables" / "descriptives.csv").exists():
            return ['The table "descriptives" was not saved (use save_table with the name "descriptives").']
        return []
    hid = sec["hyp"]["id"]
    rows = [r for r in (codegen.read_results(rep) or []) if str(r.get("hypothesis_id", "")).strip() == hid
            and not codegen.is_robustness(r)]
    if not rows:
        return [f'No result was recorded for {hid}. Call record_result("{hid}", ...) with numbers.']
    boot = rows[0].get("p_value") is None and rows[0].get("ci_lower") is not None and rows[0].get("ci_upper") is not None
    if (rows[0].get("p_value") is None and not boot) or rows[0].get("estimate") is None:   # a bootstrap result: its CI instead of p
        gone = [k for k in ("estimate", "p_value") if rows[0].get(k) is None]
        return [f"The first record_result for {hid} must be the main test, with estimate= and p_value= as plain numbers; "
                f"here {' and '.join(k + '=' for k in gone)} is missing or not a number. Add it"
                + (" (the coefficient or the difference; if the test has none, its effect size or its test statistic)"
                   if "estimate" in gone else "") + ". Record descriptive numbers after the main test, not before."]
    return []


def _until_it_runs(ctx, body, run, *, step, key, script, full, clean, check=lambda b: "", tidy=lambda b: b, before="",
                   task="", last_note=""):
    """Run the code and repair it until it works. Returns (code, ok, last problem, runs).

    One error at a time: the code model gets only the statement that failed, the real error and the real column names,
    and its answer replaces that statement; everything else stays as it is. Only if that does not help (or the log does
    not name the statement) is the whole part rewritten. The tries count per error: once the script gets further than
    before, the next error gets its own tries. A column name that is clearly meant is put right by LASDA itself."""
    job, lang, n_max = ctx["job"], ctx["language"], ctx["max_attempts"]
    datasets = ctx.get("datasets") or []
    names = {c for _, cols in datasets for c in cols}
    runs = tries = 0
    best = keep = last_error = None
    renamed = set()
    while True:
        job.check_stop()
        body = tidy(body)
        problem, log_text, block, ran = check(body), "", None, False
        if not problem:
            runs += 1
            job.step(step, detail=f"running the code (run {runs})")
            ran, log_text, wrong, offset = run(body, runs)
            if ran and not wrong:
                return body, True, "", runs
            if ran:
                problem = error = "The code ran, but: " + " ".join(wrong)
                hint, block = "", repair.statement_with(lang, body, "record_result") if "record_result" in problem else None
            else:
                error, missing = repair.error_line(log_text), repair.missing_name(log_text)
                right = repair.resolve_name(missing, names)
                if right and missing not in renamed:
                    renamed.add(missing)
                    body = re.sub(rf"\b{re.escape(missing)}\b", lambda m: right, body)
                    job.say(f'Column name put right: "{missing}" is "{right}" in the data')
                    continue
                block = repair.failing_block(lang, body, log_text, offset, script)
                hint = "" if "is not defined" in error else repair.name_hint(missing, datasets)
                where = f"\nIn this line: {body.splitlines()[block[0]].strip()[:200]}" if block else ""
                problem = (error or "The script stopped with an error.") + where + (f"\n{hint}" if hint else "")
                if repair.outside(lang, log_text, offset, script):
                    return body, False, problem + ("\nThis happened while loading the data, before this part: the data is missing or was "
                                                   "changed after this code was written. Click Generate the code again."), runs
        # further than ever before: this is a new error, with its own tries
        left = -1 if ran else len(body.splitlines()) - block[1] if block else None
        if left is not None and (best is None or left < best):
            tries, best, keep = 0 if best is not None else tries, left, (body, problem)
        elif best is None:
            keep = (body, problem)
        job.say(f"Run {runs}: {problem.splitlines()[0]}")
        again = problem == last_error
        last_error = problem
        while True:   # ask until the code changes: running the same code again would only give the same error
            if tries >= n_max:
                return keep[0], False, keep[1], runs
            tries += 1
            heat = min(0.2 * tries + (0.2 if again else 0), 0.9)
            what = "fixing the line that failed" if block else "fixing the code"
            shown = lambda n, what=what, t=tries: job.step(step, detail=f"{what} (try {t} of {n_max}, {n} tokens)")   # noqa: E731
            shown(0)
            if block and tries <= (n_max + 1) // 2:
                code = body.splitlines()
                user = prompts.statement_repair_prompt(
                    lang, datasets, "\n".join((before + "\n".join(code[:block[0]])).splitlines()[-25:]),
                    "\n".join(code[block[0]:block[1]]), error, hint, task if tries > 1 else "", again)
                reply = chat(ctx["cfg"], prompts.REPAIR_SYSTEM, user, seed=ctx["seed"] + runs + tries, job=job,
                             on_progress=shown, temperature=heat)
                new = repair.splice(body, block, codegen.extract_code(reply).replace("\r\n", "\n"))
            else:
                user = full(body, problem + (last_note if tries == n_max else ""), log_text)
                reply = chat(ctx["cfg"], prompts.REPAIR_SYSTEM, user, seed=ctx["seed"] + runs + tries, job=job,
                             on_progress=shown, temperature=heat)
                new = clean(reply)
            ctx["convo"].add(f"{key}_repair_{runs}_{tries}", prompts.REPAIR_SYSTEM, user, reply)
            job.check_stop()
            if new.strip() and tidy(new).strip() != body.strip():
                body = new
                break
            again = True
            job.say("The model gave the same code again; asking for another way")


def _own_copy(body, datasets, key):
    """A chart or text section that filters or changes the data works on its own copy, so later parts still see all of it."""
    for d in datasets:
        if re.search(rf"^\s*{re.escape(d)}(\s*\[[^\n]*\]|\.loc\[[^\n]*\])?\s*=[^=]|\b{re.escape(d)}\.[^\n]*inplace\s*=\s*True", body, re.M):
            own = f"{key.lower()}_data"
            lines = body.splitlines()
            at = next((i for i, x in enumerate(lines) if x.strip() and not x.lstrip().startswith("#")), 0)
            new = [re.sub(rf"\b{re.escape(d)}\b", own, x) for x in lines[at:]]
            body = "\n".join(lines[:at] + [f"{own} = {d}.copy()   # this part changes the data: its own copy"] + new) + "\n"
    return body


def _section(ctx, sec, prior):
    """Write one section, run header + prior code + it in the section's own folder, and repair it until it works.
    Returns (code with banner, ok, last problem, runs); a section that does not work comes back without its banner."""
    job, lang, head, plan, alpha = ctx["job"], ctx["language"], ctx["head"], ctx["plan"], ctx["alpha"]
    key, ext = sec["key"], codegen.EXT[lang]
    step = sec.get("step", key)   # the robustness sub-section reports under its hypothesis
    work = ctx["log_dir"] / "work" / key          # own folder: sections can run side by side
    work.mkdir(parents=True, exist_ok=True)
    codegen.install_library(work, lang)
    script = work / f"analysis.{ext}"
    banner = _banner(lang, sec["title"])
    job.step(step, "running", "writing the robustness checks" if sec.get("robust_only") else "writing the code")
    robust = ctx.get("robustness", ()) if sec.get("robust_only") else ()   # main tests first, robustness separately
    system, edited = prompts.CODE_SYSTEM, (ctx.get("overrides") or {}).get(key)
    if sec.get("start_body") and sec.get("run_first"):   # "Fix this error": the code is there, its error is found by running it
        body = sec["start_body"]
    else:
        if sec.get("start_body"):   # "Fix this part" with the researcher's own words about what is wrong
            user = prompts.section_repair_prompt(lang, head, prior, plan, sec, sec["start_body"], sec["start_problem"], "", alpha, robust)
        elif edited and str(edited.get("prompt") or "").strip():   # the researcher edited the full prompt (4.5 / 5.5): sent as it is
            system, user = str(edited.get("system") or "").strip() or prompts.CODE_SYSTEM, str(edited["prompt"])
            job.say(f"{sec['title']}: using your edited prompt")
        else:
            user = prompts.section_prompt(lang, head, prior, plan, sec, alpha, ctx.get("analysis_prompt", ""), robust)
        reply = chat(ctx["cfg"], system, user, seed=ctx["seed"], job=job,
                     on_progress=lambda n: job.step(step, detail=f"writing the code ({n} tokens)"))
        ctx["convo"].add(f"{key}_code", system, user, reply)
        body = _clean_body(codegen.extract_code(reply), lang)

    def tidy(b):
        if lang == "python":
            b, fixed = codegen.autofix_python(b)
            if fixed:
                job.say(f"{sec['title']}: fixed stray indentation in the model's code")
        if lang == "python" and (sec.get("text") or sec.get("chart") or sec.get("item")):
            b = _own_copy(b, [d for d, _ in ctx.get("datasets") or []], key)
        return _with_dataset_guard(b, lang) if sec.get("kind") == "prepare" else b

    def check(b):   # LASDA's own rules, before anything runs
        bad = codegen.forbidden_calls(lang, b)
        if sec.get("kind") in ("prepare", "eda", "eda_extra") and re.search(r"\b(record_result|record_robustness|lasda_result)\b", b):
            return ("Do not record results (record_result, record_robustness) in the data preparation or the exploratory "
                    "analysis: those are only for hypothesis tests. Save tables with save_table and figures instead.")
        if sec.get("keep") and sec["keep"] not in b:
            return ("Keep LASDA's tested library line exactly as it was:\n" + sec["keep"] +
                    "\nThen add or change only what was asked, after it.")
        if bad:
            return ("The code uses calls a LASDA analysis may not use: " + ", ".join(bad) +
                    ". Remove them; the analysis only reads the loaded data and writes outputs.")
        if codegen.swallowed_errors(lang, b) and not sec.get("robust_only"):
            # (allowed in robustness checks: a check that errors records nothing, so it cannot fake a result)
            return ("The code catches errors (try/except or tryCatch), which hides failures. Remove the error "
                    "handling and write code that works directly.")
        return packages.ensure(job, lang, b, ctx.get("words", "") or ctx.get("analysis_prompt", ""), lambda t: job.step(step, detail=t))

    def run(b, n):
        script.write_text(head + prior + banner + b, encoding="utf-8")
        shutil.copy2(script, ctx["log_dir"] / f"{key}_attempt_{n}.{ext}")
        shutil.rmtree(work / "output", ignore_errors=True)
        # large data: checking newly written code on the first rows takes seconds; Apply then runs it on every row
        quick = {"LASDA_TRY_ROWS": str(TRY_ROWS)} if sec.get("large") else None
        ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], ctx["timeout"], quick)
        (ctx["log_dir"] / f"{key}_attempt_{n}_log.txt").write_text(log_text, encoding="utf-8")
        return ran, log_text, _section_problems(work, sec) if ran else [], len((head + prior + banner).splitlines())

    body, ok, problem, runs = _until_it_runs(
        ctx, body, run, step=step, key=key, script=script.name, check=check, tidy=tidy, before=prior,
        full=lambda b, why, log: prompts.section_repair_prompt(lang, head, prior, plan, sec, b, why, _tail(log, 40), alpha, robust),
        clean=lambda reply: _clean_body(codegen.extract_code(reply), lang), task=prompts.section_task(sec, alpha, robust),
        last_note=("\nTHIS IS THE LAST TRY: rewrite the section WITHOUT any figures or plots. Only prepare the data, run "
                   "the test, call record_result and save the model table.") if sec.get("hyp") else
                   "\nTHIS IS THE LAST TRY: leave out figures and extras; only do the analysis and save its tables." if sec.get("text") else "")
    if not ok:
        job.step(step, "failed", "stopped by an error")
        return body, False, problem, runs
    job.step(step, "done", f"{runs} run{'s' if runs > 1 else ''}")
    return banner + _with_summary(body, sec, lang), True, "", runs


GUARDS = {
    "python": 'assert "analysis_data" in globals(), "The prepared dataset must be a data frame named analysis_data"',
    "r": 'if (!exists("analysis_data")) stop("The prepared dataset must be a data frame named analysis_data")',
    "spss": codegen.SPSS_SAVE.strip("\n"),
}


def _on_table(code, x):
    """The library call on the table this analysis uses (several files); analysis_data otherwise."""
    return code.replace(", analysis_data,", f", {x['data']},", 1) if x.get("data") else code


def library_call(h, language, robustness):
    """The LASDA library call for one hypothesis (built from the approved plan; no model involved)."""
    return _on_table(_library_call(h, language, robustness), h)


def _process_arg(h):
    """The mediation and moderation structure for the library: mediators, their links, the second moderator, the paths
    each moderator changes (the first moderator is the moderator argument)."""
    sp = process_models.spec(h)
    out = {"mediators": sp["mediators"]}
    if sp["links"]:
        out["links"] = [list(lk) for lk in sp["links"]]
    if sp["W"]:
        out["W_paths"] = " ".join(sp["W_paths"])
    if sp["Z"]:
        out.update(Z=sp["Z"], Z_paths=" ".join(sp["Z_paths"]))
    if sp["paths"]["WZ"]:
        out["three_way"] = True
    return out


def _library_call(h, language, robustness):
    checks = [k for k in robustness if k != "multiple_testing"]
    opts = selection.options(h)
    proc = _process_arg(h) if h.get("model") == "process" else None
    if proc:
        h = {**h, "mediator": ""}
    if language == "python":
        val = lambda v: repr(v) if v else "None"   # noqa: E731
        extra = "".join(f", {k}={opts[k]!r}" for k in ("squared", "reference", "versus_rest", "only") if opts[k])
        extra += f", process={proc!r}" if proc else ""
        return (f'lasda_test("{h["id"]}", "{h["model"]}", analysis_data, outcome={h["dependent_variable"]!r}, '
                f'predictors={h["independent_variables"]!r}, controls={h["controls"]!r}, moderator={val(h.get("moderator"))}, '
                f'mediator={val(h.get("mediator"))}, cluster={val(h.get("cluster_variable"))}, '
                f'second={val(h.get("paired_with"))}, robustness={checks!r}{extra})\n')
    q = lambda x: json.dumps(str(x), ensure_ascii=False)                # noqa: E731
    vec = lambda xs: "c(" + ", ".join(q(x) for x in xs) + ")"           # noqa: E731
    val = lambda v: q(v) if v else "NULL"                              # noqa: E731
    named = lambda d: "list(" + ", ".join(f"{k} = {q(g)}" for k, g in d.items()) + ")"   # noqa: E731
    extra = (f", squared = {vec(opts['squared'])}" if opts["squared"] else "") + "".join(
        f", {k} = {named(opts[k])}" for k in ("reference", "versus_rest") if opts[k]) + (
        ", only = list(" + ", ".join(f"{k} = {vec(g)}" for k, g in opts["only"].items()) + ")" if opts["only"] else "")
    if proc:
        parts = [f"mediators = {vec(proc['mediators'])}"]
        if proc.get("links"):
            parts.append("links = list(" + ", ".join(vec(lk) for lk in proc["links"]) + ")")
        parts += [f"{k} = {q(proc[k])}" for k in ("W_paths", "Z", "Z_paths") if proc.get(k)]
        parts += ["three_way = TRUE"] if proc.get("three_way") else []
        extra += ", process = list(" + ", ".join(parts) + ")"
    return (f'lasda_test("{h["id"]}", "{h["model"]}", analysis_data, outcome = "{h["dependent_variable"]}", '
            f'predictors = {vec(h["independent_variables"])}, controls = {vec(h["controls"])}, '
            f'moderator = {val(h.get("moderator"))}, mediator = {val(h.get("mediator"))}, '
            f'cluster = {val(h.get("cluster_variable"))}, second = {val(h.get("paired_with"))}, robustness = {vec(checks)}{extra})\n')


def _item_body(kind, x, language):
    """The library call for a descriptive, explore or predictive item, with its one-line summary."""
    if kind == "text":
        how = {"lda": "found with an LDA topic model", "llm": f"coded by {x['model']}, " + (f"a cloud model ({x['provider']}): the texts are sent to it" if texts.cloud(x) else "a language model on this computer"), "classifier": "coded by a RoBERTa model on this computer"}.get(
            x["method"], "found in word patterns (topic model)")
        return f"# Summary: Themes in {x['variables'][0]}, {how} (LASDA library; {' '.join(x['question'].split())}).\n{texts.call(x)}\n"
    mark = prompts.SUMMARY_MARK[language]
    if language == "python":
        val = lambda v: repr(v) if v else "None"   # noqa: E731
        call = {"descriptive": f'lasda_describe("{x["id"]}", analysis_data, {x["variables"]!r}, group_by={val(x.get("group_by"))}, '
                               f'time_var={val(x.get("time_var"))})',
                "explore": f'lasda_explore("{x["id"]}", "{x.get("kind")}", analysis_data, {x["variables"]!r}, outcome={val(x.get("outcome"))})',
                "predictive": f'lasda_forecast("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {val(x.get("time_var"))}, '
                              f'horizon={x.get("horizon") or None}, agg={x.get("agg", "sum")!r})' if x.get("kind") == "forecast" else
                              f'lasda_predict("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {x["variables"]!r}, '
                              f'time_var={val(x.get("time_var"))})'}.get(kind, "")
    else:
        vec = "c(" + ", ".join(f'"{v}"' for v in x["variables"]) + ")"
        val = lambda v: f'"{v}"' if v else "NULL"   # noqa: E731
        call = {"descriptive": f'lasda_describe("{x["id"]}", analysis_data, {vec}, group_by = {val(x.get("group_by"))}, '
                               f'time_var = {val(x.get("time_var"))})',
                "explore": f'lasda_explore("{x["id"]}", "{x.get("kind")}", analysis_data, {vec}, outcome = {val(x.get("outcome"))})',
                "predictive": f'lasda_forecast("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {val(x.get("time_var"))}, '
                              f'horizon = {x.get("horizon") or "NULL"}, agg = "{x.get("agg", "sum")}")' if x.get("kind") == "forecast" else
                              f'lasda_predict("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {vec}, '
                              f'time_var = {val(x.get("time_var"))})'}.get(kind, "")
    if kind == "prescriptive":
        sc = {s_["name"]: s_["changes"] for s_ in x.get("scenarios", [])}
        if language == "python":
            call = (f'lasda_prescribe("{x["id"]}", analysis_data, {x.get("outcome")!r}, {x["variables"]!r}, '
                    f'controls={x.get("controls", [])!r}, scenarios={sc!r}, costs={x.get("costs") or None!r}, '
                    f'bounds={x.get("bounds") or None!r}, budget={x.get("budget")!r}, goal={x.get("goal", "max")!r}, '
                    f'assumption_accepted={bool(x.get("assumption_accepted"))})')
        else:
            q = lambda v: json.dumps(str(v))   # noqa: E731
            rlist = lambda d, f: "list(" + ", ".join(f"{q(k)} = {f(v)}" for k, v in d.items()) + ")" if d else "NULL"   # noqa: E731
            call = (f'lasda_prescribe("{x["id"]}", analysis_data, {q(x.get("outcome"))}, c({", ".join(q(v) for v in x["variables"])}), '
                    f'controls = c({", ".join(q(v) for v in x.get("controls", []))}), '
                    f'scenarios = {rlist(sc, lambda ch: rlist(ch, q))}, costs = {rlist(x.get("costs") or {}, repr)}, '
                    f'bounds = {rlist(x.get("bounds") or {}, lambda b: f"c({b[0]!r}, {b[1]!r})")}, '
                    f'budget = {x.get("budget") if x.get("budget") is not None else "NULL"}, goal = "{x.get("goal", "max")}", '
                    f'assumption_accepted = {"TRUE" if x.get("assumption_accepted") else "FALSE"})')
    if kind == "descriptive":
        what = ("Describes " + ", ".join(x["variables"][:6]) + (f" by {x['group_by']}" if x.get("group_by") else "")
                + (f" over {x['time_var']}" if x.get("time_var") else ""))
    elif kind == "predictive" and x.get("kind") == "forecast":
        what = (f"Forecasts {x.get('outcome')} ({x.get('agg', 'sum')} per period of {x.get('time_var')}) for the coming periods, "
                "tested on held-out recent periods against a seasonal naive baseline")
    elif kind == "prescriptive":
        what = (f"What-if scenarios for {', '.join(x['variables'])} on {x.get('outcome')}"
                + (" and the best use of a budget" if x.get("budget") is not None else "")
                + (", adjusted for " + ", ".join(x["controls"]) if x.get("controls") else ", with no controls")
                + ("" if x.get("assumption_accepted") else " (causal assumption not accepted: associations only)"))
    elif kind == "predictive":
        what = (f"Predicts {x.get('outcome')} for unseen cases (held-out test set"
                + (f" of the latest cases by {x['time_var']}" if x.get("time_var") else "")
                + "), compared with a baseline, with leakage checks")
    else:
        what = {"associations": "Finds the strongest associations, checked in two halves of the data",
                "segments": "Finds segments (clusters) of similar cases", "anomalies": "Finds unusual cases",
                "drivers": f"Ranks what drives {x.get('outcome')} (Shapley share of explained variance)"}[x["kind"]]
    return f"{mark} Summary: {what} (LASDA library; {x['question']}).\n{_on_table(call, x)}\n"


def _coder_key(code, cfg):
    """The API key a script needs to have texts coded by a cloud model: only in the environment of that run, never in a file.
    Returns (environment, problem)."""
    want = set(re.findall(r"^lasda_text\(.*options=\{'provider': '(\w+)'", code, re.M))
    if not want:
        return None, ""
    if cfg is None or cfg.provider not in want:
        return None, f"The texts are to be coded by a cloud model ({', '.join(sorted(want))}). Choose it in Step 1 with your API key, or click Refine my instruction again."
    return {"LASDA_API_KEY": cfg.api_key}, ""


def _fixed_section(ctx, sec, prior, body):
    """Run LASDA-written code (no model involved) in its own folder. Returns (code with banner, ok, problem)."""
    job, lang, key = ctx["job"], ctx["language"], sec["key"]
    job.step(key, "running", "LASDA library")
    banner = _banner(lang, sec["title"])
    work = ctx["log_dir"] / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    codegen.install_library(work, lang)
    script = work / f"analysis.{codegen.EXT[lang]}"
    script.write_text(ctx["head"] + prior + banner + body, encoding="utf-8")
    shutil.rmtree(work / "output", ignore_errors=True)
    is_text, kept = "\nlasda_text(" in body, ctx["log_dir"].parent / "text_coding"
    if is_text:
        env, problem = _coder_key(body, ctx.get("coder"))
        problem = problem or packages.ensure(job, lang, body, say=lambda t: job.step(key, detail=t))
        if problem:
            return body, False, problem
        job.step(key, detail="reading and coding the texts (see the live log)")
        if kept.exists():   # codes of an earlier run: the same request gives the same codes, a stopped one goes on
            shutil.copytree(kept, work / "text_coding", dirs_exist_ok=True)
    ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], TEXT_TIMEOUT if is_text else ctx["timeout"], env if is_text else None)
    if is_text and (work / "text_coding").exists():
        shutil.copytree(work / "text_coding", kept, dirs_exist_ok=True)
    (ctx["log_dir"] / f"{key}_library_log.txt").write_text(log_text, encoding="utf-8")
    if ran and not (sec.get("hyp") and _section_problems(work, sec)):
        job.step(key, "done", "LASDA library")
        return banner + body, True, ""
    return body, False, _tail(log_text, 15)


def _library_section(ctx, sec, prior, robustness):
    """Run a hypothesis with the tested LASDA library. Returns (code with banner, ok, problem)."""
    job, lang, h, key = ctx["job"], ctx["language"], sec["hyp"], sec["key"]
    job.step(key, "running", f"{h.get('model_label', h['model'])} from the LASDA test library")
    mark = prompts.SUMMARY_MARK[lang]
    roles = [f"outcome {h['dependent_variable']}"]
    if h["independent_variables"]:
        roles.append("predictors " + ", ".join(h["independent_variables"]))
    if h["controls"]:
        roles.append("controls " + ", ".join(h["controls"]))
    for k, label in (("moderator", "moderator"), ("mediator", "mediator"), ("cluster_variable", "grouped by"), ("paired_with", "paired with")):
        if h.get(k):
            roles.append(f"{label} {h[k]}")
    roles += prompts.option_words(h)
    if h.get("model") == "process":
        roles = [f"outcome {h['dependent_variable']}", process_models.describe(h)] + (
            ["controls " + ", ".join(h["controls"])] if h["controls"] else [])
    body = (f"{mark} Summary: Tests {h['id']} with {h.get('model_label', h['model'])} from the LASDA test library: "
            f"{'; '.join(roles)}" + (", with the chosen robustness checks." if [r for r in robustness if r != 'multiple_testing'] else ".")
            + "\n" + library_call(h, lang, robustness))
    banner = _banner(lang, sec["title"])
    work = ctx["log_dir"] / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    codegen.install_library(work, lang)
    script = work / f"analysis.{codegen.EXT[lang]}"
    script.write_text(ctx["head"] + prior + banner + body, encoding="utf-8")
    shutil.rmtree(work / "output", ignore_errors=True)
    ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], ctx["timeout"])
    (ctx["log_dir"] / f"{key}_library_log.txt").write_text(log_text, encoding="utf-8")
    if ran and not _section_problems(work, sec):
        job.step(key, "done", "LASDA test library")
        return banner + body, True, ""
    return body, False, _tail(log_text, 15)


def _with_dataset_guard(body, lang):
    """LASDA's fixed last line of the preparation: later sections need a dataset called analysis_data."""
    guard = GUARDS.get(lang)
    if not guard or guard in body:
        return body
    return body.rstrip("\n") + "\n" + guard + "\n"


def _with_summary(body, sec, lang):
    """Every section starts with a one-sentence summary; LASDA writes one if the model left it out."""
    if codegen.extract_summary(body):
        return body
    h = sec.get("hyp")
    text = (f"Tests {h['id']} ({h['statement']}) with {h['test'] or 'the planned test'}." if h
            else f"Draws chart {sec['chart']['id']}: {sec['chart'].get('question', '')}" if sec.get("chart")
            else f"Text analysis {sec['text']['id']}: {sec['text']['question']}" if sec.get("text")
            else f"{ITEM_LABEL[sec['kind_name']]} {sec['item']['id']}: {sec['item'].get('question', '')}" if sec.get("item")
            else "Prepares the data and computes the descriptive statistics.")
    return f"{prompts.SUMMARY_MARK[lang]} Summary: {text}\n" + body


def _read_tables(rep):
    out = []
    for p in sorted((rep / "output" / "tables").glob("*.csv"), key=lambda p: (p.stem != "descriptives", p.stem)):
        rows = codegen.read_csv_rows(p, max_rows=60)
        if rows:
            out.append({"name": p.stem, "rows": rows})
    return out


def fmt(x, p=False):
    if x is None:
        return ""
    if p:
        return "< 0.001" if x < 0.001 else f"{x:.3f}"
    if float(x).is_integer() and abs(x) < 1e12:
        return f"{int(x)}"
    if abs(x) >= 0.001 or x == 0:
        return f"{x:.3f}"
    return f"{x:.2e}"


def rows_used(h, n, prof):
    """How many rows a test used of the rows in its data, and why the rest were left out (missing values per variable)."""
    sets = [d for d in combine.only(prof or {}, h.get("data")).get("datasets", []) if not d.get("error")] if prof else []
    if n is None or len(sets) != 1 or not sets[0].get("rows"):
        return None, ""
    total, cols = int(sets[0]["rows"]), {c["name"]: c for c in sets[0].get("columns", [])}
    n = int(round(n))
    if h.get("paired_with") or n > total:   # pairs, or counts that are not rows: nothing to compare
        return total, ""
    if n == total:
        return total, f"All {total:,} rows were used."
    roles = [h.get("dependent_variable"), *(h.get("independent_variables") or []), *(h.get("controls") or []),
             h.get("moderator"), h.get("mediator"), h.get("cluster_variable")]
    miss = []
    for v in dict.fromkeys(r for r in roles if r):
        c = cols.get(v) or {}
        k = c.get("n_missing")
        k = k if k is not None else round((c.get("missing_pct") or 0) * total / 100)
        if k:
            miss.append(f"{v} {k:,}")
    why = (f" because of missing values (missing in {', '.join(miss)}; a row is left out when any variable of the test is missing)"
           if miss else " (a subset of the data, or rows the test could not use)")
    return total, f"{n:,} of {total:,} rows were used; {total - n:,} were left out{why}."


def decide(plan, results, alpha, failed=None, holm=False, prof=None):
    failed = failed or {}
    out = []
    for h in plan["hypotheses"]:
        rows = [r for r in results if str(r.get("hypothesis_id", "")).strip() == h["id"]]
        main_rows = [r for r in rows if not codegen.is_robustness(r)]
        main = main_rows[0] if main_rows else {}
        p, est = main.get("p_value"), main.get("estimate")
        d = h["expected_direction"]
        if h["id"] in failed:
            why = str(failed[h["id"]] or "")
            decision = ("Not analysed: " + why.split("Cannot be tested:", 1)[1].strip().split(". ")[0] + "."
                        if "Cannot be tested:" in why else "Not analysed (the code for this test failed)")
        else:
            decision = _decision(p, est, d, alpha, main.get("ci_lower"), main.get("ci_upper"))
        checks = []
        for r in rows:
            if codegen.is_robustness(r):
                rp, re_ = r.get("p_value"), r.get("estimate")
                agrees = None
                if rp is not None and p is not None:
                    agrees = (rp < alpha) == (p < alpha) and not (re_ is not None and est is not None and re_ * est < 0)
                elif p is None and main.get("ci_lower") is not None and r.get("ci_lower") is not None:   # bootstrap: the CIs
                    sig = lambda lo, hi: lo is not None and hi is not None and not (lo <= 0 <= hi)   # noqa: E731
                    agrees = sig(main["ci_lower"], main["ci_upper"]) == sig(r.get("ci_lower"), r.get("ci_upper")) and not (
                        re_ is not None and est is not None and re_ * est < 0)
                checks.append({"check": str(r.get("test", "")).split(":", 1)[-1].strip(), "estimate": re_, "p_value": rp,
                               "n": r.get("n"), "agrees": agrees, "note": r.get("note", "")})
        out.append({"id": h["id"], "statement": h["statement"], "test": main.get("test") or h["test"],
                    "expected_direction": d, "estimate": est, "std_error": main.get("std_error"),
                    "statistic": main.get("statistic"), "df": main.get("df"), "p_value": p,
                    "ci_lower": main.get("ci_lower"), "ci_upper": main.get("ci_upper"), "n": main.get("n"),
                    "effect_size": main.get("effect_size"), "effect_size_name": main.get("effect_size_name", ""),
                    "note": main.get("note", ""), "decision": decision, "all_rows": main_rows, "robustness": checks,
                    "robust_holds": sum(1 for c in checks if c["agrees"]), "robust_total": sum(1 for c in checks if c["agrees"] is not None),
                    "holm_p": None, "holm_decision": None})
        out[-1]["rows_total"], out[-1]["rows_note"] = rows_used(h, main.get("n"), prof)
    if holm:
        tested = [x for x in out if x["p_value"] is not None and not x["decision"].startswith("Not analysed")]
        m, running = len(tested), 0.0
        for i, x in enumerate(sorted(tested, key=lambda x: x["p_value"])):
            running = max(running, min(1.0, (m - i) * x["p_value"]))
            x["holm_p"] = running
            x["holm_decision"] = _decision(running, x["estimate"], x["expected_direction"], alpha)
    return out


def _decision(p, est, d, alpha, lo=None, hi=None):
    if p is None and lo is not None and hi is not None:   # a bootstrap result: significant if its CI leaves out 0
        p = 0.0 if not (lo <= 0 <= hi) else 1.0
    if p is None:
        return "Inconclusive (no p-value)"
    if p < alpha:
        if d == "positive" and est is not None and est < 0 or d == "negative" and est is not None and est > 0:
            return "Not supported (significant, opposite direction)"
        return "Significant" if d == "none" else "Supported"
    return "Not significant" if d == "none" else "Not supported"


def _results_text(plan, decisions):
    lines = []
    for d in decisions:
        parts = [f"{d['id']} ({d['test']}): decision {d['decision']}", f"expected direction {d['expected_direction']}"]
        for k, label in (("estimate", "estimate"), ("std_error", "SE"), ("statistic", "test statistic"), ("df", "df"),
                         ("ci_lower", "95% CI lower"), ("ci_upper", "95% CI upper"), ("n", "n"), ("effect_size", "effect size")):
            if d[k] is not None:
                parts.append(f"{label} {fmt(d[k])}")
        if d["p_value"] is not None:
            parts.append(f"p {fmt(d['p_value'], p=True)}")
        if d["effect_size_name"]:
            parts.append(f"effect size measure {d['effect_size_name']}")
        if d["note"]:
            parts.append(f"note: {d['note']}")
        if d.get("rows_note"):
            parts.append(f"rows: {d['rows_note']}")
        lines.append("- " + "; ".join(parts))
        for c in d["robustness"]:
            agree = {True: "agrees with the main test", False: "differs from the main test", None: "cannot be compared"}[c["agrees"]]
            lines.append(f"    robustness check {c['check']}: estimate {fmt(c['estimate'])}, p {fmt(c['p_value'], p=True)} ({agree})")
        if d["holm_p"] is not None:
            lines.append(f"    Holm-adjusted p across hypotheses {fmt(d['holm_p'], p=True)}: {d['holm_decision']}")
        for r in d["all_rows"][1:6]:
            extra = [f"{k} {fmt(r[k], p=(k == 'p_value'))}" for k in ("estimate", "p_value", "n") if r.get(k) is not None]
            lines.append(f"    secondary: {r.get('test', '')}: " + ", ".join(extra) + (f" ({r['note']})" if r.get("note") else ""))
    return "\n".join(lines)


def table_cell(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    if v.strip().lower() in ("nan", "inf", "-inf"):
        return v
    return fmt(x)


def _table_text(rows):
    return "\n".join(" | ".join(table_cell(c) if i else c for c in r) for i, r in enumerate(rows))


def _allowed_numbers(results, tables, prof, alpha, seed):
    vals = {alpha, float(seed), 0.001, 0.01, 0.05, 0.1, 90.0, 95.0, 99.0}
    for r in results:
        for k in ("estimate", "std_error", "statistic", "df", "p_value", "ci_lower", "ci_upper", "n", "effect_size"):
            if r.get(k) is not None:
                vals.add(r[k])
    for t in tables:
        for row in t["rows"]:
            for c in row:
                try:
                    vals.add(float(c))
                except (TypeError, ValueError):   # numbers inside text cells, e.g. "4.60 (1.10); 4.50 [3.80, 5.30]"
                    vals.update(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(c)))
    for d in prof["datasets"]:
        if d.get("error"):
            continue
        vals.update({float(d["rows"]), float(len(d["columns"]))})
        for c in d["columns"]:
            for k in ("mean", "sd", "min", "max", "missing_pct", "n_unique"):
                if c.get(k) is not None:
                    vals.add(float(c[k]))
            vals.update(float(v) for v in (c.get("top_values") or {}).values())
    return vals


def _write_readme(run_dir, language, meta, decisions):
    run = {"python": "python analysis.py   (install the packages in requirements.txt first)",
           "r": "Rscript analysis.R   (needs the readxl and haven packages; glmnet and ranger for predictive items)",
           "stata": "do analysis.do   (Stata 16 or newer)"}[language]
    prep = meta.get("prep_script") or "prepare_data.py"
    prun = {"py": f"python {prep}", "R": f"Rscript {prep}", "do": f"do {prep}",
            "sps": f"open {prep} in SPSS Statistics and Run All"}.get(prep.rsplit(".", 1)[-1], prep)
    lines = [
        "# Replication package", "",
        f"Created by LASDA {meta['lasda_version']} on {meta['date']} with {meta['model']}.", "",
        "## How to rerun", "",
        "1. In `data_preparation/`, set `DATA_DIR` at the top of the script to the folder with the original data files",
        f"   (or set the environment variable `LASDA_DATA_DIR`), then from that folder run: `{prun}`.",
        "   It writes the cleaned data to `data_preparation/output/` (analysis_data.csv, or one file per data file used as it is).",
        f"2. In `analysis/`, set `DATA_DIR` at the top of `{meta['script']}` to `data_preparation/output`, then run: `{run}`",
        "3. The results are written to `analysis/output/` (hypothesis_results.csv, tables/, figures/, results.json, results.xlsx).", "",
        f"Random seed: {meta['seed']}. Significance level: {meta['alpha']}. Software: {meta['versions'] or meta['language']}.", "",
        "## Files", "",
        f"- `data_preparation/{prep}`: the data preparation, exactly as LASDA ran it (the cleaned data itself is not included)",
        f"- `analysis/{meta['script']}`: the complete analysis, exactly as LASDA ran it",
        "- `analysis/analysis_plan.json`: the analysis plan the researcher approved",
        "- `LASDA_<name>_Analysis_Info_<date>.docx`: every input of this analysis; load it in LASDA to run it again",
        "- `analysis/researcher_brief.json`: the researcher's hypotheses and instructions exactly as entered",
        "- `analysis/output/`: results produced by the script; `results.json` lists every analysis with its tables and figures",
        "- `dashboard/` (if built in Step 7): `dashboard.html` (open in any browser) and `dashboard.py` (rebuilds it)",
        "- `lasda_log/` (in each folder): every code attempt, its run log, and every prompt and model reply", "",
        "## Results", "",
        "| Hypothesis | Test | Estimate | p | Decision |", "|---|---|---|---|---|",
    ]
    for d in decisions:
        lines.append(f"| {d['id']} | {d['test']} | {fmt(d['estimate'])} | {fmt(d['p_value'], p=True)} | {d['decision']} |")
    lines += ["", "The code was written by a language model and checked only by running it. Review it before relying "
              "on the results."]
    (Path(run_dir) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_requirements(rep, py):
    script = next((p.read_text(encoding="utf-8", errors="ignore") for p in rep.glob("analysis.py")), "")
    raw = _load_state(rep.parent / PREP_DIR / "data_profile_raw.json").get("datasets", [])   # what Step 4 has to read
    pkgs = ANALYSIS_PACKAGES + (["scikit-learn"] if "lasda_predict(" in script else []) + \
        sorted({formats.PACKAGES[d["ext"]][1] for d in raw if d.get("ext") in formats.PACKAGES})
    prep = next((p.read_text(encoding="utf-8", errors="ignore") for p in (rep.parent / PREP_DIR).glob("prepare_data.py")), "")
    pkgs = list(dict.fromkeys(pkgs + packages.versions_of(script) + packages.versions_of(prep)))
    code = ("import importlib.metadata as m\n"
            f"for p in {pkgs!r}:\n"
            "    try: print(f'{p}=={m.version(p)}')\n"
            "    except m.PackageNotFoundError: pass\n")
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60)
        (rep / "requirements.txt").write_text(r.stdout, encoding="utf-8")
    except Exception:
        (rep / "requirements.txt").write_text("\n".join(pkgs) + "\n", encoding="utf-8")
