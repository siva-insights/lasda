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

from . import analysis_info, codegen, prompts, selection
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
            **{k: _role(h.get(k)) for k in ("moderator", "mediator", "cluster_variable", "paired_with")},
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
    figures = plan.get("figures") or []
    if isinstance(figures, str):
        figures = [figures]
    return {
        "descriptive": descriptive,
        "explore": explore,
        "predictive": predictive,
        "title": str(plan.get("title") or "Data analysis report").strip(),
        "data_preparation": _text(plan.get("data_preparation")),
        "descriptives": _text(plan.get("descriptives")),
        "hypotheses": hyps,
        "figures": [str(f) for f in figures],
    }


ITEM_KEYS = ("descriptive", "explore", "predictive")   # plan lists run by LASDA's library (not hypothesis tests)
ITEM_LABEL = {"descriptive": "Descriptive", "explore": "Explore", "predictive": "Predictive"}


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


def _ensure_insights(plan, prof, insights):
    """Every kind of insight the researcher asked for gets at least one item (LASDA adds a sensible default if the
    model left it empty), and items of asked-for kinds are never mere suggestions."""
    for kind, key in (("descriptive", "descriptive"), ("explore", "explore"), ("predictive", "predictive"),
                      ("diagnostic", "hypotheses")):
        for x in plan.get(key, []):
            if kind in insights and x.get("suggested"):
                x["suggested"], x["enabled"] = False, True
            elif kind not in insights and not x.get("suggested"):   # a kind nobody asked for is only ever a suggestion
                x["suggested"], x["enabled"] = True, False
                x["why"] = x.get("why") or "Suggested by the model; you did not ask for this kind of insight."
    for x in plan_items(plan):   # small models copy the example text of the schema instead of writing a question
        if not x.get("question") or "in plain words" in x["question"].lower():
            x["question"] = (f"What will {x.get('outcome')} be in the coming periods?" if x.get("kind") == "forecast"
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
    return plan


def plan_warnings(plan, prof):
    """Variables the plan names that are not in the data (matched case-insensitively and fixed when possible)."""
    names = all_column_names(prof)
    lower = {n.lower(): n for n in names}
    warnings = []
    for h in plan["hypotheses"]:
        for field in ("dependent_variable", "independent_variables", "controls", "moderator", "mediator", "cluster_variable",
                      "paired_with"):
            if field not in h:
                continue
            vals = h[field] if isinstance(h[field], list) else [h[field]]
            fixed = []
            for v in vals:
                if not v or v in names:
                    fixed.append(v)
                elif v.lower() in lower:
                    fixed.append(lower[v.lower()])
                else:
                    fixed.append(v)
                    warnings.append(f"{h['id']}: \"{v}\" is not a column in the data. Edit it before approving.")
            h[field] = fixed if isinstance(h[field], list) else fixed[0]
    for item in plan_items(plan):
        for v in item["variables"] + [item.get(k) for k in ("group_by", "time_var", "outcome") if item.get(k)]:
            if v and v not in names:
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
    if not any(x.get("enabled", True) for x in plan["hypotheses"] + plan_items(plan)):
        warnings.append("No analysis is included. Tick at least one item before approving.")
    return warnings


def make_plan(job, cfg: LLMConfig, prof, analysis_prompt, language, alpha, seed, include_samples, exploratory=False,
              insights=("descriptive", "diagnostic")):
    """The writing model drafts the plan (statistical reasoning in plain words) from the researcher's analysis prompt."""
    data_text = profile_for_prompt(prof, include_samples, hide_flags=True)
    job.define_steps([("plan", f"Drafting the analysis plan with {cfg.describe()}")])
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(cfg, prompts.PLAN_SYSTEM, prompts.plan_prompt(data_text, analysis_prompt, language, alpha, insights),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    plan = normalize_plan(raw, exploratory=exploratory)
    _ensure_insights(plan, prof, insights)
    warnings = plan_warnings(plan, prof)
    selection.apply(plan, prof)          # LASDA's rule table chooses each model from the data facts and the roles
    job.step("plan", "done", "")
    return {"plan": plan, "warnings": warnings}


# ---------- Run ----------

def _run_dir(folder, sub):
    for root in (Path(folder) / "LASDA_outputs", Path.home() / "Documents" / "LASDA" / Path(folder).name):
        try:
            d = root / sub
            (d / "replication" / "lasda_log").mkdir(parents=True)
            return d
        except OSError:
            continue
    raise RuntimeError("Could not create an output folder next to the data or in Documents/LASDA.")


def _tool(language, stata_user_path):
    tool = {"python": analysis_python, "r": rscript_path}.get(language, lambda: stata_path(stata_user_path))()
    if not tool:
        raise RuntimeError(f"{codegen.LANG_LABEL[language]} is not set up. Go back to Step 1 and validate.")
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


def normalize_prep(prep):
    def lst(v):
        if isinstance(v, str):
            return [x.strip(" -") for x in v.splitlines() if x.strip(" -")]
        return [str(x).strip() for x in (v or []) if str(x).strip()]
    return {"combine": _join(prep.get("combine")) or "One file, nothing to combine.", "steps": lst(prep.get("steps")),
            "new_variables": lst(prep.get("new_variables")), "exclusions": lst(prep.get("exclusions")),
            "checks": lst(prep.get("checks"))}


def make_prep_plan(job, interp: LLMConfig, prof, hypotheses, instructions, prep_instructions, cleaning, seed, include_samples):
    """The interpretation model proposes how to combine and clean the files."""
    job.define_steps([("plan", f"Drafting the data preparation plan with {interp.describe()}")])
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(interp, prompts.PREP_PLAN_SYSTEM,
                       prompts.prep_plan_prompt(profile_for_prompt(prof, include_samples), hypotheses, instructions,
                                                prep_instructions, cleaning),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    job.step("plan", "done", "")
    return {"prep": normalize_prep(raw)}


def prepare_data(job, cfg: LLMConfig, interp: LLMConfig, prof, prep, language, alpha, seed, brief,
                 stata_user_path=None, max_attempts=4, timeout=1800, info_config=None):
    """Step 3: write and test-run the data preparation and the exploratory data analysis, let the interpretation
    model note what it sees, and start the Word document for the researcher to review."""
    tool = _tool(language, stata_user_path)
    info_config = info_config or {}
    names = analysis_info.file_names(info_config.get("analysis_name"))
    run_dir = _run_dir(prof["folder"], names["folder"])
    rep = run_dir / "replication"
    log_dir = rep / "lasda_log"
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    prep = normalize_prep(prep)
    prep_text = prompts.prep_plan_text(prep)
    models = _models(cfg, interp)
    (rep / "data_preparation_plan.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")
    (rep / "data_profile_raw.json").write_text(json.dumps(_profile_without_rows(prof), indent=1), encoding="utf-8")
    job.say(f"Output folder: {run_dir}")
    job.define_steps([("prepare_model", f"Loading {cfg.describe()}"), ("prepare", "Preparing the data"),
                      ("eda", "Exploratory data analysis"), ("final", "Running the preparation from a clean start"),
                      ("notes", f"Reviewing the exploratory analysis ({interp.describe()})"),
                      ("doc", "Writing the data chapter of the Word report")])
    job.step("prepare_model", "running")
    if cfg.provider == "ollama":
        chat(cfg, "Reply with OK.", "OK", job=job)
    if interp.describe() != cfg.describe():
        warm(interp)
    job.step("prepare_model", "done")

    head = codegen.header(language, prof, models, seed, alpha)
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": {}, "alpha": alpha, "seed": seed,
           "log_dir": log_dir, "tool": tool, "timeout": timeout, "convo": convo, "max_attempts": max_attempts,
           "analysis_prompt": "", "robustness": ()}
    raw_cols = sorted({c["name"] for d in prof["datasets"] if not d.get("error") for c in d["columns"]})
    prep_code, ok, problem, attempts = _section(ctx, {"key": "prepare", "title": "Data preparation", "kind": "prepare",
                                                      "prep_text": prep_text, "raw_cols": raw_cols}, "")
    if not ok:
        raise RuntimeError(f"The data preparation code failed after {attempts} attempts: {problem}\nEvery attempt and "
                           f"its log are in {log_dir}. Simplify the preparation plan, or try a stronger code model.")
    if language in ("python", "r"):
        # The standard EDA is the same for every dataset, so LASDA writes it (tested code); the model only adds the
        # checks this study needs, and if those fail the standard EDA still stands
        mark = prompts.SUMMARY_MARK[language]
        eda_code = (f"\n{mark} ---- Exploratory data analysis ----\n{mark} Summary: Standard exploratory analysis by LASDA: "
                    f"descriptive statistics, missing values, category balance, extreme values, correlations and quick charts.\n"
                    "lasda_eda(analysis_data)\n")
        job.step("eda", "running", "standard exploratory analysis, plus the checks for these hypotheses")
        extra, extra_ok, eda_problem, tries = _section(ctx, {"key": "eda_extra", "step": "eda", "kind": "eda_extra",
                                                             "title": "Exploratory checks for these hypotheses",
                                                             "prep_text": prep_text}, prep_code + eda_code)
        attempts += tries
        eda_ok = True
        if extra_ok:
            eda_code += extra
        job.step("eda", "done", "" if extra_ok else "standard analysis done; the extra checks could not be run")
    else:
        eda_code, eda_ok, eda_problem, tries = _section(ctx, {"key": "eda", "title": "Exploratory data analysis",
                                                              "kind": "eda", "prep_text": prep_text}, prep_code)
        attempts += tries
        if not eda_ok:
            eda_code = ""
            job.step("eda", "failed", "the exploratory analysis could not be run; the data is still prepared")

    # The preparation and EDA from a clean start, in the analysis folder
    job.step("final", "running")
    script = rep / f"analysis.{codegen.EXT[language]}"
    codegen.install_library(rep, language)
    script.write_text(head + prep_code + eda_code, encoding="utf-8")
    shutil.rmtree(rep / "output", ignore_errors=True)
    ran, log_text = codegen.run_script(job, language, script, tool, timeout)
    (log_dir / "prepare_run_log.txt").write_text(log_text, encoding="utf-8")
    if not ran:
        job.step("final", "failed")
        raise RuntimeError("The preparation failed on its clean run. See " + str(log_dir / "prepare_run_log.txt"))
    job.step("final", "done")
    (log_dir / "prepare_code.txt").write_text(prep_code, encoding="utf-8")
    (log_dir / "eda_code.txt").write_text(eda_code, encoding="utf-8")
    # The preparation on its own: Step 5 adds the analysis to analysis.<ext>, this copy stays for anyone who only
    # needs the cleaned, reshaped data
    prep_script = rep / f"prepare_data.{codegen.EXT[language]}"
    prep_script.write_text(head + prep_code + eda_code, encoding="utf-8")
    prepared = _prepared_profile(rep)

    # The interpretation model notes what the EDA shows (it changes nothing)
    job.step("notes", "running")
    tables = _read_tables(rep)
    prep_log = next((_table_text(t["rows"][:30]) for t in tables if t["name"] == "prep_log"), "(no log table)")
    eda_tables = "\n\n".join(f"Table {t['name']}:\n" + _table_text(t["rows"][:20]) for t in tables
                               if t["name"] == "descriptives" or t["name"].startswith("eda_"))
    data_flags = _collapsed_flags(prof, prepared) + _data_flags(tables)
    if data_flags:
        eda_tables += "\n\nLASDA's data checks:\n" + "\n".join(f"- {f}" for f in data_flags)
    notes = {"observations": [], "concerns": []}
    try:
        notes, reply = chat_json(interp, prompts.EDA_SYSTEM, prompts.eda_notes_prompt(brief.get("hypotheses", ""), prep_text,
                                                                                      prep_log, eda_tables,
                                                                                      info_config.get("prep_instructions", "")),
                                 seed=seed, job=job, on_progress=lambda n: job.step("notes", detail=f"{n} tokens written"),
                                 schema=prompts.EDA_SCHEMA)
        convo.add("eda_notes", prompts.EDA_SYSTEM, "eda", reply)
        notes = {"observations": [str(x) for x in notes.get("observations") or []],
                 "concerns": [str(x) for x in notes.get("concerns") or []]}
        job.step("notes", "done")
    except StopRequested:
        raise
    except Exception as e:
        job.step("notes", "failed", str(e)[:120])

    sections = [{"key": "prepare", "title": "Data preparation", "summary": codegen.extract_summary(prep_code), "status": "ok",
                 "code": prep_code},
                {"key": "eda", "title": "Exploratory data analysis", "summary": codegen.extract_summary(eda_code),
                 "status": "ok" if eda_ok else "failed", "code": eda_code, "problem": eda_problem if not eda_ok else ""}]
    state = {"language": language, "stata_path": stata_user_path, "alpha": alpha, "seed": seed, "models": models,
             "local": cfg.is_local, "attempts": attempts, "prep": prep, "prep_text": prep_text, "notes": notes,
             "data_flags": data_flags,
             "names": names, "info_config": info_config, "brief": brief, "raw_rows": sum(d.get("rows", 0) for d in prof["datasets"] if not d.get("error")),
             "prepared_rows": prepared["datasets"][0]["rows"] if prepared["datasets"] else 0,
             "sections": [{k: v for k, v in x.items() if k != "code"} for x in sections]}
    (log_dir / "prepare.json").write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")

    job.step("doc", "running")
    report_path = run_dir / names["report"]
    figures = sorted((rep / "output" / "figures").glob("*.png"))
    from .report import build_data_report
    build_data_report(report_path, prof, prepared, tables, figures, state)
    job.step("doc", "done")
    data_file = rep / "output" / "analysis_data.csv"
    return {"run_dir": str(run_dir), "report": str(report_path), "script": str(prep_script), "sections": sections,
            "data": str(data_file), "preview": _csv_preview(data_file), "notes": notes, "data_flags": data_flags, "prep_log": next((t["rows"] for t in tables if t["name"] == "prep_log"), []),
            "raw_rows": state["raw_rows"], "prepared_rows": state["prepared_rows"], "prepared": prepared,
            "figures": len(figures)}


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
                           "preparation. The preparation probably recoded it wrongly; fix the preparation plan and run it again.")
    return out


def _data_flags(tables):
    """Fixed checks of the EDA tables (no model involved): things to fix or consider before modelling."""
    t = {x["name"]: x["rows"] for x in tables}
    flags = []

    def recs(name):
        rows = t.get(name) or []
        return [dict(zip(rows[0], r)) for r in rows[1:]] if rows else []

    levels = {}
    for r in recs("eda_categories"):
        levels.setdefault(r.get("variable", ""), []).append((str(r.get("level", "")), _num(r.get("pct"))))
    for var, lv in levels.items():
        names = [x for x, _ in lv if x.lower() not in ("nan", "none", "")]
        norm = {}
        for x in names:
            norm.setdefault(x.strip().lower(), []).append(x)
        dup = [v for v in norm.values() if len(v) > 1]
        short = [(a, b) for a in names for b in names if a != b and len(a.strip()) <= 2 and b.strip().lower().startswith(a.strip().lower())]
        if dup or short:
            pairs = ["/".join(v) for v in dup] + [f"{a}/{b}" for a, b in short]
            flags.append(f"{var}: labels that look like the same category ({', '.join(pairs[:4])}). Unify them in the "
                         "data preparation.")
        small = [x for x, pct in lv if pct is not None and pct < 5 and x.lower() not in ("nan", "none")]
        if small and len(lv) > 2:
            flags.append(f"{var}: small categories under 5% of cases ({', '.join(small[:4])}).")
    for r in recs("eda_missing"):
        pct = _num(r.get("pct_missing"))
        if pct is not None and pct > 20:
            flags.append(f"{r.get('variable')}: {pct}% missing.")
    for r in recs("eda_outliers"):
        sk, n3 = _num(r.get("skewness")), _num(r.get("n_beyond_3sd"))
        if sk is not None and abs(sk) > 2:
            flags.append(f"{r.get('variable')}: strongly skewed (skewness {sk}); consider a transformation or a robust test.")
        if n3:
            flags.append(f"{r.get('variable')}: {int(n3)} value(s) beyond 3 standard deviations.")
    return flags


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _prepared_profile(rep):
    prepared = profiler.profile(rep / "output", ["analysis_data.csv"])
    for d in prepared["datasets"]:   # the code refers to it by this name, whatever the file is called
        d["dataset"] = "analysis_data"
    return prepared


def generate_code(job, cfg: LLMConfig, writer: LLMConfig, prof, plan, language, alpha, seed, brief, analysis_prompt,
                  robustness, stata_user_path=None, max_attempts=4, timeout=1800, info_config=None, run_dir=None,
                  spss=False):
    """Step 4: write and test-run the analysis code on top of the approved data preparation (Step 3), check it
    against the plan, and package it. prof is the raw data profile (the script header loads the raw files)."""
    tool = _tool(language, stata_user_path)
    run_dir = Path(run_dir)
    rep = run_dir / "replication"
    log_dir = rep / "lasda_log"
    prep_state = json.loads((log_dir / "prepare.json").read_text(encoding="utf-8"))
    info_config = {**(prep_state.get("info_config") or {}), **(info_config or {})}
    prep_state["data_approved_at"] = brief.get("data_approved_at")
    names = prep_state["names"]
    prep_code = (log_dir / "prepare_code.txt").read_text(encoding="utf-8")
    eda_code = (log_dir / "eda_code.txt").read_text(encoding="utf-8")
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    models = _models(cfg, writer)
    (rep / "analysis_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (rep / "analysis_prompt.txt").write_text(analysis_prompt, encoding="utf-8")
    (rep / "data_profile.json").write_text(json.dumps(_profile_without_rows(_prepared_profile_cached(rep)), indent=1), encoding="utf-8")
    # The researcher's own words, exactly as entered, with the approval time: they go into the report verbatim
    (rep / "researcher_brief.json").write_text(json.dumps({
        "hypotheses_as_entered": brief.get("hypotheses", ""), "general_instructions_as_entered": brief.get("instructions", ""),
        "plan_approved_at": brief.get("approved_at"), "data_approved_at": brief.get("data_approved_at"), "model": models,
        "analysis_language": codegen.LANG_LABEL[language], "significance_level": alpha, "seed": seed,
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
        chat(cfg, "Reply with OK.", "OK", job=job)
    if writer.describe() != cfg.describe():
        warm(writer)
    job.step("prepare", "done")

    head = codegen.header(language, prof, models, seed, alpha)
    script = rep / f"analysis.{codegen.EXT[language]}"
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": plan, "alpha": alpha, "seed": seed,
           "log_dir": log_dir, "tool": tool, "timeout": timeout, "convo": convo, "max_attempts": max_attempts,
           "analysis_prompt": analysis_prompt, "robustness": robustness}

    # Every hypothesis builds on the approved data preparation (Step 3)
    setup_code, attempts = prep_code, 0
    sections = [x for x in prep_state.get("sections", [])]

    # Hypotheses: independent of each other, so they are written, run and repaired in parallel
    workers = 1 if language == "stata" else (2 if cfg.is_local else 4)
    accepted, failed = {}, {}

    robust_failed = {}

    def one(h):
        sec = {"key": h["id"], "title": f"Hypothesis {h['id']}", "hyp": h}
        try:
            if language in ("python", "r") and h.get("model") in selection.MODELS and h["model"] != "custom":
                code, ok, problem = _library_section(ctx, sec, setup_code, robustness)
                if ok:
                    return h["id"], (code, True, "", 1)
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
                failed[hid] = problem
    job.check_stop()
    # Descriptive, explore and predictive items: LASDA library calls built from the approved plan (no model involved)
    item_code, item_sections = "", []
    if any(k == "predictive" and x.get("kind") != "forecast" for k, x in items):   # installed once, on first use
        {"python": env_manager.ensure_predict_support, "r": env_manager.ensure_r_predict_support}.get(language, lambda: None)()
    for kind, x in items:
        sec = {"key": x["id"], "title": f"{ITEM_LABEL[kind]} {x['id']}", "item": x}
        unavailable = "Not available for Stata yet." if language not in ("python", "r") else ""
        if unavailable:
            job.step(x["id"], "skipped", unavailable)
            item_sections.append({"key": x["id"], "title": sec["title"], "summary": "", "status": "failed", "problem": unavailable})
            continue
        code, ok, problem = _fixed_section(ctx, sec, setup_code, _item_body(kind, x, language))
        if ok:
            item_code += code
        else:
            job.step(x["id"], "failed", problem.splitlines()[-1][:120] if problem else "")
        item_sections.append({"key": x["id"], "title": sec["title"], "summary": codegen.extract_summary(code) if ok else "",
                              "status": "ok" if ok else "failed", "problem": "" if ok else problem, "code": code if ok else ""})
    if hyps and len(failed) == len(hyps) and not item_code:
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
            sec["problem"] = failed.get(h["id"], "")
        sections.append(sec)
    sections += item_sections
    mismatches = sum(1 for x in sections if (x.get("plan_check") or {}).get("matches") is False)
    job.step("check", "done", f"{mismatches} section(s) to review" if mismatches else "all sections match the plan")

    # The finished script, a README for running it yourself, and a zip
    job.step("package", "running")
    script.write_text(head + prep_code + eda_code + item_code + "".join(accepted[h["id"]] for h in hyps if h["id"] in accepted),
                      encoding="utf-8")
    if language == "python":
        _write_requirements(rep, tool)
    if spss:   # the same analyses as standard SPSS commands, written from the approved plan by rules
        (rep / "analysis.sps").write_text(spss_syntax.syntax(plan, _prepared_profile_cached(rep), alpha, seed), encoding="utf-8")
    _write_code_readme(rep, language, script.name, spss)
    state = {"language": language, "spss": spss, "stata_path": stata_user_path, "alpha": alpha, "seed": seed, "models": models,
             "local": cfg.is_local, "attempts": attempts + prep_state.get("attempts", 0), "failed": failed,
             "robustness": robustness, "prep": prep_state,
             "sections": [{k: v for k, v in x.items() if k != "code"} for x in sections], "names": names,
             "info_config": info_config, "brief": brief}
    (log_dir / "generation.json").write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    code_zip = _zip_code(rep, run_dir / names["zip"].replace("_Replication_", "_Code_"))
    sections = [x for x in sections if x["key"] not in ("prepare", "eda")]   # Step 4 shows its own sections
    job.step("package", "done")
    return {"run_dir": str(run_dir), "replication_dir": str(rep), "script": str(script), "code_zip": str(code_zip),
            "sections": sections, "failed": failed, "attempts": attempts, "language": language}


def _prepared_profile_cached(rep):
    return _prepared_profile(rep)


def _write_code_readme(rep, language, script_name, spss=False):
    run = {"python": "python " + script_name + "   (install the packages in requirements.txt first)",
           "r": "Rscript " + script_name + "   (needs the readxl and haven packages for Excel / SPSS / Stata files; glmnet and ranger for predictive items)",
           "stata": "do " + script_name + "   (Stata 16 or newer)"}[language]
    (rep / "README.md").write_text(f"""# LASDA analysis code

1. Put the original data files in one folder and set `DATA_DIR` at the top of `{script_name}` to it
   (or set the environment variable `LASDA_DATA_DIR`).
2. From this folder run: `{run}`
3. The results are written to `output/` (hypothesis_results.csv, tables/, figures/).
4. For the LASDA Word report, open LASDA, go to Step 6 and choose **Interpret results I ran myself**, then pick this
   folder.

{SPSS_NOTE if spss else ""}`analysis_plan.json` is the approved plan, `analysis_prompt.txt` the analysis prompt the code was written from, and
`data_profile.json` the data description the model saw. The code was written by a language model and checked only by
running it. Review it before relying on the results.
""", encoding="utf-8")


SPSS_NOTE = """SPSS: `analysis.sps` runs the same analyses as standard SPSS commands (written by LASDA from the approved plan,
not run by LASDA). It reads `output/analysis_data.csv`, the prepared dataset LASDA saved on your computer; run
`analysis.py` once to create it if you only have this package. The numbers in the LASDA report come from `analysis.py`.

"""


def _zip_code(rep, dest_stem):
    import zipfile
    dest = Path(str(dest_stem) + ".zip")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(rep.rglob("*")):
            rel = f.relative_to(rep).as_posix()
            if f.is_file() and not rel.startswith(("lasda_log/work/", "output/")):
                z.write(f, rel)
    return dest


def _find_rep(folder):
    p = Path(folder).expanduser()
    for cand in (p, p / "replication"):
        if (cand / "analysis_plan.json").exists():
            return cand
    raise RuntimeError("This folder is not a LASDA analysis folder (analysis_plan.json is missing). Choose the folder "
                       "you unzipped the LASDA code into, or a LASDA_outputs folder.")


def report_from_folder(job, writer: LLMConfig, folder, run_code=True, timeout=1800, instructions=None):
    """Step 5: run the finished script from a clean start (or read results the user produced by running it
    themselves), compare the robustness checks, write the text and build the Word report and replication package."""
    rep = _find_rep(folder)
    out_dir = rep.parent if rep.name == "replication" else rep
    log_dir = rep / "lasda_log"
    log_dir.mkdir(exist_ok=True)
    gen_file = log_dir / "generation.json"
    state = json.loads(gen_file.read_text(encoding="utf-8")) if gen_file.exists() else {}
    plan = normalize_plan(json.loads((rep / "analysis_plan.json").read_text(encoding="utf-8")))
    for k in ("hypotheses",) + ITEM_KEYS:
        plan[k] = [x for x in plan.get(k, []) if x.get("enabled", True)]
    brief_saved = json.loads((rep / "researcher_brief.json").read_text(encoding="utf-8")) if (rep / "researcher_brief.json").exists() else {}
    prof = json.loads((rep / "data_profile.json").read_text(encoding="utf-8")) if (rep / "data_profile.json").exists() else {"folder": "", "datasets": []}
    analysis_prompt = (rep / "analysis_prompt.txt").read_text(encoding="utf-8") if (rep / "analysis_prompt.txt").exists() else ""
    language = state.get("language") or {"Python": "python", "R": "r", "Stata": "stata"}.get(brief_saved.get("analysis_language"), "python")
    alpha = state.get("alpha", brief_saved.get("significance_level", 0.05))
    seed = state.get("seed", brief_saved.get("seed", 42))
    robustness = state.get("robustness", [])
    failed = state.get("failed", {})
    names = state.get("names") or analysis_info.file_names("Analysis")
    brief = state.get("brief") or {"hypotheses": brief_saved.get("hypotheses_as_entered", ""),
                                   "instructions": brief_saved.get("general_instructions_as_entered", ""),
                                   "approved_at": brief_saved.get("plan_approved_at"),
                                   "include_samples": brief_saved.get("example_rows_shared_with_model")}
    if instructions is not None:   # report instructions given in Step 6, for the interpretation model
        brief = {**brief, "instructions": instructions}
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    script = next((rep / f"analysis.{e}" for e in ("py", "R", "do") if (rep / f"analysis.{e}").exists()), None)
    if script is None:
        raise RuntimeError("No analysis script (analysis.py, analysis.R or analysis.do) was found in this folder.")

    job.define_steps([("run", "Running the finished script from a clean start" if run_code else "Reading your results"),
                      ("robust", "Comparing the robustness checks"),
                      ("review", f"Reviewing the results ({writer.describe()}; it flags, never changes code)"),
                      ("text", f"Interpreting the results ({writer.describe()})"),
                      ("report", "Adding the analysis to the Word report and building the replication package")])
    tool = None
    job.step("run", "running")
    if run_code:
        tool = _tool(language, state.get("stata_path"))
        if writer.provider == "ollama":
            warm(writer)   # load the writing model while the script runs
        shutil.rmtree(rep / "output", ignore_errors=True)
        ran, log_text = codegen.run_script(job, language, script, tool, timeout)
        (log_dir / "final_run_log.txt").write_text(log_text, encoding="utf-8")
        if not ran:
            job.step("run", "failed")
            raise RuntimeError("The script failed on its clean run. See " + str(log_dir / "final_run_log.txt"))
    results = codegen.read_results(rep)
    if results is None and {h["id"] for h in plan["hypotheses"]} <= set(failed):
        results = []   # no hypothesis results (none asked for, or none could run): the item tables are the results
    if results is None:
        job.step("run", "failed")
        raise RuntimeError("No results found: output/hypothesis_results.csv is missing. Run the script first.")
    job.step("run", "done")

    job.step("robust", "running")
    tables = _read_tables(rep)
    decisions = decide(plan, results, alpha, failed, holm="multiple_testing" in robustness)
    n_checks = sum(len(d["robustness"]) for d in decisions)
    job.step("robust", "done", f"{n_checks} check(s) compared" if n_checks else "no robustness checks recorded")

    # Results review: fixed checks by LASDA, then the interpretation model; both only flag, nothing is changed
    job.step("review", "running")
    prep_state = state.get("prep") or {}
    concerns = _sanity_flags(decisions, prep_state.get("prepared_rows")) + _check_flags(tables, decisions, plan.get("predictive", []))
    summaries = "\n".join(f"- {x['title']}: {x.get('summary', '')}" for x in state.get("sections", []) if x.get("summary"))
    try:
        review, reply = chat_json(writer, prompts.REVIEW_SYSTEM,
                                  prompts.results_review_prompt(_results_text(plan, decisions), summaries,
                                                                "\n".join((prep_state.get("notes") or {}).get("concerns", []))),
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
    tables_text = "\n\n".join(f"Table {t['name']}:\n" + _table_text(t["rows"][:16]) for t in tables[:12])
    data_summary = profile_for_prompt(prof, include_samples=False, max_cols=60)
    narrative = _write_narrative(job, writer, convo, plan, decisions, results_text, tables_text, data_summary,
                                 brief.get("instructions", ""), alpha, seed, tables)

    job.step("report", "running")
    allowed = _allowed_numbers(results, tables, prof, alpha, seed) | {d["holm_p"] for d in decisions if d["holm_p"] is not None}
    sections = state.get("sections", [])
    meta = {"model": state.get("models", brief_saved.get("model", "")) + (f"; report text by {writer.describe()}" if writer.describe() not in state.get("models", "") else ""),
            "language": codegen.LANG_LABEL[language] + (" (SPSS chosen: LASDA's Python library; SPSS syntax in analysis.sps)"
                                                         if state.get("spss") else ""), "versions": codegen.runtime_versions(language, tool) if tool else "",
            "alpha": alpha, "seed": seed, "attempts": state.get("attempts", 0), "lasda_version": LASDA_VERSION,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "folder": prof.get("folder", ""), "script": script.name,
            "local": state.get("local", writer.is_local), "brief": brief, "include_samples": brief.get("include_samples"),
            "analysis_name": (state.get("info_config") or {}).get("analysis_name", ""), "analysis_prompt": analysis_prompt,
            "sections": sections, "robustness": robustness, "ran_by_user": not run_code, "prep": prep_state,
            "descriptive": plan.get("descriptive", []), "explore": plan.get("explore", []),
            "predictive": plan.get("predictive", []),
            "concerns": concerns,
            "raw_profile": json.loads((rep / "data_profile_raw.json").read_text(encoding="utf-8")) if (rep / "data_profile_raw.json").exists() else None}
    report_path = out_dir / names["report"]
    unverified = build_report(report_path, plan, prof, decisions, tables, sorted((rep / "output" / "figures").glob("*.png")),
                              narrative, meta, allowed)
    _write_readme(rep, language, meta, decisions)
    info_path = out_dir / names["info"]
    analysis_info.build(info_path, {**(state.get("info_config") or {}), "plan": plan, "approved_at": brief.get("approved_at"),
                                    "robustness": robustness, "template": analysis_prompt})
    if out_dir != rep:
        shutil.copy2(info_path, rep / names["info"])
    zip_path = _zip_replication(rep, out_dir / names["zip"])
    job.step("report", "done")
    return {"run_dir": str(out_dir), "report": str(report_path), "replication_dir": str(rep), "info": str(info_path),
            "replication_zip": str(zip_path), "script": str(script), "attempts": state.get("attempts", 0),
            "decisions": decisions, "unverified_numbers": unverified, "failed": failed, "concerns": concerns}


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
                     tables=()):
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
            out, reply = chat_json(writer, prompts.NARRATIVE_SYSTEM, user, seed=seed, job=job, schema=sch)
            convo.add(f"text_{hid or part}", prompts.NARRATIVE_SYSTEM, user, reply)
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
    missing = len(parts) - (len([k for k in ("executive_summary", "discussion") if narrative.get(k)]) + len(narrative["hypotheses"]))
    job.step("text", "done" if narrative.get("executive_summary") or narrative["hypotheses"] else "failed",
             "" if missing <= 0 else "some paragraphs could not be written; the tables are complete")
    return narrative


def _sanity_flags(decisions, prepared_rows):
    """Fixed checks of the reported numbers (no model involved)."""
    out = []
    for d in decisions:
        est, lo, hi, p, n = d["estimate"], d["ci_lower"], d["ci_upper"], d["p_value"], d["n"]
        if est is not None and lo is not None and hi is not None and not (min(lo, hi) - 1e-9 <= est <= max(lo, hi) + 1e-9):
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


def _zip_replication(rep, dest_stem):
    import zipfile
    dest = Path(str(dest_stem) + ".zip")
    files = [f for f in sorted(rep.rglob("*")) if f.is_file() and f.suffix != ".zip"   # never the zip itself
             and f.name != "analysis_data.csv"]                                          # nor the user's data
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            rel = f.relative_to(rep).as_posix()
            if not rel.startswith("lasda_log/work/"):
                z.write(f, rel)
    return dest


def _tail(text, n=60):
    return "\n".join(text.splitlines()[-n:]) if text else "(no output)"


def _banner(language, title):
    mark = "*" if language == "stata" else "#"
    return f"\n{mark} ---- {title} ----\n"


def _clean_body(body, language):
    """Small models often repeat the header; keep only what follows its last marker."""
    marker = "* ---- Analysis ----" if language == "stata" else "# ---- Analysis ----"
    if marker in body:
        body = body.rsplit(marker, 1)[1]
    return body.strip("\n") + "\n"


def _locate_error(log_text, offset, body, language):
    """Point at the failing line of this section (Python tracebacks name the line)."""
    if language != "python":
        return ""
    hits = re.findall(r'analysis\.py", line (\d+)', log_text)
    if not hits:
        return ""
    n = int(hits[-1]) - offset
    lines = body.splitlines()
    if 1 <= n <= len(lines):
        return f"\nThe error is on line {n} of this section: `{lines[n - 1].strip()}`"
    return ""


def _section_problems(rep, sec):
    if sec.get("kind") == "prepare":
        f = rep / "output" / "analysis_data.csv"
        if not f.exists():
            return ["The prepared dataset was not saved: call save_analysis_data(analysis_data) (Stata: export delimited "
                    "using \"output/analysis_data.csv\", replace)."]
        rows = codegen.read_csv_rows(f, max_rows=2)
        if len(rows) < 2:
            return ["The prepared dataset analysis_data has no rows: a filter or merge removed everything."]
        bad = [c for c in rows[0] if not re.fullmatch(r"[a-z][a-z0-9_]*", c)]
        if bad:
            return ["Rename these columns of analysis_data to snake_case (lowercase letters, digits, _): " + ", ".join(bad[:8])]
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
    if not sec.get("hyp"):
        if not (rep / "output" / "tables" / "descriptives.csv").exists():
            return ['The table "descriptives" was not saved (use save_table with the name "descriptives").']
        return []
    hid = sec["hyp"]["id"]
    rows = [r for r in (codegen.read_results(rep) or []) if str(r.get("hypothesis_id", "")).strip() == hid
            and not codegen.is_robustness(r)]
    if not rows:
        return [f'No result was recorded for {hid}. Call record_result("{hid}", ...) with numbers.']
    if rows[0].get("p_value") is None or rows[0].get("estimate") is None:
        return [f"The first result recorded for {hid} must be the main test with both its estimate and its p-value "
                "(numbers, not text); record descriptive numbers after it, not before."]
    return []


def _section(ctx, sec, prior):
    """Write one section, run header + prior code + it in the section's own folder, and repair it until it works.
    Returns (code with banner, ok, last problem, attempts)."""
    job, lang, head, plan, alpha = ctx["job"], ctx["language"], ctx["head"], ctx["plan"], ctx["alpha"]
    key, ext, n_max = sec["key"], codegen.EXT[lang], ctx["max_attempts"]
    step = sec.get("step", key)   # the robustness sub-section reports under its hypothesis
    work = ctx["log_dir"] / "work" / key          # own folder: sections can run side by side
    work.mkdir(parents=True, exist_ok=True)
    codegen.install_library(work, lang)
    script = work / f"analysis.{ext}"
    progress = lambda what: (lambda n: job.step(step, detail=f"{what} ({n} tokens)"))   # noqa: E731

    job.step(step, "running", "writing the robustness checks" if sec.get("robust_only") else "writing the code")
    robust = ctx.get("robustness", ()) if sec.get("robust_only") else ()   # main tests first, robustness separately
    user = prompts.section_prompt(lang, head, prior, plan, sec, alpha, ctx.get("analysis_prompt", ""), robust)
    reply = chat(ctx["cfg"], prompts.CODE_SYSTEM, user, seed=ctx["seed"], job=job, on_progress=progress("writing the code"))
    ctx["convo"].add(f"{key}_code", prompts.CODE_SYSTEM, user, reply)
    body = _clean_body(codegen.extract_code(reply), lang)
    problem, log_text = "", ""
    for attempt in range(1, n_max + 1):
        job.check_stop()
        if lang == "python":
            body, fixed = codegen.autofix_python(body)
            if fixed:
                job.say(f"{sec['title']}: fixed stray indentation in the model's code")
        if sec.get("kind") == "prepare":
            body = _with_dataset_guard(body, lang)
        if sec.get("kind") in ("prepare", "eda", "eda_extra") and re.search(r"\b(record_result|record_robustness|lasda_result)\b", body):
            problem = ("Do not record results (record_result, record_robustness) in the data preparation or the exploratory "
                       "analysis: those are only for hypothesis tests. Save tables with save_table and figures instead.")
            log_text = ""
            job.say(f"{sec['title']}, attempt {attempt}: {problem}")
            if attempt == n_max:
                break
            user = prompts.section_repair_prompt(lang, head, prior, plan, sec, body, problem, "", alpha, robust)
            reply = chat(ctx["cfg"], prompts.REPAIR_SYSTEM, user, seed=ctx["seed"] + attempt, job=job)
            body = _clean_body(codegen.extract_code(reply), lang)
            continue
        bad = codegen.forbidden_calls(lang, body)
        if bad:
            problem = ("The code uses calls a LASDA analysis may not use: " + ", ".join(bad) +
                       ". Remove them; the analysis only reads the loaded data and writes outputs.")
            log_text = ""
        elif codegen.swallowed_errors(lang, body) and not sec.get("robust_only"):
            # (allowed in robustness checks: a check that errors records nothing, so it cannot fake a result)
            problem = ("The code catches errors (try/except or tryCatch), which hides failures. Remove the error "
                       "handling and write code that works directly.")
            log_text = ""
        else:
            banner = _banner(lang, sec["title"])
            script.write_text(head + prior + banner + body, encoding="utf-8")
            shutil.copy2(script, ctx["log_dir"] / f"{key}_attempt_{attempt}.{ext}")
            shutil.rmtree(work / "output", ignore_errors=True)
            job.step(step, detail=f"running the {'robustness checks' if sec.get('robust_only') else 'code'} (attempt {attempt} of {n_max})")
            ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], ctx["timeout"])
            (ctx["log_dir"] / f"{key}_attempt_{attempt}_log.txt").write_text(log_text, encoding="utf-8")
            if ran:
                problems = _section_problems(work, sec)
                if not problems:
                    job.step(step, "done", f"{attempt} attempt{'s' if attempt > 1 else ''}")
                    return banner + _with_summary(body, sec, lang), True, "", attempt
                problem = "The section ran but: " + " ".join(problems)
            else:
                offset = len((head + prior + banner).splitlines())
                problem = "The script stopped with an error." + _locate_error(log_text, offset, body, lang)
        job.say(f"{sec['title']}, attempt {attempt}: {problem.splitlines()[0]}")
        if attempt == n_max:
            break
        if attempt == n_max - 1 and sec.get("hyp"):
            # Last chance: a working test matters more than a chart, so drop figures from this section
            problem += ("\nTHIS IS THE LAST ATTEMPT: rewrite the section WITHOUT any figures or plots. Only prepare the "
                        "data, run the test, call record_result and save the model table.")
        user = prompts.section_repair_prompt(lang, head, prior, plan, sec, body, problem, _tail(log_text, 40), alpha, robust)
        reply = chat(ctx["cfg"], prompts.REPAIR_SYSTEM, user, seed=ctx["seed"] + attempt, job=job,   # new seed: no identical retry
                     on_progress=progress(f"fixing the code (attempt {attempt + 1})"))
        ctx["convo"].add(f"{key}_repair_{attempt}", prompts.REPAIR_SYSTEM, user, reply)
        body = _clean_body(codegen.extract_code(reply), lang)
    job.step(step, "failed", f"not analysed after {n_max} attempts")
    return body, False, problem, n_max


GUARDS = {
    "python": 'assert "analysis_data" in globals(), "The prepared dataset must be a data frame named analysis_data"',
    "r": 'if (!exists("analysis_data")) stop("The prepared dataset must be a data frame named analysis_data")',
}


def library_call(h, language, robustness):
    """The LASDA library call for one hypothesis (built from the approved plan; no model involved)."""
    checks = [k for k in robustness if k != "multiple_testing"]
    if language == "python":
        val = lambda v: repr(v) if v else "None"   # noqa: E731
        return (f'lasda_test("{h["id"]}", "{h["model"]}", analysis_data, outcome={h["dependent_variable"]!r}, '
                f'predictors={h["independent_variables"]!r}, controls={h["controls"]!r}, moderator={val(h.get("moderator"))}, '
                f'mediator={val(h.get("mediator"))}, cluster={val(h.get("cluster_variable"))}, '
                f'second={val(h.get("paired_with"))}, robustness={checks!r})\n')
    vec = lambda xs: "c(" + ", ".join(f'"{x}"' for x in xs) + ")"   # noqa: E731
    val = lambda v: f'"{v}"' if v else "NULL"                        # noqa: E731
    return (f'lasda_test("{h["id"]}", "{h["model"]}", analysis_data, outcome = "{h["dependent_variable"]}", '
            f'predictors = {vec(h["independent_variables"])}, controls = {vec(h["controls"])}, '
            f'moderator = {val(h.get("moderator"))}, mediator = {val(h.get("mediator"))}, '
            f'cluster = {val(h.get("cluster_variable"))}, second = {val(h.get("paired_with"))}, robustness = {vec(checks)})\n')


def _item_body(kind, x, language):
    """The library call for a descriptive, explore or predictive item, with its one-line summary."""
    mark = prompts.SUMMARY_MARK[language]
    if language == "python":
        val = lambda v: repr(v) if v else "None"   # noqa: E731
        call = {"descriptive": f'lasda_describe("{x["id"]}", analysis_data, {x["variables"]!r}, group_by={val(x.get("group_by"))}, '
                               f'time_var={val(x.get("time_var"))})',
                "explore": f'lasda_explore("{x["id"]}", "{x.get("kind")}", analysis_data, {x["variables"]!r}, outcome={val(x.get("outcome"))})',
                "predictive": f'lasda_forecast("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {val(x.get("time_var"))}, '
                              f'horizon={x.get("horizon") or None}, agg={x.get("agg", "sum")!r})' if x.get("kind") == "forecast" else
                              f'lasda_predict("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {x["variables"]!r}, '
                              f'time_var={val(x.get("time_var"))})'}[kind]
    else:
        vec = "c(" + ", ".join(f'"{v}"' for v in x["variables"]) + ")"
        val = lambda v: f'"{v}"' if v else "NULL"   # noqa: E731
        call = {"descriptive": f'lasda_describe("{x["id"]}", analysis_data, {vec}, group_by = {val(x.get("group_by"))}, '
                               f'time_var = {val(x.get("time_var"))})',
                "explore": f'lasda_explore("{x["id"]}", "{x.get("kind")}", analysis_data, {vec}, outcome = {val(x.get("outcome"))})',
                "predictive": f'lasda_forecast("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {val(x.get("time_var"))}, '
                              f'horizon = {x.get("horizon") or "NULL"}, agg = "{x.get("agg", "sum")}")' if x.get("kind") == "forecast" else
                              f'lasda_predict("{x["id"]}", analysis_data, {val(x.get("outcome"))}, {vec}, '
                              f'time_var = {val(x.get("time_var"))})'}[kind]
    if kind == "descriptive":
        what = ("Describes " + ", ".join(x["variables"][:6]) + (f" by {x['group_by']}" if x.get("group_by") else "")
                + (f" over {x['time_var']}" if x.get("time_var") else ""))
    elif kind == "predictive" and x.get("kind") == "forecast":
        what = (f"Forecasts {x.get('outcome')} ({x.get('agg', 'sum')} per period of {x.get('time_var')}) for the coming periods, "
                "tested on held-out recent periods against a seasonal naive baseline")
    elif kind == "predictive":
        what = (f"Predicts {x.get('outcome')} for unseen cases (held-out test set"
                + (f" of the latest cases by {x['time_var']}" if x.get("time_var") else "")
                + "), compared with a baseline, with leakage checks")
    else:
        what = {"associations": "Finds the strongest associations, checked in two halves of the data",
                "segments": "Finds segments (clusters) of similar cases", "anomalies": "Finds unusual cases",
                "drivers": f"Ranks what drives {x.get('outcome')} (Shapley share of explained variance)"}[x["kind"]]
    return f"{mark} Summary: {what} (LASDA library; {x['question']}).\n{call}\n"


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
    ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], ctx["timeout"])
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


def decide(plan, results, alpha, failed=None, holm=False):
    failed = failed or {}
    out = []
    for h in plan["hypotheses"]:
        rows = [r for r in results if str(r.get("hypothesis_id", "")).strip() == h["id"]]
        main_rows = [r for r in rows if not codegen.is_robustness(r)]
        main = main_rows[0] if main_rows else {}
        p, est = main.get("p_value"), main.get("estimate")
        d = h["expected_direction"]
        if h["id"] in failed:
            decision = "Not analysed (the code for this test failed)"
        else:
            decision = _decision(p, est, d, alpha)
        checks = []
        for r in rows:
            if codegen.is_robustness(r):
                rp, re_ = r.get("p_value"), r.get("estimate")
                agrees = None
                if rp is not None and p is not None:
                    agrees = (rp < alpha) == (p < alpha) and not (re_ is not None and est is not None and re_ * est < 0)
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
    if holm:
        tested = [x for x in out if x["p_value"] is not None and not x["decision"].startswith("Not analysed")]
        m, running = len(tested), 0.0
        for i, x in enumerate(sorted(tested, key=lambda x: x["p_value"])):
            running = max(running, min(1.0, (m - i) * x["p_value"]))
            x["holm_p"] = running
            x["holm_decision"] = _decision(running, x["estimate"], x["expected_direction"], alpha)
    return out


def _decision(p, est, d, alpha):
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


def _write_readme(rep, language, meta, decisions):
    run = {"python": "python analysis.py   (install the packages in requirements.txt first)",
           "r": "Rscript analysis.R   (needs the readxl and haven packages for Excel / SPSS / Stata files; glmnet and ranger for predictive items)",
           "stata": "do analysis.do   (Stata 16 or newer)"}[language]
    lines = [
        "# Replication package", "",
        f"Created by LASDA {meta['lasda_version']} on {meta['date']} with {meta['model']}.", "",
        "## How to rerun", "",
        f"1. Put the original data files in one folder and set `DATA_DIR` at the top of `{meta['script']}` to it",
        "   (or set the environment variable `LASDA_DATA_DIR`).",
        f"2. From this folder run: `{run}`",
        "3. The results are written to `output/` (hypothesis_results.csv, tables/, figures/).", "",
        f"Random seed: {meta['seed']}. Significance level: {meta['alpha']}. Software: {meta['versions'] or meta['language']}.", "",
        "## Files", "",
        f"- `{meta['script']}`: the complete analysis, exactly as LASDA ran it",
        "- `prepare_data.*`: only the data preparation and exploratory analysis; it writes `output/analysis_data.csv`",
        "- `analysis_plan.json`: the analysis plan the researcher approved",
        "- `LASDA_<name>_Analysis_Info_<date>.docx`: every input of this analysis; load it in LASDA to run it again",
        "- `researcher_brief.json`: the researcher's hypotheses and instructions exactly as entered, and when the plan was approved",
        "- `output/`: results produced by the script",
        "- `lasda_log/`: every code attempt, its run log, and every prompt and model reply", "",
        "## Results", "",
        "| Hypothesis | Test | Estimate | p | Decision |", "|---|---|---|---|---|",
    ]
    for d in decisions:
        lines.append(f"| {d['id']} | {d['test']} | {fmt(d['estimate'])} | {fmt(d['p_value'], p=True)} | {d['decision']} |")
    lines += ["", "The code was written by a language model and checked only by running it. Review it before relying "
              "on the results."]
    (rep / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_requirements(rep, py):
    script = next((p.read_text(encoding="utf-8", errors="ignore") for p in rep.glob("analysis.py")), "")
    pkgs = ANALYSIS_PACKAGES + (["scikit-learn"] if "lasda_predict(" in script else []) + \
        (["pyarrow"] if "read_parquet" in script else [])
    code = ("import importlib.metadata as m\n"
            f"for p in {pkgs!r}:\n"
            "    try: print(f'{p}=={m.version(p)}')\n"
            "    except m.PackageNotFoundError: pass\n")
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60)
        (rep / "requirements.txt").write_text(r.stdout, encoding="utf-8")
    except Exception:
        (rep / "requirements.txt").write_text("\n".join(pkgs) + "\n", encoding="utf-8")
