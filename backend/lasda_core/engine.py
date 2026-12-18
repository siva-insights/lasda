"""A LASDA run: plan -> (user approves) -> write code -> run -> repair until it works -> report + replication package."""
import ast
import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import analysis_info, codegen, prompts
from .config import ANALYSIS_PACKAGES, LASDA_VERSION
from .env_manager import analysis_python, rscript_path, stata_path
from .jobs import StopRequested
from .llm import LLMConfig, chat, chat_json, warm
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
        })
    for h in hyps:  # a variable listed as both predictor and control enters the model twice
        h["controls"] = [c for c in h["controls"] if c not in h["independent_variables"]]
    figures = plan.get("figures") or []
    if isinstance(figures, str):
        figures = [figures]
    return {
        "title": str(plan.get("title") or "Data analysis report").strip(),
        "data_preparation": _text(plan.get("data_preparation")),
        "descriptives": _text(plan.get("descriptives")),
        "hypotheses": hyps,
        "figures": [str(f) for f in figures],
    }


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
    if isinstance(v, list):
        return "\n".join(f"{i}. {s}" for i, s in enumerate(v, 1))
    return str(v or "").strip()


def plan_warnings(plan, prof):
    """Variables the plan names that are not in the data (matched case-insensitively and fixed when possible)."""
    names = all_column_names(prof)
    lower = {n.lower(): n for n in names}
    warnings = []
    for h in plan["hypotheses"]:
        for field in ("dependent_variable", "independent_variables", "controls"):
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
    if not plan["hypotheses"]:
        warnings.append("The plan has no hypotheses. Add at least one before approving.")
    return warnings


def make_plan(job, cfg: LLMConfig, prof, hypotheses, instructions, language, alpha, seed, include_samples):
    """The writing model drafts the plan (statistical reasoning in plain words)."""
    data_text = profile_for_prompt(prof, include_samples)
    job.define_steps([("plan", f"Drafting the analysis plan with {cfg.describe()}")])
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(cfg, prompts.PLAN_SYSTEM, prompts.plan_prompt(data_text, hypotheses, instructions, language, alpha),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    plan = normalize_plan(raw, exploratory=not hypotheses.strip())
    warnings = plan_warnings(plan, prof)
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


def run_analysis(job, cfg: LLMConfig, prof, plan, language, alpha, seed, instructions, include_samples,
                 stata_user_path=None, max_attempts=4, timeout=1800, brief=None, info_config=None, writer=None):
    """cfg is the code model; writer (default: the same model) drafts the report text."""
    writer = writer or cfg
    tool = _tool(language, stata_user_path)
    info_config = info_config or {}
    names = analysis_info.file_names(info_config.get("analysis_name"))
    run_dir = _run_dir(prof["folder"], names["folder"])
    brief = brief or {"hypotheses": "", "instructions": instructions, "approved_at": None}
    rep = run_dir / "replication"
    log_dir = rep / "lasda_log"
    convo = _Conversation(log_dir / "prompts_and_replies.jsonl")
    models = cfg.describe() if writer.describe() == cfg.describe() else f"{cfg.describe()} for code and {writer.describe()} for writing"
    (rep / "analysis_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    # The researcher's own words, exactly as entered, with the approval time: they go into the report verbatim
    (rep / "researcher_brief.json").write_text(json.dumps({
        "hypotheses_as_entered": brief.get("hypotheses", ""), "general_instructions_as_entered": brief.get("instructions", ""),
        "plan_approved_at": brief.get("approved_at"), "model": models, "analysis_language": codegen.LANG_LABEL[language],
        "significance_level": alpha, "seed": seed, "example_rows_shared_with_model": bool(include_samples),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    job.say(f"Output folder: {run_dir}")

    hyps = plan["hypotheses"]
    job.define_steps([("prepare", f"Loading {cfg.describe()}"), ("setup", "Data preparation and descriptive statistics")]
                     + [(h["id"], f"Hypothesis {h['id']}") for h in hyps]
                     + [("final", "Running the finished script from a clean start"), ("text", "Writing the report text"),
                        ("report", "Building the Word report and replication package")])

    # Load the code model now (and the writing model in the background) so no step waits for a model to load
    job.step("prepare", "running")
    if cfg.provider == "ollama":
        chat(cfg, "Reply with OK.", "OK", job=job)
    if writer.describe() != cfg.describe():
        warm(writer)
    job.step("prepare", "done")

    head = codegen.header(language, prof, models, seed, alpha)
    script = rep / f"analysis.{codegen.EXT[language]}"
    ctx = {"job": job, "cfg": cfg, "language": language, "head": head, "plan": plan, "alpha": alpha, "seed": seed,
           "log_dir": log_dir, "tool": tool, "timeout": timeout, "convo": convo, "max_attempts": max_attempts}

    # 1. Data preparation + descriptives: every hypothesis builds on it
    setup_sec = {"key": "setup", "title": "Data preparation and descriptive statistics", "hyp": None}
    setup_code, ok, problem, attempts = _section(ctx, setup_sec, "")
    if not ok:
        job.step("setup", "failed", problem.splitlines()[0])
        raise RuntimeError(f"The data preparation code failed after {attempts} attempts: {problem}\nEvery attempt and "
                           f"its log are in {log_dir}. Try a stronger code model, or simplify the data preparation.")

    # 2. Hypotheses: independent of each other, so they are written, run and repaired in parallel
    workers = 1 if language == "stata" else (2 if cfg.is_local else 4)
    accepted, failed = {}, {}

    def one(h):
        sec = {"key": h["id"], "title": f"Hypothesis {h['id']}", "hyp": h}
        try:
            return h["id"], _section(ctx, sec, setup_code)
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
    if len(failed) == len(hyps):
        first = next(iter(failed.values()), "")
        raise RuntimeError(f"No hypothesis could be tested automatically ({first.splitlines()[0] if first else 'unknown'}). "
                           f"Every attempt and its log are in {log_dir}. Try a stronger code model.")

    # Final clean run of the finished script, so every output comes from exactly the code in the package
    job.step("final", "running")
    script.write_text(head + setup_code + "".join(accepted[h["id"]] for h in hyps if h["id"] in accepted), encoding="utf-8")
    shutil.rmtree(rep / "output", ignore_errors=True)
    ran, log_text = codegen.run_script(job, language, script, tool, timeout)
    (log_dir / "final_run_log.txt").write_text(log_text, encoding="utf-8")
    if not ran:
        job.step("final", "failed")
        raise RuntimeError("The finished script failed on its final clean run. See " + str(log_dir / "final_run_log.txt"))
    job.step("final", "done")
    results = codegen.read_results(rep) or []

    # 3. Narrative (writing model)
    job.step("text", "running", f"with {writer.describe()}")
    tables = _read_tables(rep)
    decisions = decide(plan, results, alpha, failed)
    results_text = _results_text(plan, decisions)
    tables_text = "\n\n".join(f"Table {t['name']}:\n" + _table_text(t["rows"][:16]) for t in tables[:12])
    data_summary = profile_for_prompt(prof, include_samples=False, max_cols=60)
    user = prompts.narrative_prompt(plan, results_text, tables_text, data_summary, instructions, alpha)
    try:
        narrative, reply = chat_json(writer, prompts.NARRATIVE_SYSTEM, user, seed=seed, job=job,
                                     on_progress=lambda n: job.step("text", detail=f"{n} tokens written"))
        convo.add("narrative", prompts.NARRATIVE_SYSTEM, user, reply)
        job.step("text", "done", "")
    except StopRequested:
        raise
    except Exception as e:  # the numbers stand on their own; a report without prose is still useful
        job.step("text", "failed", "the report will hold tables only")
        job.say(f"The model could not write the report text ({e}); the report will hold tables only.")
        narrative = {}

    allowed = _allowed_numbers(results, tables, prof, alpha, seed)

    # 4. Report + package
    job.step("report", "running")
    versions = codegen.runtime_versions(language, tool)
    meta = {"model": models, "language": codegen.LANG_LABEL[language], "versions": versions,
            "alpha": alpha, "seed": seed, "attempts": attempts, "lasda_version": LASDA_VERSION,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "folder": prof["folder"],
            "script": script.name, "local": cfg.is_local, "brief": brief, "include_samples": include_samples}
    report_path = run_dir / names["report"]
    meta["analysis_name"] = info_config.get("analysis_name") or ""
    unverified = build_report(report_path, plan, prof, decisions, tables, sorted((rep / "output" / "figures").glob("*.png")),
                              narrative, meta, allowed)
    _write_readme(rep, language, meta, decisions)
    if language == "python":
        _write_requirements(rep, tool)
    # The Analysis Info file (all inputs, loadable again) goes next to the report and into the package
    info_path = run_dir / names["info"]
    analysis_info.build(info_path, {**info_config, "plan": plan, "approved_at": brief.get("approved_at")})
    shutil.copy2(info_path, rep / names["info"])
    zip_path = Path(shutil.make_archive(str(run_dir / names["zip"]), "zip", root_dir=rep))
    job.step("report", "done")
    return {
        "run_dir": str(run_dir), "report": str(report_path), "replication_dir": str(rep), "info": str(info_path),
        "replication_zip": str(zip_path), "script": str(script), "attempts": attempts,
        "decisions": decisions, "unverified_numbers": unverified, "failed": failed,
    }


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
    if not sec.get("hyp"):
        if not (rep / "output" / "tables" / "descriptives.csv").exists():
            return ['The table "descriptives" was not saved (use save_table with the name "descriptives").']
        return []
    hid = sec["hyp"]["id"]
    rows = [r for r in (codegen.read_results(rep) or []) if str(r.get("hypothesis_id", "")).strip() == hid]
    if not rows:
        return [f'No result was recorded for {hid}. Call record_result("{hid}", ...) with numbers.']
    if rows[0].get("estimate") is None and rows[0].get("p_value") is None:
        return [f"The first result recorded for {hid} has neither an estimate nor a p-value (pass numbers, not text)."]
    return []


def _section(ctx, sec, prior):
    """Write one section, run header + prior code + it in the section's own folder, and repair it until it works.
    Returns (code with banner, ok, last problem, attempts)."""
    job, lang, head, plan, alpha = ctx["job"], ctx["language"], ctx["head"], ctx["plan"], ctx["alpha"]
    key, ext, n_max = sec["key"], codegen.EXT[lang], ctx["max_attempts"]
    work = ctx["log_dir"] / "work" / key          # own folder: sections can run side by side
    work.mkdir(parents=True, exist_ok=True)
    script = work / f"analysis.{ext}"
    progress = lambda what: (lambda n: job.step(key, detail=f"{what} ({n} tokens)"))   # noqa: E731

    job.step(key, "running", "writing the code")
    user = prompts.section_prompt(lang, head, prior, plan, sec, alpha)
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
        bad = codegen.forbidden_calls(lang, body)
        if bad:
            problem = ("The code uses calls a LASDA analysis may not use: " + ", ".join(bad) +
                       ". Remove them; the analysis only reads the loaded data and writes outputs.")
            log_text = ""
        elif codegen.swallowed_errors(lang, body):
            problem = ("The code catches errors (try/except or tryCatch), which hides failures. Remove the error "
                       "handling and write code that works directly.")
            log_text = ""
        else:
            banner = _banner(lang, sec["title"])
            script.write_text(head + prior + banner + body, encoding="utf-8")
            shutil.copy2(script, ctx["log_dir"] / f"{key}_attempt_{attempt}.{ext}")
            shutil.rmtree(work / "output", ignore_errors=True)
            job.step(key, detail=f"running the code (attempt {attempt} of {n_max})")
            ran, log_text = codegen.run_script(job, lang, script, ctx["tool"], ctx["timeout"])
            (ctx["log_dir"] / f"{key}_attempt_{attempt}_log.txt").write_text(log_text, encoding="utf-8")
            if ran:
                problems = _section_problems(work, sec)
                if not problems:
                    job.step(key, "done", f"{attempt} attempt{'s' if attempt > 1 else ''}")
                    return banner + body, True, "", attempt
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
        user = prompts.section_repair_prompt(lang, head, prior, plan, sec, body, problem, _tail(log_text, 40), alpha)
        reply = chat(ctx["cfg"], prompts.REPAIR_SYSTEM, user, seed=ctx["seed"] + attempt, job=job,   # new seed: no identical retry
                     on_progress=progress(f"fixing the code (attempt {attempt + 1})"))
        ctx["convo"].add(f"{key}_repair_{attempt}", prompts.REPAIR_SYSTEM, user, reply)
        body = _clean_body(codegen.extract_code(reply), lang)
    job.step(key, "failed", f"not analysed after {n_max} attempts")
    return body, False, problem, n_max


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


def decide(plan, results, alpha, failed=None):
    failed = failed or {}
    out = []
    for h in plan["hypotheses"]:
        rows = [r for r in results if str(r.get("hypothesis_id", "")).strip() == h["id"]]
        main = rows[0] if rows else {}
        p, est = main.get("p_value"), main.get("estimate")
        d = h["expected_direction"]
        if h["id"] in failed:
            decision = "Not analysed (the code for this test failed)"
        elif p is None:
            decision = "Inconclusive (no p-value)"
        elif p < alpha:
            if d == "positive" and est is not None and est < 0 or d == "negative" and est is not None and est > 0:
                decision = "Not supported (significant, opposite direction)"
            elif d == "none":
                decision = "Significant"
            else:
                decision = "Supported"
        else:
            decision = "Not significant" if d == "none" else "Not supported"
        out.append({"id": h["id"], "statement": h["statement"], "test": main.get("test") or h["test"],
                    "expected_direction": d, "estimate": est, "std_error": main.get("std_error"),
                    "statistic": main.get("statistic"), "df": main.get("df"), "p_value": p,
                    "ci_lower": main.get("ci_lower"), "ci_upper": main.get("ci_upper"), "n": main.get("n"),
                    "effect_size": main.get("effect_size"), "effect_size_name": main.get("effect_size_name", ""),
                    "note": main.get("note", ""), "decision": decision, "all_rows": rows})
    return out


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
                except (TypeError, ValueError):
                    pass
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
           "r": "Rscript analysis.R   (needs the readxl and haven packages for Excel / SPSS / Stata files)",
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
    code = ("import importlib.metadata as m\n"
            f"for p in {ANALYSIS_PACKAGES!r}:\n"
            "    try: print(f'{p}=={m.version(p)}')\n"
            "    except m.PackageNotFoundError: pass\n")
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60)
        (rep / "requirements.txt").write_text(r.stdout, encoding="utf-8")
    except Exception:
        (rep / "requirements.txt").write_text("\n".join(ANALYSIS_PACKAGES) + "\n", encoding="utf-8")
