"""Step 7: interactive dashboards. The model turns the researcher's instruction into a build plan (charts, filters,
key numbers); the researcher reviews and approves it; LASDA writes dashboard.py from the approved plan (a CONFIG block
plus fixed, tested drawing code); running dashboard.py writes dashboard.html: one file, opens in any browser, works
offline, with the data inside it."""
import json
import re
import pprint
import shutil
from pathlib import Path

from . import codegen, combine, env_manager
from .env_manager import analysis_python
from .llm import chat_json
from .profiler import profile_for_prompt

BUILDER = Path(__file__).resolve().parent / "library" / "lasda_dashboard_builder.py"
TYPES = ("bar", "line", "scatter", "histogram", "box", "pie", "heatmap", "table")
AGGS = ("count", "sum", "mean", "median", "min", "max", "share")
POSITIVE = ("yes", "y", "true", "1", "pass", "passed", "success", "succeeded", "won", "win", "agree", "positive", "completed", "active")

SYSTEM = """You design clear, honest interactive dashboards for researchers and the people they report to. You use
only the variables in the data description, with their exact names, and choose the simplest chart that answers each
need. Reply with one JSON object and nothing else."""

SCHEMA = """{
  "title": "dashboard title",
  "description": "one sentence: who it is for and what it shows",
  "filters": ["exact variable names the viewer can filter by (categories, dates or numbers), at most 5"],
  "kpis": [{"label": "short label", "column": "exact variable name, or empty for the number of rows",
            "agg": "count | sum | mean | median | min | max | share", "value": "only for share: the value counted, e.g. yes"}],
  "charts": [{"title": "chart title", "type": "bar | line | scatter | histogram | box | pie | heatmap | table",
              "x": "exact variable name", "y": "exact variable name or empty", "color": "exact variable name or empty",
              "agg": "count | sum | mean | median | min | max | share", "value": "only for share: the value of y counted",
              "description": "what the chart shows, one sentence"}]
}
A rate or percentage of a category (pass rate, share of women, churn rate) is "share": the % of rows where the column
equals "value" (for a chart, y is that column and x the groups). "count" is the number of rows, never a rate."""


def _levels(col):
    return [str(v) for v in ((col or {}).get("top_values") or {})]


def _share_value(col, asked):
    """The value a share counts: the one asked for if the column has it, else the 'positive' value of a yes/no column."""
    levels = _levels(col)
    if asked is not None and str(asked).strip():
        hit = next((v for v in levels if v.lower() == str(asked).strip().lower()), None)
        return hit if hit is not None else (str(asked).strip() if not levels else None)
    if len(levels) == 2 or (col or {}).get("kind") == "binary":
        return next((v for v in levels if v.lower() in POSITIVE), sorted(levels)[-1] if levels else None)
    return None


def _rate(agg, col, label, cols):
    """A rate asked for as a count (\"pass rate\" = count of passed) is a share of the yes/no column."""
    words = str(label or "").lower()
    if col and agg in ("count", "sum", "mean") and re.search(r"\b(rate|share|percent|percentage|proportion|%)", words) \
            and (cols.get(col) or {}).get("kind") in ("binary", "categorical") and len(_levels(cols.get(col))) == 2:
        return "share", col
    return agg, col


def _prompt(data_text, instruction):
    return f"""Plan an interactive dashboard of this data.

## The data (variable names are final; use them exactly)
{data_text}

## What the researcher wants
{instruction.strip() or "(nothing specific: a clear overview of the most important variables)"}

## Rules
- 3 to 8 charts and 2 to 5 key numbers (kpis), following the researcher's wishes first.
- bar: x = a category (or date), y = a number to summarise with agg (or empty to count rows); color = an optional
  category. line: x = a date or ordered number, y = a number with agg. scatter: x and y both numbers. histogram:
  x = a number. box: y = a number, x = an optional category. pie: x = a category with few values. heatmap: x and y
  two categories (counts). table: the rows themselves (x, y and color are the columns to show).
- filters: the variables a viewer most needs to narrow the view by (e.g. region, year, product).

Reply with JSON in exactly this shape:
{SCHEMA}"""


def _columns(prof, table=""):
    d = (combine.only(prof, table).get("datasets") or [{}])[0]
    return {c["name"]: c for c in d.get("columns", [])}


def _numeric(c):
    return c is not None and c.get("mean") is not None


def normalize_plan(raw, prof):
    """Keep what fits the data: exact variable names, known chart types and summaries. Returns (plan, warnings)."""
    table = str(raw.get("data") or "")
    cols = _columns(prof, table)
    names = {n.lower(): n for n in cols}
    fix = lambda v: names.get(str(v or "").strip().lower(), "")   # noqa: E731
    warnings = []
    plan = {**({"data": table} if table else {}), "title": str(raw.get("title") or "Dashboard").strip()[:120],
            "description": str(raw.get("description") or "").strip()[:300], "filters": [], "kpis": [], "charts": []}
    for f in raw.get("filters") or []:
        v = fix(f)
        c = cols.get(v)
        many = c is not None and not _numeric(c) and "date" not in str(c.get("kind")) and (c.get("n_unique") or 0) > 50
        if v and many:
            warnings.append(f'Filter "{v}" has {c["n_unique"]} different values, too many to tick through; left out.')
        elif v and v not in plan["filters"]:
            plan["filters"].append(v)
        elif not v:
            warnings.append(f'Filter "{f}" is not a variable in the data; left out.')
    plan["filters"] = plan["filters"][:6]
    for k in raw.get("kpis") or []:
        if not isinstance(k, dict):
            continue
        col, agg = fix(k.get("column")), str(k.get("agg") or "count").lower()
        agg = agg if agg in AGGS else "count"
        agg, col = _rate(agg, col, k.get("label"), cols)
        value = _share_value(cols.get(col), k.get("value")) if agg == "share" else None
        if agg == "share" and value is None:
            warnings.append(f'Key number "{k.get("label") or col}": no value of {col} to count; left out.')
            continue
        if agg not in ("count", "share") and not _numeric(cols.get(col)):
            agg, col = "count", ""
        kpi = {"label": str(k.get("label") or (f"{agg} of {col}" if col else "Rows")).strip()[:60], "column": col, "agg": agg}
        if agg == "share":
            kpi["value"] = value
        plan["kpis"].append(kpi)
    plan["kpis"] = plan["kpis"][:6]
    for i, c in enumerate([c for c in raw.get("charts") or [] if isinstance(c, dict)], start=1):
        t = str(c.get("type") or "bar").lower().strip()
        x, y, color = fix(c.get("x")), fix(c.get("y")), fix(c.get("color"))
        agg = str(c.get("agg") or ("mean" if y else "count")).lower()
        agg = agg if agg in AGGS else ("mean" if y else "count")
        problem = None
        if t not in TYPES:
            problem = f"unknown chart type {t}"
        elif t in ("scatter",) and not (_numeric(cols.get(x)) and _numeric(cols.get(y))):
            problem = "a scatter plot needs two number variables"
        elif t == "histogram" and not _numeric(cols.get(x)):
            problem = "a histogram needs a number variable"
        elif t == "box" and not _numeric(cols.get(y or x)):
            problem = "a box plot needs a number variable"
        elif t == "heatmap" and not (x and y):
            problem = "a heatmap needs two category variables"
        elif t not in ("box", "table") and not x:
            problem = "no x variable"
        if t == "box" and not y:
            x, y = "", x
        agg, y = _rate(agg, y, c.get("title"), cols) if y else (agg, y)
        value = _share_value(cols.get(y), c.get("value")) if agg == "share" and y else None
        if agg == "share" and value is None:
            agg = "count" if not _numeric(cols.get(y)) else "mean"
        if t in ("bar", "line", "pie") and y and agg != "share" and not _numeric(cols.get(y)):
            y, agg = "", "count"
        if not y and agg != "count" and t in ("bar", "line", "pie"):
            agg = "count"
        title = str(c.get("title") or "").strip()[:120]
        if problem:
            warnings.append(f'Chart "{title or i}" left out: {problem}.')
            continue
        chart = {"id": f"V{len(plan['charts']) + 1}", "title": title or f"{t} of {y or x}", "type": t,
                 "x": x, "y": y, "color": color, "agg": agg, "description": str(c.get("description") or "").strip()[:300]}
        if agg == "share":
            chart["value"] = value
        plan["charts"].append(chart)
    plan["charts"] = plan["charts"][:10]
    if not plan["charts"]:   # nothing usable: a sensible overview
        nums = [n for n, c in cols.items() if _numeric(c) and not n.endswith("_id") and n != "id"]
        cats = [n for n, c in cols.items() if not _numeric(c) and (c.get("n_unique") or 99) <= 20]
        if cats:
            plan["charts"].append({"id": "V1", "title": f"Rows by {cats[0]}", "type": "bar", "x": cats[0], "y": "",
                                   "color": "", "agg": "count", "description": ""})
        if nums:
            plan["charts"].append({"id": f"V{len(plan['charts']) + 1}", "title": f"Distribution of {nums[0]}",
                                   "type": "histogram", "x": nums[0], "y": "", "color": "", "agg": "count", "description": ""})
        warnings.append("No usable chart in the plan: LASDA added a simple overview.")
    if not plan["kpis"]:
        plan["kpis"] = [{"label": "Rows", "column": "", "agg": "count"}]
    return plan, warnings


def make_plan(job, cfg, run_dir, instruction, seed=42, table=""):
    """7.3: the model drafts the build plan from the researcher's instruction and the data description."""
    from .engine import PREP_DIR, _prepared_profile
    prof = combine.only(_prepared_profile(Path(run_dir) / PREP_DIR), table)
    job.define_steps([("plan", f"Drafting the dashboard plan ({cfg.describe()})")])
    job.step("plan", "running", "waiting for the model")
    raw, _ = chat_json(cfg, SYSTEM, _prompt(profile_for_prompt(prof, include_samples=False, max_cols=80), instruction),
                       seed=seed, job=job, on_progress=lambda n: job.step("plan", detail=f"{n} tokens written"))
    plan, warnings = normalize_plan({**(raw if isinstance(raw, dict) else {}), "data": table}, prof)
    job.step("plan", "done", f"{len(plan['charts'])} charts")
    return {"plan": plan, "warnings": warnings, "variables": list(_columns(prof))}


def check_plan(run_dir, plan):
    from .engine import PREP_DIR, _prepared_profile
    return normalize_plan(plan, _prepared_profile(Path(run_dir) / PREP_DIR))


def write_code(run_dir, plan, instruction=""):
    """7.4: dashboard.py from the approved plan (the CONFIG block is the plan; the drawing code is LASDA's)."""
    run_dir = Path(run_dir)
    d = run_dir / "dashboard"
    d.mkdir(exist_ok=True)
    from .engine import PREP_DIR, data_files
    files = data_files(run_dir / PREP_DIR)
    data = next((f for f in files if f.stem == plan.get("data")), files[0])
    cfg = {**{k: v for k, v in plan.items() if k != "data"}, "instruction": instruction.strip(), "built_with": "LASDA", "data_name": data.name}
    text = BUILDER.read_text(encoding="utf-8")
    text = text.replace("CONFIG = {}  # __CONFIG__", "CONFIG = " + pprint.pformat(cfg, sort_dicts=False, width=110))
    text = text.replace('DATA_FILE = Path("")  # __DATA_FILE__', f"DATA_FILE = Path({str(data)!r})")
    (d / "dashboard.py").write_text(text, encoding="utf-8")
    (d / "dashboard_plan.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return d / "dashboard.py"


def build(job, run_dir, code=None, timeout=600):
    """7.5: run dashboard.py (as written, or as the researcher edited it); it writes dashboard.html."""
    run_dir = Path(run_dir)
    d = run_dir / "dashboard"
    script = d / "dashboard.py"
    if code is not None:
        script.write_text(code.replace("\r\n", "\n"), encoding="utf-8")
    if not script.exists():
        raise RuntimeError("Generate the dashboard code first.")
    bad = codegen.script_forbidden_calls("python", script.read_text(encoding="utf-8"))
    if bad:
        raise RuntimeError("The code uses calls LASDA does not run: " + ", ".join(bad) + ".")
    job.define_steps([("install", "Checking the chart library (plotly; installed once, about 20 MB)"),
                      ("build", "Building dashboard.html")])
    job.step("install", "running")
    env_manager.ensure_dashboard_support()
    job.step("install", "done")
    job.step("build", "running")
    (d / "dashboard.html").unlink(missing_ok=True)
    ran, log = codegen.run_script(job, "python", script, analysis_python(), timeout)
    (d / "build_log.txt").write_text(log, encoding="utf-8")
    html = d / "dashboard.html"
    if not ran or not html.exists():
        job.step("build", "failed")
        raise RuntimeError("The dashboard could not be built.\n\nEnd of the log:\n" + "\n".join(log.splitlines()[-20:]))
    info = json.loads((d / "dashboard_info.json").read_text(encoding="utf-8")) if (d / "dashboard_info.json").exists() else {}
    job.step("build", "done", f"{html.stat().st_size / 1e6:.1f} MB")
    zip_path = _zip(d, run_dir)
    return {"run_dir": str(run_dir), "html": str(html), "script": str(script), "zip": str(zip_path),
            "size_mb": round(html.stat().st_size / 1e6, 1), **info}


def _zip(d, run_dir):
    """Download Dashboard: dashboard.html (open it) and dashboard.py (rebuild or change it), in one zip."""
    import zipfile
    name = f"LASDA_{run_dir.name}_Dashboard.zip"
    dest = d / name
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("dashboard.html", "dashboard.py"):
            if (d / f).exists():
                z.write(d / f, f)
        z.writestr("README.txt", "dashboard.html: open it in any web browser (it works offline; the data is inside it).\n"
                   "dashboard.py: change the CONFIG at the top and run  python dashboard.py  to rebuild dashboard.html\n"
                   "(needs pandas and plotly, and the data file named in DATA_FILE).\n")
    return dest


def reset(run_dir):
    shutil.rmtree(Path(run_dir) / "dashboard", ignore_errors=True)

