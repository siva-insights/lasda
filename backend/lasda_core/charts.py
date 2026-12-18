"""Step 5.1: charts asked for in plain words. The code model writes matplotlib code for the request, LASDA runs it
on the cleaned data and the result tables (repairing it until it works), and the charts wait in dashboard/added for
the researcher to choose which go into the Word report. The chart code is kept next to them."""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from . import codegen
from .env_manager import analysis_python
from .llm import chat
from .profiler import profile_for_prompt

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]

SYSTEM = """You are an expert at clear, honest statistical graphics in Python (pandas + matplotlib). You draw exactly
what the researcher asks for from the data you are given, label every axis, and never invent data. Reply with the
code in one fenced code block."""


def _header(run_dir, out_dir):
    data = Path(run_dir) / "data_preparation" / "output" / "analysis_data.csv"
    tables = Path(run_dir) / "analysis" / "output" / "tables"
    return f'''# LASDA chart script (written by the code model from the researcher's request; run by LASDA)
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE = Path({str(data)!r})
TABLES_DIR = Path({str(tables)!r})
OUT = Path({str(out_dir)!r})
OUT.mkdir(parents=True, exist_ok=True)
PALETTE = {PALETTE!r}   # colours that stay distinguishable with colour blindness
plt.rcParams.update({{"axes.prop_cycle": plt.cycler(color=PALETTE), "figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False}})

analysis_data = pd.read_csv(DATA_FILE) if DATA_FILE.exists() else pd.DataFrame()


def table(name):
    """A result table of the analysis (see the list in the prompt), as a DataFrame."""
    return pd.read_csv(TABLES_DIR / f"{{name}}.csv")


_CHARTS = []


def save_chart(fig, title, description):
    """Save one chart. title: shown under it in the report. description: one or two sentences saying what it shows,
    for readers who cannot see it."""
    name = f"chart_{{len(_CHARTS) + 1}}.png"
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _CHARTS.append({{"file": name, "title": str(title), "description": str(description)}})
    (OUT / "charts.json").write_text(json.dumps(_CHARTS, indent=1), encoding="utf-8")


# ---- Charts ----
'''


def _context(run_dir):
    """What the model may draw from: the cleaned data's variables and the result tables (names, columns, first rows)."""
    from .engine import _prepared_profile
    run_dir = Path(run_dir)
    parts = []
    if (run_dir / "data_preparation" / "output" / "analysis_data.csv").exists():
        parts.append("## analysis_data (the cleaned dataset)\n" + profile_for_prompt(_prepared_profile(run_dir / "data_preparation"),
                                                                                   include_samples=False, max_cols=80))
    tdir = run_dir / "analysis" / "output" / "tables"
    if tdir.exists():
        lines = []
        for p in sorted(tdir.glob("*.csv"))[:40]:
            rows = codegen.read_csv_rows(p, max_rows=3)
            if rows:
                lines.append(f"- table(\"{p.stem}\"): columns {', '.join(rows[0][:14])}"
                             + (f"; first row: {', '.join(str(x)[:18] for x in rows[1][:8])}" if len(rows) > 1 else ""))
        if lines:
            parts.append("## Result tables of the analysis (read with table(name))\n" + "\n".join(lines))
    return "\n\n".join(parts) or "(no data)"


def _prompt(header, context, request, code=None, problem=None):
    task = f"""Write the charts the researcher asks for.

## The script header LASDA wrote (runs first; do not repeat it)
```
{header}
```

## Data you can use
{context}

## The researcher's request
{request.strip()}

## Rules
- pandas, numpy and matplotlib only. Make each chart with fig, ax = plt.subplots(...), then call
  save_chart(fig, "<title>", "<what the chart shows, in one or two plain sentences>").
- One save_chart per chart, at most 6 charts. Use only variables and tables listed above, with their exact names.
- Label both axes (with units where known), give every chart a title, keep text readable, and add a legend when
  colours mean something. Use the PALETTE colours. Aggregate before plotting when there are many rows.
- Do not use try/except, do not read other files, and do not show the charts (no plt.show())."""
    if code is None:
        return task + "\n\nReply with only the chart code in one fenced code block."
    return task + f"""

## Your previous code failed
```
{code}
```

## What went wrong
{problem}

Fix it. Reply with the complete corrected chart code in one fenced code block."""


def make_charts(job, cfg, run_dir, request, max_attempts=4, timeout=600):
    """Write, run and repair chart code for the request; the charts join dashboard/added (not yet in the report)."""
    run_dir = Path(run_dir)
    if not request.strip():
        raise RuntimeError("Describe the charts you want first.")
    py = analysis_python()
    if not py:
        raise RuntimeError("LASDA's Python is not installed yet (see Step 1).")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work = run_dir / "dashboard" / "chart_work" / stamp
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    header = _header(run_dir, work / "charts")
    context = _context(run_dir)
    job.define_steps([("write", f"Writing the chart code ({cfg.describe()})"), ("run", "Drawing the charts"),
                      ("save", "Saving the charts")])
    job.step("write", "running")
    reply = chat(cfg, SYSTEM, _prompt(header, context, request), job=job,
                 on_progress=lambda n: job.step("write", detail=f"{n} tokens"))
    code = codegen.extract_code(reply).strip("\n") + "\n"
    job.step("write", "done")
    job.step("run", "running")
    script = work / "charts.py"
    problem = ""
    for attempt in range(1, max_attempts + 1):
        job.check_stop()
        bad = codegen.forbidden_calls("python", code)
        if bad or codegen.swallowed_errors("python", code):
            problem = ("The code uses calls a chart script may not use: " + ", ".join(bad)) if bad else \
                "Remove the try/except: let errors show so they can be fixed."
        else:
            if "---- Charts ----" in code:   # the model repeated the header
                code = code.rsplit("---- Charts ----", 1)[1].lstrip("\n")
            script.write_text(header + code, encoding="utf-8")
            shutil.rmtree(work / "charts", ignore_errors=True)
            job.step("run", detail=f"attempt {attempt} of {max_attempts}")
            ran, log = codegen.run_script(job, "python", script, py, timeout)
            (work / f"run_{attempt}.log").write_text(log, encoding="utf-8")
            made = json.loads((work / "charts" / "charts.json").read_text(encoding="utf-8")) if (work / "charts" / "charts.json").exists() else []
            if ran and made:
                break
            problem = ("The script ran but saved no chart: call save_chart(fig, title, description) for each chart."
                       if ran else "The script stopped with an error:\n" + "\n".join(log.splitlines()[-25:]))
        job.say(f"Charts, attempt {attempt}: {problem.splitlines()[0]}")
        if attempt == max_attempts:
            job.step("run", "failed")
            raise RuntimeError(f"The charts could not be drawn in {max_attempts} attempts. Last problem: {problem}")
        reply = chat(cfg, SYSTEM, _prompt(header, context, request, code, problem), job=job, seed=42 + attempt)
        code = codegen.extract_code(reply).strip("\n") + "\n"
    job.step("run", "done", f"{len(made)} chart(s)")

    job.step("save", "running")
    added = run_dir / "dashboard" / "added"
    added.mkdir(parents=True, exist_ok=True)
    code_file = run_dir / "dashboard" / f"chart_code_{stamp}.py"
    shutil.copy2(script, code_file)
    items = load(run_dir)
    new = []
    for c in made:
        name = f"chart_{stamp}_{re.sub(r'[^a-z0-9]+', '_', c['title'].lower()).strip('_')[:30] or 'chart'}.png"
        shutil.copy2(work / "charts" / c["file"], added / name)
        new.append({"file": name, "title": c["title"], "description": c["description"], "in_report": False,
                    "made_by": cfg.describe(), "request": request.strip(), "code": code_file.name})
    save(run_dir, items + new)
    job.step("save", "done")
    return {"run_dir": str(run_dir), "charts": [{**c, "path": str(added / c["file"])} for c in new],
            "code_file": str(code_file)}


def load(run_dir):
    f = Path(run_dir) / "dashboard" / "added" / "charts.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def save(run_dir, items):
    d = Path(run_dir) / "dashboard" / "added"
    d.mkdir(parents=True, exist_ok=True)
    (d / "charts.json").write_text(json.dumps(items, indent=1), encoding="utf-8")


def listing(run_dir):
    d = Path(run_dir) / "dashboard" / "added"
    return [{**c, "path": str(d / c["file"]), "in_report": c.get("in_report", True)} for c in load(run_dir)
            if (d / c.get("file", "")).exists()]


def select(run_dir, file, in_report=None, remove=False):
    items = load(run_dir)
    if remove:
        (Path(run_dir) / "dashboard" / "added" / file).unlink(missing_ok=True)
        items = [c for c in items if c["file"] != file]
    else:
        for c in items:
            if c["file"] == file:
                c["in_report"] = bool(in_report)
    save(run_dir, items)
    return listing(run_dir)
