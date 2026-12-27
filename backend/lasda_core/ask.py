"""Ask your data: an interactive analysis. The user asks; the model writes a few lines of code; a Python session that
keeps the data (and every variable made so far) runs it; the result comes back as text, tables and charts.

Light on the computer: the model gets a short prompt (the columns, the variables, the question, never the data itself
with a cloud model) and writes plain code; LASDA runs it. Only the code is kept: the timeline of steps becomes one
clean script that reproduces the results.
"""
import ast
import json
import re
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import codegen, formats, llm, profiler
from .config import LASDA_VERSION
from .env_manager import analysis_python
from .jobs import StopRequested, _no_window

SESSIONS = {}
SEED = 42
MARK = "\x1eLASDA "   # the worker's replies start with this; anything else on its output is ignored

# The session: one Python process per Ask session. It reads one JSON request per line ({"code": ...}), runs the code in
# one namespace (like a notebook) and answers with one line: printed text, tables, charts, the error if any, and the
# variables that now exist (so the model knows what earlier steps made).
WORKER = r'''
import ast, base64, io, json, os, sys, traceback
os.environ.setdefault("MPLBACKEND", "Agg")
MARK = "\x1eLASDA "
reply_to = os.fdopen(os.dup(1), "w", encoding="utf-8")
NS = {"__name__": "__main__"}
OUT = []

class _Shown:   # what display() returns: print(display(x)) then prints nothing instead of "None"
    def __repr__(self):
        return ""
    __str__ = __repr__
SHOWN = _Shown()

def _table(obj):
    import pandas as pd
    if isinstance(obj, pd.Series):
        obj = obj.to_frame()
    n = len(obj)
    shown = obj.head(50)
    keep_index = not isinstance(shown.index, pd.RangeIndex)
    if keep_index:
        shown = shown.reset_index()
    def cell(v):
        try:
            if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)):
                return ""
        except Exception:
            pass
        if isinstance(v, float):
            if v == int(v) and abs(v) < 1e15:
                return f"{int(v):,}"
            return f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.4g}"
        if isinstance(v, int) and not isinstance(v, bool):
            return f"{v:,}"
        return str(v)[:200]
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in shown.columns]
    return {"type": "table", "columns": cols[:60], "rows": [[cell(v) for v in r[:60]] for r in shown.itertuples(index=False)],
            "n_rows": n, "n_cols": len(cols)}

def display(*objs):
    for obj in objs:
        try:
            import pandas as pd
            if isinstance(obj, (pd.DataFrame, pd.Series)):
                OUT.append(_table(obj)); continue
        except ImportError:
            pass
        try:
            import matplotlib.figure
            if isinstance(obj, matplotlib.figure.Figure):
                _figure(obj); continue
        except ImportError:
            pass
        OUT.append({"type": "text", "text": repr(obj)[:5000]})
    return SHOWN
NS["display"] = display

def _figure(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    OUT.append({"type": "image", "png": base64.b64encode(buf.getvalue()).decode()})

def _figures():
    if "matplotlib.pyplot" not in sys.modules:
        return
    import matplotlib.pyplot as plt
    for n in plt.get_fignums():
        _figure(plt.figure(n))
    plt.close("all")

def _variables():
    out = []
    for k, v in NS.items():
        if k.startswith("_") or k in ("display", "DATA_DIR", "SEED") or type(v).__name__ in ("module", "function", "type", "builtin_function_or_method"):
            continue
        t = type(v).__name__
        if t == "DataFrame":
            cols = [str(c) for c in v.columns]
            out.append({"name": k, "type": t, "shape": list(v.shape), "columns": cols[:40]})
        elif t == "Series":
            out.append({"name": k, "type": t, "shape": [len(v)]})
        elif t in ("int", "float", "str", "bool"):
            out.append({"name": k, "type": t, "value": repr(v)[:60]})
        else:
            out.append({"name": k, "type": t})
    return out[:60]

for line in sys.stdin:
    req = json.loads(line)
    OUT.clear()
    text, err = io.StringIO(), None
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = text
    try:
        tree = ast.parse(req["code"], "<step>")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, "<step>", "exec"), NS)
        if last is not None:   # a value on the last line is shown, as in a notebook
            value = eval(compile(ast.Expression(last.value), "<step>", "eval"), NS)
            plot_obj = type(value).__module__.startswith("matplotlib") or (isinstance(value, (list, tuple)) and value and type(value[0]).__module__.startswith("matplotlib"))
            if value is not None and value is not SHOWN and not plot_obj:
                display(value)
        _figures()
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            err = "Stopped."
        else:
            tb = traceback.format_exception(type(e), e, e.__traceback__)
            keep = [x for x in tb if "<step>" in x or not x.startswith("  File")][-12:]
            err = "".join(keep).strip()[-4000:]
        try:
            _figures()
        except Exception:
            pass
    finally:
        sys.stdout, sys.stderr = real_out, real_err
    printed = text.getvalue()
    reply_to.write(MARK + json.dumps({"printed": printed[-20000:], "outputs": OUT, "error": err, "variables": _variables()}) + "\n")
    reply_to.flush()
'''

SYSTEM = """You write {lang} code for an interactive data analysis. The data is already loaded, and the code runs in a session that keeps every variable made by earlier steps.
Rules:
- Reply with one ```{fence} code block and nothing else. Its first line is a comment: # Title: <a short title for this step, 2 to 6 words>
- Use pandas, numpy, scipy, statsmodels and matplotlib. Do not read or write files, do not install packages, do not use the internet.
- Use the tables and variables by the names given below. Never make up example data. Join tables only when the question asks for it, on the column they share.
- Show a table with display(table), only the rows that matter. Make at most one chart, with matplotlib, with a title and axis labels.
- End with one sentence that answers the question, printed from the computed values, for example:
  print(f"Answer: {{top_region}} has the highest total sales ({{top_total:,.0f}}).")
- Every number must come from the code; never type a number in yourself."""


def _lang_name(language):
    return "Python" if language == "python" else "R"


# ---------- The session ----------

class Session:
    def __init__(self, folder, files, language="python"):
        self.id = uuid.uuid4().hex[:12]
        self.folder, self.files, self.language = folder, files, language
        self.steps = []          # {"id", "question", "title", "code", "status": ok|failed|pending, "outputs", "printed", "error", "answer", ...}
        self.proc = None
        self.variables = []
        self.lock = threading.Lock()
        self.prof = _profile(folder, files)
        self.tables = _tables(self.prof)
        self.setup = setup_code(self.prof, self.tables, Path(folder))
        self.created = time.time()

    # The worker: started on first use and again after Stop; then the setup and the kept steps run again
    def _start(self, job=None):
        py = analysis_python()
        if not py:
            raise RuntimeError("LASDA's Python environment is not installed. Set it up in the LASDA Helper (Components).")
        self.proc = subprocess.Popen([py, "-I", "-u", "-c", WORKER], cwd=self.folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", **_no_window())
        r = self._send(self.setup, job)
        if r["error"]:
            self.close()
            raise RuntimeError("LASDA could not load the data:\n" + r["error"])
        for s in self.steps:   # in timeline order; an edited or deleted step can change what the later ones show
            if s["status"] == "ok":
                r2 = self._send(s["code"], job)
                s.update(status="failed" if r2["error"] else "ok", error=r2["error"], outputs=r2["outputs"], printed=r2["printed"],
                         answer=_answer(r2["printed"]))
                s["unchecked"] = unchecked_numbers(s["answer"], r2["printed"], r2["outputs"], s["code"])

    def _send(self, code, job=None):
        if job:
            job.check_stop()
            job.procs.add(self.proc)
        try:
            self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.startswith(MARK):
                    r = json.loads(line[len(MARK):])
                    self.variables = r["variables"]
                    return r
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            if job:
                job.procs.discard(self.proc)
        self.close()   # the worker ended: stopped, or it crashed
        if job and job.stop_flag:
            raise StopRequested()
        raise RuntimeError("The Python session ended unexpectedly. Run the step again to start a fresh one.")

    def run(self, code, job=None):
        with self.lock:
            if not self.alive():
                if job:
                    job.set_stage("Starting the Python session and loading the data…")
                self._start(job)
            return self._send(code, job)

    def replay(self, job=None):
        """A fresh session: the setup and every kept step again (after an edit or a delete: later steps may depend on it)."""
        with self.lock:
            self.close()
            self._start(job)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None

    def kept(self):
        return [s for s in self.steps if s["status"] == "ok"]

    def view(self):
        return {"session": self.id, "language": self.language, "tables": [{k: v for k, v in t.items() if k != "_d"} for t in self.tables], "common": common_columns(self.tables),
                "setup": self.setup, "steps": [step_view(s, self) for s in self.steps]}


def step_view(s, session):
    n = next((i + 1 for i, k in enumerate(session.kept()) if k["id"] == s["id"]), None)
    return {k: s.get(k) for k in ("id", "question", "title", "code", "status", "outputs", "printed", "error", "answer", "unchecked", "model", "seconds", "fixed")} | {"n": n}


def _profile(folder, files):
    """The data's description. A file from Step 4 ("prep:<path>") is read from its own folder and called prepared."""
    plain = [f for f in files if not f.startswith("prep:")]
    prof = profiler.profile(folder, plain) if plain else {"folder": folder, "datasets": []}
    for f in files:
        if f.startswith("prep:"):
            p = Path(f[5:])
            extra = profiler.profile(str(p.parent), [p.name])
            for d in extra["datasets"]:
                d["dataset"], d["prep_path"] = "prepared", str(p)
            prof["datasets"] += extra["datasets"]
    bad = [d for d in prof["datasets"] if d.get("error")]
    if bad and len(bad) == len(prof["datasets"]):
        raise RuntimeError("; ".join(f"{d['file']}: {d['error']}" for d in bad))
    return prof


def _tables(prof):
    good = [d for d in prof["datasets"] if not d.get("error")]
    out = []
    for d in good:
        name = "df" if len(good) == 1 else d["dataset"]
        out.append({"name": name, "file": d["file"] if not d.get("prep_path") else "Preprocessed data (Step 4)",
                    "rows": d.get("rows"), "columns": [{"name": c["name"], "kind": c["kind"]} for c in d["columns"]], "_d": d})
    return out


ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$")


def is_date(c):
    """A date column: the profile says so, or all its common values are written as dates (2023-01-31)."""
    if c.get("kind") in ("date", "date (text)"):
        return True
    top = list((c.get("top_values") or {}).keys())
    return c.get("kind") in ("categorical", "text") and bool(top) and all(ISO_DATE.match(str(v)) for v in top)


def common_columns(tables):
    if len(tables) < 2:
        return []
    out = []
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            shared = sorted({c["name"] for c in a["columns"]} & {c["name"] for c in b["columns"]})
            if shared:
                out.append({"tables": [a["name"], b["name"]], "columns": shared})
    return out


def setup_code(prof, tables, folder):
    """Loading the data, written by LASDA (not the model): the same lines start the downloaded script."""
    datasets = [t["_d"] for t in tables]
    L = ["from pathlib import Path", "import random", "import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt"]
    helpers = formats.python_helpers(datasets)
    if helpers.strip():
        L += helpers.strip("\n").splitlines()
    L += ["", f"SEED = {SEED}", "random.seed(SEED); np.random.seed(SEED)", "",
          "# The folder with the data: change this line if you move the data", f"DATA_DIR = Path({codegen._q(str(folder))})"]
    for t in tables:
        d, name = t["_d"], t["name"]
        if d.get("prep_path"):
            path = f"Path({codegen._q(d['prep_path'])})"
            L.append("# The preprocessed data from LASDA Step 4")
        else:
            top, member, _, packed = formats.source(d["file"])
            path = f"DATA_DIR / {codegen._q(top)}"
            if packed:
                path = f"unpack({path}{', ' + codegen._q(member) if member else ''})"
        ext = d["ext"]
        if ext in formats.TEXT:
            enc = "utf-8-sig" if d.get("encoding", "utf-8") == "utf-8" else "latin-1"
            L.append(f"{name} = pd.read_csv({path}, sep={codegen._q(d.get('delimiter', ','))}, encoding={codegen._q(enc)}, low_memory=False)")
        elif ext in formats.EXCEL + (".ods",):
            sh = formats.sheet(d["file"])
            L.append(f"{name} = pd.read_excel({path}, sheet_name={codegen._q(sh) if sh else 0})")
        elif ext == ".dta":
            L.append(f"{name} = pd.read_stata({path}, convert_categoricals=False)")
        elif ext in formats.SPSS + (".por", ".sas7bdat", ".xpt"):
            read = {".por": "read_por", ".sas7bdat": "read_sas7bdat", ".xpt": "read_xport"}.get(ext, "read_sav")
            L += ["import pyreadstat", f"{name}, _meta_{name} = pyreadstat.{read}(str({path}))"]
        elif ext in formats.ARROW:
            L.append(f"{name} = pd.read_{ext[1:]}({path})")
        elif ext in formats.JSON:
            L.append(f"{name} = read_json_table({path})")
        elif ext in formats.R_DATA:
            L.append(f"{name} = read_r_table({path}, {ext == '.rds'})")
        names = [c["name"] for c in d["columns"]]
        if names != [c["original"] for c in d["columns"]]:
            L.append(f"{name}.columns = {names!r}   # clean column names")
        dates = [c["name"] for c in d["columns"] if is_date(c)]
        for c in dates:
            L.append(f'{name}["{c}"] = pd.to_datetime({name}["{c}"], errors="coerce")')
    L.append("try:\n    display\nexcept NameError:   # outside a notebook, tables are printed\n    display = print")
    return "\n".join(L)


# ---------- One question: the model writes the code, the session runs it, one fix if it fails ----------

def _context(session, cloud):
    def told(d, name):   # the setup has already turned date columns into dates
        cols = [dict(c, kind="date (already a pandas datetime)", top_values={}) if is_date(c) else c for c in d["columns"]]
        return dict(d, dataset=name, columns=cols)
    prof = {"datasets": [told(t["_d"], t["name"]) for t in session.tables]}
    parts = ["## Tables (already loaded)", profiler.profile_for_prompt(prof, include_samples=not cloud, max_cols=80).strip()]
    for c in common_columns(session.tables):
        parts.append(f"Tables {c['tables'][0]} and {c['tables'][1]} share the column(s): {', '.join(c['columns'])}")
    table_names = {t["name"] for t in session.tables}
    made = [v for v in session.variables if v["name"] not in table_names]
    if made:
        parts.append("## Variables made by earlier steps")
        for v in made:
            extra = f" shape {v['shape']}" if v.get("shape") else f" = {v['value']}" if v.get("value") else ""
            cols = f"; columns: {', '.join(v['columns'])}" if v.get("columns") else ""
            parts.append(f"- {v['name']} ({v['type']}){extra}{cols}")
    done = session.kept()[-6:]
    if done:
        parts.append("## Earlier steps")
        for i, s in enumerate(done, 1):
            parts.append(f"{i}. {s['title']} (asked: {s['question'][:120]})")
    return "\n".join(parts)


def _title(code, question):
    m = re.search(r"^\s*#\s*Title:\s*(.+)$", code, re.M)
    t = (m.group(1) if m else question).strip().rstrip(".")
    return t[:70] or "Step"


def _answer(printed):
    """The answer line; without one, the last lines the code printed."""
    m = re.findall(r"^Answer:\s*(.+)$", printed or "", re.M)
    if m:
        return m[-1].strip()
    lines = [x for x in (printed or "").strip().splitlines() if x.strip()]
    return "\n".join(lines[-3:])[:600]


NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")


def _numbers(text):
    out = []
    for m in NUM.findall(text or ""):
        try:
            out.append(float(m.rstrip("%").replace(",", "")))
        except ValueError:
            pass
    return out


def unchecked_numbers(answer, printed, outputs, code=""):
    """Numbers in the answer that no computed result shows (the model typed them). Years and small counts in the
    question's words are common; a number counts as computed when a table cell or other printed line has it, at the
    answer's rounding."""
    if not answer:
        return []
    other = "\n".join(x for x in (printed or "").splitlines() if not x.startswith("Answer:"))
    found = _numbers(other)
    for o in outputs:
        if o["type"] == "table":
            for r in o["rows"]:
                found += _numbers(" ".join(r))
    # The answer's print call: numbers written into its text were typed; numbers filled in from {values} were computed
    lits = re.findall(r"print\(\s*f?([\"'])Answer:(.*?)\1", code or "", re.S)
    if lits:
        typed = set()
        for _, lit in lits:
            typed |= set(NUM.findall(re.sub(r"\{[^}]*\}", " ", lit)))
        return [m for m in NUM.findall(answer) if m in typed and not _harmless(m)]
    bad = []
    typed = set()
    for m in NUM.findall(answer):
        try:
            v = float(m.rstrip("%").replace(",", ""))
        except ValueError:
            continue
        decimals = len(m.rstrip("%").split(".")[1]) if "." in m else 0
        close = any(abs(v - f) <= 0.5 * 10 ** -decimals + 1e-9 or (abs(f) >= 1000 and abs(v - f) / abs(f) < 0.005) for f in found)
        if not close and not _harmless(m):
            bad.append(m)
    return bad


def _harmless(m):
    """Small whole numbers and years: words of the question ("top 3", "in 2023"), not results."""
    try:
        v = float(m.rstrip("%").replace(",", ""))
    except ValueError:
        return True
    return "." not in m and not m.endswith("%") and (abs(v) < 13 or 1900 <= v <= 2100)


def _check(code, language):
    hits = codegen.forbidden_calls(language, code)
    if re.search(r"\b(read_csv|read_excel|read_stata|read_parquet|to_csv|to_excel|open)\s*\(", code):
        hits.append("reading or writing files")
    return hits


def ask(job, session_id, question, cfg_dict, mode="auto"):
    session = get(session_id)
    cfg = llm.LLMConfig.from_dict(cfg_dict)
    cloud = cfg.provider != "ollama"
    lang = _lang_name(session.language)
    system = SYSTEM.format(lang=lang, fence=session.language)
    user = _context(session, cloud) + f"\n\n## Question\n{question}"
    t0 = time.time()
    job.set_stage("Thinking…")
    reply = llm.chat(cfg, system, user, job=job, timeout=900, on_progress=lambda n: job.set_stage(f"Writing the code… {n} tokens"))
    code = codegen.extract_code(reply)
    if session.language == "python":
        code, _ = codegen.autofix_python(code)
    step = {"id": uuid.uuid4().hex[:8], "question": question, "title": _title(code, question), "code": code, "model": cfg.model,
            "status": "pending", "outputs": [], "printed": "", "error": None, "answer": "", "fixed": False}
    session.steps.append(step)
    if mode == "manual":
        step["seconds"] = round(time.time() - t0, 1)
        return step_view(step, session)
    _run_step(job, session, step, cfg, system, user)
    step["seconds"] = round(time.time() - t0, 1)
    return step_view(step, session)


def _run_step(job, session, step, cfg=None, system=None, user=None):
    """Run the step's code; with a model, a failed run gets one fix from the real error."""
    for attempt in (0, 1):
        hits = _check(step["code"], session.language)
        if hits:
            r = {"error": "LASDA does not run code that uses: " + ", ".join(sorted(set(hits))) + ". The data is already loaded; work with the tables by name.",
                 "outputs": [], "printed": ""}
        else:
            job.set_stage("Running the code…")
            r = session.run(step["code"], job)
            slip = re.search(r"<(bound method [\w.]+|function [\w.]+|built-in method [\w.]+)", r["printed"] or "")
            if not r["error"] and slip and cfg:   # a method printed instead of its value: usually missing ()
                r = dict(r, error=f"The code printed <{slip.group(1)} ...> instead of a value: call it with () to get the result.")
        step.update(outputs=r["outputs"], printed=r["printed"], error=r["error"], answer=_answer(r["printed"]))
        step["unchecked"] = unchecked_numbers(step["answer"], r["printed"], r["outputs"], step["code"])
        if not r["error"]:
            step["status"] = "ok"
            return
        if attempt or not cfg:
            break
        job.set_stage("Fixing the code…")
        fix = (f"{user}\n\n## Your code\n```{session.language}\n{step['code']}\n```\n\n## It failed with this error\n{r['error'][-2500:]}\n\n"
               "Reply with the whole corrected code block, following the same rules.")
        reply = llm.chat(cfg, system, fix, job=job, timeout=900, temperature=0.4)
        code = codegen.extract_code(reply)
        if session.language == "python":
            code, _ = codegen.autofix_python(code)
        step.update(code=code, title=_title(code, step["question"]), fixed=True)
    step["status"] = "failed"


def run_code(job, session_id, step_id, code, cfg_dict=None):
    """Run a step's code as it is now: a Manual step, or one the user edited. An earlier step changed: the later
    steps may depend on it, so the whole timeline runs again from a fresh session."""
    session = get(session_id)
    step = _step(session, step_id)
    later = [s for s in session.steps[session.steps.index(step) + 1:] if s["status"] == "ok"]
    step["code"] = code
    step["title"] = _title(code, step["question"])
    if later:   # it sits before kept steps: run the whole timeline again, in order, with the new code in its place
        step["status"] = "ok"
        job.set_stage("Running every step again from the start…")
        session.replay(job)
        return session.view()
    if cfg_dict:   # the model's code as it wrote it (Manual mode): one fix from the real error, as in Auto mode
        cfg = llm.LLMConfig.from_dict(cfg_dict)
        system = SYSTEM.format(lang=_lang_name(session.language), fence=session.language)
        _run_step(job, session, step, cfg, system, _context(session, cfg.provider != "ollama") + f"\n\n## Question\n{step['question']}")
    else:   # the user's own edit runs exactly as written
        _run_step(job, session, step)
    return session.view()


def delete_step(job, session_id, step_id):
    session = get(session_id)
    step = _step(session, step_id)
    later = [s for s in session.steps[session.steps.index(step) + 1:] if s["status"] == "ok"]
    session.steps.remove(step)
    if step["status"] == "ok" and later:
        job.set_stage("Running the other steps again from the start…")
        session.replay(job)
    return session.view()


# ---------- The download: one clean script, checked by running it again from the start ----------

def script(session, fmt="py"):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    files = ", ".join(t["file"] for t in session.tables)
    head = [f"Analysis made with LASDA Ask your data ({stamp})",
            f"Data: {files}",
            "How to rerun: install pandas, numpy, scipy, statsmodels and matplotlib; check DATA_DIR below points at the",
            "folder with the data; then run this file from top to bottom. Each numbered step reproduces one result."]
    steps = session.kept()
    if fmt == "ipynb":
        cells = [_md("# " + head[0] + "\n\n" + "\n\n".join(head[1:])), _md("## Setup: packages and data"), _code(session.setup)]
        for i, s in enumerate(steps, 1):
            cells += [_md(f"## {i}. {s['title']}\n\nAsked: {s['question']}"), _code(_strip_title(s["code"]))]
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}, "lasda": {"version": LASDA_VERSION}},
              "nbformat": 4, "nbformat_minor": 5}
        return json.dumps(nb, indent=1)
    L = ["# " + h for h in head] + ["", "# ---- Setup: packages and data ----", session.setup]
    for i, s in enumerate(steps, 1):
        L += ["", "", f"# ---- {i}. {s['title']} ----", f"# Asked: {s['question']}", _strip_title(s["code"])]
    L += ["", "if __name__ == \"__main__\":", "    plt.show()"]
    return "\n".join(L) + "\n"


def _strip_title(code):
    return re.sub(r"^\s*#\s*Title:.*\n?", "", code, count=1, flags=re.M).strip("\n")


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def _fingerprint(r):
    """What a step showed, to compare a fresh run with the session: printed text and tables (charts are left out)."""
    tables = [json.dumps([o["columns"], o["rows"]]) for o in r["outputs"] if o["type"] == "table"]
    return (r["printed"].strip(), tables)


def export(job, session_id, fmt="py"):
    """The script, after one fresh run of the setup and every step: do the numbers come out the same?"""
    session = get(session_id)
    steps = session.kept()
    if not steps:
        raise RuntimeError("There are no steps to download yet.")
    fresh = Session.__new__(Session)
    fresh.__dict__.update(id="check", folder=session.folder, files=session.files, language=session.language, steps=[], proc=None,
                          variables=[], lock=threading.Lock(), prof=session.prof, tables=session.tables, setup=session.setup)
    differ = []
    try:
        for i, s in enumerate(steps, 1):
            job.set_stage(f"Checking that the script reproduces the results: step {i} of {len(steps)}", i / (len(steps) + 1))
            r = fresh.run(s["code"], job)
            if r["error"]:
                differ.append(f"Step {i} ({s['title']}) fails when run from the start: {r['error'].splitlines()[-1][:200]}")
            elif _fingerprint(r) != _fingerprint({"printed": s["printed"], "outputs": s["outputs"]}):
                differ.append(f"Step {i} ({s['title']}) gives different results when run from the start.")
    finally:
        fresh.close()
    name = "lasda_ask_analysis." + ("ipynb" if fmt == "ipynb" else "py")
    return {"filename": name, "content": script(session, fmt), "checked": not differ, "differences": differ}


# ---------- Sessions ----------

def start(folder, files, language="python"):
    if language != "python":
        raise RuntimeError("R comes in a later version of Ask your data; choose Python for now.")
    if not files:
        raise RuntimeError("Choose at least one data file.")
    for s in list(SESSIONS.values()):   # one session at a time: an older one's Python process is closed
        s.close()
    SESSIONS.clear()
    s = Session(folder, files, language)
    SESSIONS[s.id] = s
    return s.view()


def get(session_id):
    s = SESSIONS.get(session_id)
    if not s:
        raise RuntimeError("This Ask session has ended (the helper restarted). Choose the data again to start a new one.")
    return s


def _step(session, step_id):
    for s in session.steps:
        if s["id"] == step_id:
            return s
    raise RuntimeError("That step no longer exists.")


def stop_session(session_id):
    s = SESSIONS.get(session_id)
    if s:
        s.close()
