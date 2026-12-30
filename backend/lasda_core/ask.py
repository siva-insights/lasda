"""Ask your data: an interactive analysis. The user asks; the model writes a few lines of code; a Python session that
keeps the data (and every variable made so far) runs it; the result comes back as text, tables and charts.

Light on the computer: the model gets a short prompt (the columns, the variables, the question, never the data itself
with a cloud model) and writes plain code; LASDA runs it. Only the code is kept: the timeline of steps becomes one
clean script that reproduces the results.
"""
import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import bigdata, codegen, formats, languages, llm, packages, profiler
from .config import LASDA_VERSION
from .env_manager import analysis_python, rscript_path
from .jobs import StopRequested, _no_window

SESSIONS = {}
SEED = 42
MARK = "\x1eLASDA "   # the worker's replies start with this; anything else on its output is ignored

# The session: one Python process per Ask session. It reads one JSON request per line ({"code": ...}), runs the code in
# one namespace (like a notebook) and answers with one line: printed text, tables, charts, the error if any, and the
# variables that now exist (so the model knows what earlier steps made).
WORKER = r'''
import ast, base64, io, json, os, sys, traceback, warnings
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore", message=".*non-interactive.*")   # plt.show() with no screen: the chart is captured anyway
warnings.filterwarnings("ignore", message="Glyph .* missing from")   # a character no installed font has: drawn as a box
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

# The R session: like the Python one. A request is the code between a line "\036BEGIN" and a line "\036END" (base R
# has no JSON reader); the reply is one JSON line written by the small writer below. Charts go to PNG files that the
# helper reads (base R has no base64 writer).
WORKER_R = r'''
MARK <- "\036LASDA "
.lasda <- new.env()
.lasda$out <- list()
.lasda$dir <- file.path(tempdir(), "lasda_plots")
dir.create(.lasda$dir, showWarnings = FALSE)
.js_str <- function(s) {
  s <- enc2utf8(as.character(s))
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  s <- gsub("[[:cntrl:]]", " ", s)
  paste0("\"", s, "\"")
}
.js <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (!is.null(names(x)) && length(x) > 0) return(paste0("{", paste0(.js_str(names(x)), ":", vapply(x, .js, ""), collapse = ","), "}"))
    return(paste0("[", paste0(vapply(x, .js, ""), collapse = ","), "]"))
  }
  if (length(x) != 1) return(paste0("[", paste0(vapply(as.list(x), .js, ""), collapse = ","), "]"))
  if (is.na(x)) return("null")
  if (is.logical(x)) return(if (x) "true" else "false")
  if (is.numeric(x)) return(format(x, digits = 15, scientific = FALSE))
  .js_str(x)
}
.cell <- function(v) {
  if (length(v) == 0 || is.na(v)) return("")
  if (is.numeric(v)) {
    if (is.finite(v) && v == round(v) && abs(v) < 1e15) return(format(v, big.mark = ",", scientific = FALSE, trim = TRUE))
    if (is.finite(v) && abs(v) >= 1000) return(formatC(v, format = "f", digits = 2, big.mark = ","))
    return(format(signif(v, 4), trim = TRUE))
  }
  substr(as.character(v), 1, 200)
}
.table <- function(x) {
  if (inherits(x, "table") && length(dim(x)) == 1) x <- as.data.frame(x, stringsAsFactors = FALSE)
  else if (inherits(x, "table") || is.matrix(x)) x <- as.data.frame.matrix(x)
  x <- as.data.frame(x)
  n <- nrow(x)
  shown <- utils::head(x, 50)
  rn <- rownames(shown)
  keep_rn <- !is.null(rn) && any(is.na(suppressWarnings(as.integer(rn))))   # labels, not leftover row numbers
  cols <- c(if (keep_rn) "", names(shown))
  rows <- lapply(seq_len(nrow(shown)), function(i) {
    r <- c(if (keep_rn) rn[i], vapply(seq_along(shown), function(j) .cell(shown[[j]][i]), ""))
    as.list(r[seq_len(min(60, length(r)))])
  })
  list(type = "table", columns = as.list(cols[seq_len(min(60, length(cols)))]), rows = rows, n_rows = n, n_cols = length(cols))
}
display <- function(...) {
  for (obj in list(...)) {
    if (is.data.frame(obj) || is.matrix(obj) || inherits(obj, "table")) .lasda$out[[length(.lasda$out) + 1]] <- .table(obj)
    else print(obj)
  }
  invisible(NULL)
}
.lasda$run <- function(code) {   # a function, so its own variables stay out of the user's workspace
  .lasda$out <- list(); .lasda$err <- NULL
  unlink(list.files(.lasda$dir, full.names = TRUE))
  grDevices::png(file.path(.lasda$dir, "plot%03d.png"), width = 7, height = 4.5, units = "in", res = 110)
  printed <- utils::capture.output({
    withCallingHandlers(
      tryCatch({
        for (e in parse(text = code, keep.source = FALSE)) {
          r <- withVisible(eval(e, envir = globalenv()))
          if (r$visible && !is.null(r$value)) display(r$value)
        }
      }, error = function(e) {
        call <- paste(deparse(conditionCall(e)), collapse = " ")
        .lasda$err <- paste0("Error", if (nzchar(call) && call != "NULL" && !startsWith(call, "eval(")) paste0(" in ", call) else "", ": ", conditionMessage(e))
      }),
      warning = function(w) { cat("Warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") },
      message = function(m) { if (!inherits(m, "packageStartupMessage")) cat(conditionMessage(m)); invokeRestart("muffleMessage") })
  }, type = "output")
  while (grDevices::dev.cur() > 1) grDevices::dev.off()
  vars <- list()
  for (nm in setdiff(ls(globalenv()), c("display", "DATA_DIR", "SEED", "MARK"))) {
    obj <- get(nm, envir = globalenv())
    if (is.function(obj)) next
    v <- list(name = nm, type = class(obj)[1])
    if (is.data.frame(obj)) { v$shape <- as.list(dim(obj)); v$columns <- as.list(utils::head(names(obj), 40)) }
    else if (is.atomic(obj) && length(obj) == 1) v$value <- substr(paste(format(obj), collapse = ""), 1, 60)
    else if (is.atomic(obj)) v$shape <- list(length(obj))
    vars[[length(vars) + 1]] <- v
  }
  cat(MARK, .js(list(printed = paste(printed, collapse = "\n"), outputs = .lasda$out, error = .lasda$err, variables = vars,
                     plots = as.list(sort(list.files(.lasda$dir, full.names = TRUE))))), "\n", sep = "")
  flush(stdout())
}
.lasda$con <- file("stdin", open = "r")
repeat {
  .lasda$line <- readLines(.lasda$con, n = 1, warn = FALSE)
  if (length(.lasda$line) == 0) break
  if (.lasda$line != "\036BEGIN") next
  .lasda$code <- character()
  repeat {
    .lasda$l <- readLines(.lasda$con, n = 1, warn = FALSE)
    if (length(.lasda$l) == 0 || .lasda$l == "\036END") break
    .lasda$code <- c(.lasda$code, .lasda$l)
  }
  .lasda$run(.lasda$code)
}
'''

SYSTEM = """You write {lang} code for an interactive data analysis. The data is already loaded, and the code runs in a session that keeps every variable made by earlier steps.
Rules:
- Reply with one ```{fence} code block and nothing else. Its first line is a comment: # Title: <a short title for this step, 2 to 6 words>
- Its second line is a comment: # Why: <one plain sentence: why this method fits the question and these data, e.g. "Welch t-test: two groups whose spread differs">
- Use pandas, numpy, scipy, statsmodels and matplotlib. Do not read or write files, do not install packages, do not use the internet.
- Use the tables and variables by the names given below. Never make up example data. Join tables only when the question asks for it, on the column they share.
- Show a table with display(table), only the rows that matter. Make at most one chart, with matplotlib, with a title and axis labels
  (a boxplot names its boxes with tick_labels=, not labels=).
- End with one sentence that answers the question, printed from the computed values, for example:
  print(f"Answer: {{top_region}} has the highest total sales ({{top_total:,.0f}}).")
- Every number must come from the code; never type a number in yourself."""


SYSTEM_R = """You write R code for an interactive data analysis. The data is already loaded (data.frames), and the code runs in a session that keeps every variable made by earlier steps.
Rules:
- Reply with one ```r code block and nothing else. Its first line is a comment: # Title: <a short title for this step, 2 to 6 words>
- Its second line is a comment: # Why: <one plain sentence: why this method fits the question and these data, e.g. "Welch t-test: two groups whose spread differs">
- Use base R, dplyr and ggplot2; load a package you use with library(). Do not read or write files, do not install packages, do not use the internet.
- Use the tables and variables by the names given below. Never make up example data. Join tables only when the question asks for it, on the column they share.
- Show a table with display(table), only the rows that matter. Make at most one chart (ggplot2, then print it), with a title and axis labels.
- End with one sentence that answers the question, printed from the computed values, for example:
  cat(sprintf("Answer: %s has the highest total sales (%s).\n", top_region, format(round(top_total), big.mark = ",")))
- Every number must come from the code; never type a number in yourself."""


_SCRATCH = []


def _scratch():
    if not _SCRATCH:
        _SCRATCH.append(tempfile.mkdtemp(prefix="lasda_ask_"))
    return _SCRATCH[0]


def _lang_name(language):
    return "Python" if language == "python" else "R"


LARGE_ASK = """
LARGE DATA: {tables} {are} too large to load into memory, so {they} {are} DuckDB tables, not pandas DataFrames, and
every row counts. Get what you need with sql("SELECT ... FROM {first} ..."), which returns a small pandas DataFrame:
- Do the counting, averaging, grouping and filtering in the SQL itself, e.g.
  by_plan = sql("SELECT plan, avg(monthly_spend) AS mean_spend, count(*) AS n FROM {first} GROUP BY plan ORDER BY mean_spend DESC")
- For a model or a chart, select only the columns it needs, and keep text columns as categories (a tenth of the memory):
  d = sql("SELECT monthly_spend, plan FROM {first}"); d["plan"] = d["plan"].astype("category")
- Never SELECT * from a large table without a LIMIT, and never read files."""


def large_rules(session):
    big = [t["name"] for t in session.tables if t["_d"].get("large")]
    if not big:
        return ""
    many = len(big) > 1
    return LARGE_ASK.format(tables=", ".join(big), are="are" if many else "is", they="they" if many else "it", first=big[0])


def system_for(language, reply_language=""):
    base = SYSTEM.format(lang="Python", fence="python") if language == "python" else SYSTEM_R
    rule = languages.instruction(reply_language)
    if rule:   # the reader's language: the step's title, reason and answer sentence; the markers stay as they are
        base += (f"\n- Write the Title, the Why and the Answer sentence in {languages.name(reply_language)}; keep the markers "
                 f"'# Title:', '# Why:' and 'Answer:' in English. {rule}")
        if languages.BY_CODE.get(reply_language, ("", "", "ltr"))[2] == "rtl":   # charts cannot shape right-to-left text
            base += " Keep chart titles and axis labels in English."
    return base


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
        self.large = any(t["_d"].get("large") for t in self.tables)
        if self.large and language != "python":
            raise RuntimeError("This data is too large to load whole, so Ask reads it with DuckDB, piece by piece: choose Python.")
        self.setup = (setup_code if language == "python" else setup_code_r)(self.prof, self.tables, Path(folder))
        self.created = time.time()

    # The worker: started on first use and again after Stop; then the setup and the kept steps run again
    def _start(self, job=None):
        if self.language == "r":
            rs = rscript_path()
            if not rs:
                raise RuntimeError("R was not found on this computer. Install R (cloud.r-project.org), or choose Python.")
            worker = Path(_scratch()) / "lasda_ask_worker.R"
            worker.write_text(WORKER_R, encoding="utf-8")
            cmd = [rs, str(worker)]
        else:
            py = analysis_python()
            if not py:
                raise RuntimeError("LASDA's Python environment is not installed. Set it up in the LASDA Helper (Components).")
            cmd = [py, "-I", "-u", "-c", WORKER]
        self.proc = subprocess.Popen(cmd, cwd=self.folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     env={**os.environ, "LASDA_DUCKDB_MEMORY": bigdata.duckdb_memory()} if self.large else None,
                                     **_no_window())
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
            if self.language == "r":
                self.proc.stdin.write("\x1eBEGIN\n" + code.replace("\r\n", "\n") + "\n\x1eEND\n")
            else:
                self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.startswith(MARK):
                    r = json.loads(line[len(MARK):])
                    for f in r.pop("plots", None) or []:   # R's charts: PNG files
                        p = Path(f)
                        if p.exists() and p.stat().st_size:
                            r["outputs"].append({"type": "image", "png": base64.b64encode(p.read_bytes()).decode()})
                        p.unlink(missing_ok=True)
                    r["printed"] = r.get("printed") or ""
                    r["outputs"] = r.get("outputs") or []
                    r["variables"] = r.get("variables") or []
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
        raise RuntimeError(f"The {_lang_name(self.language)} session ended unexpectedly. Run the step again to start a fresh one.")

    def run(self, code, job=None):
        with self.lock:
            if not self.alive():
                if job:
                    job.set_stage(f"Starting the {_lang_name(self.language)} session and loading the data…")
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
    return {k: s.get(k) for k in ("id", "question", "title", "why", "lang", "code", "status", "outputs", "printed", "error", "answer", "unchecked", "model", "seconds", "fixed", "uploaded")} | {"n": n}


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


CHART_FONTS = ["Arial Unicode MS", "PingFang SC", "Hiragino Sans", "Apple SD Gothic Neo", "Thonburi", "Microsoft YaHei",
               "Yu Gothic", "Malgun Gothic", "Leelawadee UI", "Nirmala UI", "Noto Sans CJK SC", "Noto Sans CJK JP",
               "Noto Sans CJK KR", "Noto Sans Thai"]


def setup_code(prof, tables, folder):
    """Loading the data, written by LASDA (not the model): the same lines start the downloaded script."""
    datasets = [t["_d"] for t in tables]
    L = ["from pathlib import Path", "import random", "import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
         "from scipy import stats",
         "# Fonts for charts in other scripts (Chinese, Japanese, Korean, Thai, ...): those this computer has",
         "from matplotlib import font_manager as _fm",
         f"plt.rcParams['font.family'] = ['DejaVu Sans'] + [f for f in {CHART_FONTS!r} if f in {{x.name for x in _fm.fontManager.ttflist}}]"]
    helpers = formats.python_helpers(datasets)
    if helpers.strip():
        L += helpers.strip("\n").splitlines()
    L += ["", f"SEED = {SEED}", "random.seed(SEED); np.random.seed(SEED)", "",
          "# The folder with the data: change this line if you move the data", f"DATA_DIR = Path({codegen._q(str(folder))})"]
    large = [t for t in tables if t["_d"].get("large")]
    if large:
        L += LARGE_SETUP.splitlines()
    for t in tables:
        d, name = t["_d"], t["name"]
        if d.get("large"):   # every row, never loaded whole
            top = formats.source(d["file"])[0] if not d.get("prep_path") else None
            path = f"Path({codegen._q(d['prep_path'])})" if d.get("prep_path") else f"DATA_DIR / {codegen._q(top)}"
            pairs = [(c["original"], c["name"]) for c in d["columns"]]
            L.append(f"lasda_table({codegen._q(name)}, {path}, {pairs!r}, delimiter={codegen._q(d.get('delimiter', ','))}, "
                     f"encoding={codegen._q(d.get('encoding', 'utf-8'))}, copy={codegen._q(d.get('cache', ''))})")
            continue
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
    if large:   # the smaller tables can be joined with the large ones in SQL, by their names
        L += [f"con.register({codegen._q(t['name'])}, {t['name']})" for t in tables if not t["_d"].get("large")]
    L.append("try:\n    display\nexcept NameError:   # outside a notebook, tables are printed\n    display = print")
    return "\n".join(L)


LARGE_SETUP = """
# ---- Large data: DuckDB reads it piece by piece, so every row is used and memory stays under the cap ----
import os, tempfile
import duckdb
con = duckdb.connect()
con.execute(f"SET memory_limit='{os.environ.get('LASDA_DUCKDB_MEMORY', '3GB')}'")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{Path(tempfile.gettempdir(), 'lasda_duckdb').as_posix()}'")
def lasda_table(name, path, columns, delimiter=',', encoding='utf-8', copy=''):
    \"\"\"A large file as the DuckDB table `name`, with the clean column names: LASDA's compact copy of it if it is on this
    computer, else the file itself.\"\"\"
    q = lambda v: "'" + str(v).replace("'", "''") + "'"
    if copy and Path(copy).exists():
        con.execute(f"ATTACH {q(copy)} AS {name}_copy (READ_ONLY)")
        source = f"{name}_copy.t"
    elif str(path).lower().endswith('.parquet'):
        source = f"read_parquet({q(Path(path).as_posix())})"
    else:
        enc = 'latin-1' if encoding == 'latin1' else 'utf-8'
        source = (f"read_csv({q(Path(path).as_posix())}, delim={q(delimiter)}, header=true, encoding={q(enc)}, sample_size=-1, "
                  "auto_type_candidates=['BIGINT', 'DOUBLE', 'DATE', 'TIMESTAMP', 'VARCHAR'])")
    names = ', '.join(f'"{a}" AS {b}' for a, b in columns)
    con.execute(f"CREATE VIEW {name} AS SELECT {names} FROM {source}")
def sql(query):
    \"\"\"The result of a DuckDB query as a pandas DataFrame (keep it small: summarise in the SQL).\"\"\"
    return con.sql(query).df()"""


def setup_code_r(prof, tables, folder):
    """The R version of the setup: the same data, the same clean column names, dates as dates."""
    datasets = [t["_d"] for t in tables]
    L = [*formats.r_helpers(datasets)]
    L += [f"SEED <- {SEED}", "set.seed(SEED)", "", "# The folder with the data: change this line if you move the data",
          f"DATA_DIR <- {codegen._q(str(folder).replace(chr(92), '/'))}"]
    for t in tables:
        d, name = t["_d"], t["name"]
        if d.get("prep_path"):
            path = codegen._q(d["prep_path"].replace(chr(92), "/"))
            L.append("# The preprocessed data from LASDA Step 4")
        else:
            top, member, _, packed = formats.source(d["file"])
            path = f"file.path(DATA_DIR, {codegen._q(top)})"
            if packed:
                path = f"unpack({path}{', ' + codegen._q(member) if member else ''})"
        ext = d["ext"]
        if ext in formats.TEXT:
            enc = "UTF-8-BOM" if d.get("encoding", "utf-8") == "utf-8" else "latin1"
            L.append(f"{name} <- read.csv({path}, sep = {codegen._q(d.get('delimiter', ','))}, fileEncoding = {codegen._q(enc)}, "
                     "check.names = FALSE, stringsAsFactors = FALSE)")
        elif ext in formats.EXCEL + (".ods",):
            sh = formats.sheet(d["file"])
            L.append(f"{name} <- as.data.frame(readxl::read_excel({path}, sheet = {codegen._q(sh) if sh else 1}))")
        elif ext == ".dta":
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::read_dta({path})))")
        elif ext in formats.SPSS + (".por", ".sas7bdat", ".xpt"):
            read = {".por": "read_por", ".sas7bdat": "read_sas", ".xpt": "read_xpt"}.get(ext, "read_sav")
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::{read}({path})))")
        elif ext in formats.R_DATA:
            L.append(f"{name} <- read_r_table({path})")
        elif ext in formats.ARROW:
            L.append(f"{name} <- as.data.frame(arrow::read_{ext[1:]}({path}))")
        elif ext in formats.JSON:
            L.append(f"{name} <- as.data.frame(jsonlite::fromJSON({path}, flatten = TRUE))")
        names = [c["name"] for c in d["columns"]]
        if names != [c["original"] for c in d["columns"]]:
            L.append(f"names({name}) <- c({', '.join(codegen._q(n) for n in names)})   # clean column names")
        for c in d["columns"]:
            if is_date(c):
                timed = any(":" in str(v) for v in (c.get("top_values") or {}))
                conv = f'as.POSIXct({name}[["{c["name"]}"]], tz = "UTC")' if timed else f'as.Date({name}[["{c["name"]}"]])'
                L.append(f'{name}[["{c["name"]}"]] <- {conv}')
    L.append('if (!exists("display")) display <- function(x) print(x)   # outside LASDA, tables are printed')
    return "\n".join(L)


# ---------- One question: the model writes the code, the session runs it, one fix if it fails ----------

def _context(session, cloud, samples=True):
    def told(d, name):   # the setup has already turned date columns into dates
        kind = "date (already a pandas datetime)" if session.language == "python" else "date (already a Date)"
        cols = [dict(c, kind=kind, top_values={}) if is_date(c) else c for c in d["columns"]]
        return dict(d, dataset=name, columns=cols)
    prof = {"datasets": [told(t["_d"], t["name"]) for t in session.tables]}
    parts = ["## Tables (already loaded)", profiler.profile_for_prompt(prof, include_samples=samples, max_cols=80).strip()]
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


def _why(code):
    """The reason the model recorded for its method (# Why: ...), or ""."""
    m = re.search(r"^\s*#\s*Why:\s*(.+)$", code or "", re.M)
    return m.group(1).strip()[:300] if m else ""


def _answer(printed):
    """The answer line; without one, the last lines the code printed."""
    m = re.findall(r"^Answer:\s*(.+)$", printed or "", re.M)
    if m:
        return m[-1].strip()
    lines = [x for x in (printed or "").strip().splitlines() if x.strip()]
    return "\n".join(lines[-3:])[:600]


NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


def _to_float(m):
    """A number as written: 1,250 (thousands), 3,86 (a decimal comma, as in German or French), 8.25e-05, 45%."""
    t = m.rstrip("%")
    if "," in t and "." not in t and not re.fullmatch(r"-?\d{1,3}(,\d{3})+", t):
        t = t.replace(",", ".")
    return float(t.replace(",", ""))


def _computed(m, found):
    """Is the written number m one of the computed ones, at the precision it is written with? 3,86 and 3.86 are the same;
    8.25e-05 and 0.0000825 too; large numbers within 0.5%."""
    v = _to_float(m)
    t = m.rstrip("%").replace(",", ".") if ("," in m and "." not in m and not re.fullmatch(r"-?\d{1,3}(,\d{3})+%?", m)) else m.rstrip("%")
    if "e" in t.lower():
        return any(f and abs(v - f) <= abs(f) * 0.006 for f in found)
    decimals = len(t.split(".")[1]) if "." in t else 0
    return any(abs(v - f) <= 0.5 * 10 ** -decimals + 1e-9 or (f and abs(f) >= 1000 and abs(v - f) / abs(f) < 0.005)
               or (f and abs(f) < 0.001 and abs(v - f) <= abs(f) * 0.006) for f in found)


def _numbers(text):
    out = []
    for m in NUM.findall(text or ""):
        try:
            out.append(_to_float(m))
        except ValueError:
            pass
    return out


def unchecked_numbers(answer, printed, outputs, code=""):
    """Numbers in the answer that no computed result shows (the model typed them). Years and small counts in the
    question's words are common; a number counts as computed when a table cell or other printed line has it, at the
    answer's rounding."""
    if not answer:
        return []
    answer, printed = languages.ascii_digits(answer), languages.ascii_digits(printed)
    other = "\n".join(x for x in (printed or "").splitlines() if not x.startswith("Answer:"))
    found = _numbers(other)
    for o in outputs:
        if o["type"] == "table":
            for r in o["rows"]:
                found += _numbers(" ".join(r))
    # The answer's print call: numbers written into its text were typed; numbers filled in from {values} were computed
    lines = [x for x in (code or "").splitlines() if "Answer:" in x]
    if lines:   # the strings written on the answer's line(s), without {values} (Python) or %s formats (R)
        typed = set()
        for x in lines:
            for _, lit in re.findall(r"([\"'])(.*?)(?<!\\)\1", x):
                lit = re.sub(r"\{[^}]*\}", " ", lit)
                lit = re.sub(r"%[-+ 0#]*\d*(?:\.\d+)?[sdifeEgGxX%]", " ", lit)
                typed |= set(NUM.findall(lit))
        return [m for m in NUM.findall(answer) if m in typed and not _harmless(m)]
    bad = []
    typed = set()
    for m in NUM.findall(answer):
        try:
            close = _computed(m, found)
        except ValueError:
            continue
        if not close and not _harmless(m):
            bad.append(m)
    return bad


def _harmless(m):
    """Small whole numbers and years: words of the question ("top 3", "in 2023"), not results."""
    try:
        v = _to_float(m)
    except ValueError:
        return True
    return "." not in m and not m.endswith("%") and (abs(v) < 13 or 1900 <= v <= 2100)


FILES = {"python": r"\b(read_csv|read_excel|read_stata|read_parquet|read_spss|read_sas|to_csv|to_excel|to_parquet|open)\s*\(",
         "r": r"\b(read\.csv|read\.table|read_csv|read_excel|read_dta|read_sav|readRDS|readLines|fromJSON|write\.csv|write\.table|saveRDS|writeLines|sink|file)\s*\("}
BASIC = {"python": {"pandas", "numpy", "matplotlib", "scipy", "statsmodels"}, "r": {"dplyr", "ggplot2"}}


DUCK_FILES = r"(?i)\b(read_csv\w*|read_parquet|read_json\w*|parquet_scan)\s*\(|\b(ATTACH|INSTALL|COPY|EXPORT)\b"


def _check(code, language, allow_files=False):
    """Why the code may not run ([] = it may). The model's code works on the loaded tables; uploaded code may read files."""
    hits = codegen.forbidden_calls(language, code)
    if not allow_files and (re.search(FILES[language], code) or re.search(DUCK_FILES, code)):
        hits.append("reading or writing files")
    return hits


EXPLAIN_SYSTEM = """You explain one step of a data analysis to a student or researcher who is not a statistician.
Use only what is given: the question, the reason recorded for the method, the code and its output. Never invent numbers:
every number you write must appear in the output. Answer in plain words, in at most 150 words, without code.
- Say why this method fits (use the recorded reason; if there is none, say what the code does and that its reason was not recorded).
- Say what the result means in everyday words, with its size and how sure it is.
- Say what it cannot show, e.g. "it shows that the two groups differ, not that sleep causes the higher scores: other
  things, such as study time, may explain both".
- A p-value is not a confidence level and not the chance the result is true. Say it like this: "if there were no real
  difference, a gap this large would be rare (p = ...)". A 95% confidence interval is the range of values the data fit.
- If the step FAILED it has no results at all: explain only the error in plain words and what to change. Never describe
  a result for a failed step."""

EXPLAIN_WORDS = re.compile(
    r"\bwhy (did|do|does|was|were|is|are) (you|we|it|this|that|the|lasda)\b|\bwhy (this|that|these|the|a|an) (test|method|model|chart|plot|"
    r"graph|step|code|approach|analysis|result|table)|\b(can|could|would) you explain\b|^\s*(please )?explain\b(?![\w\s-]{1,40}\b(by|with|using|from|across|for each)\b)|"
    r"\bexplain (this|that|it|these|the (result|output|code|step|test|method|model|chart|table|numbers?|p[- ]?value)|step \d+|what|why|how|me)\b|"
    r"\bwhat (does|do) (this|that|it|these|those|the [\w\s-]{1,30}) mean\b|\bhow (do|should|can) i (read|interpret|understand)\b|"
    r"\binterpret\b|\bhelp me understand\b|\bin (plain|simple) (words|english|terms)\b|"
    r"\bwhat (is|are) (a |an |the )?(p[- ]?values?|confidence intervals?|t[- ]?tests?|coefficients?|r[- ]?squared|odds ratios?|standard errors?|"
    r"effect sizes?|interactions?|indirect effects?|degrees of freedom|null hypothes[ie]s)\b|\bis (this|that|it|the result) (significant|good|bad|"
    r"enough|strong|reliable|meaningful)\b|\bdoes (this|that|it) (prove|mean|show|tell)\b", re.I)


def wants_explanation(question):
    """A question about the analysis itself ("why did you use a t-test?", "what does this mean?"), not a new analysis."""
    return bool(EXPLAIN_WORDS.search(question or ""))


def _step_text(s):
    """One step as text for the explanation: the reason, the code, what it printed and its tables."""
    tables = []
    for o in (s.get("outputs") or [])[:3]:
        if o.get("type") == "table":
            rows = [" | ".join(map(str, o["columns"]))] + [" | ".join(map(str, r)) for r in o["rows"][:15]]
            tables.append("\n".join(rows))
    return (f"Question asked: {s.get('question', '')}\nReason recorded for the method: {s.get('why') or '(none recorded)'}\n"
            f"Code:\n```\n{(s.get('code') or '')[:4000]}\n```\n"
            + ("Tables shown:\n" + "\n\n".join(tables) + "\n" if tables else "")
            + (f"Printed:\n{(s.get('printed') or '')[-3000:]}\n" if s.get("printed") else "")
            + (f"THIS STEP FAILED: it has no results. The error:\n{(s.get('error') or '')[-1500:]}\n" if s.get("status") == "failed" else ""))


def _explain_unchecked(text, step):
    """Numbers in an explanation that the step's output does not show (a failed step shows none)."""
    found = [] if step.get("status") != "ok" else _numbers(step.get("printed") or "")
    for o in (step.get("outputs") or []) if step.get("status") == "ok" else []:
        if o.get("type") == "table":
            for r in o["rows"]:
                found += _numbers(" ".join(map(str, r)))
    text = languages.ascii_digits(text)
    asked = set(NUM.findall(languages.ascii_digits(" ".join([step.get("question") or "", step.get("why") or ""]))))
    bad = []
    for m in NUM.findall(text or ""):
        try:
            close = _computed(m, found)
        except ValueError:
            continue
        usual = m in ("0.05", "0.01", "0.001", "0.1", "0.10", "95%", "99%", "90%", "5%", "1%")   # significance and confidence levels
        if not close and not usual and m not in asked and not _harmless(m) and m not in bad:
            bad.append(m)
    return bad


def explain(job, session_id, question, cfg_dict, step_id=None, reply_language=""):
    """Explain a step in words (no code runs): the step named (or "step 3" in the question), else the latest one."""
    session = get(session_id)
    cfg = llm.LLMConfig.from_dict(cfg_dict)
    steps = [s for s in session.steps if s["status"] in ("ok", "failed")]
    if not steps:
        raise RuntimeError("There is no step to explain yet. Ask a question about the data first.")
    step = next((s for s in steps if s["id"] == step_id), None)
    m = re.search(r"\bstep\s+(\d+)\b", question or "", re.I)
    if not step and m:
        kept = session.kept()
        k = int(m.group(1))
        step = kept[k - 1] if 0 < k <= len(kept) else None
    step = step or steps[-1]
    t0 = time.time()
    job.set_stage("Explaining…")
    rule = languages.instruction(reply_language)
    text = llm.chat(cfg, EXPLAIN_SYSTEM + (f"\n- {rule}" if rule else ""), _step_text(step) + f"\nThe student asks: {question}",
                    job=job, timeout=600, temperature=0.2).strip()
    text = re.sub(r"```.*?```", "", text, flags=re.S).strip()
    return {"kind": "explain", "about": step["id"], "n": step_view(step, session)["n"], "title": step["title"], "question": question,
            "text": text, "unchecked": _explain_unchecked(text, step),
            "model": cfg.model, "seconds": round(time.time() - t0, 1), "lang": reply_language or "en"}


CHAT_SYSTEM = """You are the research assistant in LASDA's Ask window: a helpful colleague who knows statistics, research
methods and data analysis. Answer in plain words, short (under 200 words) unless asked for more, without code unless
asked. Be correct; if you are unsure, say so.
- {data}
- Never state facts, numbers or patterns about the researcher's own data: those come only from an analysis LASDA runs on it."""
NO_DATA = ("No data is loaded. When a question needs their data, say they can add it with + in this window (Use data from "
           "Step 3, or Select a data file); then LASDA writes and runs the analysis.")
WITH_DATA = ("Their data is loaded (its tables and columns are below), but this answer is in words only: no code runs. When "
             "the question needs their data, suggest what to ask, e.g. \"Ask: compare satisfaction across regions\".")

# A general question (about a method, a word, how to do something), not one about the loaded data
GENERAL = re.compile(r"^\s*(what(?:'s| is| are| does| do)\b|how (?:do|does|should|can|would) (?:i|we|you|one)\b|explain\b|define\b|tell me\b|"
                     r"why (?:is|are|do|does|should|would)\b|when (?:should|do|is)\b|which (?:test|method|model|analysis)\b|"
                     r"can you (?:help|suggest|explain|tell)\b|should i\b|is it (?:ok|okay|fine|better|right)\b|(?:what is the )?difference between\b|"
                     r"(?:hi|hello|hey|thanks|thank you)\b|who are you\b|what can you do\b)", re.I)
DATA_WORDS = re.compile(r"\b(my data|the data|this data|our data|data ?set|tables?|rows?|columns?|plot|chart|graph|draw|show me|average|"
                        r"mean of|median|count|how many|distribution|correlat\w*|regress\w*|compare|test whether|trend|percent\w*|"
                        r"proportion|sum|total|top \d+|missing|outliers?|summar\w*)\b", re.I)


def is_chat(question, session=None):
    """Words only, no code: always without data; with data, a clear general question that names none of its tables or
    columns and asks for nothing computed ("what is a mixed model?", "hi"). Anything else is an analysis, as before."""
    q = question or ""
    if session is None:
        return True
    names = {t["name"] for t in session.tables} | {c["name"] for t in session.tables for c in t["_d"]["columns"]}
    if any(re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", q, re.I) or (len(n) > 3 and "_" in n and n.replace("_", " ").lower() in q.lower())
           for n in names if len(n) > 1):
        return False
    return bool(GENERAL.search(q)) and not DATA_WORDS.search(q)


def chat(job, question, cfg_dict, history=(), session_id=None, reply_language=""):
    """A words-only answer in the Ask window: with no data at all, or a general question while data is loaded."""
    session = SESSIONS.get(session_id) if session_id else None
    cfg = llm.LLMConfig.from_dict(cfg_dict)
    rule = languages.instruction(reply_language)
    system = CHAT_SYSTEM.replace("{data}", WITH_DATA if session else NO_DATA) + (f"\n- {rule}" if rule else "")
    parts = []
    if session:   # the tables and their columns only (no rows): enough to suggest what to ask
        parts.append("## The loaded tables\n" + "\n".join(f"- {t['name']}: {', '.join(c['name'] for c in t['_d']['columns'][:60])}"
                                                           for t in session.tables))
    turns = [h for h in (history or []) if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("text")][-6:]
    if turns:
        parts.append("## The conversation so far\n" + "\n".join(f"{'Researcher' if h['role'] == 'user' else 'You'}: {str(h['text'])[:1500]}"
                                                                 for h in turns))
    parts.append(f"## The researcher asks\n{question}")
    t0 = time.time()
    job.set_stage("Thinking…")
    text = llm.chat(cfg, system, "\n\n".join(parts), job=job, timeout=600, temperature=0.3,
                    on_progress=lambda n: job.set_stage(f"Writing… {n} tokens")).strip()
    return {"kind": "chat", "question": question, "text": text, "model": cfg.model, "seconds": round(time.time() - t0, 1),
            "lang": reply_language or "en", "data": bool(session)}


def ask(job, session_id, question, cfg_dict, mode="auto", samples=True, reply_language="", history=()):
    session = get(session_id)
    if wants_explanation(question) and any(s["status"] in ("ok", "failed") for s in session.steps):
        return explain(job, session_id, question, cfg_dict, reply_language=reply_language)
    if is_chat(question, session):   # a general question: answered in words, no code runs
        return chat(job, question, cfg_dict, history, session_id, reply_language)
    cfg = llm.LLMConfig.from_dict(cfg_dict)
    cloud = cfg.provider != "ollama"
    system = system_for(session.language, reply_language) + large_rules(session)
    user = _context(session, cloud, samples) + f"\n\n## Question\n{question}"
    t0 = time.time()
    job.set_stage("Thinking…")
    reply = llm.chat(cfg, system, user, job=job, timeout=900, on_progress=lambda n: job.set_stage(f"Writing the code… {n} tokens"))
    code = codegen.extract_code(reply)
    if session.language == "python":
        code, _ = codegen.autofix_python(code)
    step = {"id": uuid.uuid4().hex[:8], "question": question, "title": _title(code, question), "why": _why(code), "code": code, "model": cfg.model,
            "lang": reply_language or "en",
            "status": "pending", "outputs": [], "printed": "", "error": None, "answer": "", "fixed": False}
    session.steps.append(step)
    if mode == "manual":
        step["seconds"] = round(time.time() - t0, 1)
        return step_view(step, session)
    _run_step(job, session, step, cfg, system, user)
    step["seconds"] = round(time.time() - t0, 1)
    return step_view(step, session)


def _run_step(job, session, step, cfg=None, system=None, user=None):
    """Run the step's code; with a model, a failed run gets one fix from the real error. A renamed argument of a newer
    package is fixed by rule first, and that does not use up the model's fix."""
    attempt, ruled = 0, False
    while attempt < 2:
        hits = _check(step["code"], session.language, allow_files=step.get("uploaded"))
        need = "" if hits else _packages(job, session.language, step["code"], step.get("uploaded"))
        if hits:
            r = {"error": "LASDA does not run code that uses: " + ", ".join(sorted(set(hits))) + "." +
                 ("" if step.get("uploaded") else " The data is already loaded; work with the tables by name."), "outputs": [], "printed": ""}
        elif need:
            r = {"error": need, "outputs": [], "printed": ""}
        else:
            if session.large:   # large data: a heavy step (a model on raw rows) pauses the local model only if it does not fit
                bigdata.make_room(job, bigdata.step_need(step["code"], max(t["rows"] or 0 for t in session.tables)))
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
        mended = "" if ruled else _known_fix(step["code"], r["error"])
        if mended:   # a renamed argument of a newer package: fixed by rule, no model needed
            step.update(code=mended, fixed=True)
            ruled = True
            continue
        if attempt or not cfg:
            break
        attempt += 1
        job.set_stage("Fixing the code…")
        fix = (f"{user}\n\n## Your code\n```{session.language}\n{step['code']}\n```\n\n## It failed with this error\n{r['error'][-2500:]}\n\n"
               "Reply with the whole corrected code block, following the same rules.")
        reply = llm.chat(cfg, system, fix, job=job, timeout=900, temperature=0.4)
        code = codegen.extract_code(reply)
        if session.language == "python":
            code, _ = codegen.autofix_python(code)
        step.update(code=code, title=_title(code, step["question"]), why=_why(code) or step.get("why", ""), fixed=True)
    step["status"] = "failed"


KNOWN_FIXES = [   # (error text, function, old argument, new argument): renamed in newer versions of the packages
    (r"boxplot\(\) got an unexpected keyword argument 'labels'", "boxplot", "labels", "tick_labels"),
]


def _rename_argument(code, func, old, new):
    """old= -> new= inside every call of func(...), however deeply its brackets nest."""
    out, pos = [], 0
    for m in re.finditer(rf"\b{func}\s*\(", code):
        if m.start() < pos:
            continue
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[i], 0)
            i += 1
        out += [code[pos:m.end()], re.sub(rf"(?<![\w.]){old}(\s*=)(?!=)", rf"{new}\1", code[m.end():i])]
        pos = i
    return "".join(out) + code[pos:]


def _known_fix(code, error):
    for err, func, old, new in KNOWN_FIXES:
        if re.search(err, error or ""):
            fixed = _rename_argument(code, func, old, new)
            if fixed != code:
                return fixed
    return ""


def _packages(job, language, code, uploaded=False):
    """Install a well-known package the code needs (first use only); the user's own code may name any package."""
    extra = packages.imports(language, code) - BASIC[language]
    if not extra:
        return ""
    job.set_stage("Checking the packages the code needs…")
    return packages.ensure(job, language, code, words=code if uploaded else "", say=lambda text: job.set_stage(text[0].upper() + text[1:] + "…"))


def run_code(job, session_id, step_id, code, cfg_dict=None, samples=True):
    """Run a step's code as it is now: a Manual step, or one the user edited. An earlier step changed: the later
    steps may depend on it, so the whole timeline runs again from a fresh session."""
    session = get(session_id)
    step = _step(session, step_id)
    later = [s for s in session.steps[session.steps.index(step) + 1:] if s["status"] == "ok"]
    step["code"] = code
    step["title"] = _title(code, step["title"])
    step["why"] = _why(code)
    if later:   # it sits before kept steps: run the whole timeline again, in order, with the new code in its place
        step["status"] = "ok"
        job.set_stage("Running every step again from the start…")
        session.replay(job)
        return session.view()
    if cfg_dict:   # the model's code as it wrote it (Manual mode): one fix from the real error, as in Auto mode
        cfg = llm.LLMConfig.from_dict(cfg_dict)
        system = system_for(session.language, step.get("lang")) + large_rules(session)
        _run_step(job, session, step, cfg, system, _context(session, cfg.provider != "ollama", samples) + f"\n\n## Question\n{step['question']}")
    else:   # the user's own edit runs exactly as written
        _run_step(job, session, step)
    return session.view()


# ---------- Uploaded code: the user's own script, split into steps and run as written ----------

UPLOAD_LANG = {".py": "python", ".ipynb": "python", ".r": "r", ".rmd": "r"}


def split_upload(filename, text, language):
    """[(title, code)]: notebook cells, R Markdown chunks, or the parts of a script between "# %%" (or RStudio's
    "# Name ----") markers; a script without markers is one step."""
    ext = Path(filename).suffix.lower()
    want = UPLOAD_LANG.get(ext)
    if not want:
        raise RuntimeError("Upload a .py or .ipynb file (Python), or a .R or .Rmd file (R).")
    if ext == ".ipynb":
        try:
            nb = json.loads(text)
        except ValueError:
            raise RuntimeError(f"{filename} is not a readable Jupyter notebook.")
        meta = nb.get("metadata") or {}
        lang = ((meta.get("kernelspec") or {}).get("language") or (meta.get("language_info") or {}).get("name") or "python").lower()
        want = "r" if lang == "r" else "python"
    if want != language:
        raise RuntimeError(f"This session is {_lang_name(language)}; {filename} is {_lang_name(want)} code. "
                           f"Choose {_lang_name(want)} in the chat box (before the first step) to run it.")
    parts, title = [], ""
    if ext == ".ipynb":
        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else cell.get("source", "")
            if cell.get("cell_type") == "markdown":
                head = next((x.lstrip("#").strip() for x in src.splitlines() if x.strip()), "")
                title = head[:70] or title
            elif cell.get("cell_type") == "code":
                code = "\n".join(x for x in src.splitlines() if not re.match(r"\s*[%!]", x))   # notebook magics (%matplotlib, !pip)
                if code.strip():
                    parts.append((title, code)); title = ""
    elif ext == ".rmd":
        for m in re.finditer(r"(?ms)^(.*?)^```\{r[^}]*\}[ \t]*\n(.*?)^```[ \t]*$", text):
            heads = [x.lstrip("#").strip() for x in m.group(1).splitlines() if x.startswith("#")]
            if m.group(2).strip():
                parts.append(((heads[-1] if heads else "")[:70], m.group(2).rstrip()))
    else:
        marker = r"^\s*#\s*%%(.*)$" + (r"|^#+\s*(.+?)\s*-{4,}\s*$" if ext == ".r" else "")
        cur_title, cur = "", []
        for line in text.splitlines():
            m = re.match(marker, line)
            if m:
                if "\n".join(cur).strip():
                    parts.append((cur_title, "\n".join(cur).strip("\n")))
                cur_title, cur = ((m.group(1) or (m.group(2) if m.lastindex and m.lastindex > 1 else "") or "").strip())[:70], []
            else:
                cur.append(line)
        if "\n".join(cur).strip():
            parts.append((cur_title, "\n".join(cur).strip("\n")))
    if not parts:
        raise RuntimeError(f"{filename} has no code to run.")
    out = []
    for i, (ttl, code) in enumerate(parts, 1):
        first = next((x.lstrip("#").strip() for x in code.splitlines() if x.strip().startswith("#") and len(x.strip()) > 2), "")
        out.append((ttl or first[:70] or (f"{Path(filename).name}, part {i}" if len(parts) > 1 else Path(filename).name), code))
    return out


def upload(job, session_id, filename, text, mode="auto"):
    session = get(session_id)
    parts = split_upload(filename, text, session.language)
    new = []
    for i, (title, code) in enumerate(parts, 1):
        step = {"id": uuid.uuid4().hex[:8], "question": f"Uploaded {Path(filename).name}" + (f" (part {i} of {len(parts)})" if len(parts) > 1 else ""),
                "title": title, "code": code, "model": "", "status": "pending", "outputs": [], "printed": "", "error": None,
                "answer": "", "fixed": False, "uploaded": True}
        session.steps.append(step)
        new.append(step)
    if mode != "manual":
        for i, step in enumerate(new, 1):
            job.set_stage(f"Running {Path(filename).name}: part {i} of {len(new)}…" if len(new) > 1 else f"Running {Path(filename).name}…")
            _run_step(job, session, step)
            if step["status"] != "ok":
                break   # the later parts likely need this one: they wait, not run
    return session.view() | {"added": [s["id"] for s in new]}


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
    need = ("pandas, numpy, scipy, statsmodels and matplotlib" if session.language == "python" else "R with the packages the steps load (library lines)")
    head = [f"Analysis made with LASDA Ask your data ({stamp})",
            f"Data: {files}",
            f"How to rerun: install {need}; check DATA_DIR below points at the",
            "folder with the data; then run this file from top to bottom. Each numbered step reproduces one result."]
    steps = session.kept()
    if fmt == "rmd":
        L = ["---", f'title: "{head[0]}"', "output: html_document", "---", "", " ".join(head[1:]), "", "## Setup: packages and data", "",
             "```{r setup, message=FALSE}", session.setup, "```"]
        for i, s in enumerate(steps, 1):
            L += ["", f"## {i}. {s['title']}", "", f"Asked: {s['question']}", "", "```{r}", _strip_title(s["code"]), "```"]
        return "\n".join(L) + "\n"
    if fmt == "r":
        L = ["# " + h for h in head] + ["", "# ---- Setup: packages and data ----", session.setup]
        for i, s in enumerate(steps, 1):
            L += ["", "", f"# ---- {i}. {s['title']} ----", f"# Asked: {s['question']}", _strip_title(s["code"])]
        return "\n".join(L) + "\n"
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
    fmt = fmt if fmt in (("py", "ipynb") if session.language == "python" else ("r", "rmd")) else ("py" if session.language == "python" else "r")
    steps = session.kept()
    if not steps:
        raise RuntimeError("There are no steps to download yet.")
    fresh = Session.__new__(Session)
    fresh.__dict__.update(id="check", folder=session.folder, files=session.files, language=session.language, steps=[], proc=None,
                          variables=[], lock=threading.Lock(), prof=session.prof, tables=session.tables, setup=session.setup,
                          large=getattr(session, "large", False))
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
    name = "lasda_ask_analysis." + {"ipynb": "ipynb", "r": "R", "rmd": "Rmd"}.get(fmt, "py")
    return {"filename": name, "content": script(session, fmt), "checked": not differ, "differences": differ}


# ---------- Sessions ----------

def start(folder, files, language="python"):
    if language not in ("python", "r"):
        raise RuntimeError("Choose Python or R.")
    if language == "r" and not rscript_path():
        raise RuntimeError("R was not found on this computer. Install R (cloud.r-project.org), or choose Python.")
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
