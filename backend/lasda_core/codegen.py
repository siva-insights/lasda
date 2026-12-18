"""Builds and runs analysis scripts in Python, R or Stata.

LASDA writes the fixed parts itself, so they are right by construction:
  * a header that loads every selected file and renames its columns to the clean names the model was shown,
  * small helpers (record_result / save_table / save_figure) that write results in the one format LASDA reads back.
The model writes only the analysis between them.
"""
import csv
import json
import re
import subprocess
from datetime import datetime

from .config import IS_WINDOWS, LASDA_VERSION
from .jobs import run_streamed

EXT = {"python": "py", "r": "R", "stata": "do"}
LANG_LABEL = {"python": "Python", "r": "R", "stata": "Stata"}
RESULT_COLUMNS = ["hypothesis_id", "test", "estimate", "std_error", "statistic", "df", "p_value",
                  "ci_lower", "ci_upper", "n", "effect_size", "effect_size_name", "note"]

# Calls a data analysis never needs; a script containing one is sent back to the model before it runs
FORBIDDEN = {
    "python": [r"\bsubprocess\b", r"\bos\.(system|remove|unlink|rmdir|removedirs|popen|exec\w*)\b", r"\bshutil\.(rmtree|move)\b",
               r"\b(requests|urllib|socket|httpx|ftplib|smtplib)\b", r"\beval\(", r"\bexec\(", r"\b__import__\(",
               r"\.unlink\(", r"\brmtree\b", r"pip install"],
    "r": [r"\bsystem2?\s*\(", r"\bunlink\s*\(", r"\bfile\.remove\s*\(", r"\bdownload\.file\s*\(",
          r"\binstall\.packages\s*\(", r"\burl\s*\(", r"\bshell\s*\("],
    "stata": [r"^\s*(shell|winexec|erase|rm|rmdir)\b", r"^\s*!", r"\bssc\s+install\b", r"\bnet\s+install\b",
              r"\bcopy\s+https?:"],
}
# Error handling that would hide a failure from LASDA (the run would "succeed" with missing outputs)
SWALLOWED_ERRORS = {"python": r"^\s*except\b", "r": r"\b(tryCatch|try)\s*\(", "stata": None}


def autofix_python(body):
    """Small models sometimes indent a line by a stray 1-3 spaces. If the code does not compile for that reason only,
    realign such lines with the line before them; keep the fix only if the result compiles."""
    try:
        compile(body, "section", "exec")
        return body, False
    except IndentationError:
        pass
    except SyntaxError:
        return body, False
    out, prev_indent, prev_opens = [], 0, False
    for line in body.splitlines():
        if not line.strip():
            out.append(line)
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent % 4 and not prev_opens and not out[-1:] == [""] and not _open_brackets("\n".join(out)):
            indent = prev_indent
            line = " " * indent + line.lstrip(" ")
        out.append(line)
        prev_indent, prev_opens = indent, line.rstrip().endswith(":")
    fixed = "\n".join(out) + "\n"
    try:
        compile(fixed, "section", "exec")
        return fixed, True
    except SyntaxError:
        return body, False


def _open_brackets(text):
    depth = 0
    for ch in re.sub(r"(\"[^\"\n]*\"|'[^'\n]*'|#[^\n]*)", "", text):
        depth += ch in "([{"
        depth -= ch in ")]}"
    return depth > 0


def swallowed_errors(language, body):
    pat = SWALLOWED_ERRORS.get(language)
    return bool(pat and re.search(pat, body, re.M))


def _q(s):
    return json.dumps(str(s))  # a double-quoted string literal valid in Python, R and (for paths) Stata


# ---------- Headers: data loading + helpers ----------

def header(language, prof, model_desc, seed, alpha):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return {"python": _py_header, "r": _r_header, "stata": _stata_header}[language](prof, model_desc, seed, alpha, stamp)


LIBRARY = {"python": "lasda_tests.py", "r": "lasda_tests.R"}


def install_library(folder, language):
    """Put the LASDA test library next to a script (the script loads it from there)."""
    import shutil
    from pathlib import Path
    name = LIBRARY.get(language)
    if name:
        src = Path(__file__).resolve().parent / "library" / name
        if src.exists():
            shutil.copy2(src, Path(folder) / name)


def _datasets(prof):
    return [d for d in prof["datasets"] if not d.get("error")]


def _py_header(prof, model, seed, alpha, stamp):
    L = [
        f"# LASDA replication script ({stamp})",
        f"# Written by LASDA {LASDA_VERSION} with {model}; checked by running it. The approved plan is in analysis_plan.json.",
        "# To rerun: point DATA_DIR at the folder with the data files, then run:  python analysis.py",
        "import os, random, warnings",
        "from pathlib import Path",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib",
        'matplotlib.use("Agg")',
        "import matplotlib.pyplot as plt",
        'warnings.filterwarnings("ignore", category=FutureWarning)',
        "",
        f'DATA_DIR = Path(os.environ.get("LASDA_DATA_DIR", {_q(prof["folder"])}))',
        'OUT = Path(__file__).resolve().parent / "output"',
        '(OUT / "tables").mkdir(parents=True, exist_ok=True)',
        '(OUT / "figures").mkdir(parents=True, exist_ok=True)',
        f"SEED = {int(seed)}",
        "random.seed(SEED)",
        "np.random.seed(SEED)",
        f"ALPHA = {alpha}",
        "",
        "# ---- Helpers that write results in the format LASDA reads (do not change) ----",
        f"RESULT_COLUMNS = {RESULT_COLUMNS!r}",
        "_RESULTS = []",
        "def _num(x):",
        "    try:",
        "        x = float(x)",
        "        return None if np.isnan(x) else x",
        "    except (TypeError, ValueError):",
        "        return None",
        "def record_result(hypothesis_id, test, estimate=None, std_error=None, statistic=None, df=None, p_value=None,",
        '                  ci_lower=None, ci_upper=None, n=None, effect_size=None, effect_size_name="", note=""):',
        '    """Record one test. The first row recorded for a hypothesis is its main test."""',
        "    _RESULTS.append({'hypothesis_id': str(hypothesis_id), 'test': str(test), 'estimate': _num(estimate),",
        "        'std_error': _num(std_error), 'statistic': _num(statistic), 'df': _num(df), 'p_value': _num(p_value),",
        "        'ci_lower': _num(ci_lower), 'ci_upper': _num(ci_upper), 'n': _num(n), 'effect_size': _num(effect_size),",
        "        'effect_size_name': str(effect_size_name or ''), 'note': str(note or '')})",
        '    pd.DataFrame(_RESULTS, columns=RESULT_COLUMNS).to_csv(OUT / "hypothesis_results.csv", index=False)',
        "def save_table(table, name, index=False):",
        '    """Save a table (DataFrame) as output/tables/<name>.csv; it appears in the report."""',
        '    pd.DataFrame(table).to_csv(OUT / "tables" / f"{name}.csv", index=index)',
        "def save_figure(fig, name):",
        '    """Save a matplotlib figure as output/figures/<name>.png; it appears in the report."""',
        '    fig.savefig(OUT / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")',
        "    plt.close(fig)",
        "def record_robustness(hypothesis_id, check, note=\"\", **values):",
        '    """Record one robustness check of a hypothesis: same fields as record_result (LASDA compares it with the main test)."""',
        "    keep = {k: v for k, v in values.items() if k in RESULT_COLUMNS and k not in ('hypothesis_id', 'test', 'note')}",
        "    record_result(hypothesis_id, f\"Robustness: {check}\", note=(\"robustness \" + str(note)).strip(), **keep)",
        "def save_analysis_data(data):",
        '    """Save the prepared dataset as output/analysis_data.csv (stays on this computer) and return it."""',
        '    data.to_csv(OUT / "analysis_data.csv", index=False)',
        "    return data",
        "def lasda_eda(data):",
        '    """Standard exploratory analysis written by LASDA: tables and quick charts of every analysis variable."""',
        "    n = len(data)",
        "    cols = [c for c in data.columns if not str(c).endswith('_outlier')]",
        "    is_num = lambda c: pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])",
        "    is_id = lambda c: (str(c) == 'id' or str(c).endswith('_id')) and data[c].nunique() >= 0.9 * n",
        "    num = [c for c in cols if is_num(c) and not is_id(c) and data[c].nunique() > 2]",
        "    cat = [c for c in cols if not is_id(c) and ((not is_num(c) and data[c].nunique() <= 30) or (is_num(c) and data[c].nunique() <= 2))]",
        "    save_table(describe_vars(data, [c for c in cols if not is_id(c)]), 'descriptives')",
        "    save_table(pd.DataFrame({'variable': cols, 'n_missing': [int(data[c].isna().sum()) for c in cols],",
        "                             'pct_missing': [round(100 * float(data[c].isna().mean()), 1) for c in cols]}), 'eda_missing')",
        "    rows = [{'variable': c, 'level': str(k), 'n': int(v), 'pct': round(100 * v / n, 1)}",
        "            for c in cat for k, v in data[c].value_counts(dropna=False).items()]",
        "    if rows:",
        "        save_table(pd.DataFrame(rows), 'eda_categories')",
        "    if len(num) > 1:",
        "        save_table(data[num].corr().round(3).reset_index().rename(columns={'index': 'variable'}), 'eda_correlations')",
        "    out = []",
        "    for c in num:",
        "        x = data[c].astype(float)",
        "        z = (x - x.mean()) / x.std()",
        "        out.append({'variable': c, 'n_beyond_3sd': int((z.abs() > 3).sum()), 'min': x.min(), 'max': x.max(),",
        "                    'skewness': round(float(x.skew()), 3)})",
        "    if out:",
        "        save_table(pd.DataFrame(out), 'eda_outliers')",
        "    for c in num[:8]:",
        "        fig, ax = plt.subplots(figsize=(6, 3.6))",
        "        ax.hist(data[c].dropna(), bins=30, color='#2346c4', edgecolor='white')",
        "        ax.set_title(f'Distribution of {c}'); ax.set_xlabel(c); ax.set_ylabel('Count')",
        "        save_figure(fig, f'eda_hist_{c}')",
        "    for c in cat[:4]:",
        "        fig, ax = plt.subplots(figsize=(6, 3.6))",
        "        data[c].astype(str).value_counts().plot.bar(ax=ax, color='#2346c4')",
        "        ax.set_title(f'{c}: cases per category'); ax.set_ylabel('Count')",
        "        save_figure(fig, f'eda_bar_{c}')",
        "def describe_vars(data, columns):",
        '    """Descriptive statistics, one row per column: n, missing, mean, sd, min, max, or the top levels of a category."""',
        "    rows = []",
        "    for c in columns:",
        "        x = data[c]",
        "        row = {'variable': c, 'n': int(x.notna().sum()), 'missing': int(x.isna().sum())}",
        "        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):",
        "            row.update(mean=x.mean(), sd=x.std(), min=x.min(), max=x.max(), levels='')",
        "        else:",
        "            top = x.value_counts().head(5)",
        "            row.update(mean=None, sd=None, min=None, max=None, levels='; '.join(f'{k} ({v})' for k, v in top.items()))",
        "        rows.append(row)",
        "    return pd.DataFrame(rows)",
        "# The LASDA test library (lasda_tests.py, next to this script): tested functions for the common models",
        'exec((Path(__file__).resolve().parent / "lasda_tests.py").read_text(encoding="utf-8"), globals())',
        "",
        "# ---- Load data (written by LASDA: columns renamed to clean names by position) ----",
    ]
    for d in _datasets(prof):
        path = f'DATA_DIR / {_q(d["file"])}'
        name, ext = d["dataset"], d["ext"]
        if ext in (".csv", ".tsv", ".txt"):
            enc = "utf-8-sig" if d.get("encoding", "utf-8") == "utf-8" else "latin-1"
            L.append(f"{name} = pd.read_csv({path}, sep={_q(d.get('delimiter', ','))}, encoding={_q(enc)}, low_memory=False)")
        elif ext == ".xlsx":
            L.append(f"{name} = pd.read_excel({path}, sheet_name=0)")
        elif ext == ".dta":
            L.append(f"{name} = pd.read_stata({path}, convert_categoricals=False)")
        elif ext == ".sav":
            L.append("import pyreadstat")
            L.append(f"{name}, _meta_{name} = pyreadstat.read_sav(str({path}))")
        elif ext == ".parquet":
            L.append(f"{name} = pd.read_parquet({path})")
        L.append(f"{name}.columns = {[c['name'] for c in d['columns']]!r}")
    L += ["", "# ---- Analysis ----", ""]
    return "\n".join(L)


def _r_header(prof, model, seed, alpha, stamp):
    L = [
        f"# LASDA replication script ({stamp})",
        f"# Written by LASDA {LASDA_VERSION} with {model}; checked by running it. The approved plan is in analysis_plan.json.",
        "# To rerun: point DATA_DIR at the folder with the data files, then run:  Rscript analysis.R",
        f'DATA_DIR <- Sys.getenv("LASDA_DATA_DIR", {_q(prof["folder"])})',
        'OUT <- "output"',
        'dir.create(file.path(OUT, "tables"), recursive = TRUE, showWarnings = FALSE)',
        'dir.create(file.path(OUT, "figures"), recursive = TRUE, showWarnings = FALSE)',
        f"SEED <- {int(seed)}",
        "set.seed(SEED)",
        f"ALPHA <- {alpha}",
        "",
        "# ---- Helpers that write results in the format LASDA reads (do not change) ----",
        ".lasda_results <- NULL",
        ".num <- function(x) { x <- suppressWarnings(as.numeric(x)); if (length(x) == 0 || is.na(x[1])) NA_real_ else x[1] }",
        "record_result <- function(hypothesis_id, test, estimate = NA, std_error = NA, statistic = NA, df = NA, p_value = NA,",
        '                          ci_lower = NA, ci_upper = NA, n = NA, effect_size = NA, effect_size_name = "", note = "") {',
        "  # Record one test. The first row recorded for a hypothesis is its main test.",
        "  row <- data.frame(hypothesis_id = as.character(hypothesis_id), test = as.character(test),",
        "    estimate = .num(estimate), std_error = .num(std_error), statistic = .num(statistic), df = .num(df),",
        "    p_value = .num(p_value), ci_lower = .num(ci_lower), ci_upper = .num(ci_upper), n = .num(n),",
        "    effect_size = .num(effect_size), effect_size_name = as.character(effect_size_name), note = as.character(note),",
        "    stringsAsFactors = FALSE)",
        "  .lasda_results <<- rbind(.lasda_results, row)",
        '  write.csv(.lasda_results, file.path(OUT, "hypothesis_results.csv"), row.names = FALSE, na = "")',
        "}",
        "save_table <- function(table, name) {",
        "  # Save a data frame as output/tables/<name>.csv; it appears in the report.",
        '  write.csv(as.data.frame(table), file.path(OUT, "tables", paste0(name, ".csv")), row.names = FALSE, na = "")',
        "}",
        "save_figure <- function(name, draw, width = 7, height = 5) {",
        "  # Save a figure as output/figures/<name>.png: draw is a function that draws the plot (or a ggplot object).",
        '  png(file.path(OUT, "figures", paste0(name, ".png")), width = width, height = height, units = "in", res = 150)',
        "  on.exit(dev.off())",
        "  if (is.function(draw)) draw() else print(draw)",
        "}",
        "record_robustness <- function(hypothesis_id, check, ..., note = \"\") {",
        "  # Record one robustness check of a hypothesis: same fields as record_result (LASDA compares it with the main test).",
        "  record_result(hypothesis_id, paste0(\"Robustness: \", check), ..., note = trimws(paste(\"robustness\", note)))",
        "}",
        "save_analysis_data <- function(data) {",
        "  # Save the prepared dataset as output/analysis_data.csv (stays on this computer) and return it.",
        '  write.csv(data, file.path(OUT, "analysis_data.csv"), row.names = FALSE, na = "")',
        "  invisible(data)",
        "}",
        "lasda_eda <- function(data) {",
        "  # Standard exploratory analysis written by LASDA: tables and quick charts of every analysis variable.",
        "  n <- nrow(data); cols <- names(data)[!grepl('_outlier$', names(data))]",
        "  nu <- function(c) length(unique(na.omit(data[[c]])))",
        "  is_id <- function(c) (c == 'id' || grepl('_id$', c)) && nu(c) >= 0.9 * n",
        "  num <- Filter(function(c) is.numeric(data[[c]]) && !is_id(c) && nu(c) > 2, cols)",
        "  cat <- Filter(function(c) !is_id(c) && ((!is.numeric(data[[c]]) && nu(c) <= 30) || (is.numeric(data[[c]]) && nu(c) <= 2)), cols)",
        "  save_table(describe_vars(data, Filter(function(c) !is_id(c), cols)), 'descriptives')",
        "  save_table(data.frame(variable = cols, n_missing = sapply(cols, function(c) sum(is.na(data[[c]]))),",
        "                        pct_missing = round(100 * sapply(cols, function(c) mean(is.na(data[[c]]))), 1)), 'eda_missing')",
        "  if (length(cat)) save_table(do.call(rbind, lapply(cat, function(c) { tb <- table(data[[c]], useNA = 'ifany')",
        "    data.frame(variable = c, level = names(tb), n = as.integer(tb), pct = round(100 * as.integer(tb) / n, 1)) })), 'eda_categories')",
        "  if (length(num) > 1) { cm <- round(cor(data[num], use = 'pairwise.complete.obs'), 3)",
        "    save_table(data.frame(variable = rownames(cm), cm, check.names = FALSE), 'eda_correlations') }",
        "  if (length(num)) save_table(do.call(rbind, lapply(num, function(c) { x <- data[[c]]; z <- (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)",
        "    data.frame(variable = c, n_beyond_3sd = sum(abs(z) > 3, na.rm = TRUE), min = min(x, na.rm = TRUE), max = max(x, na.rm = TRUE)) })), 'eda_outliers')",
        "  for (c in head(num, 8)) save_figure(paste0('eda_hist_', c), function() hist(data[[c]], breaks = 30, col = '#2346c4',",
        "    border = 'white', main = paste('Distribution of', c), xlab = c))",
        "  for (c in head(cat, 4)) save_figure(paste0('eda_bar_', c), function() barplot(table(data[[c]]), col = '#2346c4',",
        "    main = paste0(c, ': cases per category')))",
        "}",
        "describe_vars <- function(data, vars) {",
        "  # Descriptive statistics, one row per variable: n, missing, mean, sd, min, max, or the top levels of a category.",
        "  rows <- lapply(vars, function(v) {",
        "    x <- data[[v]]",
        "    base <- data.frame(variable = v, n = sum(!is.na(x)), missing = sum(is.na(x)), stringsAsFactors = FALSE)",
        "    if (is.numeric(x)) {",
        "      cbind(base, mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE), min = min(x, na.rm = TRUE),",
        '            max = max(x, na.rm = TRUE), levels = "")',
        "    } else {",
        "      tb <- sort(table(x), decreasing = TRUE)[seq_len(min(5, length(unique(na.omit(x)))))]",
        '      cbind(base, mean = NA, sd = NA, min = NA, max = NA, levels = paste(sprintf("%s (%d)", names(tb), as.integer(tb)), collapse = "; "))',
        "    }",
        "  })",
        "  do.call(rbind, rows)",
        "}",
        "# The LASDA test library (lasda_tests.R, next to this script): tested functions for the common models",
        'source("lasda_tests.R")',
        "",
        "# ---- Load data (written by LASDA: columns renamed to clean names by position) ----",
    ]
    for d in _datasets(prof):
        path = f'file.path(DATA_DIR, {_q(d["file"])})'
        name, ext = d["dataset"], d["ext"]
        if ext in (".csv", ".tsv", ".txt"):
            enc = "UTF-8-BOM" if d.get("encoding", "utf-8") == "utf-8" else "latin1"
            L.append(f"{name} <- read.csv({path}, sep = {_q(d.get('delimiter', ','))}, fileEncoding = {_q(enc)}, "
                     "check.names = FALSE, stringsAsFactors = FALSE)")
        elif ext == ".xlsx":
            L.append(f"{name} <- as.data.frame(readxl::read_excel({path}, sheet = 1))")
        elif ext == ".dta":
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::read_dta({path})))")
        elif ext == ".sav":
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::read_sav({path})))")
        cols = ", ".join(_q(c["name"]) for c in d["columns"])
        L.append(f"names({name}) <- c({cols})")
    L += ["", "# ---- Analysis ----", ""]
    return "\n".join(L)


def _stata_header(prof, model, seed, alpha, stamp):
    L = [
        f"* LASDA replication script ({stamp})",
        f"* Written by LASDA {LASDA_VERSION} with {model}; checked by running it. The approved plan is in analysis_plan.json.",
        "* To rerun: set DATA_DIR below to the folder with the data files, then run this do-file (Stata 16 or newer).",
        "version 16",
        "clear all",
        "set more off",
        f'global DATA_DIR {_q(prof["folder"])}',
        'capture mkdir "output"',
        'capture mkdir "output/tables"',
        'capture mkdir "output/figures"',
        f"set seed {int(seed)}",
        f"global ALPHA {alpha}",
        "",
        "* ---- Helpers that write results in the format LASDA reads (do not change) ----",
        "* lasda_result, id(H1) test(\"OLS regression\") estimate(..) se(..) stat(..) df(..) p(..) cilo(..) cihi(..) n(..) es(..) esname(\"..\") note(\"..\")",
        "* The first row recorded for a hypothesis is its main test. Export tables with: export delimited using \"output/tables/<name>.csv\", replace",
        "* Export figures with: graph export \"output/figures/<name>.png\", replace width(1600)",
        "capture file close lasda_fh",
        'file open lasda_fh using "output/hypothesis_results.csv", write replace',
        "file write lasda_fh \"" + ",".join(RESULT_COLUMNS) + "\" _n",
        "file close lasda_fh",
        "capture program drop lasda_result",
        "program define lasda_result",
        "    syntax , id(string) test(string) [estimate(real -999999) se(real -999999) stat(real -999999) df(real -999999) ///",
        "        p(real -999999) cilo(real -999999) cihi(real -999999) n(real -999999) es(real -999999) esname(string) note(string)]",
        "    local row `\"\"`id'\",\"`test'\"\"'",
        "    foreach v in estimate se stat df p cilo cihi n es {",
        "        local x = cond(``v''==-999999 | missing(``v''), \"\", strtrim(string(``v'', \"%20.10g\")))",
        "        local row `\"`row',`x'\"'",
        "    }",
        "    local row `\"`row',\"`esname'\",\"`note'\"\"'",
        '    file open lasda_fh using "output/hypothesis_results.csv", write append',
        "    file write lasda_fh `\"`row'\"' _n",
        "    file close lasda_fh",
        "end",
        "",
        "* ---- Load data (written by LASDA: columns renamed to clean names by position) ----",
    ]
    ds = _datasets(prof)
    for i, d in enumerate(ds):
        path = f'"$DATA_DIR/{d["file"]}"'
        ext = d["ext"]
        if ext in (".csv", ".tsv", ".txt"):
            delim = "tab" if d.get("delimiter") == "\t" else f'"{d.get("delimiter", ",")}"'
            enc = "utf-8" if d.get("encoding", "utf-8") == "utf-8" else "latin1"
            load = (f"import delimited using {path}, delimiters({delim}) varnames(nonames) rowrange(2) "
                    f"encoding(\"{enc}\") clear")
        elif ext == ".xlsx":
            load = f"import excel using {path}, cellrange(A2) clear"
        elif ext == ".dta":
            load = f"use {path}, clear"
        else:
            load = f"import spss using {path}, clear"
        pairs = [(o, c["name"]) for o, c in zip(_stata_old_names(d), d["columns"]) if o != c["name"]]
        rename = ("rename (" + " ".join(o for o, _ in pairs) + ") (" + " ".join(n for _, n in pairs) + ")"
                  if pairs else "* (column names are already clean)")
        if i == 0:
            L += [f"* Dataset {d['dataset']} (file {d['file']}) is in the default frame", load, rename]
        else:
            L += [f"* Dataset {d['dataset']} (file {d['file']}) is in frame {d['dataset']}",
                  f"frame create {d['dataset']}", f"frame {d['dataset']} {{", "    " + load, "    " + rename, "}"]
    L += ["", "* ---- Analysis ----", ""]
    return "\n".join(L)


def _excel_letters(n):
    out = []
    for i in range(1, n + 1):
        s = ""
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        out.append(s)
    return out


def _stata_old_names(d):
    """The names Stata gives the columns right after import, in file order."""
    n = len(d["columns"])
    if d["ext"] in (".csv", ".tsv", ".txt"):
        return [f"v{i}" for i in range(1, n + 1)]
    if d["ext"] == ".xlsx":
        return _excel_letters(n)
    return [c["original"] for c in d["columns"]]


# ---------- Checks, running, reading results ----------

def extract_summary(body):
    """The section's one-line plain-language summary (its first "Summary:" comment)."""
    m = re.search(r"^\s*(?:#|\*|//)+\s*Summary:\s*(.+?)\s*$", body or "", re.M | re.I)
    return m.group(1).strip() if m else ""


def is_robustness(row):
    return str(row.get("test", "")).strip().lower().startswith("robustness")


def extract_code(reply):
    blocks = re.findall(r"```[a-zA-Z]*\s*\n(.*?)```", reply, re.S)
    if blocks:
        return max(blocks, key=len).strip("\n")
    return reply.strip()


def forbidden_calls(language, body):
    hits = []
    for pat in FORBIDDEN[language]:
        m = re.search(pat, body, re.M | re.I if language == "stata" else re.M)
        if m:
            hits.append(m.group(0).strip())
    return hits


def run_script(job, language, script_path, tool_path, timeout):
    """Run the script in its folder. Returns (ok, log_text)."""
    cwd = script_path.parent
    if language == "python":
        code, out = run_streamed(job, [tool_path, "-I", script_path.name], cwd=cwd, timeout=timeout, prefix="  │ ")
        return code == 0, out
    if language == "r":
        # source(echo=TRUE) prints each command before it runs, so the log shows which line failed
        src = f"source({json.dumps(script_path.name)}, echo = TRUE, max.deparse.length = 400, keep.source = TRUE)"
        code, out = run_streamed(job, [tool_path, "--no-save", "--no-restore", "-e", src], cwd=cwd, timeout=timeout,
                                 prefix="  │ ")
        return code == 0, out
    # Stata batch mode writes <name>.log next to the do-file
    cmd = [tool_path, "/e", "do", script_path.name] if IS_WINDOWS else [tool_path, "-b", "do", script_path.name]
    code, out = run_streamed(job, cmd, cwd=cwd, timeout=timeout, prefix="  │ ")
    log = cwd / (script_path.stem + ".log")
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else out
    failed = bool(re.search(r"^r\(\d+\);", text, re.M)) or not log.exists()
    return not failed, text


def read_csv_rows(path, max_rows=None):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    if max_rows:
        rows = rows[: max_rows + 1]
    return rows


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_results(rep_dir):
    path = rep_dir / "output" / "hypothesis_results.csv"
    if not path.exists():
        return None
    rows = read_csv_rows(path)
    if not rows:
        return []
    head = [h.strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if not any(x.strip() for x in r):
            continue
        d = dict(zip(head, r))
        for k in ("estimate", "std_error", "statistic", "df", "p_value", "ci_lower", "ci_upper", "n", "effect_size"):
            d[k] = _float(d.get(k))
        out.append(d)
    return out


def runtime_versions(language, tool_path):
    try:
        if language == "python":
            r = subprocess.run([tool_path, "-c", "import sys,pandas,statsmodels,scipy;print('Python',sys.version.split()[0],"
                               "'| pandas',pandas.__version__,'| statsmodels',statsmodels.__version__,'| scipy',scipy.__version__)"],
                               capture_output=True, text=True, timeout=60)
            return r.stdout.strip()
        if language == "r":
            r = subprocess.run([tool_path, "-e", "cat(R.version.string)"], capture_output=True, text=True, timeout=60)
            return r.stdout.strip()
    except Exception:
        pass
    return "Stata" if language == "stata" else ""
