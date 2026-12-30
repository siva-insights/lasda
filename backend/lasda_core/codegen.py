"""Builds and runs analysis scripts in Python, R or Stata (and data preparation syntax in SPSS).

LASDA writes the fixed parts itself, so they are right by construction:
  * a header that loads every selected file and renames its columns to the clean names the model was shown,
  * small helpers (record_result / save_table / save_figure) that write results in the one format LASDA reads back.
The model writes only the analysis between them.
"""
import csv
import glob
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

from . import combine, formats
from .config import IS_MAC, IS_WINDOWS, LASDA_VERSION
from .jobs import run_streamed

EXT = {"python": "py", "r": "R", "stata": "do", "spss": "sps"}
LANG_LABEL = {"python": "Python", "r": "R", "stata": "Stata", "spss": "SPSS"}
PREPARED = "analysis_data"   # the cleaned dataset Step 3 saves and Step 4 analyses
RESULT_COLUMNS = ["hypothesis_id", "test", "estimate", "std_error", "statistic", "df", "p_value",
                  "ci_lower", "ci_upper", "n", "effect_size", "effect_size_name", "note"]

# Packages that send the data to an outside service: LASDA's promise is that the data stays on this computer
SENDS_DATA = r"^\s*(?:import|from)\s+(openai|anthropic|litellm|cohere|mistralai|groq|replicate|deep_translator|googletrans|google\.(?:generativeai|genai|cloud))\b"
# Calls a data analysis never needs; a script containing one is sent back to the model before it runs
FORBIDDEN = {
    "python": [r"\bsubprocess\b", r"\bos\.(system|remove|unlink|rmdir|removedirs|popen|exec\w*)\b", r"\bshutil\.(rmtree|move)\b",
               r"\b(requests|urllib|socket|httpx|ftplib|smtplib)\b", SENDS_DATA, r"(?<!\.)\beval\(", r"(?<!\.)\bexec\(", r"\b__import__\(",
               r"\.unlink\(", r"\brmtree\b", r"pip install"],
    "r": [r"\bsystem2?\s*\(", r"\bunlink\s*\(", r"\bfile\.remove\s*\(", r"\bdownload\.file\s*\(",
          r"\binstall\.packages\s*\(", r"\burl\s*\(", r"\bshell\s*\("],
    "stata": [r"^\s*(shell|winexec|erase|rm|rmdir)\b", r"^\s*!", r"\bnet\s+install\b",
              r"\bcopy\s+https?:"],
    "spss": [r"^\s*(HOST|ERASE|SCRIPT|BEGIN\s+PROGRAM)\b"],
}
# Error handling that would hide a failure from LASDA (the run would "succeed" with missing outputs)
SWALLOWED_ERRORS = {"python": r"^\s*except\b", "r": r"\b(tryCatch|try)\s*\(", "stata": None, "spss": None}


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
    """prof is the data the script loads: the raw files (data preparation) or the cleaned dataset (analysis)."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return {"python": _py_header, "r": _r_header, "stata": _stata_header, "spss": _spss_header}[language](
        prof, model_desc, seed, alpha, stamp)


def _is_prepared(prof):
    ds = _datasets(prof)
    return bool(ds) and all(d.get("prepared") or d["dataset"] == PREPARED for d in ds)


def _date_columns(d):
    """Columns the cleaned CSV holds as text dates: the analysis reads them back as dates."""
    return [c["name"] for c in d["columns"] if c.get("kind") in ("date", "date (text)")] if d.get("prepared") or d["dataset"] == PREPARED else []


def _script_name(prof):
    return "analysis" if _is_prepared(prof) else "prepare_data"


LIBRARY = {"python": "lasda_tests.py", "r": "lasda_tests.R"}
LIBRARY_LOAD = 'exec((Path(__file__).resolve().parent / "lasda_tests.py").read_text(encoding="utf-8"), globals())'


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
        f"# LASDA {'analysis' if _is_prepared(prof) else 'data preparation'} script ({stamp})",
        f"# Written by LASDA {LASDA_VERSION} with {model}; checked by running it.",
        f"# To rerun: point DATA_DIR at the folder with the data, then run:  python {_script_name(prof)}.py",
        "import os, random, warnings",
        "from pathlib import Path",
        "import numpy as np",
        "import pandas as pd",
        "import statsmodels.api as sm",
        "import statsmodels.formula.api as smf",
        "import matplotlib",
        'matplotlib.use("Agg")',
        "import matplotlib.pyplot as plt",
        'warnings.filterwarnings("ignore", category=FutureWarning)',
        'if hasattr(pd.errors, "ChainedAssignmentError"):   # pandas 3: a change made on a copy does nothing; stop, do not go on with unchanged data',
        '    warnings.filterwarnings("error", category=pd.errors.ChainedAssignmentError)',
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
        '    """Save a table (DataFrame) as output/tables/<name>.csv; it appears in the report. A fitted model or its summary()',
        '    is saved as its table of coefficients."""',
        "    if not isinstance(table, pd.DataFrame) and hasattr(table, 'df') and hasattr(table, 'write_csv'):   # a small DuckDB result",
        "        table = table.df()",
        "    if hasattr(table, 'summary2'):",
        "        table = table.summary2()",
        "    if hasattr(table, 'tables') and len(table.tables) > 1:",
        "        part = table.tables[1]",
        "        table = part.reset_index().rename(columns={'index': 'term'}) if isinstance(part, pd.DataFrame) else pd.DataFrame(part.data[1:], columns=['term'] + list(part.data[0][1:]))",
        "    if isinstance(table, str):",
        "        raise TypeError(f'save_table needs a table (a DataFrame), not text: {name}')",
        '    pd.DataFrame(table).to_csv(OUT / "tables" / f"{name}.csv", index=index)',
        "def save_figure(fig, name):",
        '    """Save a matplotlib figure as output/figures/<name>.png; it appears in the report."""',
        '    fig.savefig(OUT / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")',
        "    plt.close(fig)",
        "def record_robustness(hypothesis_id, check, note=\"\", **values):",
        '    """Record one robustness check of a hypothesis: same fields as record_result (LASDA compares it with the main test)."""',
        "    keep = {k: v for k, v in values.items() if k in RESULT_COLUMNS and k not in ('hypothesis_id', 'test', 'note')}",
        "    record_result(hypothesis_id, f\"Robustness: {check}\", note=(\"robustness \" + str(note)).strip(), **keep)",
        "_RECODE_KEPT = []",
        "def lasda_recode(values, mapping):",
        '    """Recode the values of a column: lasda_recode(data["gender"], {"F": "Female", "M": "Male"}). Capitals and spaces do not matter',
        "    (\"male \" matches \"Male\"); a value that is already one of the new labels gets that label; any other value is KEPT as it was, never made blank (LASDA lists it), and a blank stays",
        '    blank. To make a value blank on purpose, map it to None."""',
        "    import re as _re",
        "    norm = lambda x: _re.sub(r'\\s+', ' ', x).strip().casefold() if isinstance(x, str) else x",
        "    loose = {norm(k): v for k, v in mapping.items()}",
        "    labels = {norm(v): v for v in mapping.values() if isinstance(v, str)}   # already one of the new labels: \"female\" is \"Female\"",
        "    kept = {}",
        "    def one(x):",
        "        if x is None or (isinstance(x, float) and x != x):",
        "            return x",
        "        if x in mapping:",
        "            return mapping[x]",
        "        if norm(x) in loose:",
        "            return loose[norm(x)]",
        "        if norm(x) in labels:",
        "            return labels[norm(x)]",
        "        kept[x] = kept.get(x, 0) + 1",
        "        return x",
        "    out = pd.Series([one(x) for x in values], index=values.index, name=values.name)",
        "    out = out.where(out.notna(), np.nan).infer_objects()",
        "    if kept:",
        "        _RECODE_KEPT.extend({'variable': str(values.name), 'value': str(k), 'rows': n} for k, n in kept.items())",
        "        print(f'lasda_recode {values.name}: kept as they were (not in the mapping): ' + ', '.join(f'{k!r} ({n})' for k, n in kept.items()))",
        '        pd.DataFrame(_RECODE_KEPT).to_csv(OUT / "tables" / "lasda_recode_kept.csv", index=False)',
        "    return out",
        "def save_analysis_data(data, name='analysis_data'):",
        '    """Save the prepared dataset as output/analysis_data.csv (stays on this computer) and return it. A DuckDB relation',
        '    (large data) is written piece by piece, never loaded whole."""',
        "    if not isinstance(data, pd.DataFrame) and hasattr(data, 'write_csv'):",
        '        data.write_csv(str(OUT / f"{name}.csv"), header=True)',
        "        return data",
        '    data.to_csv(OUT / f"{name}.csv", index=False)',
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
        LIBRARY_LOAD,
        *formats.python_helpers(_datasets(prof)).splitlines(),
        *_large_helpers(prof),
        "",
        "# ---- Load data (written by LASDA: columns renamed to clean names by position) ----",
    ]
    large = [d for d in _datasets(prof) if d.get("large") and not d.get("load_columns")]
    for d in _datasets(prof):
        if d.get("combined"):   # made from the tables above, further down
            continue
        if d in large:   # every row, never loaded whole: a DuckDB table with the clean column names
            top, _, _, _ = formats.source(d["file"])
            pairs = [(c["original"], c["name"]) for c in d["columns"]]
            L.append(f"lasda_table({_q(d['dataset'])}, DATA_DIR / {_q(top)}, {pairs!r}, delimiter={_q(d.get('delimiter', ','))}, "
                     f"encoding={_q(d.get('encoding', 'utf-8'))}, copy={_q(d.get('cache', ''))})")
            continue
        if d.get("load_columns"):   # a large prepared table: all rows, only the columns the plan uses
            top, _, _, _ = formats.source(d["file"])
            cols = [c["name"] for c in d["columns"] if c["name"] in d["load_columns"]]
            L.append(f"{d['dataset']} = pd.read_csv(DATA_DIR / {_q(top)}, usecols={cols!r}, engine=\"pyarrow\")   "
                     f"# {len(cols)} of {len(d['columns'])} columns: the ones the plan uses (all rows)")
            L.append(f"{d['dataset']} = {d['dataset']}[{cols!r}]")
            L.append(f"for _c in {d['dataset']}.select_dtypes(include=['object', 'string']).columns:   # text labels kept as categories: "
                     "a tenth of the memory")
            L.append(f"    {d['dataset']}[_c] = {d['dataset']}[_c].astype('category')")
            for c in _date_columns({**d, "columns": [x for x in d["columns"] if x["name"] in cols]}):
                L.append(f'{d["dataset"]}["{c}"] = pd.to_datetime({d["dataset"]}["{c}"], errors="coerce")')
            continue
        top, member, _, packed = formats.source(d["file"])
        path = f"DATA_DIR / {_q(top)}"
        if packed:
            path = f"unpack({path}{', ' + _q(member) if member else ''})"
        name, ext = d["dataset"], d["ext"]
        if ext in formats.TEXT:
            enc = "utf-8-sig" if d.get("encoding", "utf-8") == "utf-8" else "latin-1"
            L.append(f"{name} = pd.read_csv({path}, sep={_q(d.get('delimiter', ','))}, encoding={_q(enc)}, low_memory=False)")
        elif ext in formats.EXCEL + (".ods",):
            L.append(f"{name} = pd.read_excel({path}, sheet_name={_q(formats.sheet(d['file'])) if formats.sheet(d['file']) else 0})")
        elif ext == ".dta":
            L.append(f"{name} = pd.read_stata({path}, convert_categoricals=False)")
        elif ext in formats.SPSS + (".por", ".sas7bdat", ".xpt"):
            read = {".por": "read_por", ".sas7bdat": "read_sas7bdat", ".xpt": "read_xport"}.get(ext, "read_sav")
            L.append("import pyreadstat")
            L.append(f"{name}, _meta_{name} = pyreadstat.{read}(str({path}))")
        elif ext in formats.ARROW:
            L.append(f"{name} = pd.read_{ext[1:]}({path})")
        elif ext in formats.JSON:
            L.append(f"{name} = read_json_table({path})")
        elif ext in formats.R_DATA:
            L.append(f"{name} = read_r_table({path}, {ext == '.rds'})")
        L.append(f"{name}.columns = {[c['name'] for c in d['columns']]!r}")
    for d in _datasets(prof):
        if d.get("combined"):
            L += combine.python_code(d["combined"]) + [f"{d['dataset']}.columns = {[c['name'] for c in d['columns']]!r}"]
    for d in _datasets(prof):
        if d in large or d.get("load_columns"):
            continue
        for c in _date_columns(d):
            L.append(f'{d["dataset"]}["{c}"] = pd.to_datetime({d["dataset"]}["{c}"], errors="coerce")')
    if large:   # the smaller tables can be joined with the large ones in SQL, by their names
        for d in _datasets(prof):
            if d not in large and not d.get("combined"):
                L.append(f"con.register({_q(d['dataset'])}, {d['dataset']})")
    L += ["", "# ---- Analysis ----", ""]
    return "\n".join(L)


def _large_helpers(prof):
    """The lines a script needs for large files: DuckDB (Step 4), or the memory note of a column-only load (Step 5)."""
    from . import bigdata
    ds = _datasets(prof)
    raw = [d for d in ds if d.get("large") and not d.get("load_columns")]
    cols = [d for d in ds if d.get("load_columns")]
    if not raw and not cols:
        return []
    need = bigdata.prep_need() if raw else sum(bigdata.analysis_need(d.get("rows") or 0, len(d["load_columns"])) for d in cols)
    L = ["", f"# LASDA memory need: {need} bytes   (large data: LASDA pauses the local model during the run only if this does not fit)"]
    if not raw:
        return L
    return L + [
        "# ---- Large data: DuckDB reads it piece by piece, so every row is used and memory stays under the cap ----",
        "import duckdb",
        "con = duckdb.connect()",
        "con.execute(f\"SET memory_limit='{os.environ.get('LASDA_DUCKDB_MEMORY', '4GB')}'\")",
        "con.execute(\"SET preserve_insertion_order=false\")",
        "con.execute(f\"SET temp_directory='{(Path(__file__).resolve().parent / 'duckdb_tmp').as_posix()}'\")",
        "def lasda_table(name, path, columns, delimiter=',', encoding='utf-8', copy=''):",
        '    """A large file as the DuckDB table `name`, with the clean column names. LASDA\'s compact copy of the file (made',
        '    when it first read the file) is used if it is on this computer; otherwise the file itself is read."""',
        "    q = lambda v: \"'\" + str(v).replace(\"'\", \"''\") + \"'\"",
        "    if copy and Path(copy).exists():",
        "        con.execute(f\"ATTACH {q(copy)} AS {name}_copy (READ_ONLY)\")",
        "        source = f\"{name}_copy.t\"",
        "    elif str(path).lower().endswith('.parquet'):",
        "        source = f\"read_parquet({q(Path(path).as_posix())})\"",
        "    else:",
        "        enc = 'latin-1' if encoding == 'latin1' else 'utf-8'",
        "        source = (f\"read_csv({q(Path(path).as_posix())}, delim={q(delimiter)}, header=true, encoding={q(enc)}, sample_size=-1, \"",
        "                  \"auto_type_candidates=['BIGINT', 'DOUBLE', 'DATE', 'TIMESTAMP', 'VARCHAR'])\")",
        "    names = ', '.join(f'\"{a}\" AS {b}' for a, b in columns)",
        "    rows = os.environ.get('LASDA_TRY_ROWS')   # set only while LASDA checks newly written code; Apply reads every row",
        "    con.execute(f\"CREATE VIEW {name} AS SELECT {names} FROM {source}\" + (f\" LIMIT {int(rows)}\" if rows else \"\"))",
    ]


def _r_header(prof, model, seed, alpha, stamp):
    L = [
        f"# LASDA {'analysis' if _is_prepared(prof) else 'data preparation'} script ({stamp})",
        f"# Written by LASDA {LASDA_VERSION} with {model}; checked by running it.",
        f"# To rerun: point DATA_DIR at the folder with the data, then run:  Rscript {_script_name(prof)}.R",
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
        ".recode_kept <- data.frame(variable = character(), value = character(), rows = integer())",
        "lasda_recode <- function(values, mapping, name = deparse(substitute(values))) {",
        '  # Recode the values of a column: lasda_recode(data$gender, c(F = "Female", M = "Male")). Capitals and spaces do not matter;',
        "  # a value that is already one of the new labels gets that label; any other value is KEPT as it was, never made NA (LASDA lists it), and NA stays NA. To make a value NA on",
        "  # purpose, map it to NA.",
        "  name <- sub('^.*[$]', '', gsub('^.*\\\\[\\\\[.|.\\\\]\\\\]$', '', name))",
        "  norm <- function(x) tolower(trimws(gsub('\\\\s+', ' ', x)))",
        "  keys <- names(mapping); x <- as.character(values)",
        "  hit <- match(x, keys); loose <- match(norm(x), norm(keys)); hit[is.na(hit)] <- loose[is.na(hit)]",
        "  targets <- unname(as.character(mapping)); out <- x; out[!is.na(hit)] <- targets[hit[!is.na(hit)]]",
        "  lab <- if (is.character(mapping)) match(norm(x), norm(targets)) else rep(NA_integer_, length(x))   # already a new label",
        "  same <- is.na(hit) & !is.na(lab); out[same] <- targets[lab[same]]",
        "  left <- is.na(hit) & is.na(lab) & !is.na(x)",
        "  if (any(left)) {",
        "    tab <- table(x[left])",
        "    .recode_kept <<- rbind(.recode_kept, data.frame(variable = name, value = names(tab), rows = as.integer(tab)))",
        "    message('lasda_recode ', name, ': kept as they were (not in the mapping): ', paste0(names(tab), ' (', tab, ')', collapse = ', '))",
        '    write.csv(.recode_kept, file.path(OUT, "tables", "lasda_recode_kept.csv"), row.names = FALSE)',
        "  }",
        "  if (is.numeric(mapping) && !any(left)) out <- as.numeric(out)",
        "  out",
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
        *"\n".join(formats.r_helpers(_datasets(prof))).splitlines(),
        "",
        "# ---- Load data (written by LASDA: columns renamed to clean names by position) ----",
    ]
    for d in _datasets(prof):
        top, member, _, packed = formats.source(d["file"])
        path = f"file.path(DATA_DIR, {_q(top)})"
        if packed:
            path = f"unpack({path}{', ' + _q(member) if member else ''})"
        name, ext = d["dataset"], d["ext"]
        if d.get("combined"):
            L.append(f"# {d['combined']['text']} (made in data_preparation)")
        if ext in formats.TEXT:
            enc = "UTF-8-BOM" if d.get("encoding", "utf-8") == "utf-8" else "latin1"
            L.append(f"{name} <- read.csv({path}, sep = {_q(d.get('delimiter', ','))}, fileEncoding = {_q(enc)}, "
                     "check.names = FALSE, stringsAsFactors = FALSE)")
        elif ext in formats.EXCEL:
            L.append(f"{name} <- as.data.frame(readxl::read_excel({path}, sheet = {_q(formats.sheet(d['file'])) if formats.sheet(d['file']) else 1}))")
        elif ext == ".dta":
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::read_dta({path})))")
        elif ext in formats.SPSS + (".por", ".sas7bdat", ".xpt"):
            read = {".por": "read_por", ".sas7bdat": "read_sas", ".xpt": "read_xpt"}.get(ext, "read_sav")
            L.append(f"{name} <- as.data.frame(haven::zap_labels(haven::{read}({path})))")
        elif ext in formats.R_DATA:
            L.append(f"{name} <- read_r_table({path})")
        cols = ", ".join(_q(c["name"]) for c in d["columns"])
        L.append(f"names({name}) <- c({cols})")
        for c in _date_columns(d):
            L.append(f'{name}[["{c}"]] <- as.Date({name}[["{c}"]], optional = TRUE)')
    L += ["", "# ---- Analysis ----", ""]
    return "\n".join(L)


def _stata_header(prof, model, seed, alpha, stamp):
    L = [
        f"* LASDA {'analysis' if _is_prepared(prof) else 'data preparation'} script ({stamp})",
        f"* Written by LASDA {LASDA_VERSION} with {model}; checked by running it.",
        "* To rerun: set DATA_DIR below to the folder with the data, then run this do-file (Stata 16 or newer).",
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
        path = f'"$DATA_DIR/{formats.source(d["file"])[0]}"'
        sheet = f' sheet("{formats.sheet(d["file"])}")' if formats.sheet(d["file"]) else ""
        ext = d["ext"]
        if ext in formats.TEXT:
            delim = "tab" if d.get("delimiter") == "\t" else f'"{d.get("delimiter", ",")}"'
            enc = "utf-8" if d.get("encoding", "utf-8") == "utf-8" else "latin1"
            load = (f"import delimited using {path}, delimiters({delim}) varnames(nonames) rowrange(2) "
                    f"encoding(\"{enc}\") clear")
        elif ext in (".xlsx", ".xls"):
            load = f"import excel using {path},{sheet} cellrange(A2) clear"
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


def _spss_header(prof, model, seed, alpha, stamp):
    """SPSS data preparation: every file becomes a named dataset with the clean column names."""
    L = [
        f"* LASDA data preparation syntax ({stamp}).",
        f"* Written by LASDA {LASDA_VERSION} with {model}.",
        "* To rerun: set the data folder in the FILE HANDLE below, open this file in SPSS Statistics and Run All.",
        "* Relative paths (output/...) are read from SPSS's working folder: if needed, add CD '<this folder>'. first.",
        f"FILE HANDLE data_dir /NAME={_spss_q(prof['folder'])}.",
        f"SET SEED={int(seed)}.",
        "",
        "* ---- Load data (written by LASDA: columns renamed to clean names) ----.",
    ]
    for d in _datasets(prof):
        path = _spss_q("data_dir/" + formats.source(d["file"])[0])
        sheet = f"NAME {_spss_q(formats.sheet(d['file']))}" if formats.sheet(d["file"]) else "INDEX 1"
        ext, name = d["ext"], d["dataset"]
        cols = d["columns"]
        if ext in formats.TEXT:
            delim = "\\t" if d.get("delimiter") == "\t" else d.get("delimiter", ",")
            enc = "UTF8" if d.get("encoding", "utf-8") == "utf-8" else "Locale"
            fmt = lambda c: "F12.4" if c.get("mean") is not None or c.get("kind") in ("numeric", "integer (few values)") else "A255"   # noqa: E731
            L += [f"GET DATA /TYPE=TXT /FILE={path} /ENCODING='{enc}' /DELCASE=LINE /DELIMITERS=\"{delim}\"",
                  "  /QUALIFIER='\"' /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /VARIABLES="]
            L += [f"  {c['name']} {fmt(c)}" for c in cols]
            L[-1] += "."
            old = None
        elif ext == ".xlsx":
            L.append(f"GET DATA /TYPE=XLSX /FILE={path} /SHEET={sheet} /CELLRANGE=RANGE 'A2:{_excel_letters(len(cols))[-1]}1048576' /READNAMES=OFF.")
            old = [f"V{i}" for i in range(1, len(cols) + 1)]
        elif ext == ".dta":
            L.append(f"GET STATA FILE={path}.")
            old = [c["original"] for c in cols]
        else:
            L.append(f"GET FILE={path}.")
            old = [c["original"] for c in cols]
        if old:
            pairs = [(o, c["name"]) for o, c in zip(old, cols) if o.lower() != c["name"]]
            if pairs:
                L.append("RENAME VARIABLES (" + " ".join(o for o, _ in pairs) + " = " + " ".join(n for _, n in pairs) + ").")
        L += [f"DATASET NAME {name}.", "EXECUTE."]
    L += ["", "* ---- Data preparation ----.", ""]
    return "\n".join(L)


def _spss_q(s):
    return "'" + str(s).replace("'", "''") + "'"


SPSS_SAVE = ("DATASET ACTIVATE analysis_data.\n"
             "SAVE TRANSLATE OUTFILE='output/analysis_data.csv' /TYPE=CSV /ENCODING='UTF8' /FIELDNAMES /CELLS=VALUES /REPLACE.\n")


def spss_python():
    """SPSS Statistics runs syntax from its own Python ('import spss'); LASDA uses that to run SPSS syntax.
    Not tested on a machine with SPSS yet."""
    if IS_MAC:
        roots = glob.glob("/Applications/IBM SPSS Statistics*") + glob.glob("/Applications/SPSS*")
        pats = ["**/Python3/bin/python3", "**/Python3/bin/python"]
    elif IS_WINDOWS:
        roots = glob.glob(r"C:\Program Files\IBM\SPSS Statistics*") + glob.glob(r"C:\Program Files\IBM\SPSS\Statistics\*")
        pats = ["Python3/python.exe", "**/Python3/python.exe"]
    else:
        roots = glob.glob("/opt/IBM/SPSS*/**", recursive=False)
        pats = ["**/Python3/bin/python3"]
    for root in sorted(roots, reverse=True):
        for pat in pats:
            hits = sorted(glob.glob(str(Path(root) / pat), recursive=True))
            if hits:
                return hits[0]
    return None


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
    if d["ext"] in formats.TEXT:
        return [f"v{i}" for i in range(1, n + 1)]
    if d["ext"] in (".xlsx", ".xls"):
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


def script_forbidden_calls(language, text):
    """forbidden_calls for a whole script, as the researcher may have edited it (LASDA's own library loader is allowed)."""
    return forbidden_calls(language, text.replace(LIBRARY_LOAD, ""))


def forbidden_calls(language, body):
    hits = []
    for pat in FORBIDDEN[language]:
        m = re.search(pat, body, re.M | re.I if language == "stata" else re.M)
        if m:
            hits.append(m.group(0).strip())
    return hits


def run_script(job, language, script_path, tool_path, timeout, env=None):
    """Run the script in its folder. env: extra environment variables for this run. Returns (ok, log_text)."""
    cwd = script_path.parent
    if language == "python":
        from . import bigdata
        need = bigdata.script_need(script_path.read_text(encoding="utf-8", errors="replace"))
        if need and not (env or {}).get("LASDA_TRY_ROWS"):   # a large-data run: the model is paused only if it does not fit
            bigdata.make_room(job, need)
            env = {**(env or {}), "LASDA_DUCKDB_MEMORY": bigdata.duckdb_memory()}
        code, out = run_streamed(job, [tool_path, "-I", script_path.name], cwd=cwd, timeout=None if need else timeout,
                                 prefix="  │ ", env={**os.environ, **env} if env else None)
        return code == 0, out
    if language == "r":
        # source(echo=TRUE) prints each command before it runs, so the log shows which line failed
        src = f"source({json.dumps(script_path.name)}, echo = TRUE, max.deparse.length = 400, keep.source = TRUE)"
        code, out = run_streamed(job, [tool_path, "--no-save", "--no-restore", "-e", src], cwd=cwd, timeout=timeout,
                                 prefix="  │ ")
        return code == 0, out
    if language == "spss":
        (cwd / "output").mkdir(exist_ok=True)
        folder = str(cwd).replace("\\", "/").replace("'", "''")
        cmds = [f"CD '{folder}'.", f"INSERT FILE='{script_path.name}' ERROR=STOP."]
        code, out = run_streamed(job, [tool_path, "-c", "import spss; spss.Submit(" + json.dumps(cmds) + ")"],
                                 cwd=cwd, timeout=timeout, prefix="  │ ")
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
    return LANG_LABEL.get(language, "") if language in ("stata", "spss") else ""
