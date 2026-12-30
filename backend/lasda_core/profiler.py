"""Describes the selected data files (columns, types, missing values, summaries) for the page and the model.

The work runs as a script in LASDA's analysis Python, which has pandas and pyreadstat, so the helper app stays small.
The model only ever sees this profile (and, if the user allows it, a few example rows), never the whole dataset.
"""
import json
import subprocess
import tempfile
from pathlib import Path

from . import bigdata, formats
from .env_manager import _ensure_package, analysis_python, ensure_format_support
from .jobs import _no_window
from .names import clean_names, dataset_name

MAX_PROFILE_ROWS = 200_000  # very large files are profiled from their first rows

PROFILE_SCRIPT = r'''
import csv, json, math, re, sys, warnings
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore")
''' + formats.UNPACK_PY + formats.JSON_PY + formats.RDATA_PY + r'''args = json.load(open(sys.argv[1], encoding="utf-8"))
MAX_ROWS = args["max_rows"]

def sniff(path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                head = f.read(65536)
            break
        except UnicodeDecodeError:
            continue
    try:
        delim = csv.Sniffer().sniff(head.split("\n", 1)[0] + "\n", delimiters=",\t;|").delimiter
    except Exception:
        delim = "\t" if path.lower().endswith((".tsv", ".tab")) else ","
    return enc, delim

def load(path, ext, sheet=""):
    meta = {"labels": {}}
    if ext in (".csv", ".tsv", ".tab", ".txt"):
        enc, delim = sniff(path)
        meta.update(encoding="latin1" if enc == "latin-1" else "utf-8", delimiter=delim)
        df = pd.read_csv(path, sep=delim, encoding=enc, nrows=MAX_ROWS + 1, low_memory=False)
    elif ext in (".xlsx", ".xlsm", ".xls", ".ods"):
        xl = pd.ExcelFile(path)
        meta["sheets"] = xl.sheet_names
        if sheet and sheet not in xl.sheet_names:
            raise ValueError("there is no sheet named " + sheet)
        df = xl.parse(sheet or xl.sheet_names[0], nrows=MAX_ROWS + 1)
    elif ext == ".dta":
        with pd.io.stata.StataReader(path) as r:
            meta["labels"] = r.variable_labels()
        df = pd.read_stata(path, convert_categoricals=False)
    elif ext in (".sav", ".zsav", ".por", ".sas7bdat", ".xpt"):
        import pyreadstat
        read = {".por": "read_por", ".sas7bdat": "read_sas7bdat", ".xpt": "read_xport"}.get(ext, "read_sav")
        df, m = getattr(pyreadstat, read)(path, row_limit=MAX_ROWS + 1)
        meta["labels"] = m.column_names_to_labels or {}
        meta["value_labels"] = {k: {str(a): b for a, b in v.items()} for k, v in (m.variable_value_labels or {}).items()}
    elif ext == ".parquet":   # only the first rows: a large Parquet file is never read whole here
        import pyarrow.parquet as pq
        first = next(pq.ParquetFile(path).iter_batches(batch_size=MAX_ROWS + 1), None)
        df = first.to_pandas() if first is not None else pd.read_parquet(path)
    elif ext == ".feather":
        df = pd.read_feather(path)
    elif ext in (".json", ".jsonl", ".ndjson"):
        df = read_json_table(path)
    elif ext in (".rds", ".rdata", ".rda"):
        df = read_r_table(path, ext == ".rds")
    else:
        raise ValueError("unsupported file type " + ext)
    truncated = len(df) > MAX_ROWS
    return df.head(MAX_ROWS), meta, truncated

def duck_source(path, ext, meta):
    """The DuckDB expression that reads a large file (types from the whole file, so a late odd value cannot break a run)."""
    q = lambda v: "'" + str(v).replace("'", "''") + "'"
    if ext == ".parquet":
        return f"read_parquet({q(path)})"
    enc = "latin-1" if meta.get("encoding") == "latin1" else "utf-8"
    return (f"read_csv({q(path)}, delim={q(meta.get('delimiter', ','))}, header=true, encoding={q(enc)}, sample_size=-1, "
            "auto_type_candidates=['BIGINT', 'DOUBLE', 'DATE', 'TIMESTAMP', 'VARCHAR'])")   # "Yes"/"No" stay text, as written


def load_large(path, ext, spec):
    """A large file, every row: imported once into LASDA's DuckDB copy (spec["cache"], reused by Ask and the next
    profile), then summarised there. Returns the first rows (for types and the preview) and the whole file's figures."""
    import duckdb, os
    meta = {"labels": {}}
    if ext != ".parquet":
        enc, delim = sniff(path)
        meta.update(encoding="latin1" if enc == "latin-1" else "utf-8", delimiter=delim)
    cache = spec["cache"]
    saved = cache + ".profile.json"
    if os.path.exists(saved) and os.path.exists(cache):   # looked at before: the same figures, at once
        got = json.load(open(saved, encoding="utf-8"))
        con = duckdb.connect(cache, read_only=True)
        df = con.execute(f"SELECT * FROM t LIMIT {MAX_ROWS}").df()
        con.close()
        return df, got["meta"], got["n"], got["full"]
    con = duckdb.connect(cache)
    con.execute(f"SET memory_limit='{args.get('duckdb_memory', '2GB')}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{os.path.dirname(cache)}'")
    have = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 't'").fetchall()[0][0]
    if not have:
        con.execute(f"CREATE TABLE t AS SELECT * FROM {duck_source(path, ext, meta)}")
    n = con.execute("SELECT count(*) FROM t").fetchall()[0][0]
    summary = {r[0]: r for r in con.execute("SUMMARIZE t").fetchall()}   # name, type, min, max, approx_unique, avg, std, q25, q50, q75, count, null_percentage
    low = [c for c, r in summary.items() if r[4] is not None and r[4] <= CATEGORY_VALUES * 1.3]
    hist = {}
    if low:
        cols = ", ".join(f'histogram("{c}")' for c in low)
        for c, h in zip(low, con.execute(f"SELECT {cols} FROM t").fetchall()[0]):
            hist[c] = dict(sorted(((str(k), int(v)) for k, v in (h or {}).items()), key=lambda kv: -kv[1]))
    for c, r in summary.items():   # many different values: the six most common, counted over every row
        if c not in hist and str(r[1]).upper() == "VARCHAR":
            hist[c] = {str(k): int(v) for k, v in con.execute(f'SELECT "{c}", count(*) FROM t WHERE "{c}" IS NOT NULL '
                                                                f'GROUP BY 1 ORDER BY 2 DESC LIMIT 6').fetchall()}
            hist[c]["__many__"] = 1
    codes = {}
    for c, r in summary.items():   # exact counts of codes for a missing answer (-99, 999, 9 on a 1-7 scale)
        if str(r[1]).upper() in ("BIGINT", "INTEGER", "SMALLINT", "TINYINT", "HUGEINT") and r[2] is not None:
            lo, hi = float(r[2]), float(r[3])
            cand = sorted(k for k in NEG_CODES | POS_CODES | {8, 9} if lo <= k <= hi)
            if cand:
                got = con.execute("SELECT " + ", ".join(f'count(*) FILTER (WHERE "{c}" = {k})' for k in cand) + " FROM t").fetchall()[0]
                codes[c] = {str(k): int(v) for k, v in zip(cand, got) if v}
    df = con.execute(f"SELECT * FROM t LIMIT {MAX_ROWS}").df()
    con.close()
    full = {}
    for c, r in summary.items():
        numeric = r[5] is not None and str(r[1]).upper() not in ("VARCHAR", "DATE", "TIMESTAMP", "BOOLEAN")
        many = hist.get(c, {}).pop("__many__", None)
        f = {"missing_pct": round(float(r[11] or 0), 1), "n_missing": int(round(n * float(r[11] or 0) / 100)),
             "n_unique": int(min(n, len(hist[c]) if c in hist and not many else (r[4] or 0)))}
        if numeric:
            f.update(mean=num(r[5]), sd=num(r[6]), min=num(r[2]), max=num(r[3]))
        if c in hist:
            f["top_values"] = {k[:60]: v for k, v in list(hist[c].items())[:CATEGORY_VALUES]}
        if c in codes:
            f["_codes"] = codes[c]
        full[c] = f
    json.dump({"meta": meta, "n": n, "full": full}, open(saved, "w", encoding="utf-8"))
    return df, meta, n, full


def num(x):
    try:
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else round(x, 4)
    except Exception:
        return None

def kind(s):
    if pd.api.types.is_bool_dtype(s):
        return "binary"
    if pd.api.types.is_numeric_dtype(s):
        vals = s.dropna().unique()
        if len(vals) <= 2:
            return "binary"
        if len(vals) <= 10 and all(float(v).is_integer() for v in vals):
            return "integer (few values)"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    nun = s.nunique(dropna=True)
    if nun <= max(20, 0.05 * max(len(s), 1)):
        return "categorical"
    parsed = pd.to_datetime(s.dropna().head(200), errors="coerce")
    if len(parsed) and parsed.notna().mean() > 0.9:
        return "date (text)"
    return "text"

THOUSANDS = re.compile(r"^[-+]?\d{1,3}([,' ]\d{3})+(\.\d+)?$")
NEG_CODES = {-1, -7, -8, -9, -77, -88, -97, -98, -99, -999, -9999, -99999}
POS_CODES = {98, 99, 998, 999, 9998, 9999, 99999, 999999}
CATEGORY_VALUES = 50   # a column with this many different values or fewer is a category: all its values are kept
MISSING_WORDS = re.compile(r"missing|don'?t know|do not know|refus|not applicable|no answer|n/a|not asked|skipped", re.I)

def as_number(v):
    """A number written as text ("1,250", "$3,400", "45%"), or None."""
    t = re.sub(r"\s*%$", "", re.sub(r"^([-+]?)[\s$€£¥]+", r"\1", v.strip()))
    if THOUSANDS.match(t):
        t = re.sub(r"[,' ]", "", t)
    try:
        x = float(t)
        return None if math.isnan(x) else x
    except ValueError:
        return None

def text_numbers(s):
    """Mostly numbers, stored as text: separators, currency, percent signs or a few words such as "n/a"."""
    vc = s.dropna().astype(str).value_counts()
    if not len(vc):
        return None
    parsed = {v: as_number(v) for v in vc.index}
    good = sum(n for v, n in vc.items() if parsed[v] is not None)
    total = int(vc.sum())
    if good < 0.9 * total or good < 3:
        return None
    styled = [v for v in vc.index if parsed[v] is not None and not re.fullmatch(r"[-+]?\d+(\.\d+)?", v.strip())]
    other = {str(v)[:30]: int(n) for v, n in vc.items() if parsed[v] is None}
    if not styled and not other:
        return None
    return {"type": "text_numbers", "examples": [str(v)[:20] for v in styled[:3]], "other": dict(list(other.items())[:5])}

def missing_codes(s, value_labels):
    """Values that look like codes for a missing answer (-99, 999, 9 on a 1-5 scale) rather than real values."""
    vals = s.dropna()
    if not len(vals) or not (vals % 1 == 0).all():
        return None
    counts = vals.value_counts()
    found = {}
    lo, hi = vals.min(), vals.max()
    for code in sorted(NEG_CODES | POS_CODES | {8, 9}):   # only the known codes: an ID column has thousands of values
        if not (lo <= code <= hi) or code not in counts.index:
            continue
        n = counts[code]
        rest = vals[vals != code]
        if not len(rest):
            continue
        if code in NEG_CODES and rest.min() >= 0:
            found[code] = int(n)
        elif code in POS_CODES and code >= 1.1 * rest.max() and n >= 2:
            found[code] = int(n)
        elif code in (8, 9) and rest.max() <= 7 and rest.min() >= 0 and n >= 2 and rest.nunique() >= 3:
            found[code] = int(n)
    for code, label in (value_labels or {}).items():   # SPSS or Stata labels such as 99 = "Don't know"
        try:
            c = int(float(code))
        except ValueError:
            continue
        if MISSING_WORDS.search(str(label)) and c in counts.index:
            found[c] = int(counts[c])
    if not found:
        return None
    return {"type": "missing_codes", "codes": {str(k): v for k, v in sorted(found.items())}}

out = []
for spec in args["files"]:
    ext = spec["ext"]
    full, total = {}, None
    try:
        path = str(unpack(spec["path"], spec["member"])) if spec["packed"] else spec["path"]
        if spec.get("large"):
            df, meta, total, full = load_large(path, ext, spec)
            truncated = False
        else:
            df, meta, truncated = load(path, ext, spec.get("sheet"))
    except Exception as e:
        out.append({"file": spec["file"], "error": f"{type(e).__name__}: {e}"})
        continue
    cols = []
    for i, c in enumerate(df.columns):
        s = df[c]
        info = {"original": str(c), "kind": kind(s), "missing_pct": round(float(s.isna().mean()) * 100, 1),
                "n_missing": int(s.isna().sum()), "n_unique": int(s.nunique(dropna=True))}
        lab = meta["labels"].get(c) if meta.get("labels") else None
        if lab:
            info["label"] = str(lab)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.describe()
            info.update(mean=num(d.get("mean")), sd=num(d.get("std")), min=num(d.get("min")), max=num(d.get("max")))
            vals = s.dropna()
            info["integer"] = bool(len(vals) and (vals % 1 == 0).all())
        else:
            top = s.astype("string").value_counts(dropna=True).head(CATEGORY_VALUES if info["n_unique"] <= CATEGORY_VALUES else 6)   # every group of a category
            info["top_values"] = {str(k)[:60]: int(v) for k, v in top.items()}
        vl = (meta.get("value_labels") or {}).get(c)
        if vl:
            info["value_labels"] = dict(list(vl.items())[:12])
        try:   # data problems Step 3 shows (fixed only if the researcher asks for it in Step 4)
            numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            issue = missing_codes(s, vl) if numeric else (
                text_numbers(s) if s.dtype == object or pd.api.types.is_string_dtype(s) else None)
            if issue:
                info["issues"] = [issue]
        except Exception:
            pass
        if str(c) in full:   # a large file: the figures of every row (DuckDB), not of the first rows
            exact = full[str(c)].pop("_codes", {})
            info.update(full[str(c)])
            for x in info.get("issues") or []:
                if x.get("type") == "missing_codes":
                    x["codes"] = {k: exact.get(k, 0) for k in x["codes"] if exact.get(k)} or x["codes"]   # counted over every row
        cols.append(info)
    sample = df.head(5).astype(object).where(df.head(5).notna(), None)
    rows = [[(str(v)[:40] if v is not None else None) for v in r] for r in sample.values.tolist()]
    out.append({"file": spec["file"], "ext": ext, "rows": int(total if total is not None else len(df)), "truncated": truncated,
                **({"large": True, "bytes": spec["bytes"], "cache": spec["cache"]} if spec.get("large") else {}),
                "columns": cols, "sample_rows": rows,
                **{k: meta[k] for k in ("encoding", "delimiter", "sheets") if k in meta}})
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
'''


ROWS_SCRIPT = PROFILE_SCRIPT.split("def num(x):")[0] + r'''
spec = args["files"][0]
df, meta, truncated = load(str(unpack(spec["path"], spec["member"])) if spec["packed"] else spec["path"], spec["ext"], spec.get("sheet"))
df = df.head(MAX_ROWS)
rows = [[None if v is None else str(v)[:80] for v in r] for r in df.astype(object).where(df.notna(), None).values.tolist()]
json.dump({"rows": rows}, open(sys.argv[2], "w", encoding="utf-8"))
'''


def rows(folder, file, n=500):
    """The first n rows of one data file, as text (Step 3's Data view). The data stays on this computer."""
    py = analysis_python()
    if not py:
        raise RuntimeError("LASDA's Python environment is not installed. Finish Step 1 first.")
    folder = Path(folder).expanduser().resolve()
    spec = formats.check(folder, file)
    ensure_format_support([spec["ext"]])
    with tempfile.TemporaryDirectory() as tmp:
        script, args_f, out_f = Path(tmp) / "rows.py", Path(tmp) / "args.json", Path(tmp) / "out.json"
        script.write_text(ROWS_SCRIPT, encoding="utf-8")
        args_f.write_text(json.dumps({"files": [spec], "max_rows": int(n)}),
                          encoding="utf-8")
        r = subprocess.run([py, "-I", str(script), str(args_f), str(out_f)], capture_output=True, text=True,
                           timeout=600, **_no_window())
        if r.returncode != 0 or not out_f.exists():
            raise RuntimeError("Could not read the file:\n" + (r.stderr or r.stdout)[-1200:])
        return json.loads(out_f.read_text(encoding="utf-8"))["rows"]


def scan_folder(folder):
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    files, notes = formats.scan(p)
    return {"folder": str(p.resolve()), "files": files, "notes": notes}


def profile(folder, files):
    py = analysis_python()
    if not py:
        raise RuntimeError("LASDA's Python environment is not installed. Finish Step 1 first.")
    folder = Path(folder).expanduser().resolve()
    specs = [formats.check(folder, name) for name in files]
    ensure_format_support([x["ext"] for x in specs])
    for x in specs:   # a large CSV or Parquet file: every row is checked with DuckDB, in pieces
        if not x["packed"] and bigdata.is_large(x["path"], x["ext"]):
            x["large"], x["bytes"], x["cache"] = True, Path(x["path"]).stat().st_size, str(bigdata.cache_file(x["path"]))
    if any(x.get("large") for x in specs):
        _ensure_package("duckdb", "duckdb", "Large data files")
        for x in specs:
            if x.get("large") and not Path(x["cache"]).exists():
                bigdata.check_disk(bigdata.cache_dir(), int(x["bytes"] * 0.8), f"Reading {Path(x['path']).name} ({bigdata.gb(x['bytes'])})")
    with tempfile.TemporaryDirectory() as tmp:
        script, args_f, out_f = Path(tmp) / "profile.py", Path(tmp) / "args.json", Path(tmp) / "out.json"
        script.write_text(PROFILE_SCRIPT, encoding="utf-8")
        args_f.write_text(json.dumps({"files": specs, "max_rows": MAX_PROFILE_ROWS, "duckdb_memory": bigdata.duckdb_memory()}),
                          encoding="utf-8")
        r = subprocess.run([py, "-I", str(script), str(args_f), str(out_f)], capture_output=True, text=True,
                           timeout=None if any(x.get("large") for x in specs) else 600, **_no_window())
        if r.returncode != 0 or not out_f.exists():
            raise RuntimeError("Could not read the data files:\n" + (r.stderr or r.stdout)[-1500:])
        result = json.loads(out_f.read_text(encoding="utf-8"))
    taken = set()
    for d in result:
        name = formats.sheet(d["file"])
        d["dataset"] = dataset_name(name + ".x" if name else d["file"].rsplit("/", 1)[-1], taken)   # data.zip/survey.csv -> survey
        d["languages"] = formats.languages(d["file"])
        if "columns" in d:
            for c, clean in zip(d["columns"], clean_names([c["original"] for c in d["columns"]])):
                c["name"] = clean
    return {"folder": str(folder), "datasets": result}


def profile_for_prompt(prof, include_samples, max_cols=150, hide_flags=False):
    """Compact text description of the data for the model. hide_flags leaves out the *_outlier flag columns that the
    data preparation adds (they are bookkeeping, not variables to analyse)."""
    lines = []
    for d in prof["datasets"]:
        if d.get("error"):
            continue
        if hide_flags:
            d = {**d, "columns": [c for c in d["columns"] if not c["name"].endswith("_outlier")]}
        trunc = " (profiled from the first rows only)" if d.get("truncated") else ""
        lines.append(f"### Dataset `{d['dataset']}` from file {d['file']}: {d['rows']} rows, "
                     f"{len(d['columns'])} columns{trunc}")
        for c in d["columns"][:max_cols]:
            parts = [f"- `{c['name']}`", c["kind"], f"missing {c['missing_pct']}%", f"{c['n_unique']} distinct"]
            if c.get("label"):
                parts.append(f'label "{c["label"]}"')
            if c["original"] != c["name"]:
                parts.append(f'original name "{c["original"]}"')
            if c.get("mean") is not None:
                parts.append(f"mean {c['mean']}, sd {c['sd']}, range {c['min']} to {c['max']}")
            if c.get("top_values") and (c["kind"] != "text" or include_samples):   # free text is the data itself, not a description
                every = c["n_unique"] <= len(c["top_values"])   # a category: every value, so a recoding can cover them all
                parts.append(("values: " if every else "most common values: ") + ", ".join(f"{k} ({v})" for k, v in c["top_values"].items()))
            if c.get("value_labels"):
                parts.append("codes: " + ", ".join(f"{k}={v}" for k, v in list(c["value_labels"].items())[:8]))
            parts += [f"check: {issue_text(x)}" for x in c.get("issues") or []]
            lines.append("; ".join(parts))
        if len(d["columns"]) > max_cols:
            rest = ", ".join(c["name"] for c in d["columns"][max_cols:])
            lines.append(f"- (more columns, names only): {rest}")
        if include_samples and d.get("sample_rows"):
            lines.append("Example rows (" + ", ".join(c["name"] for c in d["columns"][:30]) + "):")
            for r in d["sample_rows"][:5]:
                lines.append("  " + " | ".join("NA" if v is None else str(v) for v in r[:30]))
        lines.append("")
    return "\n".join(lines)


def issue_text(x):
    """One data problem the profile found, in plain words."""
    if x.get("type") == "text_numbers":
        ex = ", ".join(f'"{v}"' for v in x.get("examples") or [])
        other = ", ".join(f'"{k}" ({v})' for k, v in (x.get("other") or {}).items())
        return ("numbers stored as text" + (f" (written like {ex})" if ex else "")
                + (f"; values that are not numbers: {other}" if other else ""))
    if x.get("type") == "missing_codes":
        codes = ", ".join(f"{k} ({v} rows)" for k, v in (x.get("codes") or {}).items())
        return f"possible missing-value codes, counted as real values unless treated as missing: {codes}"
    return ""


def all_column_names(prof):
    names = set()
    for d in prof["datasets"]:
        for c in d.get("columns", []):
            names.add(c["name"])
    return names
