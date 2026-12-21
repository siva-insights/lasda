"""Describes the selected data files (columns, types, missing values, summaries) for the page and the model.

The work runs as a script in LASDA's analysis Python, which has pandas and pyreadstat, so the helper app stays small.
The model only ever sees this profile (and, if the user allows it, a few example rows), never the whole dataset.
"""
import json
import subprocess
import tempfile
from pathlib import Path

from . import formats
from .env_manager import analysis_python, ensure_format_support
from .jobs import _no_window
from .names import clean_names, dataset_name

MAX_PROFILE_ROWS = 200_000  # very large files are profiled from their first rows

PROFILE_SCRIPT = r'''
import csv, json, math, sys, warnings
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
    elif ext == ".parquet":
        df = pd.read_parquet(path)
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

out = []
for spec in args["files"]:
    ext = spec["ext"]
    try:
        path = str(unpack(spec["path"], spec["member"])) if spec["packed"] else spec["path"]
        df, meta, truncated = load(path, ext, spec.get("sheet"))
    except Exception as e:
        out.append({"file": spec["file"], "error": f"{type(e).__name__}: {e}"})
        continue
    cols = []
    for i, c in enumerate(df.columns):
        s = df[c]
        info = {"original": str(c), "kind": kind(s), "missing_pct": round(float(s.isna().mean()) * 100, 1),
                "n_unique": int(s.nunique(dropna=True))}
        lab = meta["labels"].get(c) if meta.get("labels") else None
        if lab:
            info["label"] = str(lab)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.describe()
            info.update(mean=num(d.get("mean")), sd=num(d.get("std")), min=num(d.get("min")), max=num(d.get("max")))
            vals = s.dropna()
            info["integer"] = bool(len(vals) and (vals % 1 == 0).all())
        else:
            top = s.astype("string").value_counts(dropna=True).head(6)
            info["top_values"] = {str(k)[:60]: int(v) for k, v in top.items()}
        vl = (meta.get("value_labels") or {}).get(c)
        if vl:
            info["value_labels"] = dict(list(vl.items())[:12])
        cols.append(info)
    sample = df.head(5).astype(object).where(df.head(5).notna(), None)
    rows = [[(str(v)[:40] if v is not None else None) for v in r] for r in sample.values.tolist()]
    out.append({"file": spec["file"], "ext": ext, "rows": int(len(df)), "truncated": truncated,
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
    """The first n rows of one data file, as text (Step 2's Data view). The data stays on this computer."""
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
    with tempfile.TemporaryDirectory() as tmp:
        script, args_f, out_f = Path(tmp) / "profile.py", Path(tmp) / "args.json", Path(tmp) / "out.json"
        script.write_text(PROFILE_SCRIPT, encoding="utf-8")
        args_f.write_text(json.dumps({"files": specs, "max_rows": MAX_PROFILE_ROWS}), encoding="utf-8")
        r = subprocess.run([py, "-I", str(script), str(args_f), str(out_f)], capture_output=True, text=True,
                           timeout=600, **_no_window())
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
                parts.append("values: " + ", ".join(f"{k} ({v})" for k, v in list(c["top_values"].items())[:5]))
            if c.get("value_labels"):
                parts.append("codes: " + ", ".join(f"{k}={v}" for k, v in list(c["value_labels"].items())[:8]))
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


def all_column_names(prof):
    names = set()
    for d in prof["datasets"]:
        for c in d.get("columns", []):
            names.add(c["name"])
    return names
