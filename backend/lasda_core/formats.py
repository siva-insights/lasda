"""The data files LASDA reads: which formats, which language can load them, and files inside archives.

A file inside an archive is named "archive/file inside" ("data.zip/survey.csv"); a .gz file is one packed file
("survey.csv.gz"). Scripts open them from the original archive into a temporary folder; the data folder is not changed.
A sheet of a workbook is named "workbook/sheet" ("survey.xlsx/Wave 2"); the workbook alone means its first sheet."""
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

TEXT = (".csv", ".tsv", ".tab", ".txt")
EXCEL = (".xlsx", ".xlsm", ".xls")
SPSS = (".sav", ".zsav")
R_DATA = (".rds", ".rdata", ".rda")
JSON = (".json", ".jsonl", ".ndjson")
ARROW = (".parquet", ".feather")
PYTHON_ONLY = JSON + ARROW + (".ods",)

# Stata and SPSS read what their own import commands read directly; the other formats go through Python or R in Step 3
SUPPORTED = {
    "python": {*TEXT, *EXCEL, *SPSS, *R_DATA, *PYTHON_ONLY, ".dta", ".por", ".sas7bdat", ".xpt"},
    "r": {*TEXT, *EXCEL, *SPSS, *R_DATA, ".dta", ".por", ".sas7bdat", ".xpt"},
    "stata": {*TEXT, ".xlsx", ".xls", ".dta", ".sav"},
    "spss": {*TEXT, ".xlsx", ".dta", *SPSS},
}
ALL = SUPPORTED["python"]
TARS = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
ARCHIVES = (".zip",) + TARS
CANNOT_OPEN = {".rar": "RAR", ".7z": "7-Zip"}
IN_WORDS = ("CSV, TSV and text files, Excel (.xlsx, .xls, .xlsm), OpenDocument (.ods), Stata (.dta), SPSS (.sav, .zsav, .por), "
            "SAS (.sas7bdat, .xpt), R (.rds, .RData), JSON, Parquet and Feather, also inside .zip, .tar and .gz files")

# Packages installed the first time a format needs one: extension -> (module, package, name in messages)
PACKAGES = {**{e: ("pyarrow", "pyarrow", "Parquet and Feather") for e in ARROW}, ".xls": ("xlrd", "xlrd", "Excel .xls"),
            ".ods": ("odf", "odfpy", "OpenDocument"), **{e: ("rdata", "rdata", "R data file") for e in R_DATA}}


def is_gz(name):
    return name.lower().endswith((".gz", ".gzip")) and not name.lower().endswith(TARS)


def _ext(name):
    """The format of a file, looking through .gz ("survey.csv.gz" is a .csv; a bare "survey.gz" is read as text)."""
    if is_gz(name):
        return PurePosixPath(name[:name.rfind(".")]).suffix.lower() or ".csv"
    return PurePosixPath(name).suffix.lower()


_SHEET = re.compile(r"^(.+\.(?:xlsx|xlsm|xls|ods))/([^/]+)$", re.I)


def sheet(file):
    """The sheet a name like "survey.xlsx/Wave 2" means, or "" (the first sheet)."""
    m = _SHEET.match(str(file))
    return m.group(2) if m else ""


def source(file):
    """(file in the data folder, file inside it or "", format, packed?)"""
    m = _SHEET.match(str(file))
    file = m.group(1) if m else file
    top, _, member = str(file).partition("/")
    if member and top.lower().endswith(ARCHIVES):
        return top, member, _ext(member), True
    return str(file), "", _ext(str(file)), is_gz(str(file))


def languages(file):
    """The languages whose own code can load this file (Stata and SPSS cannot look inside archives)."""
    _, _, ext, packed = source(file)
    return [k for k, exts in SUPPORTED.items() if ext in exts and not (packed and k in ("stata", "spss"))]


def _wanted(name):
    parts = PurePosixPath(name).parts
    return (_ext(name) in ALL and "__MACOSX" not in parts and ".." not in parts and not name.startswith("/")
            and not parts[-1].startswith((".", "~$")))


def members(path):
    """[(name, size)] of the data files inside an archive. Raises ValueError with a plain reason when it cannot be used."""
    path = Path(path)
    try:
        if path.name.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                found = [i for i in z.infolist() if not i.is_dir() and _wanted(i.filename)]
                if any(i.flag_bits & 1 for i in found):
                    raise ValueError("it is password-protected: unpack it first")
                out = [(i.filename, i.file_size) for i in found]
        else:
            with tarfile.open(path) as t:
                out = [(m.name, m.size) for m in t.getmembers() if m.isfile() and _wanted(m.name)]
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError, NotImplementedError) as e:
        raise ValueError(f"it cannot be opened ({e})")
    if not out:
        raise ValueError("there is no data file LASDA reads inside")
    return sorted(out)


def scan(folder):
    """The data files in a folder, archives looked into, and notes on files LASDA sees but cannot use."""
    files, notes = [], []

    def add(name, size):
        files.append({"file": name, "ext": source(name)[2], "size_bytes": size, "languages": languages(name),
                      "packed": source(name)[3]})
    for f in sorted(Path(folder).iterdir()):
        low = f.name.lower()
        if not f.is_file() or f.name.startswith(("~$", ".")):
            continue
        if low.endswith(ARCHIVES):
            try:
                for name, size in members(f):
                    add(f"{f.name}/{name}", size)
            except ValueError as e:
                notes.append(f"{f.name}: {e}.")
        elif f.suffix.lower() in CANNOT_OPEN:
            notes.append(f"{f.name}: LASDA cannot open {CANNOT_OPEN[f.suffix.lower()]} files: unpack it first.")
        elif _ext(f.name) in ALL:
            add(f.name, f.stat().st_size)
    return files, notes


def check(folder, file):
    """The spec of one chosen file for the reading scripts; only files of the chosen folder, or inside its archives."""
    folder = Path(folder)
    top, member, ext, packed = source(file)
    f = folder / top
    if not f.is_file() or f.resolve().parent != folder or (member and member not in {n for n, _ in members(f)}):
        raise ValueError(f"Not a file in the chosen folder: {file}")
    return {"file": file, "path": str(f), "member": member, "ext": ext, "packed": packed, "sheet": sheet(file)}


# ---------- The same reading code in the profile script and in the scripts LASDA writes ----------

UNPACK_PY = '''def unpack(archive, member="", _made=[]):
    """One file out of a .zip, .tar or .gz file, in a temporary folder (the original is not changed). Returns its path."""
    import gzip, shutil, tarfile, tempfile, zipfile
    archive = Path(archive)
    if not _made:
        _made.append(tempfile.TemporaryDirectory())
    out = Path(tempfile.mkdtemp(dir=_made[0].name)) / (Path(member).name or archive.stem)
    if archive.name.lower().endswith(".zip"):
        source = zipfile.ZipFile(archive).open(member)
    elif member:
        source = tarfile.open(archive).extractfile(member)
    else:
        source = gzip.open(archive)
    with source, open(out, "wb") as f:
        shutil.copyfileobj(source, f)
    return unpack(out) if member and out.suffix.lower() in (".gz", ".gzip") else out
'''
JSON_PY = '''def read_json_table(path):
    """A JSON file as a table: a list of records (also one per line, or inside an object), or columns of values."""
    import json
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        tables = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        table = pd.json_normalize(max(tables, key=len)) if tables else pd.DataFrame(data)
    else:
        table = pd.json_normalize(data) if data and isinstance(data[0], dict) else pd.DataFrame(data)
    for c in table.columns:   # lists inside a cell become text
        if table[c].map(lambda v: isinstance(v, (list, dict))).any():
            table[c] = table[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return table
'''
RDATA_PY = '''def read_r_table(path, one):
    """The data frame in an R file (.rds; for .RData the first data frame in it)."""
    import rdata
    found = [rdata.read_rds(path)] if one else list(rdata.read_rda(path).values())
    tables = [x for x in found if isinstance(x, pd.DataFrame)]
    if not tables:
        raise ValueError("there is no data frame in this R file")
    table = tables[0].reset_index(drop=True)
    for c in table.columns:   # factors as text, like every other format
        if isinstance(table[c].dtype, pd.CategoricalDtype):
            table[c] = table[c].astype(object)
    return table
'''
UNPACK_R = '''unpack <- function(archive, member = "") {
  # One file out of a .zip, .tar or .gz file, in a temporary folder (the original is not changed). Returns its path.
  dir <- tempfile("lasda_"); dir.create(dir)
  if (grepl("\\\\.zip$", archive, ignore.case = TRUE)) {
    out <- utils::unzip(archive, files = member, exdir = dir, junkpaths = TRUE)
  } else if (nzchar(member)) {
    utils::untar(archive, files = member, exdir = dir, tar = "internal")
    out <- file.path(dir, member)
  } else {
    out <- file.path(dir, sub("\\\\.gz(ip)?$", "", basename(archive), ignore.case = TRUE))
    from <- gzfile(archive, "rb"); to <- file(out, "wb")
    while (length(part <- readBin(from, "raw", 1e7)) > 0) writeBin(part, to)
    close(from); close(to)
  }
  if (nzchar(member) && grepl("\\\\.gz(ip)?$", out, ignore.case = TRUE)) unpack(out) else out
}'''
RDATA_R = '''read_r_table <- function(path) {
  # The data frame in an R file (.rds; for .RData the first data frame in it); factors as text, like every other format
  if (grepl("\\\\.rds$", path, ignore.case = TRUE)) found <- list(readRDS(path)) else {
    box <- new.env(); found <- mget(load(path, envir = box), envir = box)
  }
  data <- as.data.frame(Filter(is.data.frame, found)[[1]])
  data[] <- lapply(data, function(x) if (is.factor(x)) as.character(x) else x)
  data
}'''


def python_helpers(datasets):
    """The helper functions a Python script needs for these files (none for plain ones)."""
    exts = {d["ext"] for d in datasets}
    return ((UNPACK_PY if any(source(d["file"])[3] for d in datasets) else "") + (JSON_PY if exts & {*JSON} else "")
            + (RDATA_PY if exts & {*R_DATA} else ""))


def r_helpers(datasets):
    exts = {d["ext"] for d in datasets}
    return [x for x, need in ((UNPACK_R, any(source(d["file"])[3] for d in datasets)), (RDATA_R, exts & {*R_DATA})) if need]
