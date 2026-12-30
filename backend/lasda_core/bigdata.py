"""Large data files (several GB) on an ordinary laptop, without leaving out a single row.

- A file is "large" when loading it whole into pandas would not fit comfortably next to everything else (by default from
  512 MB on disk). Large CSV, TSV and Parquet files are read with DuckDB, which works through a file piece by piece and
  parks what does not fit under its memory cap on the disk: every row is used, memory stays within the cap.
- Before a data run LASDA compares what the run needs with the memory that is free. Only when it does not fit does it
  pause the local model (Ollama keeps it in memory otherwise); the next model call loads it again (10 to 20 seconds).
  Small data never waits.
"""
import ctypes
import os
import re
import shutil
import subprocess
from pathlib import Path

import requests

from .config import APP_DIR, IS_MAC, IS_WINDOWS, OLLAMA_URL

LARGE_BYTES = int(os.environ.get("LASDA_LARGE_BYTES", 512 * 1024 ** 2))   # from this size a file is read with DuckDB
LARGE_KINDS = (".csv", ".tsv", ".tab", ".txt", ".parquet")                 # the formats DuckDB reads in pieces
MARGIN = 1.5 * 1024 ** 3                                                   # memory kept free for the system and the app
NEED_MARK = re.compile(r"^# LASDA memory need: (\d+) bytes", re.M)         # written into a large-data script's header
GB = 1024 ** 3


def total_memory():
    if IS_MAC:
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 16 * GB
    if IS_WINDOWS:
        return _windows_memory()[0]
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return 16 * GB


def free_memory():
    """Memory a new process can use now (macOS: free, inactive and purgeable pages, as Activity Monitor counts them)."""
    if IS_MAC:
        try:
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r"page size of (\d+)", out).group(1))
            pages = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1)) if re.search(rf"{k}:\s+(\d+)", out) else 0  # noqa: E731
            return page * (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative") + pages("Pages purgeable"))
        except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
            return 4 * GB
    if IS_WINDOWS:
        return _windows_memory()[1]
    try:
        with open("/proc/meminfo") as f:
            m = re.search(r"MemAvailable:\s+(\d+) kB", f.read())
        return int(m.group(1)) * 1024
    except (OSError, AttributeError):
        return 4 * GB


def _windows_memory():
    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return int(s.ullTotalPhys), int(s.ullAvailPhys)
    except (AttributeError, OSError):
        return 16 * GB, 4 * GB


def is_large(path_or_bytes, ext=""):
    size = path_or_bytes if isinstance(path_or_bytes, int) else _size(path_or_bytes)
    return size >= LARGE_BYTES and (not ext or ext.lower() in LARGE_KINDS)


def _size(path):
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def duckdb_memory():
    """DuckDB's memory cap for a run: half of what is free, between 1 and 6 GB (what does not fit waits on the disk)."""
    cap = max(1 * GB, min(6 * GB, int(free_memory() * 0.5)))
    return f"{max(1, cap // GB)}GB"


def gb(n):
    return f"{n / GB:.1f} GB"


def check_disk(folder, need, what):
    """Enough free disk for the work (DuckDB's temporary files, the cleaned copy): a clear message instead of a full disk."""
    try:
        free = shutil.disk_usage(Path(folder)).free
    except OSError:
        return
    if free < need:
        raise RuntimeError(f"{what} needs about {gb(need)} of free disk space, and only {gb(free)} is free on this disk. "
                           "Free some space (or move the data to a disk with more room), then try again.")


def cache_dir():
    d = APP_DIR / "large"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_file(path, keep=3):
    """LASDA's DuckDB copy of a large file (compact, typed, read fast): named by the file, its size and when it changed,
    so an edited file gets a fresh copy. Only the most recent few copies are kept."""
    import hashlib
    p = Path(path).resolve()
    st = p.stat()
    key = hashlib.sha1(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
    target = cache_dir() / f"{p.stem[:40]}_{key}.duckdb"
    old = sorted((f for f in cache_dir().glob("*.duckdb") if f != target), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in old[keep - 1:]:
        for extra in ("", ".wal", ".profile.json"):
            Path(str(f) + extra).unlink(missing_ok=True)
    return target


# ---------- The local model: paused only when a data run does not fit next to it ----------

def loaded_models():
    """The local models Ollama holds in memory now: [(name, bytes)]."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/ps", timeout=3)
        return [(m.get("name") or m.get("model"), int(m.get("size") or 0)) for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return []


def unload(name):
    try:
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": name, "keep_alive": 0}, timeout=30)
        return True
    except requests.RequestException:
        return False


def make_room(job, need):
    """Before a data run that needs `need` bytes: if that does not fit in the free memory, pause the local model(s).
    Returns the names paused (they load again on the next model call)."""
    if not need:
        return []
    free = free_memory()
    if free >= need + MARGIN:
        return []
    models = loaded_models()
    if not models:
        return []
    paused = [n for n, _ in models if unload(n)]
    if paused and job:
        job.say(f"Large data: the run needs about {gb(need)} and {gb(free)} is free, so the local model "
                f"({', '.join(paused)}) is paused to make room. It loads again for the next step (about 15 seconds).")
        job.set_stage("Large data: the local model is paused to free memory")
    return paused


def script_need(text):
    """The memory a large-data script says it needs (0 for an ordinary script)."""
    m = NEED_MARK.search(text or "")
    return int(m.group(1)) if m else 0


def analysis_need(rows, columns):
    """Memory for the analysis columns of a large table: all rows, only these columns, with room for the copies a model
    makes (measured: 40 million rows, 4 columns, ANOVA with its robustness checks peaked at 7.5 GB)."""
    return int(rows * max(1, columns) * 8 * 6 + 1 * GB)


HEAVY = re.compile(r"\.fit\(|\bsmf\.|\bsm\.|\bstats\.\w+\(|\bsklearn\b|\.corr\(|plt\.|\.plot\(")


def step_need(code, rows):
    """An Ask step on large data: a model, a test or a chart on raw rows can need a lot of memory; a summary done in SQL
    does not (the model is never paused for that)."""
    return analysis_need(rows, 3) if HEAVY.search(code or "") else 0


def prep_need():
    """Memory for DuckDB preparing a large file: its cap, plus the Python around it."""
    return int(duckdb_memory()[:-2]) * GB + 1 * GB
