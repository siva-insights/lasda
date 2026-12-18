"""The helper's Components list: is each program installed, which version, and is a newer one out?

Install and update buttons open the program's own download page (LASDA never installs other people's
software silently, except its own Python environment). Newest versions are looked up in the background
every few hours from public pages (GitHub releases for Ollama, CRAN for R) and cached; nothing about the
user or their data is sent."""
import glob
import re
import threading
import time

import requests

from . import env_manager, llm
from .config import IS_MAC, IS_WINDOWS, OLLAMA_URL

DOWNLOAD_PAGES = {
    "ollama": "https://ollama.com/download",
    "r": "https://cloud.r-project.org",
    "stata": "https://www.stata.com/order/",
    "spss": "https://www.ibm.com/products/spss-statistics",
}
LATEST_EVERY = 6 * 3600   # seconds between look-ups of the newest versions
SLOW_EVERY = 60           # R/Stata/SPSS detection runs programs: cache it this long

_latest = {}              # "ollama" / "r" -> newest version string
_latest_at = 0.0
_slow = {"at": 0.0, "value": None}
_lock = threading.Lock()


def _vtuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])


def newer(installed, latest):
    """True when `latest` is a higher version than `installed` (both like '0.40.23' or 'v4.6.2')."""
    a, b = _vtuple(installed), _vtuple(latest)
    return bool(a and b and b > a)


def _fetch_latest():
    out = {}
    try:
        r = requests.get("https://api.github.com/repos/ollama/ollama/releases/latest", timeout=10,
                         headers={"Accept": "application/vnd.github+json", "User-Agent": "LASDA-Helper"})
        if r.ok:
            out["ollama"] = r.json().get("tag_name", "").lstrip("v")
    except Exception:
        pass
    try:
        r = requests.get("https://cran.r-project.org/src/base/VERSION-INFO.dcf", timeout=10,
                         headers={"User-Agent": "LASDA-Helper"})
        m = re.search(r"^Release:\s*([\d.]+)", r.text, re.M) if r.ok else None
        if m:
            out["r"] = m.group(1)
    except Exception:
        pass
    return out


def refresh_latest(force=False):
    """Look up the newest Ollama and R versions (at most every LATEST_EVERY seconds)."""
    global _latest_at
    if not force and time.time() - _latest_at < LATEST_EVERY:
        return
    _latest_at = time.time()
    found = _fetch_latest()
    if found:
        _latest.update(found)
    else:
        _latest_at = time.time() - LATEST_EVERY + 600   # offline: try again in 10 minutes


def ollama_version():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/version", timeout=3)
        if r.ok:
            return r.json().get("version")
    except Exception:
        pass
    return None


def spss_status():
    """IBM SPSS Statistics is only detected: LASDA reads .sav files itself and writes SPSS syntax; it does not run SPSS."""
    if IS_MAC:
        hits = sorted(glob.glob("/Applications/IBM SPSS Statistics*") + glob.glob("/Applications/SPSS*"))
    elif IS_WINDOWS:
        hits = sorted(glob.glob(r"C:\Program Files\IBM\SPSS Statistics*") +
                      glob.glob(r"C:\Program Files\IBM\SPSS\Statistics\*"))
    else:
        hits = sorted(glob.glob("/opt/IBM/SPSS*") + glob.glob("/opt/IBM/SPSS/Statistics/*"))
    if not hits:
        return {"ok": False, "detail": "Not found. Not needed: LASDA reads SPSS .sav files itself."}
    name = re.sub(r"[\\/]+$", "", hits[-1]).replace("\\", "/").split("/")[-1].replace(".app", "")
    if name.isdigit():
        name = f"IBM SPSS Statistics {name}"
    return {"ok": True, "detail": f"{name} found. Choose SPSS in LASDA to get SPSS syntax (analysis.sps) for your analyses.",
            "path": hits[-1]}


def invalidate():
    """Re-detect R/Stata/SPSS on the next request (after an install finished)."""
    _slow["at"] = 0.0


def _slow_status():
    with _lock:
        if _slow["value"] is None or time.time() - _slow["at"] > SLOW_EVERY:
            _slow["value"] = {"r": env_manager.r_status(), "stata": env_manager.stata_status(),
                              "spss": spss_status()}
            _slow["at"] = time.time()
        return _slow["value"]


def status(python_status):
    """Everything the Components card shows. `python_status` comes from the caller (it knows install jobs)."""
    running = llm.ollama_status()[0]
    installed = running or llm.ollama_installed()
    ov = ollama_version() if running else None
    slow = _slow_status()
    r = dict(slow["r"])
    r["installed"] = bool(r.get("path"))
    r["latest"] = _latest.get("r")
    r["update"] = bool(r["installed"] and newer(r.get("version"), r["latest"]))
    return {
        "ollama": {"installed": installed, "running": running, "version": ov, "latest": _latest.get("ollama"),
                   "update": bool(ov and newer(ov, _latest.get("ollama"))),
                   "starting": installed and not running and time.time() - _started_at < 45},
        "python": python_status,
        "r": r,
        "stata": {**slow["stata"], "installed": slow["stata"]["ok"]},
        "spss": {**slow["spss"], "installed": slow["spss"]["ok"]},
        "pages": DOWNLOAD_PAGES,
    }


_started_at = 0.0


def start_ollama():
    global _started_at
    if llm.start_ollama():
        _started_at = time.time()
        return True
    return False


def watch_ollama(stop_event=None):
    """Start Ollama when the helper opens and again when it gets installed while the helper is open.

    It is not restarted after the user quits it on purpose (only the change from not installed to installed
    counts). Also refreshes the newest-version cache."""
    was_installed = llm.ollama_installed()
    if was_installed:
        start_ollama()
    while not (stop_event and stop_event.is_set()):
        try:
            refresh_latest()
            now_installed = llm.ollama_installed()
            if now_installed and not was_installed:
                time.sleep(3)          # let the installer finish moving files
                start_ollama()
                invalidate()
            was_installed = now_installed
        except Exception:
            pass
        time.sleep(5)
