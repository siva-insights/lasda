"""Finds or installs the runtimes analyses need: LASDA's own Python (through uv), R and Stata."""
import glob
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

import requests

from . import formats
from .config import (ANALYSIS_PACKAGES, ANALYSIS_PYTHON_VERSION, APP_DIR, DASHBOARD_PACKAGE, IS_MAC, IS_WINDOWS, PREDICT_PACKAGE,
                     PYTHON_ENV_DIR, R_PACKAGES, TOOLS_DIR)
from .jobs import _no_window, run_streamed

# Apps started from Finder get a bare PATH, so look in the usual install places too
_EXTRA_BIN_DIRS = [
    "/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local/bin"), str(Path.home() / ".cargo/bin"),
    "/Library/Frameworks/R.framework/Resources/bin",
]


def _which(name):
    found = shutil.which(name)
    if found:
        return found
    for d in _EXTRA_BIN_DIRS:
        p = Path(d) / name
        if p.exists():
            return str(p)
    return None


def _run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **_no_window())
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return 1, str(e)


# ---------- uv and the analysis Python ----------

def uv_path():
    local = TOOLS_DIR / ("uv.exe" if IS_WINDOWS else "uv")
    if local.exists():
        return str(local)
    return _which("uv.exe" if IS_WINDOWS else "uv")


def _uv_target():
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if IS_MAC:
        return ("aarch64" if arm else "x86_64") + "-apple-darwin", ".tar.gz"
    if IS_WINDOWS:
        return ("aarch64" if arm else "x86_64") + "-pc-windows-msvc", ".zip"
    return ("aarch64" if arm else "x86_64") + "-unknown-linux-gnu", ".tar.gz"


def download_uv(job):
    target, ext = _uv_target()
    url = f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}{ext}"
    job.set_stage("Downloading uv (Python installer, ~20 MB)")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / ("uv" + ext)
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(archive, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
        out = Path(tmp) / "x"
        if ext == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        else:
            with tarfile.open(archive) as t:
                t.extractall(out, filter="data")
        exe = "uv.exe" if IS_WINDOWS else "uv"
        found = next(out.rglob(exe), None)
        if not found:
            raise RuntimeError("The uv download did not contain " + exe)
        dest = TOOLS_DIR / exe
        shutil.copy2(found, dest)
        dest.chmod(0o755)
    return str(dest)


def analysis_python():
    p = PYTHON_ENV_DIR / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
    return str(p) if p.exists() else None


def _uv_env():
    env = os.environ.copy()
    env["UV_PYTHON_INSTALL_DIR"] = str(APP_DIR / "python")   # keep LASDA's Python out of the user's own setups
    env["UV_CACHE_DIR"] = str(APP_DIR / "uv-cache")
    return env


def setup_python_env(job):
    """Install (or repair) LASDA's analysis Python: uv -> Python 3.12 -> venv -> packages."""
    uv = uv_path() or download_uv(job)
    job.set_stage(f"Creating the Python {ANALYSIS_PYTHON_VERSION} environment", 0.2)
    if not analysis_python():
        code, out = run_streamed(job, [uv, "venv", "--python", ANALYSIS_PYTHON_VERSION, str(PYTHON_ENV_DIR)],
                                 env=_uv_env(), timeout=900)
        if code != 0:
            raise RuntimeError("Could not create the Python environment:\n" + out[-1500:])
    job.set_stage("Installing analysis packages (" + ", ".join(ANALYSIS_PACKAGES) + ")", 0.45)
    code, out = run_streamed(job, [uv, "pip", "install", "--python", analysis_python(), *ANALYSIS_PACKAGES],
                             env=_uv_env(), timeout=1800)
    if code != 0:
        raise RuntimeError("Package installation failed:\n" + out[-1500:])
    status = python_status()
    if not status["ok"]:
        raise RuntimeError(status["detail"])
    job.set_stage("Python environment ready", 1.0)
    return status


def python_status():
    py = analysis_python()
    if not py:
        return {"ok": False, "detail": "LASDA's Python environment is not installed yet."}
    mods = ["pandas", "numpy", "scipy", "statsmodels", "matplotlib", "openpyxl", "pyreadstat"]
    code, out = _run([py, "-c", "import sys, " + ", ".join(mods) + "; print(sys.version.split()[0])"], timeout=90)
    if code != 0:
        missing = out.strip().splitlines()[-1] if out.strip() else "unknown error"
        return {"ok": False, "detail": "Python environment is incomplete (" + missing + "). Run setup again."}
    return {"ok": True, "detail": f"Python {out.strip()} with analysis packages", "path": py}


def _ensure_package(module, package, what):
    py = analysis_python()
    if not py or _run([py, "-c", f"import {module}"], timeout=60)[0] == 0:
        return
    uv = uv_path()
    if not uv:
        raise RuntimeError(f"{what} support is missing and uv is not available to install it.")
    code, out = _run([uv, "pip", "install", "--python", py, package], timeout=900)
    if code != 0:
        raise RuntimeError(f"Could not install {what} support:\n" + out[-800:])


def ensure_format_support(exts):
    """Install what a file format needs the first time it is used (Parquet's pyarrow alone is about 125 MB)."""
    for module, package, what in sorted({formats.PACKAGES[e] for e in exts if e in formats.PACKAGES}):
        _ensure_package(module, package, what)


def ensure_predict_support():
    """Install scikit-learn (about 45 MB) the first time a predictive analysis is included."""
    _ensure_package("sklearn", PREDICT_PACKAGE, "Predictive analysis")


def ensure_dashboard_support():
    """Install plotly (about 20 MB) the first time a dashboard is built; its plotly.js goes inside dashboard.html."""
    _ensure_package("plotly", DASHBOARD_PACKAGE, "Dashboard")


# ---------- R ----------

def rscript_path():
    found = _which("Rscript.exe" if IS_WINDOWS else "Rscript")
    if found:
        return found
    if IS_WINDOWS:
        hits = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"))
        return hits[-1] if hits else None
    return None


def r_status():
    rs = rscript_path()
    if not rs:
        return {"ok": False, "detail": "R is not installed (or LASDA cannot find Rscript)."}
    pkgs = ", ".join(f'"{p}"' for p in R_PACKAGES)
    code, out = _run([rs, "-e", f"m <- setdiff(c({pkgs}), rownames(installed.packages())); "
                               "cat('LASDA_R', R.version$major, R.version$minor, '|', paste(m, collapse=','), '\\n')"],
                     timeout=60)
    line = next((l for l in out.splitlines() if l.startswith("LASDA_R")), "")
    if code != 0 or not line:
        return {"ok": False, "detail": "Rscript did not run: " + out[-300:]}
    version, missing = line[len("LASDA_R"):].split("|")
    version = version.strip().replace(" ", ".")
    missing = [m for m in missing.strip().split(",") if m]
    if missing:
        return {"ok": False, "detail": f"R {version} found; missing packages: {', '.join(missing)}",
                "path": rs, "missing_packages": missing, "version": version}
    return {"ok": True, "detail": f"R {version} with readxl and haven", "path": rs, "version": version}


def install_r_packages(job):
    rs = rscript_path()
    if not rs:
        raise RuntimeError("Install R first (https://cloud.r-project.org), then try again.")
    pkgs = ", ".join(f'"{p}"' for p in R_PACKAGES)
    job.set_stage("Installing R packages: " + ", ".join(R_PACKAGES), 0.2)
    script = (f"lib <- Sys.getenv('R_LIBS_USER'); dir.create(lib, recursive=TRUE, showWarnings=FALSE); "
              f".libPaths(c(lib, .libPaths())); install.packages(c({pkgs}), lib=lib, repos='https://cloud.r-project.org')")
    code, out = run_streamed(job, [rs, "-e", script], timeout=1800)
    status = r_status()
    if not status["ok"]:
        raise RuntimeError(status["detail"] + "\n" + out[-800:])
    return status


R_PREDICT_PACKAGES = ["glmnet", "ranger"]   # ridge/lasso and random forest, installed on first predictive use


def ensure_r_predict_support():
    """Install glmnet and ranger into the user's R library the first time a predictive analysis runs in R."""
    rs = rscript_path()
    if not rs:
        return
    pkgs = ", ".join(f'"{p}"' for p in R_PREDICT_PACKAGES)
    check = f"m <- setdiff(c({pkgs}), rownames(installed.packages())); cat('LASDA_MISSING', m, '\\n')"
    code, out = _run([rs, "-e", check], timeout=60)
    line = next((x for x in out.splitlines() if x.startswith("LASDA_MISSING")), "")
    missing = line.split()[1:]
    if not missing:
        return
    script = ("lib <- Sys.getenv('R_LIBS_USER'); dir.create(lib, recursive=TRUE, showWarnings=FALSE); "
              ".libPaths(c(lib, .libPaths())); install.packages(c(" + ", ".join(f'"{p}"' for p in missing) + "), lib=lib, "
              "repos='https://cloud.r-project.org')")
    code, out = _run([rs, "-e", script], timeout=1800)
    code, out2 = _run([rs, "-e", check], timeout=60)
    if any(p in (next((x for x in out2.splitlines() if x.startswith("LASDA_MISSING")), "")) for p in missing):
        raise RuntimeError("Could not install the R packages for predictive analysis (" + ", ".join(missing) + "):\n" + out[-800:])


# ---------- Stata ----------

_STATA_NAMES = ["stata-mp", "stata-se", "stata", "StataMP", "StataSE", "StataBE", "StataIC"]


def stata_path(user_path=None):
    if user_path and Path(user_path).exists():
        return user_path
    for n in _STATA_NAMES:
        found = _which(n)
        if found:
            return found
    patterns = []
    if IS_MAC:
        patterns = ["/Applications/Stata*/Stata*.app/Contents/MacOS/stata-*",
                    "/Applications/Stata*/Stata*.app/Contents/MacOS/Stata*"]
    elif IS_WINDOWS:
        patterns = [r"C:\Program Files\Stata*\Stata*-64.exe", r"C:\Program Files (x86)\Stata*\Stata*.exe"]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


def stata_status(user_path=None):
    sp = stata_path(user_path)
    if not sp:
        return {"ok": False, "detail": "Stata not found. Stata needs its own license; enter its path if it is installed."}
    return {"ok": True, "detail": "Stata found at " + sp, "path": sp}


def language_status(language, stata_user_path=None):
    if language == "python":
        return python_status()
    if language == "r":
        return r_status()
    if language == "stata":
        return stata_status(stata_user_path)
    return {"ok": False, "detail": "Unknown language " + str(language)}
