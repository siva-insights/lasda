"""Paths, constants and small shared helpers for the LASDA Helper."""
import os
import platform
import sys
from pathlib import Path

LASDA_VERSION = "0.1.0"
PORT = int(os.environ.get("LASDA_PORT", "8765"))
OLLAMA_URL = os.environ.get("LASDA_OLLAMA_URL", "http://localhost:11434")

# Everything LASDA installs or keeps lives here (the managed Python, uv, job logs)
APP_DIR = Path(os.environ.get("LASDA_HOME", Path.home() / ".lasda"))
TOOLS_DIR = APP_DIR / "tools"            # uv binary when LASDA downloads it
PYTHON_ENV_DIR = APP_DIR / "python-env"  # the analysis environment (a uv venv)
for _d in (APP_DIR, TOOLS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ANALYSIS_PYTHON_VERSION = "3.12"
# Packages generated Python analyses may use; the replication README lists the same set
ANALYSIS_PACKAGES = [
    "pandas", "numpy", "scipy", "statsmodels", "matplotlib", "openpyxl", "pyreadstat",
]
# Installed only when a Parquet file is used (it alone is about 125 MB)
PARQUET_PACKAGE = "pyarrow"
# Installed only when a predictive analysis is included (about 45 MB)
# What the helper can do, as one number: the page asks for at least this much and offers an update when the helper is
# older (raise it whenever the page starts using a new helper endpoint)
API_LEVEL = 37
PREDICT_PACKAGE = "scikit-learn"
DASHBOARD_PACKAGE = "plotly"   # Step 6 dashboards: its plotly.js goes inside each dashboard.html (installed on first use)
# R packages LASDA installs (base R covers the statistics; these read Excel/SPSS/Stata files)
R_PACKAGES = ["readxl", "haven"]

IS_WINDOWS = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"

ALLOWED_ORIGINS = {
    "https://siva-insights.github.io",
    f"http://localhost:{PORT}",
    f"http://127.0.0.1:{PORT}",
}
if os.environ.get("LASDA_EXTRA_ORIGIN"):
    ALLOWED_ORIGINS.add(os.environ["LASDA_EXTRA_ORIGIN"])

# Data files LASDA can read, by analysis language
SUPPORTED_EXTENSIONS = {
    "python": {".csv", ".tsv", ".txt", ".xlsx", ".dta", ".sav", ".parquet"},
    "r": {".csv", ".tsv", ".txt", ".xlsx", ".dta", ".sav"},
    "stata": {".csv", ".tsv", ".txt", ".xlsx", ".dta", ".sav"},
}
ALL_EXTENSIONS = set().union(*SUPPORTED_EXTENSIONS.values())


def resource_path(name: str) -> Path:
    """A file bundled next to app.py (or inside the PyInstaller bundle)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / name
