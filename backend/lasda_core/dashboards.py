"""Step 5: the Streamlit dashboard of one analysis, served on this computer only (127.0.0.1)."""
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import requests

from . import env_manager
from .jobs import _no_window

APP = Path(__file__).resolve().parent / "library" / "lasda_dashboard.py"
_lock = threading.Lock()
_current = {"proc": None, "folder": None, "url": None}


def install(run_dir):
    """Put the dashboard app into the analysis folder (it goes into the replication package too)."""
    d = Path(run_dir) / "dashboard"
    d.mkdir(exist_ok=True)
    shutil.copy2(APP, d / "dashboard.py")
    return d / "dashboard.py"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(job, run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / "analysis" / "output").exists() and not (run_dir / "data_preparation" / "output" / "analysis_data.csv").exists():
        raise RuntimeError("This folder has neither results nor data. Choose a LASDA analysis folder.")
    job.define_steps([("install", "Checking the dashboard software (Streamlit; installed once, about 230 MB)"),
                      ("start", "Starting the dashboard on this computer")])
    job.step("install", "running")
    env_manager.ensure_dashboard_support()
    job.step("install", "done")
    job.step("start", "running")
    stop()
    app = install(run_dir)
    port = _free_port()
    cmd = [env_manager.analysis_python(), "-m", "streamlit", "run", str(app), "--server.address", "127.0.0.1",
           "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false",
           "--global.developmentMode", "false",
           "--client.toolbarMode", "viewer",          # no Deploy button: nothing is published from here
           "--theme.primaryColor", "#2346c4", "--theme.base", "light"]
    log = open(run_dir / "dashboard" / "dashboard_log.txt", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(run_dir), stdout=log, stderr=subprocess.STDOUT, **_no_window())
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("The dashboard stopped while starting. See " + str(run_dir / "dashboard" / "dashboard_log.txt"))
        try:
            if requests.get(url + "/_stcore/health", timeout=1).ok:
                break
        except requests.RequestException:
            pass
        job.check_stop()
        time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("The dashboard did not start within a minute.")
    with _lock:
        _current.update(proc=proc, folder=str(run_dir), url=url)
    job.step("start", "done", url)
    return {"url": url, "folder": str(run_dir)}


def stop():
    with _lock:
        proc = _current["proc"]
        _current.update(proc=None, folder=None, url=None)
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def status():
    with _lock:
        alive = _current["proc"] is not None and _current["proc"].poll() is None
        return {"running": alive, "url": _current["url"] if alive else None, "folder": _current["folder"] if alive else None}
