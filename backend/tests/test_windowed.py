"""The Windows helper is a windowed app: no console, so sys.stdout and sys.stderr are None. The web server must still
start (it once failed there with "Unable to configure formatter 'default'", and the page could never connect)."""
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent


def test_the_server_starts_without_a_console(tmp_path):
    out = tmp_path / "out.txt"
    code = f"""
import sys
sys.stdout = None; sys.stderr = None
sys.path.insert(0, {str(BACKEND)!r})
import app, uvicorn
uvicorn.Config(app.app, host="127.0.0.1", port=8797, log_level="warning").configure_logging()
open({str(out)!r}, "w").write("ok")
"""
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, timeout=120)
    assert out.exists() and out.read_text() == "ok"
