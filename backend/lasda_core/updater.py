"""Self-update, as in the OLSEDG Helper: compare this build with the latest GitHub release, download the new one,
check it against GitHub's SHA-256 checksum, and let a small script swap it in after the helper closes, then reopen
it. Anything that cannot be done safely falls back to the download page.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from .config import APP_DIR

REPO = "siva-insights/lasda"
UPDATE_API = os.environ.get("LASDA_UPDATE_URL", f"https://api.github.com/repos/{REPO}/releases/latest")
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
MAC_ASSET, WINDOWS_ASSET = "LASDA-Helper-mac.zip", "LASDA-Helper.exe"
SETTINGS = APP_DIR / "settings.json"

try:
    from build_info import BUILD_COMMIT, BUILD_DATE
except ImportError:
    BUILD_COMMIT, BUILD_DATE = "", ""

# What the helper window and the page show at the top right
STATE = {"status": "checking", "release": None, "progress": None, "message": "", "busy": False}


def settings():
    try:
        return json.loads(SETTINGS.read_text())
    except Exception:
        return {"auto_update": True}


def save_settings(**kw):
    s = settings()
    s.update(kw)
    SETTINGS.write_text(json.dumps(s))
    return s


def check_for_update(build_commit=None):
    """{"status": "up_to_date" | "update_available" | "source" | "unknown", "release": {...}}"""
    build_commit = BUILD_COMMIT if build_commit is None else build_commit
    if not build_commit or build_commit == "HEAD":
        return {"status": "source"}
    try:
        release = requests.get(UPDATE_API, timeout=10, headers={"Accept": "application/vnd.github+json"}).json()
    except Exception:
        return {"status": "unknown"}
    body = release.get("body") or ""
    commit = re.search(r"commit:\s*([0-9a-f]{40})", body)
    if not commit:
        return {"status": "unknown"}
    built = re.search(r"built:\s*([0-9-]+(?: [0-9:]+ UTC)?)", body)
    info = {"commit": commit.group(1), "date": built.group(1) if built else "", "tag": release.get("tag_name", ""),
            "assets": {a.get("name"): a for a in release.get("assets", [])}}
    return {"status": "up_to_date" if commit.group(1) == build_commit else "update_available", "release": info}


def current_install():
    """("mac", path to the .app) or ("windows", path to the .exe), or (None, reason it can't self-update)."""
    if not getattr(sys, "frozen", False):
        return None, "This helper is running from source code, so it can't update itself."
    exe = Path(sys.executable).resolve()
    if sys.platform == "darwin":
        app = next((p for p in exe.parents if p.suffix == ".app"), None)
        if app is None:
            return None, "The helper's app bundle could not be found."
        if "/AppTranslocation/" in str(app):
            return None, ("macOS is running the helper from a temporary copy. Move LASDA Helper into your "
                          "Applications or Downloads folder, open it from there, and update again.")
        if not os.access(app.parent, os.W_OK):
            return None, f"The helper has no permission to replace itself in {app.parent}."
        return "mac", app
    if sys.platform.startswith("win"):
        if not os.access(exe.parent, os.W_OK):
            return None, f"The helper has no permission to replace itself in {exe.parent}."
        return "windows", exe
    return None, "Automatic updates are only available on Mac and Windows."


def download_verified(asset, dest, progress=None):
    """Download a release file and check it against GitHub's SHA-256 checksum; a mismatch is deleted."""
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:"):
        raise RuntimeError("The release has no checksum, so the download can't be verified.")
    sha, done, total = hashlib.sha256(), 0, asset.get("size") or 0
    with requests.get(asset["browser_download_url"], stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if progress and total:
                    progress(done / total)
    if sha.hexdigest() != digest.split(":", 1)[1]:
        Path(dest).unlink(missing_ok=True)
        raise RuntimeError("The download did not match GitHub's checksum, so it was not installed.")


def prepare_mac_update(app, asset, pid, progress=None):
    """Download and unpack the new .app; returns a script that swaps it in once process `pid` exits."""
    import shlex
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="lasda_update_"))
    zip_path = work / "update.zip"
    download_verified(asset, zip_path, progress)
    subprocess.run(["ditto", "-x", "-k", str(zip_path), str(work / "new")], check=True)   # keeps permissions and links
    new_app = next((work / "new").glob("*.app"), None)
    if new_app is None or not (new_app / "Contents" / "MacOS").is_dir():
        raise RuntimeError("The downloaded update does not contain the helper app.")
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(new_app)], check=False)
    q = shlex.quote
    script = work / "swap.sh"
    script.write_text(f"""#!/bin/bash
while kill -0 {pid} 2>/dev/null; do sleep 0.5; done
OLD={q(str(app))}; NEW={q(str(new_app))}; BAK="$OLD.old-$$"
if mv "$OLD" "$BAK" && mv "$NEW" "$OLD"; then
  rm -rf "$BAK"
  open "$OLD" --args --updated
else
  if [ -d "$BAK" ] && [ ! -e "$OLD" ]; then mv "$BAK" "$OLD"; fi
  open "$OLD"
  open {q(RELEASES_PAGE)}
fi
rm -rf {q(str(work))}
""")
    script.chmod(0o755)
    return [str(script)]


def prepare_windows_update(exe, asset, progress=None):
    """Download the new .exe beside the current one; returns a batch file that swaps it in once the helper has
    closed (retrying while Windows still holds the old file) and reopens it."""
    import tempfile
    new_exe = exe.with_name(exe.stem + ".new.exe")
    download_verified(asset, new_exe, progress)
    bat = Path(tempfile.gettempdir()) / f"lasda_update_{os.getpid()}.bat"
    bat.write_text(f"""@echo off
set tries=0
:retry
ping -n 2 127.0.0.1 >nul
move /Y "{new_exe}" "{exe}" >nul 2>&1 && goto ok
set /a tries+=1
if %tries% lss 60 goto retry
del "{new_exe}" >nul 2>&1
start "" "{RELEASES_PAGE}"
start "" "{exe}"
goto end
:ok
start "" "{exe}" --updated
:end
(goto) 2>nul & del "%~f0"
""")
    return ["cmd", "/c", str(bat)]


def launch_detached(command):
    if sys.platform.startswith("win"):
        subprocess.Popen(command, creationflags=0x00000200 | 0x08000000, close_fds=True)
    else:
        subprocess.Popen(command, start_new_session=True, close_fds=True, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)


def refresh():
    """Check now and store the result in STATE."""
    if STATE["busy"]:
        return STATE
    STATE.update(status="checking", message="")
    result = check_for_update()
    STATE.update(status=result["status"], release=result.get("release"))
    return STATE


def install(quit_app, busy_jobs):
    """Download and install the latest release, then quit (the swap script reopens the helper)."""
    if STATE["busy"]:
        return
    if busy_jobs():
        STATE["message"] = "An analysis or download is running; the update installs when it finishes."
        return
    kind, target = current_install()
    if kind is None:
        STATE.update(status="manual", message=target)
        return
    if not STATE.get("release"):   # "Update now" before any check: look for the release first
        refresh()
    asset = ((STATE.get("release") or {}).get("assets") or {}).get(MAC_ASSET if kind == "mac" else WINDOWS_ASSET)
    if not asset:
        STATE.update(status="manual", message="The new version's file was not found in the release.")
        return
    STATE.update(busy=True, status="downloading", progress=0.0, message="")

    def run():
        try:
            prog = lambda f: STATE.update(progress=f)   # noqa: E731
            command = (prepare_mac_update(target, asset, os.getpid(), prog) if kind == "mac"
                       else prepare_windows_update(target, asset, prog))
            STATE.update(status="installing", progress=1.0)
            launch_detached(command)
            time.sleep(1.0)
            quit_app()
        except Exception as ex:
            STATE.update(busy=False, status="manual", message=f"The update failed: {ex}")

    threading.Thread(target=run, daemon=True).start()


def background_loop(quit_app, busy_jobs, every_hours=1):
    """Check at start and every few hours; with automatic updates on, install as soon as nothing is running."""
    def loop():
        last = 0
        while True:
            if time.time() - last > every_hours * 3600:
                refresh()
                last = time.time()
            if STATE["status"] == "update_available" and settings().get("auto_update", True) and not busy_jobs():
                install(quit_app, busy_jobs)
            time.sleep(30)
    threading.Thread(target=loop, daemon=True).start()
