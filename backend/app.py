"""LASDA Helper: the local app the LASDA page talks to. It checks the setup, reads the data folder, talks to the
model, runs the analysis code and writes the report. Run from source with:  python app.py  (or --no-gui)."""
import os
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from lasda_core import analysis_info, engine, env_manager, llm, profiler
from lasda_core.config import ALLOWED_ORIGINS, IS_MAC, IS_WINDOWS, LASDA_VERSION, PORT, resource_path
from lasda_core.jobs import JOBS, _no_window, start_job

try:
    from build_info import BUILD_COMMIT, BUILD_DATE
except ImportError:
    BUILD_COMMIT, BUILD_DATE = "", ""

app = FastAPI(title="LASDA Helper")
app.add_middleware(CORSMiddleware, allow_origins=sorted(ALLOWED_ORIGINS), allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def private_network_access(request: Request, call_next):
    # Chrome asks before an https page may call localhost; this header answers yes on the preflight
    response = await call_next(request)
    if request.method == "OPTIONS":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


def check_origin(request: Request):
    # Origin is set by the browser and cannot be forged by page scripts: this blocks other websites
    origin = request.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        raise HTTPException(403, "Origin not allowed")


guard = [Depends(check_origin)]
PROFILES = {}          # profile_id -> profile (the page refers to profiles by id)
OPENABLE = set()       # output files and folders the page may open or download


def _fail(e):
    raise HTTPException(400, str(e))


# ---------- Page ----------

@app.get("/", response_class=HTMLResponse)
def page():
    for p in (resource_path("index.html"), resource_path("../index.html")):
        if p.exists():
            return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<p>LASDA Helper is running. Open the LASDA page.</p>")


@app.get("/health")
def health():
    return {"helper_running": True, "app": "LASDA Helper", "version": LASDA_VERSION,
            "build_commit": BUILD_COMMIT, "build_date": BUILD_DATE,
            "platform": "mac" if IS_MAC else "windows" if IS_WINDOWS else "linux"}


# ---------- Step 1: setup ----------

def _model_tag(name):
    return name if ":" in name else name + ":latest"


@app.get("/setup/status", dependencies=guard)
def setup_status(language: str = "python", provider: str = "ollama", model: str = "", stata_path: str = ""):
    checks = [{"id": "helper", "label": "LASDA Helper is running", "ok": True, "detail": f"Version {LASDA_VERSION}" + (f", built {BUILD_DATE}" if BUILD_DATE else ", run from source")}]
    if provider == "ollama":
        running, installed = llm.ollama_status()
        checks.append({"id": "ollama", "label": "Ollama is running", "ok": running,
                       "detail": f"{len(installed)} model(s) installed" if running else
                       "Install Ollama from ollama.com/download and open it.", "fix": None if running else "ollama"})
        has = bool(model) and _model_tag(model) in {_model_tag(m) for m in installed}
        checks.append({"id": "model", "label": f"Model {model or '(none chosen)'} is downloaded", "ok": has,
                       "detail": "Ready" if has else "Choose a model and download it.", "fix": None if has else "pull"})
    else:
        checks.append({"id": "model", "label": f"Cloud model {model or '(none chosen)'} selected", "ok": bool(model),
                       "detail": "The connection test below sends one short prompt." if model else "Load the model list."})
    py = env_manager.python_status()
    checks.append({"id": "python", "label": "LASDA's Python environment", "ok": py["ok"], "detail": py["detail"],
                   "fix": None if py["ok"] else "python"})
    if language in ("r", "stata"):
        st = env_manager.language_status(language, stata_path or None)
        checks.append({"id": language, "label": "R with readxl and haven" if language == "r" else "Stata",
                       "ok": st["ok"], "detail": st["detail"],
                       "fix": None if st["ok"] else ("r_packages" if language == "r" and st.get("path") else language)})
    return {"checks": checks, "all_ok": all(c["ok"] for c in checks)}


@app.post("/setup/python", dependencies=guard)
def setup_python():
    return {"job_id": start_job("python_setup", env_manager.setup_python_env).id}


@app.post("/setup/r-packages", dependencies=guard)
def setup_r_packages():
    return {"job_id": start_job("r_packages", env_manager.install_r_packages).id}


@app.get("/ollama/models", dependencies=guard)
def ollama_models():
    running, installed = llm.ollama_status()
    return {"running": running, "installed": installed, "recommended": llm.RECOMMENDED_OLLAMA_MODELS}


class PullRequest(BaseModel):
    model: str


@app.post("/ollama/pull", dependencies=guard)
def ollama_pull(req: PullRequest):
    return {"job_id": start_job("model_pull", llm.ollama_pull, req.model.strip()).id}


class CloudModelsRequest(BaseModel):
    provider: str
    api_key: str


@app.post("/cloud/models", dependencies=guard)
def cloud_models(req: CloudModelsRequest):
    try:
        return llm.list_cloud_models(req.provider, req.api_key.strip())
    except Exception as e:
        _fail(e)


class LLMBody(BaseModel):
    provider: str = "ollama"
    model: str = ""
    api_key: str | None = None


@app.post("/llm/test", dependencies=guard)
def llm_test(body: LLMBody):
    try:
        cfg = llm.LLMConfig.from_dict(body.model_dump())
        t = time.time()
        reply = llm.chat(cfg, "You are a test endpoint.", "Reply with the single word OK.", timeout=300)
        return {"ok": bool(reply.strip()), "reply": reply.strip()[:200], "seconds": round(time.time() - t, 1)}
    except Exception as e:
        _fail(e)


# ---------- Step 2: data ----------

@app.post("/browse-folder", dependencies=guard)
def browse_folder():
    try:
        if IS_MAC:
            r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose the data folder for LASDA")'],
                               capture_output=True, text=True, timeout=600)
        elif IS_WINDOWS:
            ps = ("Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                  "$f.Description = 'Choose the data folder for LASDA'; "
                  "if ($f.ShowDialog((New-Object System.Windows.Forms.Form -Property @{TopMost=$true})) -eq 'OK') { $f.SelectedPath }")
            r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                               timeout=600, **_no_window())
        else:
            r = subprocess.run(["zenity", "--file-selection", "--directory"], capture_output=True, text=True, timeout=600)
    except Exception as e:
        _fail(f"Could not open a folder picker ({e}). Paste the folder path instead.")
    path = r.stdout.strip()
    return {"path": path.rstrip("/\\") if path else None}


class ScanRequest(BaseModel):
    folder: str


@app.post("/data/scan", dependencies=guard)
def data_scan(req: ScanRequest):
    try:
        return profiler.scan_folder(req.folder.strip().strip('"'))
    except Exception as e:
        _fail(e)


class ProfileRequest(BaseModel):
    folder: str
    files: list[str]


@app.post("/data/profile", dependencies=guard)
def data_profile(req: ProfileRequest):
    if not req.files:
        _fail("Select at least one data file.")
    try:
        prof = profiler.profile(req.folder, req.files)
    except Exception as e:
        _fail(e)
    pid = uuid.uuid4().hex[:12]
    PROFILES[pid] = prof
    return {"profile_id": pid, **prof}


# ---------- Steps 3 and 4: plan and run ----------

class AnalysisSettings(BaseModel):
    llm: LLMBody
    profile_id: str
    language: str = "python"
    hypotheses: str = ""
    instructions: str = ""
    alpha: float = 0.05
    seed: int = 42
    include_samples: bool = True
    stata_path: str | None = None


def _profile(pid):
    if pid not in PROFILES:
        _fail("The data preview has expired (the helper restarted). Go back to Step 2 and load the data again.")
    return PROFILES[pid]


@app.post("/analysis/plan", dependencies=guard)
def analysis_plan(req: AnalysisSettings):
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    prof = _profile(req.profile_id)
    job = start_job("plan", engine.make_plan, cfg, prof, req.hypotheses, req.instructions, req.language,
                    req.alpha, req.seed, req.include_samples)
    return {"job_id": job.id}


class PlanCheckRequest(BaseModel):
    profile_id: str
    plan: dict


@app.post("/analysis/check-plan", dependencies=guard)
def check_plan(req: PlanCheckRequest):
    plan = engine.normalize_plan(req.plan)
    return {"plan": plan, "warnings": engine.plan_warnings(plan, _profile(req.profile_id))}


class RunRequest(AnalysisSettings):
    plan: dict
    max_attempts: int = 4
    approved_at: str | None = None   # when the researcher approved the plan (ISO time, from the page)
    analysis_name: str = ""
    info: dict = {}                  # the page's inputs for the Analysis Info file (no API key)


@app.post("/analysis/run", dependencies=guard)
def analysis_run(req: RunRequest):
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    prof = _profile(req.profile_id)
    plan = engine.normalize_plan(req.plan)
    if not plan["hypotheses"]:
        _fail("The plan has no hypotheses.")

    def run(job):
        brief = {"hypotheses": req.hypotheses, "instructions": req.instructions, "approved_at": req.approved_at,
                 "include_samples": req.include_samples}
        info = {**_clean_info(req.info), "analysis_name": req.analysis_name, "hypotheses": req.hypotheses,
                "instructions": req.instructions}
        result = engine.run_analysis(job, cfg, prof, plan, req.language, req.alpha, req.seed, req.instructions,
                                     req.include_samples, req.stata_path, max(1, min(req.max_attempts, 8)), brief=brief,
                                     info_config=info)
        OPENABLE.update({result["run_dir"], result["report"], result["replication_dir"], result["replication_zip"],
                         result["script"], result["info"]})
        return result

    return {"job_id": start_job("run", run).id}


@app.get("/jobs/{job_id}", dependencies=guard)
def job_status(job_id: str, log_from: int = 0):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job (the helper may have restarted)")
    return job.to_dict(log_from)


@app.post("/jobs/{job_id}/stop", dependencies=guard)
def job_stop(job_id: str):
    job = JOBS.get(job_id)
    if job:
        job.stop()
    return {"stopping": bool(job)}


# ---------- Analysis Info (Download Analysis Info / Load Analysis Config) ----------

INFO_KEYS = {"analysis_name", "mode", "provider", "model", "language", "stata_path", "folder", "files", "include_samples",
             "alpha", "seed", "max_attempts", "hypotheses", "instructions", "plan", "approved_at"}


def _clean_info(d):
    return {k: v for k, v in (d or {}).items() if k in INFO_KEYS}   # drops anything else, such as an API key


class InfoRequest(BaseModel):
    config: dict


@app.post("/analysis-info/build", dependencies=guard)
def analysis_info_build(req: InfoRequest):
    import tempfile
    cfg = _clean_info(req.config)
    name = analysis_info.file_names(cfg.get("analysis_name"))["info"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        analysis_info.build(path, cfg)
        data = path.read_bytes()
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Filename": name,
                             "Access-Control-Expose-Headers": "X-Filename"})


class ParseRequest(BaseModel):
    content_base64: str


@app.post("/analysis-info/parse", dependencies=guard)
def analysis_info_parse(req: ParseRequest):
    import base64
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "info.docx"
            path.write_bytes(base64.b64decode(req.content_base64))
            return analysis_info.parse(path)
    except Exception as e:
        _fail(f"Could not read this file ({e}). Choose a LASDA Analysis Info .docx file.")


# ---------- Outputs ----------

class OpenRequest(BaseModel):
    path: str
    reveal: bool = False


@app.post("/open", dependencies=guard)
def open_path(req: OpenRequest):
    if req.path not in OPENABLE or not Path(req.path).exists():
        _fail("That file is not one of this session's outputs.")
    p = req.path
    if IS_MAC:
        subprocess.Popen(["open", "-R", p] if req.reveal else ["open", p])
    elif IS_WINDOWS:
        if req.reveal:
            subprocess.Popen(["explorer", "/select,", p])
        else:
            os.startfile(p)  # noqa: S606 (opens with the default app)
    else:
        subprocess.Popen(["xdg-open", str(Path(p).parent) if req.reveal else p])
    return {"opened": True}


@app.get("/download", dependencies=guard)
def download(path: str):
    if path not in OPENABLE or not Path(path).is_file():
        raise HTTPException(404, "Not an output of this session")
    return FileResponse(path, filename=Path(path).name)


# ---------- Start ----------

def _serve():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


def _port_in_use():
    import socket
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def _window():
    import tkinter as tk
    root = tk.Tk()
    root.title("LASDA Helper")
    root.geometry("380x190")
    root.configure(bg="#ffffff")
    url = f"http://localhost:{PORT}/"
    tk.Label(root, text="LASDA Helper is running", font=("Helvetica", 15, "bold"), bg="#ffffff", fg="#101828").pack(pady=(22, 4))
    tk.Label(root, text=f"Keep this window open while you use LASDA.\n{url}", bg="#ffffff", fg="#475467").pack()
    row = tk.Frame(root, bg="#ffffff")
    row.pack(pady=16)
    tk.Button(row, text="Open LASDA", command=lambda: webbrowser.open(url), width=14).pack(side="left", padx=6)
    tk.Button(row, text="Quit", command=lambda: os._exit(0), width=8).pack(side="left", padx=6)
    root.protocol("WM_DELETE_WINDOW", lambda: os._exit(0))
    root.after(800, lambda: webbrowser.open(url))
    root.mainloop()


if __name__ == "__main__":
    if _port_in_use():
        webbrowser.open(f"http://localhost:{PORT}/")
        sys.exit(0)
    if "--no-gui" in sys.argv:
        _serve()
    else:
        threading.Thread(target=_serve, daemon=True).start()
        _window()
