"""LASDA Helper: the local app the LASDA page talks to. It checks the setup, reads the data folder, talks to the
model, runs the analysis code and writes the report. Run from source with:  python app.py  (or --no-gui)."""
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

# A windowed app (the Windows build) has no console: sys.stdout and sys.stderr are None, and the web server's logging
# fails to start ("Unable to configure formatter 'default'"), so the page could never connect. Give them a place to go.
for _stream in ("stdout", "stderr"):
    if getattr(sys, _stream) is None:
        setattr(sys, _stream, open(os.devnull, "w", encoding="utf-8"))

import requests  # noqa: E402

from fastapi import Depends, FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from lasda_core import analysis_info, ask, assumptions, assistant, codegen, combine, components, extract, dashboard, engine, env_manager, llm, profiler, prompts, selection, updater, web, wording
from lasda_core.config import ALLOWED_ORIGINS, API_LEVEL, IS_MAC, IS_WINDOWS, LASDA_VERSION, PORT, resource_path
from lasda_core.jobs import JOBS, _no_window, busy_jobs, start_job

try:
    from build_info import BUILD_COMMIT, BUILD_DATE
except ImportError:
    BUILD_COMMIT, BUILD_DATE = "", ""

app = FastAPI(title="LASDA Helper")


def _log(text):
    """A short log of the helper's own life (started, why it quit, unexpected errors) in ~/.lasda/logs/helper.log: when
    the page cannot reach the helper, this says why. No data and no keys go in it."""
    try:
        from lasda_core.config import APP_DIR
        folder = APP_DIR / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / "helper.log"
        if f.exists() and f.stat().st_size > 512 * 1024:   # keep it small: the older half goes
            f.write_text(f.read_text(encoding="utf-8", errors="replace")[-256 * 1024:], encoding="utf-8")
        with open(f, "a", encoding="utf-8") as out:
            out.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
    except OSError:
        pass


def _quit_now(why):
    _log(f"quit: {why}")
    os._exit(0)


def _thread_error(args):
    _log(f"unexpected error in {getattr(args.thread, 'name', 'a thread')}: {args.exc_type.__name__}: {args.exc_value}")


threading.excepthook = _thread_error
LAST_ACTION = [0.0]   # when the page last asked the helper to do something (an update waits while the page is in use)
STARTED = time.time()   # just opened: the window shows an update first, so the researcher can choose; no silent install yet


@app.middleware("http")
async def errors_the_page_can_read(request: Request, call_next):
    """An unexpected error comes back as a message the page can show. (Added before CORS, so the answer still carries
    the CORS headers: without them the browser hides it and the page could only say the helper cannot be reached.)"""
    if request.method == "POST":
        LAST_ACTION[0] = time.time()
    try:
        return await call_next(request)
    except Exception as e:   # noqa: BLE001
        _log(f"unexpected error in {request.method} {request.url.path}: {type(e).__name__}: {e}")
        return JSONResponse({"detail": f"The LASDA Helper hit an unexpected error: {type(e).__name__}: {e}"}, status_code=500)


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

def _html(name):
    for p in (resource_path(name), resource_path("../" + name)):
        if p.exists():
            # The page served here talks to this helper, whatever its port (the online page uses 8765)
            html = p.read_text(encoding="utf-8").replace("<head>", '<head>\n<meta name="lasda-helper" content="self">', 1)
            return HTMLResponse(html, headers={"Cache-Control": "no-store"})
    return HTMLResponse("<p>LASDA Helper is running.</p>")


@app.get("/", response_class=HTMLResponse)
def page():
    return _html("index.html")


@app.get("/helper", response_class=HTMLResponse)
def helper_page():
    return _html("helper.html")


def _update_view():
    u = updater.STATE
    rel = u.get("release") or {}
    return {"status": u["status"], "progress": u.get("progress"), "message": u.get("message", ""),
            "latest": rel.get("tag", ""), "auto_update": updater.settings().get("auto_update", True)}


@app.get("/health")
def health():
    return {"helper_running": True, "app": "LASDA Helper", "version": LASDA_VERSION, "api": API_LEVEL,
            "build_commit": BUILD_COMMIT, "build_date": BUILD_DATE,
            "platform": "mac" if IS_MAC else "windows" if IS_WINDOWS else "linux", "update": _update_view(),
            "busy": [j.kind for j in busy_jobs()]}


# ---------- The helper window: components, models, updates ----------

SETUP_JOBS = {}   # kind -> job id of the latest setup/download job, so the window can show its progress


def _start_setup(kind, fn, *args):
    job = JOBS.get(SETUP_JOBS.get(kind + "".join(args)))
    if job and job.status == "running":
        return job
    job = start_job(kind, fn, *args)
    SETUP_JOBS[kind + "".join(args)] = job.id
    return job


_RECHECKED = set()


@app.get("/helper/state", dependencies=guard)
def helper_state():
    py = env_manager.python_status() if not _python_job_running() else {"ok": False, "detail": "Installing…"}
    jobs = []
    for j in JOBS.values():
        if j.status == "running" or time.time() - j.started < 600:
            jobs.append({"id": j.id, "kind": j.kind, "status": j.status, "stage": j.stage, "progress": j.progress,
                         "error": j.error})
    for j in jobs:   # an R package install just finished: detect R again (once per job)
        if j["kind"] == "r_packages" and j["status"] != "running" and j["id"] not in _RECHECKED:
            _RECHECKED.add(j["id"])
            components.invalidate()
    comp = components.status(py)
    return {"version": LASDA_VERSION, "build_date": BUILD_DATE, "update": _update_view(),
            "components": comp, "ollama": comp["ollama"],
            "models": llm.ollama_models_detail() if comp["ollama"]["running"] else [],
            "recommended": llm.recommended_models(),
            "jobs": sorted(jobs, key=lambda j: j["status"] != "running"), "setup_jobs": SETUP_JOBS}


def _python_job_running():
    job = JOBS.get(SETUP_JOBS.get("python_setup"))
    return bool(job and job.status == "running")


OPENABLE_URLS = ("https://siva-insights.github.io/lasda", "http://localhost:", "https://ollama.com", "https://cloud.r-project.org",
                 "https://github.com/siva-insights/lasda", "https://www.stata.com/", "https://www.ibm.com/products/spss-statistics")


class UrlBody(BaseModel):
    url: str


@app.post("/helper/open-url", dependencies=guard)
def helper_open_url(req: UrlBody):
    """The helper window opens links in the default browser (only LASDA's own and its download pages)."""
    if not req.url.startswith(OPENABLE_URLS):
        _fail("Not an allowed link.")
    url = req.url
    if url.startswith(LASDA_WEB):   # no internet: open the same page served by this app
        try:
            requests.head(LASDA_WEB, timeout=3)
        except Exception:
            url = f"http://localhost:{PORT}/"
    webbrowser.open(url)
    return {"opened": True}


WINDOW = {}   # the native helper window, when there is one


@app.post("/helper/focus", dependencies=guard)
def helper_focus():
    """The page's "Open LASDA Helper" button: bring the helper window to the front (or open its page)."""
    w = WINDOW.get("native")
    if not w:
        webbrowser.open(f"http://localhost:{PORT}/helper")
        return {"focused": False}
    try:
        w.restore()
        w.show()
        if IS_MAC:
            from AppKit import NSApplication   # pyobjc ships with pywebview on macOS
            from PyObjCTools import AppHelper
            AppHelper.callAfter(lambda: NSApplication.sharedApplication().activateIgnoringOtherApps_(True))   # main thread
        else:
            w.on_top = True
            w.on_top = False
    except Exception:
        pass
    return {"focused": True}


@app.post("/helper/start-ollama", dependencies=guard)
def helper_start_ollama():
    return {"started": components.start_ollama()}


class ModelName(BaseModel):
    model: str


@app.post("/ollama/delete", dependencies=guard)
def ollama_delete(req: ModelName):
    try:
        llm.ollama_delete(req.model)
        return {"deleted": req.model}
    except Exception as e:
        _fail(e)


@app.post("/update/check", dependencies=guard)
def update_check():
    threading.Thread(target=updater.refresh, daemon=True).start()
    return _update_view()


@app.post("/update/install", dependencies=guard)
def update_install():
    updater.install(_quit, busy_jobs)
    return _update_view()


class SettingsBody(BaseModel):
    auto_update: bool


@app.post("/helper/settings", dependencies=guard)
def helper_settings(req: SettingsBody):
    updater.save_settings(auto_update=req.auto_update)
    return _update_view()


# ---------- Step 1: setup ----------

def _model_tag(name):
    return name if ":" in name else name + ":latest"


@app.get("/setup/status", dependencies=guard)
def setup_status(language: str = "", provider: str = "ollama", model: str = "", model2: str = "", stata_path: str = ""):
    language = "python" if language == "spss" else language   # SPSS analyses run in LASDA's Python
    checks = [{"id": "helper", "label": "LASDA Helper is running", "ok": True, "detail": f"Version {LASDA_VERSION}" + (f", built {BUILD_DATE}" if BUILD_DATE else ", run from source")}]
    if provider == "ollama":
        running, installed = llm.ollama_status()
        checks.append({"id": "ollama", "label": "Ollama is running", "ok": running,
                       "detail": f"{len(installed)} model(s) installed" if running else
                       "Install Ollama in the LASDA Helper app (Components); the helper starts it.", "fix": None if running else "ollama"})
        tags = {_model_tag(m) for m in installed}
        for role, name in (("Code model", model), ("Writing model", model2 or model)):
            has = bool(name) and _model_tag(name) in tags
            checks.append({"id": "model", "label": f"{role} {name or '(none chosen)'} is installed", "ok": has,
                           "detail": "Ready" if has else "Install it in the LASDA Helper app (Models).",
                           "fix": None if has else "pull"})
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


@app.get("/setup/language", dependencies=guard)
def setup_language(language: str = "python", stage: str = "analysis", stata_path: str = ""):
    """Is the chosen preparation (stage=prep) or analysis language ready on this computer?"""
    if language == "spss":
        if stage == "analysis":
            return {"ok": True, "detail": "LASDA runs the analysis with its tested Python library and adds SPSS syntax "
                                          "(analysis.sps) with the same analyses."}
        found = codegen.spss_python()
        return {"ok": bool(found), "warn": not found,
                "detail": "SPSS Statistics found: LASDA runs the SPSS syntax with it (new; please report problems)." if found
                else "SPSS Statistics was not found here: LASDA writes the syntax but cannot test or run it. Run it in "
                     "SPSS yourself, then use the saved file with 'My data is already clean'."}
    st = env_manager.language_status(language, stata_path or None)
    return {"ok": st["ok"], "detail": st["detail"] if not st["ok"] else
            {"python": "Ready.", "r": "R is ready.", "stata": "Stata found."}.get(language, "Ready.")}


@app.post("/setup/python", dependencies=guard)
def setup_python():
    return {"job_id": _start_setup("python_setup", env_manager.setup_python_env).id}


@app.post("/setup/r-packages", dependencies=guard)
def setup_r_packages():
    return {"job_id": _start_setup("r_packages", env_manager.install_r_packages).id}


@app.get("/ollama/models", dependencies=guard)
def ollama_models():
    running, installed = llm.ollama_status()
    return {"running": running, "installed": installed, "ollama_installed": running or llm.ollama_installed(),
            "recommended": llm.recommended_models(),
            **llm.models_detail(installed)}


class PullRequest(BaseModel):
    model: str


@app.post("/ollama/pull", dependencies=guard)
def ollama_pull(req: PullRequest):
    return {"job_id": _start_setup("model_pull", llm.ollama_pull, req.model.strip()).id}


class CloudModelsRequest(BaseModel):
    provider: str
    api_key: str


@app.post("/cloud/models", dependencies=guard)
def cloud_models(req: CloudModelsRequest):
    try:
        out = llm.list_cloud_models(req.provider, req.api_key.strip())
        return {**out, "thinking": {m: llm.thinking(req.provider, m) for m in out["models"]}}
    except Exception as e:
        _fail(e)


class LLMBody(BaseModel):
    provider: str = "ollama"
    model: str = ""
    api_key: str | None = None
    think: bool | str | None = None   # how much the model thinks first (llm.thinking); None: its own default


@app.post("/llm/warm", dependencies=guard)
def llm_warm(body: LLMBody):
    """Load a local model in the background so the next step starts without waiting."""
    try:
        llm.warm(llm.LLMConfig.from_dict(body.model_dump()))
    except Exception:
        pass
    return {"ok": True}


@app.post("/llm/test", dependencies=guard)
def llm_test(body: LLMBody):
    try:
        cfg = llm.LLMConfig.from_dict(body.model_dump())
        t = time.time()
        reply = llm.chat(cfg, "You are a test endpoint.", "Reply with the single word OK.", timeout=300, quick=True)
        return {"ok": bool(reply.strip()), "reply": reply.strip()[:200], "seconds": round(time.time() - t, 1)}
    except Exception as e:
        _fail(e)


# ---------- Step 3: data ----------

@app.post("/browse-folder", dependencies=guard)
def browse_folder():
    try:
        if IS_MAC:
            r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose the data folder for LASDA")'],
                               capture_output=True, text=True, timeout=600)
        elif IS_WINDOWS:
            # The helper runs in the background, so Windows may open the dialog behind the browser. Its owner is an invisible window
            # that stays on top, so the dialog shows on top too. The path comes back as UTF-8 (folder names with accents or Chinese).
            ps = ("[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
                  "[System.Windows.Forms.Application]::EnableVisualStyles(); "
                  "$o = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false; Opacity=0; "
                  "FormBorderStyle='None'; StartPosition='CenterScreen'}; $o.Show(); $o.Activate(); "
                  "$f = New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description = 'Choose the data folder for LASDA'; "
                  "$f.ShowNewFolderButton = $false; if ($f.ShowDialog($o) -eq 'OK') { $f.SelectedPath }; $o.Close()")
            r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600, **_no_window())
        else:
            r = subprocess.run(["zenity", "--file-selection", "--directory"], capture_output=True, text=True, timeout=600)
    except Exception as e:
        _fail(f"Could not open a folder picker ({e}). Paste the folder path instead.")
    path = r.stdout.strip()
    return {"path": path.rstrip("/\\") if path else None}


# ---------- Step 3: extract data (Google Trends) ----------

class TermsRequest(BaseModel):
    folder: str
    file: str
    column: str = ""


@app.post("/extract/terms", dependencies=guard)
def extract_terms(req: TermsRequest):
    """2.2: the columns of a file, and the search terms in one of them."""
    try:
        return extract.terms_from_file(req.folder, req.file, req.column)
    except Exception as e:
        _fail(e)


class KeywordsRequest(BaseModel):
    folder: str
    file: str
    keyword_column: str
    category_column: str = ""


@app.post("/extract/keywords", dependencies=guard)
def extract_keywords(req: KeywordsRequest):
    """2.3: keywords from one column of a file and their categories from another."""
    try:
        return extract.keywords_from_file(req.folder, req.file, req.keyword_column, req.category_column)
    except Exception as e:
        _fail(e)


class MatchRequest(BaseModel):
    folder: str
    keywords: list[dict]
    name: str = ""


@app.post("/extract/trends/match", dependencies=guard)
def extract_trends_match(req: MatchRequest):
    """2.5: Google's topic of the closest kind for each keyword with a category, to check before the run."""
    keywords = extract.clean_keywords(req.keywords)
    if not keywords:
        _fail("Give the keywords first (2.3): one per line, as keyword | category.")
    try:
        extract.folder_ok(req.folder)
    except Exception as e:
        _fail(e)
    name = req.name if re.fullmatch(r"[\w-]{1,80}", req.name or "") else extract.name_for("")

    def run(job):
        r = extract.match(job, req.folder, name, keywords)
        return r

    return {"job_id": start_job("run", run).id}


class TrendsPlanRequest(BaseModel):
    llm: LLMBody
    writer: LLMBody | None = None
    words: str = ""
    terms: list[str] = []


@app.post("/extract/trends/plan", dependencies=guard)
def extract_trends_plan(req: TrendsPlanRequest):
    """2.3 Refine: the settings from the researcher's words (the interpretation model, checked by fixed rules)."""
    try:
        cfg = _writer(req, llm.LLMConfig.from_dict(req.llm.model_dump()))
    except Exception as e:
        _fail(e)
    if not extract.clean_terms(req.terms):
        _fail("Give the search terms first (2.2): type them, one per line, or take a column of a file.")
    return {"job_id": start_job("plan", extract.plan, cfg, req.words, req.terms).id}


class TrendsCodeRequest(BaseModel):
    settings: dict
    terms: list[str] = []
    keywords: list[dict] = []        # [{keyword, category, and the checked match}]: the page from API 52 on
    folder: str
    name: str = ""


@app.post("/extract/trends/code", dependencies=guard)
def extract_trends_code(req: TrendsCodeRequest):
    """2.5: the script for the approved settings, and how long it will take."""
    if req.keywords:
        keywords = extract.clean_keywords(req.keywords)
        s = req.settings
        try:
            extract.folder_ok(req.folder)
            if not keywords:
                raise RuntimeError("Give the keywords first (2.3).")
            if s.get("comparable") and not str(s.get("anchor") or "").strip():
                raise RuntimeError("Name the anchor term for one common scale.")
            if not s.get("start") or not s.get("end") or s["start"] >= s["end"]:
                raise RuntimeError("Choose a period: From must be before To.")
        except Exception as e:
            _fail(e)
        name = req.name if re.fullmatch(r"[\w-]{1,80}", req.name or "") else extract.name_for("")
        return {"name": name, "code": extract.keyword_code(s, keywords, name), "notes": [], **extract.keyword_timing(s, keywords)}
    terms = extract.clean_terms(req.terms)
    if not terms:
        _fail("Give the search terms first (2.2).")
    try:
        extract.folder_ok(req.folder)
    except Exception as e:
        _fail(e)
    s, notes = extract.settle(req.settings, "", terms) if not req.settings.get("start") else (req.settings, [])
    name = extract.name_for("")
    return {"name": name, "code": extract.code(s, terms, name), "notes": notes, **extract.timing(s, len(terms))}


class TrendsRunRequest(BaseModel):
    folder: str
    name: str
    code: str


@app.post("/extract/trends/run", dependencies=guard)
def extract_trends_run(req: TrendsRunRequest):
    """2.6: run the extraction (a long run is fine; a stopped one goes on where it ended when run again)."""
    if not re.fullmatch(r"[\w-]{1,80}", req.name):
        _fail("That is not a name LASDA made.")

    def run(job):
        r = extract.run(job, req.folder, req.name, req.code)
        OPENABLE.update({r["folder"], r["data"], r["terms_file"], r["script"]})
        return r

    return {"job_id": start_job("run", run).id}


class WebTryRequest(BaseModel):
    llm: LLMBody
    folder: str
    name: str = ""
    links: list[str] = []
    file: str = ""
    column: str = ""
    words: str = ""
    pages: int = 1
    browser: str = "auto"       # auto: LASDA's browser only for pages that fill in later; always: every page in the browser
    fix: str = ""               # what the researcher says is wrong with the rows tried
    code: str = ""              # the script tried before (its model part is corrected)
    as_is: bool = False         # the researcher edited the code: try it as it is, without the model


@app.post("/extract/web/try", dependencies=guard)
def extract_web_try(req: WebTryRequest):
    """2.5: open the first page, have the code model write the extraction, try it on the first links."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
        folder = extract.folder_ok(req.folder)
        web.links_of(folder, req.links, req.file, req.column)
    except Exception as e:
        _fail(e)
    name = req.name if re.fullmatch(r"[\w-]{1,80}", req.name or "") else web.name_for()

    def run(job):
        r = web.try_on_first(job, cfg, req.folder, name, req.links, req.file, req.column, req.words, req.pages, req.browser,
                             req.fix, req.code, req.as_is)
        r["browser_ready"] = web.browser_ready()
        return r

    return {"job_id": start_job("plan", run).id}


@app.get("/extract/web/browser", dependencies=guard)
def extract_web_browser_state():
    return {"browser_ready": web.browser_ready()}


@app.post("/extract/web/browser", dependencies=guard)
def extract_web_browser():
    """The one-time download of LASDA's browser (about 150 MB), for pages that fill in their content later."""
    return {"job_id": _start_setup("run", web.install_browser).id}


@app.post("/extract/web/run", dependencies=guard)
def extract_web_run(req: TrendsRunRequest):
    """2.6: read all the links (a stopped run goes on quickly: the pages already read are kept)."""
    if not re.fullmatch(r"[\w-]{1,80}", req.name):
        _fail("That is not a name LASDA made.")

    def run(job):
        r = web.run(job, req.folder, req.name, req.code)
        OPENABLE.update(x for x in (r["folder"], r["data"], r["script"], r["failed_file"]) if x)
        return r

    return {"job_id": start_job("run", run).id}


class WebSitemapRequest(BaseModel):
    folder: str
    site: str
    contains: str = ""          # keep only addresses with this text (several, separated by commas: any of them)


@app.post("/extract/web/sitemap", dependencies=guard)
def extract_web_sitemap(req: WebSitemapRequest):
    """2.3: the page addresses in a site's sitemap, saved as a file of links in the folder."""
    try:
        extract.folder_ok(req.folder)
    except Exception as e:
        _fail(e)

    def run(job):
        r = web.find_pages(job, req.folder, req.site, req.contains)
        OPENABLE.add(str(Path(extract.folder_ok(req.folder)) / r["file"]))
        return r

    return {"job_id": start_job("plan", run).id}


class WebSaveFileRequest(BaseModel):
    folder: str
    url: str


@app.post("/extract/web/save-file", dependencies=guard)
def extract_web_save_file(req: WebSaveFileRequest):
    """2.5: save a data file the site offers into the folder."""
    try:
        extract.folder_ok(req.folder)
    except Exception as e:
        _fail(e)

    def run(job):
        r = web.save_file(job, req.folder, req.url)
        OPENABLE.add(str(Path(r["folder"]) / r["file"]))
        return r

    return {"job_id": start_job("plan", run).id}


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


class RowsRequest(BaseModel):
    profile_id: str
    file: str
    n: int = 500


@app.post("/data/rows", dependencies=guard)
def data_rows(req: RowsRequest):
    """Step 3 Data view: the first rows of one loaded file, with the clean column names."""
    prof = _profile(req.profile_id)
    d = next((x for x in prof["datasets"] if x["file"] == req.file and not x.get("error")), None)
    if d is None:
        _fail("Not one of the loaded files.")
    try:
        rows = profiler.rows(prof["folder"], req.file, max(1, min(req.n, 2000)))
    except Exception as e:
        _fail(e)
    return {"columns": [c["name"] for c in d["columns"]], "originals": [c["original"] for c in d["columns"]],
            "rows": rows, "total_rows": d.get("rows")}


# ---------- Steps 4 and 5: plan and run ----------

class AnalysisSettings(BaseModel):
    llm: LLMBody                     # the code model
    writer: LLMBody | None = None    # the interpretation model (report text); defaults to the code model
    profile_id: str
    language: str = "python"
    hypotheses: str = ""
    instructions: str = ""           # Step 6: report instructions (for the interpretation model)
    analysis_instructions: str = ""  # 5.4: the researcher's instruction for the analysis, in their own words
    instruction: str = ""            # 5.5: the refined instruction as approved (and maybe edited): what the code follows
    from_text: bool = False          # 5.5: the researcher edited the refined instruction; plan exactly from that text
    alpha: float = 0.05
    seed: int = 42
    include_samples: bool = True
    stata_path: str | None = None
    template: str | None = None      # the analysis prompt as the researcher edited it (None: the default)
    prep_instructions: str = ""      # Step 4: how to combine and clean the files, in the researcher's words
    cleaning: list[str] = list(prompts.DEFAULT_CLEANING)
    insights: list[str] = ["descriptive", "diagnostic"]   # which kinds of insight the researcher asked for
    robustness: list[str] = list(prompts.DEFAULT_ROBUSTNESS)
    charts: str = ""                 # 5.4: the charts the researcher wants, one per line
    use_library: bool = True         # 5.4: LASDA's tested library writes what it can; off: the code model writes every part
    data_dir: str = ""               # the analysis folder with the prepared data (several files: Step 5 works in it)

    def run_language(self):
        """SPSS: the analysis runs in LASDA's Python library and LASDA adds an SPSS syntax file (analysis.sps)."""
        return "python" if self.language == "spss" else self.language

    def analysis_prompt(self):
        if self.instruction.strip():   # approved in 5.5: the refined text plus LASDA's fixed rules
            return prompts.approved_prompt(self.instruction, self.alpha, self.run_language())
        return prompts.fill_template(self.template, self.hypotheses, self.analysis_instructions, self.robustness, self.alpha,
                                     self.run_language(), self.charts)


@app.get("/analysis/template")
def analysis_template():
    """The default analysis prompt, robustness checks and cleaning options the page offers."""
    return {"template": prompts.DEFAULT_TEMPLATE, "default_robustness": prompts.DEFAULT_ROBUSTNESS, "models": selection.MODELS,
            "assumptions": {m: assumptions.listing(m) for m in assumptions.METHODS},   # each method's fixed list
            "robustness": [{"key": k, "label": v[0], "detail": v[1]} for k, v in prompts.ROBUSTNESS_PLAIN.items()],
            "default_cleaning": prompts.DEFAULT_CLEANING,
            "cleaning": [{"key": k, "label": v[0], "detail": v[1]} for k, v in prompts.CLEANING_PLAIN.items()]}


class PromptPreview(BaseModel):
    template: str | None = None
    hypotheses: str = ""
    analysis_instructions: str = ""
    robustness: list[str] = []
    alpha: float = 0.05
    language: str = "python"
    charts: str = ""


@app.post("/analysis/preview-prompt", dependencies=guard)
def preview_prompt(req: PromptPreview):
    return {"prompt": prompts.fill_template(req.template, req.hypotheses, req.analysis_instructions, req.robustness, req.alpha,
                                            "python" if req.language == "spss" else req.language, req.charts)}


def _profile(pid):
    if pid not in PROFILES:
        _fail("The data preview has expired (the helper restarted). Go back to Step 3 and load the data again.")
    return PROFILES[pid]


def _writer(req, cfg):
    if not req.writer or not req.writer.model:
        return cfg
    try:
        return llm.LLMConfig.from_dict(req.writer.model_dump())
    except Exception as e:
        _fail(e)


# ---------- Step 4: prepare the data ----------

class PrepGenerateRequest(AnalysisSettings):
    prep_language: str = "python"
    analysis_name: str = ""
    info: dict = {}
    max_attempts: int = 4
    prep: dict | None = None         # the preparation plan the researcher approved (4.5)
    prompt_override: dict | None = None   # 4.5: the full code prompt as the researcher edited it ({system, prompt})
    reuse_dir: str = ""              # "Overwrite outputs" on: write into this analysis folder again


@app.post("/prep/plan", dependencies=guard)
def prep_plan(req: AnalysisSettings):
    """4.4: draft the preparation plan from the researcher's words."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    prof = _profile(req.profile_id)
    job = start_job("plan", engine.make_prep_plan, _writer(req, cfg), prof, req.hypotheses, req.prep_instructions,
                    req.cleaning, req.seed, req.include_samples)
    return {"job_id": job.id}


@app.post("/prep/generate", dependencies=guard)
def prep_generate(req: PrepGenerateRequest):
    """Step 4a: plan the preparation from the researcher's words and write + test the preparation code."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    if req.prep_language not in codegen.EXT:
        _fail("Unknown preprocessing language.")
    prof = _profile(req.profile_id)
    interp = _writer(req, cfg)
    reuse = _lasda_dir(req.reuse_dir) if req.reuse_dir else None

    def run(job):
        info = {**_clean_info(req.info), "analysis_name": req.analysis_name, "hypotheses": req.hypotheses}
        result = engine.generate_prep_code(job, cfg, interp, prof, req.prep_language, req.prep_instructions, req.cleaning,
                                           req.hypotheses, req.seed, req.include_samples, req.stata_path,
                                           max(1, min(req.max_attempts, 10)), info_config=info, prep=req.prep,
                                           reuse_dir=reuse, prompt_override=req.prompt_override)
        OPENABLE.update({result["run_dir"], result["script"]})
        return result

    return {"job_id": start_job("run", run).id}


class AsIsRequest(BaseModel):
    profile_id: str
    file: str = ""
    files: list[str] = []            # several files: each is used as it is
    seed: int = 42
    analysis_name: str = ""
    info: dict = {}


@app.post("/prep/as-is", dependencies=guard)
def prep_as_is(req: AsIsRequest):
    """Step 4 skipped: the chosen file is analysed as it is."""
    prof = _profile(req.profile_id)

    def run(job):
        info = {**_clean_info(req.info), "analysis_name": req.analysis_name}
        return _prepared(engine.use_data_as_is(job, prof, req.files or req.file, req.seed, info_config=info))

    return {"job_id": start_job("run", run).id}


def _lasda_dir(run_dir):
    """Only folders LASDA made: the page names them, LASDA writes code there and runs it."""
    p = Path(run_dir or "")
    if not run_dir or not (p / engine.PREP_DIR / "lasda_log" / "prepare.json").exists():
        _fail("Unknown analysis folder. Generate the preprocessing code in Step 4 first.")
    return str(p)


def _prepared(result):
    pid = uuid.uuid4().hex[:12]
    PROFILES[pid] = result.pop("prepared")
    result["prepared_profile_id"] = pid
    result["prepared_profile"] = PROFILES[pid]
    OPENABLE.update({result["run_dir"], result["script"], result["data"]})
    return result


class ApplyRequest(BaseModel):
    run_dir: str
    code: str | None = None          # the code as the researcher edited it (None: as generated)
    writer: LLMBody | None = None    # the interpretation model: a script that has texts coded in the cloud needs its key
    show_assumptions: bool = True    # hidden study switch (?assumptions=off): no Assumption checks section


@app.post("/prep/apply", dependencies=guard)
def prep_apply(req: ApplyRequest):
    """Step 4b: run the preparation code from a clean start; the cleaned dataset and LASDA's checks of it."""
    run_dir = _lasda_dir(req.run_dir)
    return {"job_id": start_job("run", lambda job: _prepared(engine.apply_prep_code(job, run_dir, req.code))).id}


@app.post("/analysis/resume", dependencies=guard)
def analysis_resume(req: ApplyRequest):
    """Continue an analysis after the page was reloaded: its state, read from its folder."""
    run_dir = _lasda_dir(req.run_dir)
    try:
        r = engine.resume(run_dir)
    except Exception as e:
        _fail(e)
    if r["prep"]:
        r["prep"] = _prepared(r["prep"])
    if r["gen"]:
        OPENABLE.update({r["gen"]["script"], r["gen"]["replication_dir"]} | ({r["gen"]["code_zip"]} if r["gen"]["code_zip"] else set()))
    if r["applied"]:
        OPENABLE.update({r["applied"]["results_dir"], r["applied"]["results_json"]} | ({r["applied"]["code_zip"]} if r["applied"]["code_zip"] else set())
                        | ({r["applied"]["results_xlsx"]} if r["applied"]["results_xlsx"] else set()))
    return r


class FixSectionRequest(BaseModel):
    llm: LLMBody
    run_dir: str
    key: str                         # H1, D1, ...
    code: str | None = None          # the analysis code as it is in the editor
    note: str = ""                   # what is wrong, in the researcher's words (optional)
    max_attempts: int = 4


@app.post("/analysis/fix-section", dependencies=guard)
def analysis_fix_section(req: FixSectionRequest):
    """5.2 "Fix this part": repair one section of the analysis code; the rest stays as it is."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    run_dir = _lasda_dir(req.run_dir)
    return {"job_id": start_job("run", engine.fix_section, cfg, run_dir, req.key, req.code, req.note,
                                max(1, min(req.max_attempts, 10))).id}


class RepairRequest(BaseModel):
    llm: LLMBody
    run_dir: str
    stage: str = "prep"              # prep | analysis
    code: str
    max_attempts: int = 4            # tries per error


@app.post("/code/repair", dependencies=guard)
def code_repair(req: RepairRequest):
    """"Fix this error" (4.6, 4.7, 5.7): the code in the editor is run and only the statement that fails is repaired."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    run_dir = _lasda_dir(req.run_dir)
    job = start_job("run", engine.repair_code, cfg, run_dir, "prep" if req.stage == "prep" else "analysis", req.code,
                    max(1, min(req.max_attempts, 10)))
    return {"job_id": job.id}


@app.post("/analysis/plan", dependencies=guard)
def analysis_plan(req: AnalysisSettings):
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    prof = _profile(req.profile_id)
    writer = _writer(req, cfg)
    own = req.hypotheses + "\n" + req.analysis_instructions
    final = req.from_text and bool(req.instruction.strip())
    run_dir = _lasda_dir(req.data_dir) if req.data_dir else None

    def run(job):
        return _tables(engine.make_plan(job, writer, prof, req.analysis_prompt(), req.run_language(), req.alpha, req.seed,
                                        req.include_samples, not req.hypotheses.strip() and "diagnostic" in req.insights, req.insights,
                                        req.charts, authoritative=final, own_hypotheses=bool(req.hypotheses.strip()), own_words=own,
                                        run_dir=run_dir, merge_words=req.instruction if final else own,
                                        hyp_words=req.hypotheses, general_words=req.analysis_instructions))

    return {"job_id": start_job("plan", run).id}


def _tables(result):
    """Several files: the plan's tables (merged ones included) become the data description of the next calls."""
    if result.get("prepared"):
        pid = uuid.uuid4().hex[:12]
        PROFILES[pid] = result["prepared"]
        result["prepared_profile_id"], result["prepared_profile"] = pid, result.pop("prepared")
    return result


class PlanCheckRequest(BaseModel):
    profile_id: str
    plan: dict
    data_dir: str = ""
    words: str = ""                  # the researcher's instruction: files are merged only if it says so


@app.post("/analysis/check-plan", dependencies=guard)
def check_plan(req: PlanCheckRequest):
    plan = engine.normalize_plan(req.plan)
    prof = _profile(req.profile_id)
    if req.data_dir and combine.several(prof):   # several files: the tables are made again, which takes a few seconds
        run_dir = _lasda_dir(req.data_dir)
        return {"job_id": start_job("plan", lambda job: _tables(engine.check_tables(job, run_dir, plan, prof, req.words))).id}
    warnings = engine.plan_warnings(plan, prof) + wording.check(plan, prof, fix=False)
    selection.apply(plan, prof)
    warnings += wording.after_models(plan)
    return {"plan": plan, "warnings": warnings, "models": selection.MODELS}


class RunRequest(AnalysisSettings):
    plan: dict
    run_dir: str = ""                # the folder Step 4 prepared
    max_attempts: int = 4
    new_folder: bool = False         # "Overwrite outputs" off: this generation gets its own folder
    approved_at: str | None = None   # when the researcher approved the plan (ISO time, from the page)
    analysis_name: str = ""
    info: dict = {}                  # the page's inputs for the Analysis Info file (no API key)
    prompt_overrides: dict = {}      # 5.5: full code prompts the researcher edited, per part ({key: {system, prompt}})


@app.post("/prep/code-prompt", dependencies=guard)
def prep_code_prompt(req: PrepGenerateRequest):
    """4.5: the exact prompt the code model will get for the preprocessing code."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    if req.prep_language not in codegen.EXT:
        _fail("Unknown preprocessing language.")
    return engine.prep_code_prompt(cfg, _writer(req, cfg), _profile(req.profile_id), req.prep_language, req.prep, req.seed)


@app.post("/analysis/code-prompts", dependencies=guard)
def analysis_code_prompts(req: RunRequest):
    """5.5: every prompt the code model will get for this plan and approved instruction."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    run_dir = Path(_lasda_dir(req.run_dir))
    if not engine.has_data(run_dir):
        _fail("Prepare the data first (Step 4, or use the file as it is): the prompt starts with the code that loads it.")
    return engine.analysis_code_prompts(cfg, _writer(req, cfg), engine.without_waiting(engine.normalize_plan(req.plan)), req.run_language(), run_dir,
                                        req.alpha, req.seed, req.analysis_prompt(), req.robustness, use_library=req.use_library)


@app.post("/analysis/generate", dependencies=guard)
def analysis_generate(req: RunRequest):
    """Step 5a: write and test-run the analysis code, check it against the plan, and package it."""
    try:
        cfg = llm.LLMConfig.from_dict(req.llm.model_dump())
    except Exception as e:
        _fail(e)
    run_dir = _lasda_dir(req.run_dir)
    plan = engine.without_waiting(engine.normalize_plan(req.plan))
    if req.language == "stata" and any(x.get("data") for x in plan["hypotheses"] + engine.plan_items(plan)):
        _fail("With several data files, choose Python, R or SPSS in 5.2, or merge the files in Step 4 first.")
    if not any(x.get("enabled", True) for x in plan["hypotheses"] + engine.plan_items(plan)):
        _fail("No analysis is included in the plan. Tick at least one item.")
    writer = _writer(req, cfg)

    def run(job):
        brief = {"hypotheses": req.hypotheses, "instructions": req.instructions, "analysis_instructions": req.analysis_instructions,
                 "approved_at": req.approved_at, "include_samples": req.include_samples}
        info = {**_clean_info(req.info), "analysis_name": req.analysis_name, "hypotheses": req.hypotheses,
                "instructions": req.instructions, "analysis_instructions": req.analysis_instructions,
                "robustness": req.robustness, "template": req.template or ""}
        result = engine.generate_code(job, cfg, writer, plan, req.run_language(), req.alpha, req.seed, brief,
                                      req.analysis_prompt(), req.robustness, req.stata_path,
                                      max(1, min(req.max_attempts, 10)), info_config=info, run_dir=run_dir,
                                      spss=req.language == "spss", new_folder=req.new_folder,
                                      prompt_overrides=req.prompt_overrides, use_library=req.use_library)
        OPENABLE.update({result["run_dir"], result["replication_dir"], result["script"], result["code_zip"]})
        return result

    return {"job_id": start_job("run", run).id}


@app.post("/analysis/apply", dependencies=guard)
def analysis_apply(req: ApplyRequest):
    """Step 5b: run the analysis code from a clean start and store the results."""
    run_dir = _lasda_dir(req.run_dir)
    coder = _writer(req, None) if req.writer and req.writer.api_key else None

    def run(job):
        result = engine.apply_analysis(job, run_dir, req.code, coder=coder, show_assumptions=req.show_assumptions)
        OPENABLE.update({result["results_dir"], result["results_json"], result["code_zip"]}
                        | ({result["results_xlsx"]} if result["results_xlsx"] else set()))
        return result

    return {"job_id": start_job("run", run).id}


class EarlierRequest(BaseModel):
    folder: str


@app.post("/prep/earlier", dependencies=guard)
def prep_earlier(req: EarlierRequest):
    """Cleaned data from earlier LASDA analyses of this data folder (Step 5 can use them)."""
    return {"earlier": engine.earlier_prepared(req.folder)}


# ---------- Step 7: interactive dashboard (build plan -> approve -> dashboard.py -> dashboard.html) ----------

class DashPlanRequest(BaseModel):
    llm: LLMBody
    writer: LLMBody | None = None
    run_dir: str
    instruction: str = ""
    seed: int = 42
    table: str = ""                  # several files: the one the dashboard shows


@app.post("/dashboard/plan", dependencies=guard)
def dashboard_plan(req: DashPlanRequest):
    """7.2 -> 7.3: the model drafts the build plan from the instruction (the interpretation model, like the other plans)."""
    try:
        cfg = _writer(req, llm.LLMConfig.from_dict(req.llm.model_dump()))
    except Exception as e:
        _fail(e)
    run_dir = _lasda_dir(req.run_dir)
    return {"job_id": start_job("plan", dashboard.make_plan, cfg, run_dir, req.instruction, req.seed, req.table).id}


class DashCodeRequest(BaseModel):
    run_dir: str
    plan: dict
    instruction: str = ""


@app.post("/dashboard/generate", dependencies=guard)
def dashboard_generate(req: DashCodeRequest):
    """7.4: dashboard.py from the approved plan (checked against the data first)."""
    run_dir = _lasda_dir(req.run_dir)
    plan, warnings = dashboard.check_plan(run_dir, req.plan)
    script = dashboard.write_code(run_dir, plan, req.instruction)
    OPENABLE.update({str(script)})
    return {"plan": plan, "warnings": warnings, "script": str(script), "code": script.read_text(encoding="utf-8")}


@app.post("/dashboard/build", dependencies=guard)
def dashboard_build(req: ApplyRequest):
    """7.5: run dashboard.py (as written or edited) -> dashboard.html."""
    run_dir = _lasda_dir(req.run_dir)

    def run(job):
        r = dashboard.build(job, run_dir, req.code)
        OPENABLE.update({r["html"], r["script"], r["zip"]})
        return r

    return {"job_id": start_job("run", run).id}


class TemplateRequest(BaseModel):
    content_base64: str
    filename: str


@app.post("/report/template", dependencies=guard)
def report_template(req: TemplateRequest):
    """Read the structure (headings and the example text under them) of a report template."""
    import base64
    import tempfile
    from lasda_core.report import template_outline
    ext = Path(req.filename).suffix.lower()
    if ext not in (".docx", ".dotx", ".md", ".txt"):
        _fail("Use a Word file (.docx or .dotx) or a text file (.md or .txt) as the template.")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / ("template" + ext)
            f.write_bytes(base64.b64decode(req.content_base64))
            out = template_outline(f)
            out["file"] = Path(req.filename).name
            return out
    except ValueError as e:
        _fail(e)
    except Exception as e:
        _fail(f"Could not read this template ({e}).")


class AskRequest(BaseModel):
    llm: LLMBody
    writer: LLMBody | None = None
    question: str
    history: list[dict] = []
    page_state: str = ""
    reply_language: str = ""


@app.post("/assistant/ask", dependencies=guard)
def assistant_ask(req: AskRequest):
    """The chat on the page: answers a question about LASDA from LASDA's own documentation and code
    (the interpretation model, so with a local model the question stays on this computer)."""
    try:
        cfg = _writer(req, llm.LLMConfig.from_dict(req.llm.model_dump()))
    except Exception as e:
        _fail(e)
    if not req.question.strip():
        _fail("Type a question first.")
    return {"job_id": start_job("chat", assistant.answer, cfg, req.question[:2000], req.history[-6:],
                                req.page_state[:3000], req.reply_language).id}


class ReportRequest(BaseModel):
    writer: LLMBody
    folder: str                      # the analysis folder from Step 5, or one where the user ran the code themselves
    run_code: bool = False           # True: run the analysis script from a clean start first
    instructions: str | None = None  # report instructions for the interpretation model (Step 6)
    template: dict | None = None     # the structure of the researcher's report template (headings + example text)
    reply_language: str = ""         # the language the report's text is written in (headings stay English)
    show_assumptions: bool | None = None   # hidden study switch; None: as Step 5 showed it


@app.post("/analysis/report", dependencies=guard)
def analysis_report(req: ReportRequest):
    """Step 6: read the results, let the interpretation model review and interpret them, and write the report."""
    try:
        writer = llm.LLMConfig.from_dict(req.writer.model_dump())
    except Exception as e:
        _fail(e)

    def run(job):
        result = engine.report_from_folder(job, writer, req.folder, run_code=req.run_code, instructions=req.instructions,
                                            template=req.template, reply_language=req.reply_language,
                                            show_assumptions=req.show_assumptions)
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


# ---------- Ask your data (#ask): questions about the data, answered by code that runs in a Python session ----------

class AskStart(BaseModel):
    folder: str
    files: list[str]
    language: str = "python"


@app.post("/ask/start", dependencies=guard)
def ask_start(req: AskStart):
    try:
        return ask.start(req.folder, req.files, req.language)
    except Exception as e:
        _fail(e)


class AskQuestion(BaseModel):
    session: str
    question: str
    llm: dict
    mode: str = "auto"
    samples: bool = True   # Step 3's switch: five example rows per file for the model
    reply_language: str = ""   # the language the model writes in (languages.py); empty: English
    history: list[dict] = []   # the words-only conversation so far ({role: user|assistant, text}), for general questions


@app.post("/ask/ask", dependencies=guard)
def ask_question(req: AskQuestion):
    if req.session not in ask.SESSIONS:
        _fail("This Ask session has ended (the helper restarted). Choose the data again.")
    return {"job_id": start_job("ask", ask.ask, req.session, req.question.strip(), req.llm, req.mode, req.samples,
                                req.reply_language, req.history[-6:]).id}


class AskChat(BaseModel):
    question: str
    llm: dict
    history: list[dict] = []
    reply_language: str = ""


@app.post("/ask/chat", dependencies=guard)
def ask_chat(req: AskChat):
    """The Ask window without data: the chosen model answers in words (nothing runs)."""
    if not req.question.strip():
        _fail("Type a question first.")
    return {"job_id": start_job("ask", ask.chat, req.question.strip()[:4000], req.llm, req.history[-6:], None,
                                req.reply_language).id}


class AskExplain(BaseModel):
    session: str
    step: str = ""
    question: str = "Explain this step: why this method, and what does the result mean?"
    llm: dict
    reply_language: str = ""          # the language the model writes in (languages.py); empty: English


@app.post("/ask/explain", dependencies=guard)
def ask_explain(req: AskExplain):
    """An explanation in words of one step (Explain button): no code runs."""
    if req.session not in ask.SESSIONS:
        _fail("This Ask session has ended (the helper restarted). Choose the data again.")
    return {"job_id": start_job("ask", ask.explain, req.session, req.question.strip(), req.llm, req.step or None,
                                req.reply_language).id}


class AskRun(BaseModel):
    session: str
    step: str
    code: str
    llm: dict | None = None   # only for the model's own code (Manual mode): one fix if it fails
    samples: bool = True


@app.post("/ask/run", dependencies=guard)
def ask_run(req: AskRun):
    return {"job_id": start_job("ask", ask.run_code, req.session, req.step, req.code, req.llm, req.samples).id}


class AskStep(BaseModel):
    session: str
    step: str


@app.post("/ask/delete", dependencies=guard)
def ask_delete(req: AskStep):
    return {"job_id": start_job("ask", ask.delete_step, req.session, req.step).id}


class AskExport(BaseModel):
    session: str
    format: str = "py"


@app.post("/ask/export", dependencies=guard)
def ask_export(req: AskExport):
    return {"job_id": start_job("ask", ask.export, req.session, req.format).id}


class AskUpload(BaseModel):
    session: str
    filename: str
    text: str
    mode: str = "auto"


@app.post("/ask/upload", dependencies=guard)
def ask_upload(req: AskUpload):
    if len(req.text) > 2_000_000:
        _fail("That file is too large to run as steps (over 2 MB of code).")
    return {"job_id": start_job("ask", ask.upload, req.session, req.filename, req.text, req.mode).id}


class AskSession(BaseModel):
    session: str


@app.post("/ask/view", dependencies=guard)
def ask_view(req: AskSession):
    try:
        return ask.get(req.session).view()
    except Exception as e:
        _fail(e)


# ---------- The config file (Download Config / Load Config) ----------

INFO_KEYS = {"alpha", "analysis_instructions", "analysis_name", "approved_at", "charts", "cleaning", "code_think",
             "corrections", "dash_instruction", "dash_plan", "data_ready", "edited_prompts", "files",
             "folder", "hypotheses", "include_samples", "insights", "instruction", "instructions", "language",
             "max_attempts", "mode", "model", "plan", "prep", "prep_corrections", "prep_instruction",
             "prep_instructions", "prep_language", "provider", "report_instructions", "report_template",
             "robustness", "seed", "stata_path", "template", "use_library", "writer_think", "writing_model"}


def _clean_info(d):
    return {k: v for k, v in (d or {}).items() if k in INFO_KEYS}   # drops anything else, such as an API key


class InfoRequest(BaseModel):
    config: dict


@app.post("/analysis-info/build", dependencies=guard)
def analysis_info_build(req: InfoRequest):
    import tempfile
    cfg = _clean_info(req.config)
    name = analysis_info.file_names(cfg.get("analysis_name"))["config"]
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
            cfg = analysis_info.parse(path)
            if cfg.get("plan"):   # in the shape the page works with (scenarios, costs and levers are plain text in the file)
                cfg["plan"] = engine.normalize_plan(cfg["plan"])
            return cfg
    except Exception as e:
        _fail(f"Could not read this file ({e}). Choose a .docx file made with Download Config.")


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

SERVER = {}


def _serve():
    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    SERVER["server"] = uvicorn.Server(config)
    SERVER["server"].run()


def _quit():
    """Close the helper (used after an update has been downloaded; the swap script reopens it)."""
    for j in list(JOBS.values()):
        j.stop()
    _quit_now("installing an update (the helper reopens by itself)")


def _port_in_use():
    import socket
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def _on_start():
    """What the helper does by itself at launch: start Ollama, install its Python once, look for updates."""
    threading.Thread(target=components.watch_ollama, daemon=True).start()   # starts Ollama, checks versions
    if not env_manager.analysis_python() or not env_manager.python_status()["ok"]:
        _start_setup("python_setup", env_manager.setup_python_env)
    updater.background_loop(_quit, _busy_or_in_use)


def _busy_or_in_use():
    """For the automatic update: a running job, or the page used in the last 10 minutes (an update restarts the helper,
    and a click during the restart would find no helper). "Update the helper now" does not wait for this."""
    if busy_jobs():
        return busy_jobs()
    if time.time() - STARTED < 600:
        return ["just opened: the update is offered in the window"]
    return ["page in use"] if time.time() - LAST_ACTION[0] < 600 else []


LASDA_WEB = "https://siva-insights.github.io/lasda/"


def _window():
    """The LASDA Helper app window: a native window showing /helper, in LASDA's own design."""
    url = f"http://localhost:{PORT}/helper"
    try:
        import webview
    except Exception:
        return _fallback_window(url)

    def on_closing():
        if busy_jobs():
            ok = window.create_confirmation_dialog(
                "Quit LASDA Helper?", "An analysis or download is still running. Quitting stops it. Quit anyway?")
            if not ok:
                return False
        _quit_now("the helper window was closed")

    try:
        window = webview.create_window("LASDA Helper", url, width=560, height=780, min_size=(480, 600),
                                       background_color="#f4f5f7")
        WINDOW["native"] = window
        window.events.closing += on_closing
        webview.start()
    except Exception:   # e.g. no system web view (Windows without WebView2): use the simple window instead
        return _fallback_window(url)
    _quit_now("the helper window ended")


def _fallback_window(url):
    """If the native window cannot open: a small Tk window with the essentials, and the helper page in the browser."""
    import tkinter as tk
    root = tk.Tk()
    root.title("LASDA Helper")
    root.geometry("380x190")
    root.configure(bg="#ffffff")
    tk.Label(root, text="LASDA Helper is running", font=("Helvetica", 15, "bold"), bg="#ffffff", fg="#101828").pack(pady=(22, 4))
    tk.Label(root, text="Keep this window open while you use LASDA.", bg="#ffffff", fg="#475467").pack()
    row = tk.Frame(root, bg="#ffffff")
    row.pack(pady=16)
    tk.Button(row, text="Open LASDA", command=lambda: webbrowser.open(LASDA_WEB), width=12).pack(side="left", padx=6)
    tk.Button(row, text="Helper settings", command=lambda: webbrowser.open(url), width=13).pack(side="left", padx=6)
    tk.Button(row, text="Quit", command=lambda: _quit_now("Quit was clicked"), width=6).pack(side="left", padx=6)
    root.protocol("WM_DELETE_WINDOW", lambda: _quit_now("the helper window was closed"))
    root.mainloop()


if __name__ == "__main__":
    if _port_in_use():   # already running: bring its window to the front (no browser tab)
        try:
            requests.post(f"http://127.0.0.1:{PORT}/helper/focus", json={}, timeout=5)
        except requests.RequestException:
            pass
        sys.exit(0)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_log("quit: asked to stop by the system (shutdown, logout or a kill)"), sys.exit(0)))
    _log(f"started: build {BUILD_COMMIT[:7] or 'from source'} ({BUILD_DATE or 'no date'}), port {PORT}")
    threading.Thread(target=_on_start, daemon=True).start()
    if "--no-gui" in sys.argv:
        _serve()
    else:
        threading.Thread(target=_serve, daemon=True).start()
        _window()   # the helper window only; LASDA opens from its "Open LASDA" button (an open LASDA tab reconnects by itself)
