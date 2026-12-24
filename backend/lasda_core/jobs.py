"""Background jobs: each long task (environment setup, model download, planning, a run) is a thread the page polls.

A job can carry named steps (shown as a checklist with a progress bar) and can run several child processes at once;
stop() kills them all and makes the next check_stop() raise.
"""
import subprocess
import threading
import time
import traceback
import uuid

JOBS = {}
_LOCK = threading.Lock()


class StopRequested(Exception):
    pass


class Job:
    def __init__(self, kind):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.status = "running"      # running | done | error | stopped
        self.stage = ""
        self.progress = None         # 0..1 when known
        self.log = []
        self.steps = []              # [{"id", "label", "status": pending|running|done|failed|skipped, "detail"}]
        self.result = None
        self.error = None
        self.stop_flag = False
        self.started = time.time()
        self.procs = set()

    # ---- log and stage ----
    def say(self, line):
        with _LOCK:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {line}")
            if len(self.log) > 3000:
                self.log = self.log[-3000:]

    def set_stage(self, stage, progress=None):
        self.stage = stage
        if progress is not None:
            self.progress = progress
        self.say(stage)

    # ---- steps ----
    def define_steps(self, steps):
        self.steps = [{"id": s_id, "label": label, "status": "pending", "detail": ""} for s_id, label in steps]

    def step(self, step_id, status=None, detail=None):
        with _LOCK:
            for s in self.steps:
                if s["id"] == step_id:
                    if status:
                        s["status"] = status
                    if detail is not None:
                        s["detail"] = detail
            if self.steps:
                done = sum(s["status"] in ("done", "failed", "skipped") for s in self.steps)
                running = sum(s["status"] == "running" for s in self.steps)
                self.progress = min(0.99, (done + 0.4 * running) / len(self.steps))
        if status == "running":
            label = next((s["label"] for s in self.steps if s["id"] == step_id), step_id)
            self.stage = label + (f": {detail}" if detail else "")

    # ---- stopping ----
    def check_stop(self):
        if self.stop_flag:
            raise StopRequested()

    def stop(self):
        self.stop_flag = True
        for p in list(self.procs):
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass

    def to_dict(self, log_from=0):
        return {
            "id": self.id, "kind": self.kind, "status": self.status, "stage": self.stage,
            "progress": self.progress, "log": self.log[log_from:], "log_length": len(self.log), "steps": self.steps,
            "result": self.result if self.status == "done" else None, "error": self.error,
            "elapsed": round(time.time() - self.started, 1),
        }


def start_job(kind, fn, *args, **kwargs):
    job = Job(kind)
    JOBS[job.id] = job

    def runner():
        try:
            job.result = fn(job, *args, **kwargs)
            job.status = "done"
            job.progress = 1.0
        except StopRequested:
            job.status = "stopped"
            for s in job.steps:
                if s["status"] in ("pending", "running"):
                    s["status"] = "skipped"
            job.say("Stopped.")
        except Exception as e:  # report to the page instead of dying silently
            job.status = "error"
            job.error = str(e) or e.__class__.__name__
            for s in job.steps:
                if s["status"] == "running":
                    s["status"] = "failed"
            job.say("Error: " + job.error)
            job.say(traceback.format_exc(limit=3))

    threading.Thread(target=runner, daemon=True).start()
    return job


def busy_jobs():
    """Jobs still running (an update or quitting should wait for them)."""
    return [j for j in JOBS.values() if j.status == "running" and j.kind in ("plan", "run", "python_setup", "model_pull", "r_packages")]


def run_streamed(job, cmd, cwd=None, env=None, timeout=None, prefix="", on_line=None):
    """Run a command, copying its output into the job log (on_line(line) sees each line). Returns (returncode, full_output)."""
    job.check_stop()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", **_no_window())
    job.procs.add(proc)
    lines, start = [], time.time()
    timer = None
    if timeout:
        timer = threading.Timer(timeout, lambda: proc.poll() is None and proc.kill())
        timer.start()
    try:
        for line in proc.stdout:
            line = line.rstrip()
            lines.append(line)
            if on_line and line.startswith("LASDA_PROGRESS"):   # for the page's progress line, not for the log
                on_line(line)
                continue
            if line:
                job.say(prefix + line[:500])
        proc.wait()
    finally:
        if timer:
            timer.cancel()
        job.procs.discard(proc)
    job.check_stop()
    out = "\n".join(lines)
    if timeout and time.time() - start >= timeout and proc.returncode != 0:
        out += f"\n[LASDA] Stopped after the {timeout}s time limit."
    return proc.returncode, out


def _no_window():
    """Keep Windows from flashing a console for each child process."""
    import sys
    if sys.platform == "win32":
        return {"creationflags": 0x08000000}  # CREATE_NO_WINDOW
    return {}
