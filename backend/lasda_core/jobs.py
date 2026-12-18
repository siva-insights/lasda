"""Background jobs: each long task (environment setup, model download, planning, a run) is a thread the page polls."""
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
        self.result = None
        self.error = None
        self.stop_flag = False
        self.started = time.time()
        self.proc = None

    def say(self, line):
        with _LOCK:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {line}")
            if len(self.log) > 2000:
                self.log = self.log[-2000:]

    def set_stage(self, stage, progress=None):
        self.stage = stage
        if progress is not None:
            self.progress = progress
        self.say(stage)

    def check_stop(self):
        if self.stop_flag:
            raise StopRequested()

    def stop(self):
        self.stop_flag = True
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass

    def to_dict(self, log_from=0):
        return {
            "id": self.id, "kind": self.kind, "status": self.status, "stage": self.stage,
            "progress": self.progress, "log": self.log[log_from:], "log_length": len(self.log),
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
            job.say("Stopped.")
        except Exception as e:  # report to the page instead of dying silently
            job.status = "error"
            job.error = str(e) or e.__class__.__name__
            job.say("Error: " + job.error)
            job.say(traceback.format_exc(limit=3))

    threading.Thread(target=runner, daemon=True).start()
    return job


def run_streamed(job, cmd, cwd=None, env=None, timeout=None, prefix=""):
    """Run a command, copying its output into the job log. Returns (returncode, full_output)."""
    job.check_stop()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", **_no_window())
    job.proc = proc
    lines, start = [], time.time()
    timer = None
    if timeout:
        timer = threading.Timer(timeout, lambda: proc.poll() is None and proc.kill())
        timer.start()
    try:
        for line in proc.stdout:
            line = line.rstrip()
            lines.append(line)
            if line:
                job.say(prefix + line[:500])
        proc.wait()
    finally:
        if timer:
            timer.cancel()
        job.proc = None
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
