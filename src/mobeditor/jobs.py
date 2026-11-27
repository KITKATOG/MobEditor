"""Background job runner for long tasks (analysis, rendering).

MCP tool calls should return quickly, so long work is submitted here and the
client checks back with ``get_job``.
"""

from __future__ import annotations

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .storage import new_id


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "Waiting to start"
    result: dict[str, Any] | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    _event: threading.Event = field(default_factory=threading.Event, repr=False)

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        if progress is not None:
            self.progress = max(0.0, min(1.0, progress))
        if message is not None:
            self.message = message

    def public(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress_pct": round(self.progress * 100),
            "message": self.message,
        }
        if self.result is not None:
            out["result"] = self.result
        if self.error:
            out["error"] = self.error
        return out


ProgressFn = Callable[[float, str], None]


class JobManager:
    def __init__(self, workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mobeditor-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[ProgressFn], dict[str, Any]]) -> Job:
        job = Job(id=new_id("job"), kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def runner() -> None:
            job.status = "running"
            job.update(0.0, "Started")
            try:
                job.result = fn(lambda p, m: job.update(p, m))
                job.status = "done"
                job.update(1.0, "Done")
            except Exception as exc:  # surface the failure to the client
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                job.message = "Failed"
                traceback.print_exc()
            finally:
                job.finished = time.time()
                job._event.set()

        self._pool.submit(runner)
        return job

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")
        return job

    def wait(self, job_id: str, timeout: float) -> Job:
        job = self.get(job_id)
        job._event.wait(timeout)
        return job

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
