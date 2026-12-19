from __future__ import annotations

import threading
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from .config import MAX_PENDING_JOBS
from .storage import make_id

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-studio")
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future] = {}

    def submit(self, kind: str, work: Callable[[Callable[[int, str], None], threading.Event], dict]) -> str:
        with self._lock:
            active = sum(j["status"] in ("queued", "running") for j in self._jobs.values())
            if active >= MAX_PENDING_JOBS:
                raise RuntimeError("The job queue is full; try again after a job finishes")
            job_id = make_id()
            stop = threading.Event()
            job = {
                "id": job_id, "kind": kind, "status": "queued", "progress": 0,
                "message": "Queued", "created_at": datetime.now(timezone.utc).isoformat(),
                "artifact_id": None, "error": None,
            }
            self._jobs[job_id] = job
            self._events[job_id] = stop

        def update(progress: int, message: str) -> None:
            with self._lock:
                current = self._jobs[job_id]
                if current["status"] not in ("cancelled", "failed"):
                    current.update(status="running", progress=max(0, min(progress, 99)), message=message)

        def run() -> None:
            with self._lock:
                self._jobs[job_id].update(status="running", message="Starting")
            try:
                result = work(update, stop)
                with self._lock:
                    if stop.is_set():
                        self._jobs[job_id].update(status="cancelled", message="Cancelled")
                    else:
                        self._jobs[job_id].update(
                            status="completed", progress=100, message="Complete",
                            artifact_id=result.get("artifact_id"), result=result,
                            completed_at=datetime.now(timezone.utc).isoformat(),
                        )
            except Exception as exc:
                logger.exception("Voice Studio job %s failed", job_id)
                with self._lock:
                    self._jobs[job_id].update(
                        status="failed", message="Failed", error="Generation failed; see the private server log.",
                        completed_at=datetime.now(timezone.utc).isoformat(),
                    )

        self._futures[job_id] = self._pool.submit(run)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._jobs.get(job_id)
            return dict(item) if item else None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] not in ("queued", "running"):
                return False
            self._events[job_id].set()
            future = self._futures.get(job_id)
            if future:
                future.cancel()
            job.update(status="cancelled", message="Cancellation requested")
            return True


jobs = JobManager()
