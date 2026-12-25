"""In-memory job queue: one simulation at a time, results kept for an hour."""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid

from . import service
from .population import PopulationError
from .scorer import Cache, Cancelled, Scorer, ScorerError

log = logging.getLogger("behavior_sim")
KEEP_SECONDS = 3600


class Busy(Exception):
    pass


class Jobs:
    def __init__(self, scorer: Scorer, cache: Cache | None, waiting: int = 8):
        self.scorer, self.cache = scorer, cache
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue = queue.Queue(maxsize=waiting)
        threading.Thread(target=self._work, daemon=True, name="simulations").start()

    def submit(self, req: service.SimulationRequest) -> str:
        job_id = uuid.uuid4().hex
        with self.lock:
            now = time.time()
            for k in [k for k, j in self.jobs.items() if j["ended"] and now - j["ended"] > KEEP_SECONDS]:
                del self.jobs[k]
            self.jobs[job_id] = {"status": "queued", "stage": "", "progress": 0.0, "result": None,
                                 "error": None, "cancel": False, "ended": None}
        try:
            self.queue.put_nowait((job_id, req))
        except queue.Full:
            with self.lock:
                del self.jobs[job_id]
            raise Busy from None
        return job_id

    def view(self, job_id: str) -> dict | None:
        with self.lock:
            j = self.jobs.get(job_id)
            return j and {"job_id": job_id, **{k: j[k] for k in ("status", "stage", "progress", "result", "error")}}

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            j = self.jobs.get(job_id)
            if not j:
                return False
            j["cancel"] = True
            if j["status"] == "queued":
                j.update(status="cancelled", ended=time.time())
            return True

    def _set(self, job_id: str, **kw) -> None:
        with self.lock:
            self.jobs[job_id].update(kw)

    def _work(self) -> None:
        while True:
            job_id, req = self.queue.get()
            with self.lock:
                job = self.jobs.get(job_id)
                if not job or job["cancel"]:
                    continue
                job["status"] = "running"

            def report(stage: str, fraction: float, job_id=job_id) -> None:
                with self.lock:
                    if self.jobs[job_id]["cancel"]:
                        raise Cancelled
                    self.jobs[job_id].update(stage=stage, progress=round(fraction, 4))

            try:
                result = service.run(req, self.scorer, self.cache, report)
                self._set(job_id, status="done", progress=1.0, result=result, ended=time.time())
            except Cancelled:
                self._set(job_id, status="cancelled", ended=time.time())
            except (PopulationError, ScorerError) as e:
                self._set(job_id, status="failed", error=str(e), ended=time.time())
            except Exception as e:  # noqa: BLE001 - one bad run must not stop the queue
                log.error("simulation %s failed: %s", job_id, type(e).__name__)
                self._set(job_id, status="failed", error="internal error", ended=time.time())
            del req
