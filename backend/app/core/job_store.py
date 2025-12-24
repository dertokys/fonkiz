from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
import threading
import time
import uuid


@dataclass
class Job:
    job_id: str
    kind: str
    created_at: float
    status: str
    stage: str
    progress: float
    result: dict[str, Any] | None
    error: str | None


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def new(self, kind: str) -> Job:
        j = Job(
            job_id=uuid.uuid4().hex,
            kind=str(kind),
            created_at=time.time(),
            status="queued",
            stage="queued",
            progress=0.0,
            result=None,
            error=None,
        )
        with self._lock:
            self._jobs[j.job_id] = j
        return j

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return
            if status is not None:
                j.status = str(status)
            if stage is not None:
                j.stage = str(stage)
            if progress is not None:
                j.progress = float(max(0.0, min(1.0, float(progress))))
            if result is not None:
                j.result = result
            if error is not None:
                j.error = str(error)

    def as_dict(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            return asdict(j)


job_store = JobStore()