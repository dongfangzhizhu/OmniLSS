# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded asynchronous fit job queue for HTTP/REST deployments."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from typing import Any
import uuid

MAX_PENDING_JOBS = 64
MAX_STORED_JOBS = 256
JOB_TTL_SECONDS = 3600.0


class FitJobManager:
    """Thread-pool backed bounded job manager for long-running model fits."""

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        max_pending: int = MAX_PENDING_JOBS,
        max_stored: int = MAX_STORED_JOBS,
        ttl_seconds: float = JOB_TTL_SECONDS,
    ) -> None:
        workers = (
            max(1, int(max_workers))
            if max_workers is not None
            else max(1, int(os.getenv("OMNILSS_FIT_WORKERS", "2")))
        )
        self._max_pending = max(1, int(max_pending))
        self._max_stored = max(1, int(max_stored))
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="omnilss-fit"
        )
        self._jobs: dict[str, dict[str, Any]] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job["status"] in {"succeeded", "failed"}
            and (now - float(job["updated_at"])) > self._ttl_seconds
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)

        if len(self._jobs) >= self._max_stored:
            finished = sorted(
                (
                    (float(job["updated_at"]), job_id)
                    for job_id, job in self._jobs.items()
                    if job["status"] in {"succeeded", "failed"}
                ),
                key=lambda item: item[0],
            )
            overflow = len(self._jobs) - self._max_stored + 1
            for _, job_id in finished[:overflow]:
                self._jobs.pop(job_id, None)

    def submit(
        self,
        fn: Callable[..., dict[str, Any]],
        *args: Any,
        safe_error_fn: Callable[[Exception], Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Enqueue a synchronous fit callable and return its initial job envelope."""
        now = time.time()
        with self._lock:
            pending = sum(
                1
                for job in self._jobs.values()
                if job["status"] in {"queued", "running"}
            )
            if pending >= self._max_pending:
                raise RuntimeError("fit job queue is full")
            self._prune_locked(now)

            job_id = str(uuid.uuid4())
            record: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = record
            initial_snapshot = dict(record)

        def _runner() -> None:
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is not None:
                    rec["status"] = "running"
                    rec["updated_at"] = time.time()
            try:
                out = fn(*args, **kwargs)
            except Exception as exc:
                err_payload = (
                    safe_error_fn(exc)
                    if safe_error_fn is not None
                    else f"{type(exc).__name__} error"
                )
                with self._lock:
                    rec = self._jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "failed"
                        rec["updated_at"] = time.time()
                        rec["error"] = err_payload
                return

            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is not None:
                    rec["status"] = "succeeded"
                    rec["updated_at"] = time.time()
                    rec["result"] = out

        self._executor.submit(_runner)
        return initial_snapshot

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._prune_locked(time.time())
            rec = self._jobs.get(job_id)
            return dict(rec) if rec is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_locked(time.time())
            return [dict(rec) for rec in self._jobs.values()]

    def shutdown(self, *, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


__all__ = [
    "FitJobManager",
    "JOB_TTL_SECONDS",
    "MAX_PENDING_JOBS",
    "MAX_STORED_JOBS",
]
