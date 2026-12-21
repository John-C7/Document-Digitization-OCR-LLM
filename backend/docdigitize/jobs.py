"""Runs in progress (spec 009): what is running or waiting, and a way to stop one.

Only one run uses the CPU at a time (OCR saturates it), so the others wait for `slot`. Every run is
registered here from the moment it is accepted until its stream ends, which lets the studio list
the work in progress after a reload and cancel a run on the server, not just stop waiting for it.

Cancelling is cooperative: `Job.progress` raises `Cancelled` when the pipeline reports the *start*
of a stage, an engine read or a page, so the work stops at the next boundary and nothing is saved.
An engine already reading a line finishes that call first (models can't be interrupted safely).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

slot = threading.Semaphore(1)
_jobs: dict[str, Job] = {}
_lock = threading.Lock()


class Cancelled(Exception):
    """The run was cancelled; the stream ends with a `cancelled` event and nothing is saved."""


@dataclass
class Job:
    run_id: str
    name: str
    pages: int
    state: str = "waiting"           # waiting | running
    stage: str = "queued"
    page: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)

    def is_cancelled(self) -> bool:
        return self.cancel.is_set()

    def check(self) -> None:
        if self.is_cancelled():
            raise Cancelled(self.run_id)

    def progress(self, stage: str, status: str, details: dict) -> None:
        """The pipeline's progress callback: remembers where the run is, and stops it if asked."""
        if status == "start":
            self.check()
            with _lock:
                self.stage = stage
                self.page = details.get("page", self.page)

    def acquire(self) -> None:
        """Wait for the CPU, waking up to notice a cancel while waiting."""
        while not slot.acquire(timeout=0.1):
            self.check()
        if self.is_cancelled():
            slot.release()
            self.check()
        with _lock:
            self.state = "running"

    def view(self) -> dict:
        with _lock:
            return {"run_id": self.run_id, "name": self.name, "state": self.state, "stage": self.stage,
                    "page": self.page, "pages": self.pages}


def register(run_id: str, name: str, pages: int) -> Job:
    job = Job(run_id, name, pages)
    with _lock:
        _jobs[run_id] = job
    return job


def finish(run_id: str) -> None:
    with _lock:
        _jobs.pop(run_id, None)


def cancel(run_id: str) -> bool:
    with _lock:
        job = _jobs.get(run_id)
    if job is None:
        return False
    job.cancel.set()
    return True


def active() -> list[dict]:
    with _lock:
        views = [
            {"run_id": j.run_id, "name": j.name, "state": j.state, "stage": j.stage,
             "page": j.page, "pages": j.pages}
            for j in _jobs.values()
        ]
    return sorted(views, key=lambda v: v["state"] != "running")
