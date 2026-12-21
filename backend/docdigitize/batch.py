"""Reliable batch processing (Section 13): atomic state persistence, deduplication,
per-item failure isolation, cooperative cancellation, retry/resume, and export."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .errors import InputError, NotFound
from .jobs import Cancelled
from .security import neutralize_csv_cell, sanitize_filename

BATCH_STATES = ("queued", "running", "completed", "partial_failure", "failed", "cancelled")
ITEM_STATES = ("pending", "running", "completed", "failed", "skipped", "cancelled")
_TERMINAL_BATCH_STATES = frozenset({"completed", "partial_failure", "failed", "cancelled"})

_BATCH_ID = re.compile(r"\A[0-9a-f]{12}\Z")
_ITEM_ID = re.compile(r"\A[0-9A-Za-z_-]+\Z")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".batch-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass
class BatchItem:
    item_id: str
    filename: str
    sha256: str
    size_bytes: int
    state: str = "pending"
    run_id: str | None = None
    error: str | None = None
    skipped_reason: str | None = None
    duplicate_of: str | None = None
    attempts: int = 0
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchItem:
        return cls(
            item_id=str(data["item_id"]),
            filename=str(data["filename"]),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
            state=str(data.get("state", "pending")),
            run_id=data.get("run_id"),
            error=data.get("error"),
            skipped_reason=data.get("skipped_reason"),
            duplicate_of=data.get("duplicate_of"),
            attempts=int(data.get("attempts", 0)),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )


def _compute_progress(items: list[BatchItem]) -> dict[str, Any]:
    counts = {state: 0 for state in ITEM_STATES}
    for item in items:
        if item.state in counts:
            counts[item.state] += 1
    total = len(items)
    terminal = counts["completed"] + counts["failed"] + counts["skipped"] + counts["cancelled"]
    percent = 100.0 if total == 0 else round((terminal / total) * 100.0, 2)
    return {
        "total": total,
        "completed": counts["completed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "cancelled": counts["cancelled"],
        "pending": counts["pending"],
        "running": counts["running"],
        "percent": percent,
    }


def _derive_batch_state(items: list[BatchItem], *, cancelled: bool = False) -> str:
    states = [item.state for item in items]
    if not items:
        return "cancelled" if cancelled else "completed"
    has_running = "running" in states
    has_pending = "pending" in states
    has_cancelled = "cancelled" in states
    if all(s in {"completed", "skipped"} for s in states):
        return "completed"
    if (cancelled and (has_cancelled or has_pending or has_running)) or (
        has_cancelled and not has_running and not has_pending
    ):
        return "cancelled"
    if has_running:
        return "running"
    if has_pending:
        return "queued"
    has_failed = "failed" in states
    has_completed = "completed" in states
    if has_failed and has_completed:
        return "partial_failure"
    non_skipped = [s for s in states if s != "skipped"]
    if non_skipped and all(s == "failed" for s in non_skipped):
        return "failed"
    return "partial_failure"


@dataclass
class BatchJob:
    batch_id: str
    state: str = "queued"
    created_at: str = ""
    updated_at: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    items: list[BatchItem] = field(default_factory=list)
    progress: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "options": dict(self.options),
            "items": [item.to_dict() for item in self.items],
            "progress": dict(self.progress),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchJob:
        items = [BatchItem.from_dict(raw) for raw in data.get("items", [])]
        progress = data.get("progress")
        if not isinstance(progress, dict) or not progress:
            progress = _compute_progress(items)
        return cls(
            batch_id=str(data["batch_id"]),
            state=str(data.get("state", "queued")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            options=dict(data.get("options") or {}),
            items=items,
            progress=dict(progress),
        )


ProcessorFn = Callable[[str, bytes, dict[str, Any], Callable[[], None]], str]
RunLoaderFn = Callable[[str], dict[str, Any]]


class BatchStore:
    """Disk-backed batch job store with atomic state persistence and safe cancellation."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self._lock = threading.RLock()
        self._active_cancels: dict[str, threading.Event] = {}

    def _batch_dir(self, batch_id: str) -> Path:
        if not isinstance(batch_id, str) or not _BATCH_ID.match(batch_id):
            raise NotFound("No such batch.")
        return self.root_dir / batch_id

    def _inputs_dir(self, batch_id: str) -> Path:
        return self._batch_dir(batch_id) / "inputs"

    def _input_path(self, batch_id: str, item_id: str) -> Path:
        if not isinstance(item_id, str) or not _ITEM_ID.match(item_id):
            raise InputError("Invalid batch item id.")
        return self._inputs_dir(batch_id) / f"{item_id}.bin"

    def _manifest_path(self, batch_id: str) -> Path:
        return self._batch_dir(batch_id) / "batch.json"

    def _save_locked(self, job: BatchJob) -> None:
        job.updated_at = _now()
        job.progress = _compute_progress(job.items)
        _atomic_write_json(self._manifest_path(job.batch_id), job.to_dict())

    def _load_locked(self, batch_id: str) -> BatchJob:
        path = self._manifest_path(batch_id)
        if not path.exists():
            raise NotFound("No such batch.")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as ex:
            raise InputError(f"Batch manifest is unreadable: {type(ex).__name__}") from ex
        return BatchJob.from_dict(raw)

    def cleanup_inputs(self, batch_id: str) -> None:
        inputs_dir = self._inputs_dir(batch_id)
        with self._lock:
            if inputs_dir.exists():
                shutil.rmtree(inputs_dir)

    def _remove_item_input_locked(self, batch_id: str, item_id: str) -> None:
        try:
            input_path = self._input_path(batch_id, item_id)
            input_path.unlink(missing_ok=True)
        except (InputError, OSError):
            return
        inputs_dir = self._inputs_dir(batch_id)
        try:
            if inputs_dir.exists() and not any(inputs_dir.iterdir()):
                inputs_dir.rmdir()
        except OSError:
            pass

    def is_running(self, batch_id: str) -> bool:
        self._batch_dir(batch_id)
        with self._lock:
            return batch_id in self._active_cancels

    def has_eligible_items(self, batch_id: str, *, retry_failed_only: bool = False) -> bool:
        eligible_states = {"failed"} if retry_failed_only else {"pending"}
        with self._lock:
            job = self._load_locked(batch_id)
            return any(item.state in eligible_states for item in job.items)

    def reserve_run(self, batch_id: str, *, retry_failed_only: bool = False) -> threading.Event:
        """Atomically reserve an execution slot for `batch_id`, raising InputError if running."""
        del retry_failed_only
        with self._lock:
            self._load_locked(batch_id)
            if batch_id in self._active_cancels:
                raise InputError("Batch is already running.")
            ev = threading.Event()
            self._active_cancels[batch_id] = ev
            return ev

    def release_run(self, batch_id: str, event: threading.Event | None = None) -> None:
        """Release a reserved run slot if it still belongs to `event` (or unconditionally if None)."""
        with self._lock:
            if event is None or self._active_cancels.get(batch_id) is event:
                self._active_cancels.pop(batch_id, None)

    def create_batch(
        self,
        files: list[tuple[str, bytes]],
        options: dict[str, Any] | None = None,
        *,
        dedupe: bool = True,
    ) -> BatchJob:
        if not files:
            raise InputError("Batch must contain at least one file.")

        batch_id = uuid.uuid4().hex[:12]
        batch_dir = self._batch_dir(batch_id)
        inputs_dir = batch_dir / "inputs"
        seen_hashes: dict[str, str] = {}
        items: list[BatchItem] = []

        with self._lock:
            inputs_dir.mkdir(parents=True, exist_ok=True)
            try:
                for filename, payload in files:
                    data = payload if isinstance(payload, bytes) else bytes(payload)
                    safe_name = sanitize_filename(filename)
                    digest = hashlib.sha256(data).hexdigest()
                    item_id = uuid.uuid4().hex[:12]

                    if dedupe and digest in seen_hashes:
                        items.append(
                            BatchItem(
                                item_id=item_id,
                                filename=safe_name,
                                sha256=digest,
                                size_bytes=len(data),
                                state="skipped",
                                skipped_reason="duplicate_content",
                                duplicate_of=seen_hashes[digest],
                            )
                        )
                    else:
                        seen_hashes.setdefault(digest, item_id)
                        input_path = inputs_dir / f"{item_id}.bin"
                        input_path.write_bytes(data)
                        items.append(
                            BatchItem(
                                item_id=item_id,
                                filename=safe_name,
                                sha256=digest,
                                size_bytes=len(data),
                                state="pending",
                            )
                        )

                now = _now()
                job = BatchJob(
                    batch_id=batch_id,
                    state=_derive_batch_state(items),
                    created_at=now,
                    updated_at=now,
                    options=dict(options or {}),
                    items=items,
                    progress=_compute_progress(items),
                )
                _atomic_write_json(batch_dir / "batch.json", job.to_dict())
            except BaseException:
                shutil.rmtree(batch_dir, ignore_errors=True)
                raise

        return job

    def get_batch(self, batch_id: str) -> BatchJob:
        with self._lock:
            return self._load_locked(batch_id)

    def list_batches(self, limit: int = 30) -> list[dict[str, Any]]:
        if limit <= 0 or not self.root_dir.exists():
            return []
        entries: list[tuple[tuple[str, int], dict[str, Any]]] = []
        with self._lock:
            for d in self.root_dir.iterdir():
                if not d.is_dir() or not _BATCH_ID.match(d.name):
                    continue
                manifest = d / "batch.json"
                if not manifest.exists():
                    continue
                try:
                    stat = manifest.stat()
                    raw = json.loads(manifest.read_text(encoding="utf-8"))
                    job = BatchJob.from_dict(raw)
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                summary = {
                    "batch_id": job.batch_id,
                    "state": job.state,
                    "created_at": job.created_at,
                    "updated_at": job.updated_at,
                    "progress": job.progress,
                }
                entries.append(((job.created_at, stat.st_mtime_ns), summary))
        entries.sort(key=lambda pair: pair[0], reverse=True)
        return [summary for _, summary in entries[:limit]]

    def cancel_batch(self, batch_id: str) -> BatchJob:
        with self._lock:
            job = self._load_locked(batch_id)
            ev = self._active_cancels.get(batch_id)
            if ev is not None:
                ev.set()
            now = _now()
            changed = False
            for item in job.items:
                if item.state == "pending":
                    item.state = "cancelled"
                    item.finished_at = now
                    changed = True
            if ev is None and not changed and job.state in _TERMINAL_BATCH_STATES:
                return job
            new_state = _derive_batch_state(job.items, cancelled=ev is not None)
            if not changed and new_state == job.state:
                return job
            job.state = new_state
            self._save_locked(job)
            return job

    def _cancel_remaining_locked(self, batch_id: str, remaining_ids: set[str]) -> BatchJob:
        job = self._load_locked(batch_id)
        now = _now()
        for item in job.items:
            if item.item_id in remaining_ids and item.state not in {"completed", "skipped"}:
                item.state = "cancelled"
                item.finished_at = now
        job.state = _derive_batch_state(job.items, cancelled=True)
        self._save_locked(job)
        return job

    def run_batch(
        self,
        batch_id: str,
        processor_fn: ProcessorFn,
        *,
        cancel_event: threading.Event | None = None,
        reserved_event: threading.Event | None = None,
        retry_failed_only: bool = False,
    ) -> BatchJob:
        eligible_states = {"failed"} if retry_failed_only else {"pending"}
        if reserved_event is not None and cancel_event is not None and reserved_event is not cancel_event:
            raise InputError("Pass either cancel_event or reserved_event, not both.")
        ev = (
            reserved_event
            if reserved_event is not None
            else (cancel_event if cancel_event is not None else threading.Event())
        )
        owns_slot = False

        def _check() -> None:
            if ev.is_set():
                raise Cancelled(batch_id)

        try:
            with self._lock:
                if reserved_event is not None:
                    if self._active_cancels.get(batch_id) is not reserved_event:
                        raise InputError("Batch run reservation is invalid or already released.")
                    owns_slot = True
                job = self._load_locked(batch_id)
                if reserved_event is None and batch_id in self._active_cancels:
                    raise InputError("Batch is already running.")
                eligible_ids = [item.item_id for item in job.items if item.state in eligible_states]
                if not eligible_ids:
                    return job
                self._active_cancels[batch_id] = ev
                owns_slot = True
                if not ev.is_set():
                    job.state = "running"
                    self._save_locked(job)

            for idx, item_id in enumerate(eligible_ids):
                remaining_ids = set(eligible_ids[idx:])
                with self._lock:
                    if ev.is_set():
                        return self._cancel_remaining_locked(batch_id, remaining_ids)
                    job = self._load_locked(batch_id)
                    item = next((i for i in job.items if i.item_id == item_id), None)
                    if item is None or item.state not in eligible_states:
                        continue
                    item.state = "running"
                    item.attempts += 1
                    item.started_at = _now()
                    item.finished_at = None
                    item.error = None
                    job.state = "running"
                    self._save_locked(job)
                    filename = item.filename
                    options = dict(job.options)
                    input_path = self._input_path(batch_id, item.item_id)

                try:
                    _check()
                    data = input_path.read_bytes()
                    run_id = processor_fn(filename, data, options, _check)
                except Cancelled:
                    with self._lock:
                        return self._cancel_remaining_locked(batch_id, remaining_ids)
                except Exception as ex:
                    with self._lock:
                        job = self._load_locked(batch_id)
                        item = next((i for i in job.items if i.item_id == item_id), None)
                        if item is not None:
                            item.state = "failed"
                            item.error = f"{type(ex).__name__}: {str(ex)[:300]}"
                            item.finished_at = _now()
                        self._save_locked(job)
                else:
                    with self._lock:
                        job = self._load_locked(batch_id)
                        item = next((i for i in job.items if i.item_id == item_id), None)
                        if item is not None:
                            item.state = "completed"
                            item.run_id = run_id
                            item.error = None
                            item.finished_at = _now()
                        self._save_locked(job)
                        self._remove_item_input_locked(batch_id, item_id)

            with self._lock:
                job = self._load_locked(batch_id)
                job.state = _derive_batch_state(job.items, cancelled=ev.is_set())
                self._save_locked(job)
                if job.state == "completed":
                    self.cleanup_inputs(batch_id)
                return job
        finally:
            if owns_slot:
                with self._lock:
                    if self._active_cancels.get(batch_id) is ev:
                        self._active_cancels.pop(batch_id, None)

    def retry_failed(
        self,
        batch_id: str,
        processor_fn: ProcessorFn,
        *,
        cancel_event: threading.Event | None = None,
        reserved_event: threading.Event | None = None,
    ) -> BatchJob:
        return self.run_batch(
            batch_id,
            processor_fn,
            cancel_event=cancel_event,
            reserved_event=reserved_event,
            retry_failed_only=True,
        )

    def resume_batch(
        self,
        batch_id: str,
        processor_fn: ProcessorFn,
        *,
        cancel_event: threading.Event | None = None,
        reserved_event: threading.Event | None = None,
    ) -> BatchJob:
        with self._lock:
            if reserved_event is not None:
                if self._active_cancels.get(batch_id) is not reserved_event:
                    raise InputError("Batch run reservation is invalid or already released.")
            elif batch_id in self._active_cancels:
                raise InputError("Batch is already running.")
            try:
                job = self._load_locked(batch_id)
                changed = False
                for item in job.items:
                    if item.state == "running":
                        item.state = "pending"
                        item.started_at = None
                        item.finished_at = None
                        changed = True
                if changed:
                    job.state = _derive_batch_state(job.items)
                    self._save_locked(job)
            except BaseException:
                if reserved_event is not None and self._active_cancels.get(batch_id) is reserved_event:
                    self._active_cancels.pop(batch_id, None)
                raise
        return self.run_batch(
            batch_id,
            processor_fn,
            cancel_event=cancel_event,
            reserved_event=reserved_event,
            retry_failed_only=False,
        )

    def export_batch(
        self,
        batch_id: str,
        fmt: str = "json",
        *,
        run_loader: RunLoaderFn | None = None,
    ) -> tuple[bytes, str, str]:
        fmt_norm = (fmt or "").lower().strip()
        if fmt_norm not in ("json", "csv", "txt"):
            raise InputError(f"Unsupported export format {fmt!r}. Use json, csv, or txt.")

        job = self.get_batch(batch_id)
        rows: list[dict[str, Any]] = []
        for item in job.items:
            text: str | None = None
            missing_run = False
            if item.state == "completed" and item.run_id and run_loader is not None:
                try:
                    run_data = run_loader(item.run_id)
                except NotFound:
                    missing_run = True
                else:
                    if isinstance(run_data, dict):
                        raw_text = run_data.get("text")
                        text = "" if raw_text is None else str(raw_text)
            row = item.to_dict()
            row["text"] = text
            if missing_run:
                row["missing_run"] = True
            rows.append(row)

        if fmt_norm == "json":
            payload = {
                "batch_id": job.batch_id,
                "state": job.state,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "progress": job.progress,
                "items": rows,
            }
            content = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            return content, "application/json; charset=utf-8", f"batch_{job.batch_id}.json"

        if fmt_norm == "csv":
            buf = io.StringIO(newline="")
            writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
            headers = [
                "item_id",
                "filename",
                "state",
                "run_id",
                "sha256",
                "size_bytes",
                "attempts",
                "error",
                "skipped_reason",
                "duplicate_of",
                "text",
            ]
            writer.writerow(headers)
            for row in rows:
                writer.writerow(
                    [
                        row["item_id"],
                        neutralize_csv_cell(row["filename"]),
                        row["state"],
                        neutralize_csv_cell(row["run_id"]),
                        row["sha256"],
                        row["size_bytes"],
                        row["attempts"],
                        neutralize_csv_cell(row["error"]),
                        neutralize_csv_cell(row["skipped_reason"]),
                        neutralize_csv_cell(row["duplicate_of"]),
                        neutralize_csv_cell(row["text"]),
                    ]
                )
            return buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8", f"batch_{job.batch_id}.csv"

        lines = [
            f"Batch: {job.batch_id}",
            f"State: {job.state}",
            f"Progress: {job.progress.get('completed', 0)}/{job.progress.get('total', 0)} completed, "
            f"{job.progress.get('failed', 0)} failed, {job.progress.get('skipped', 0)} skipped, "
            f"{job.progress.get('cancelled', 0)} cancelled ({job.progress.get('percent', 0.0)}%)",
            "",
        ]
        for row in rows:
            lines.append(f"=== {row['filename']} [{row['state']}] ===")
            if row["state"] == "completed":
                if row["run_id"]:
                    lines.append(f"Run ID: {row['run_id']}")
                if row["text"] is not None:
                    lines.append(row["text"])
            elif row["state"] == "failed":
                lines.append(f"Error: {row['error'] or 'Unknown error'}")
            elif row["state"] == "skipped":
                reason = row["skipped_reason"] or "skipped"
                detail = f" (duplicate of {row['duplicate_of']})" if row["duplicate_of"] else ""
                lines.append(f"Skipped: {reason}{detail}")
            lines.append("")
        return "\n".join(lines).encode("utf-8"), "text/plain; charset=utf-8", f"batch_{job.batch_id}.txt"
