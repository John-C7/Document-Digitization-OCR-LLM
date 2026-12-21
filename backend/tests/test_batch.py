"""Unit tests for reliable batch processing (Section 13) and Job thread-safety."""
from __future__ import annotations

import csv
import io
import json
import threading
import time

import pytest

from docdigitize import jobs
from docdigitize.batch import (
    BatchItem,
    BatchJob,
    BatchStore,
    _compute_progress,
    _derive_batch_state,
)
from docdigitize.errors import InputError, NotFound
from docdigitize.security import sanitize_filename


def test_create_batch_empty_rejected(tmp_path):
    store = BatchStore(tmp_path)
    with pytest.raises(InputError):
        store.create_batch([])


def test_atomic_persistence_and_reload(tmp_path):
    store = BatchStore(tmp_path)
    created = store.create_batch(
        [("alpha.png", b"alpha-bytes"), ("beta.pdf", b"beta-bytes")],
        options={"engines": ["paddle"]},
    )
    reloaded = BatchStore(tmp_path).get_batch(created.batch_id)
    assert reloaded.batch_id == created.batch_id
    assert reloaded.state == "queued"
    assert reloaded.options == {"engines": ["paddle"]}
    assert [i.filename for i in reloaded.items] == ["alpha.png", "beta.pdf"]
    assert reloaded.progress == {
        "total": 2,
        "completed": 0,
        "failed": 0,
        "skipped": 0,
        "cancelled": 0,
        "pending": 2,
        "running": 0,
        "percent": 0.0,
    }
    manifest = tmp_path / created.batch_id / "batch.json"
    assert manifest.exists()
    assert not list((tmp_path / created.batch_id).glob(".batch-*.tmp"))


def test_dedupe_true_and_false(tmp_path):
    store = BatchStore(tmp_path)
    job_deduped = store.create_batch(
        [("first.png", b"same"), ("dup.png", b"same"), ("unique.png", b"diff")],
        dedupe=True,
    )
    first, dup, unique = job_deduped.items
    assert first.state == "pending"
    assert dup.state == "skipped"
    assert dup.skipped_reason == "duplicate_content"
    assert dup.duplicate_of == first.item_id
    assert unique.state == "pending"
    assert job_deduped.progress["skipped"] == 1
    assert job_deduped.progress["percent"] == round(1 / 3 * 100.0, 2)
    inputs_dir = tmp_path / job_deduped.batch_id / "inputs"
    assert (inputs_dir / f"{first.item_id}.bin").exists()
    assert not (inputs_dir / f"{dup.item_id}.bin").exists()
    assert (inputs_dir / f"{unique.item_id}.bin").exists()

    job_kept = store.create_batch(
        [("first.png", b"same"), ("dup.png", b"same")],
        dedupe=False,
    )
    assert all(item.state == "pending" for item in job_kept.items)
    assert job_kept.progress["skipped"] == 0


def test_single_file_failure_isolation_and_all_failed(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch([("ok1.png", b"1"), ("bad.png", b"2"), ("ok2.png", b"3")])
    calls: list[str] = []

    def processor(filename: str, data: bytes, options: dict, check) -> str:
        calls.append(filename)
        if filename == "bad.png":
            raise RuntimeError("corrupt image payload")
        return f"run_{filename}"

    finished = store.run_batch(job.batch_id, processor)
    assert calls == ["ok1.png", "bad.png", "ok2.png"]
    assert finished.state == "partial_failure"
    by_name = {i.filename: i for i in finished.items}
    assert by_name["ok1.png"].state == "completed"
    assert by_name["ok1.png"].run_id == "run_ok1.png"
    assert by_name["bad.png"].state == "failed"
    assert "RuntimeError: corrupt image payload" in (by_name["bad.png"].error or "")
    assert by_name["ok2.png"].state == "completed"
    assert finished.progress["percent"] == 100.0

    # All non-skipped failing yields "failed"
    job2 = store.create_batch([("bad1.png", b"x"), ("bad1_dup.png", b"x"), ("bad2.png", b"y")])

    def always_fail(filename: str, data: bytes, options: dict, check) -> str:
        raise ValueError("boom")

    finished2 = store.run_batch(job2.batch_id, always_fail)
    assert finished2.state == "failed"
    assert finished2.progress["failed"] == 2
    assert finished2.progress["skipped"] == 1


def test_cancel_mid_batch_stops_work_and_preserves_completed(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch([("a.png", b"a"), ("b.png", b"b"), ("c.png", b"c")])
    in_b = threading.Event()
    allow_b_check = threading.Event()
    processed: list[str] = []
    result: dict[str, BatchJob] = {}

    def processor(filename: str, data: bytes, options: dict, check) -> str:
        processed.append(filename)
        if filename == "b.png":
            in_b.set()
            allow_b_check.wait(5.0)
            check()
        return f"run_{filename}"

    def worker() -> None:
        result["job"] = store.run_batch(job.batch_id, processor)

    t = threading.Thread(target=worker)
    t.start()
    assert in_b.wait(5.0)
    store.cancel_batch(job.batch_id)
    allow_b_check.set()
    t.join(5.0)

    final = result["job"]
    assert processed == ["a.png", "b.png"]
    assert final.state == "cancelled"
    by_name = {i.filename: i for i in final.items}
    assert by_name["a.png"].state == "completed"
    assert by_name["a.png"].run_id == "run_a.png"
    assert by_name["b.png"].state == "cancelled"
    assert by_name["c.png"].state == "cancelled"
    assert final.progress["percent"] == 100.0


def test_cancel_queued_batch_and_completed_batch(tmp_path):
    store = BatchStore(tmp_path)
    queued = store.create_batch([("p1.png", b"1"), ("p2.png", b"2")])
    cancelled = store.cancel_batch(queued.batch_id)
    assert cancelled.state == "cancelled"
    assert all(i.state == "cancelled" for i in cancelled.items)

    done = store.create_batch([("ok.png", b"ok")])
    done = store.run_batch(done.batch_id, lambda fn, data, opts, check: "run_ok")
    assert done.state == "completed"
    after = store.cancel_batch(done.batch_id)
    assert after.state == "completed"


def test_retry_failed_retries_only_failed_items(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch(
        [("ok.png", b"1"), ("dup.png", b"1"), ("flaky.png", b"2")]
    )
    first_calls: list[str] = []

    def fail_flaky(filename: str, data: bytes, options: dict, check) -> str:
        first_calls.append(filename)
        if filename == "flaky.png":
            raise OSError("temporary error")
        return f"run_{filename}"

    after_first = store.run_batch(job.batch_id, fail_flaky)
    assert first_calls == ["ok.png", "flaky.png"]
    assert after_first.state == "partial_failure"

    retry_calls: list[str] = []

    def succeed(filename: str, data: bytes, options: dict, check) -> str:
        retry_calls.append(filename)
        return f"retry_{filename}"

    after_retry = store.retry_failed(job.batch_id, succeed)
    assert retry_calls == ["flaky.png"]
    assert after_retry.state == "completed"
    by_name = {i.filename: i for i in after_retry.items}
    assert by_name["ok.png"].attempts == 1
    assert by_name["ok.png"].run_id == "run_ok.png"
    assert by_name["dup.png"].attempts == 0
    assert by_name["flaky.png"].attempts == 2
    assert by_name["flaky.png"].run_id == "retry_flaky.png"
    assert by_name["flaky.png"].error is None


def test_resume_batch_recovers_running_without_duplicating_completed(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch(
        [("done.png", b"1"), ("crashed.png", b"2"), ("pending.png", b"3"), ("failed.png", b"4")]
    )
    # Simulate a crash mid-batch by writing manifest directly
    manifest_path = tmp_path / job.batch_id / "batch.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["state"] = "running"
    raw["items"][0]["state"] = "completed"
    raw["items"][0]["run_id"] = "run_done"
    raw["items"][1]["state"] = "running"
    raw["items"][1]["attempts"] = 1
    raw["items"][2]["state"] = "pending"
    raw["items"][3]["state"] = "failed"
    raw["items"][3]["error"] = "prior failure"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    calls: list[str] = []

    def processor(filename: str, data: bytes, options: dict, check) -> str:
        calls.append(filename)
        return f"resumed_{filename}"

    resumed = store.resume_batch(job.batch_id, processor)
    assert calls == ["crashed.png", "pending.png"]
    assert resumed.state == "partial_failure"
    by_name = {i.filename: i for i in resumed.items}
    assert by_name["done.png"].run_id == "run_done"
    assert by_name["crashed.png"].state == "completed"
    assert by_name["crashed.png"].attempts == 2
    assert by_name["pending.png"].state == "completed"
    assert by_name["failed.png"].state == "failed"


def test_progress_and_state_derivation_helpers():
    assert _compute_progress([]) == {
        "total": 0,
        "completed": 0,
        "failed": 0,
        "skipped": 0,
        "cancelled": 0,
        "pending": 0,
        "running": 0,
        "percent": 100.0,
    }
    assert _derive_batch_state([]) == "completed"
    assert _derive_batch_state([], cancelled=True) == "cancelled"

    def make(state: str) -> BatchItem:
        return BatchItem(item_id=state, filename=f"{state}.png", sha256="0" * 64, size_bytes=1, state=state)

    assert _derive_batch_state([make("running"), make("pending")]) == "running"
    assert _derive_batch_state([make("completed"), make("pending")]) == "queued"
    assert _derive_batch_state([make("completed"), make("skipped")]) == "completed"
    assert _derive_batch_state([make("completed"), make("failed")]) == "partial_failure"
    assert _derive_batch_state([make("failed"), make("skipped")]) == "failed"
    assert _derive_batch_state([make("completed"), make("cancelled")]) == "cancelled"
    # A 100%-completed (or completed+skipped) batch is never overridden to cancelled.
    assert _derive_batch_state([make("completed")], cancelled=True) == "completed"
    assert _derive_batch_state([make("completed"), make("skipped")], cancelled=True) == "completed"
    assert _derive_batch_state([make("completed"), make("failed")], cancelled=True) == "partial_failure"
    assert _derive_batch_state([make("completed"), make("pending")], cancelled=True) == "cancelled"
    assert _derive_batch_state([make("completed"), make("running")], cancelled=True) == "cancelled"


def test_batch_id_traversal_rejected(tmp_path):
    store = BatchStore(tmp_path)
    for bad_id in ("../escape", "..\\escape", "abc", "0123456789ab\n", "ZZZZZZZZZZZZ", "0123456789ab"):
        with pytest.raises(NotFound):
            store.get_batch(bad_id)


def test_sanitize_name():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret\\doc.pdf") == "doc.pdf"
    assert sanitize_filename("C:\\Windows\\System32\\scan.png") == "scan.png"
    assert sanitize_filename("file\x00name\r\n.png") == "filename.png"
    assert sanitize_filename("..") == "document"
    assert sanitize_filename("   ") == "document"
    assert sanitize_filename("C:") == "document"
    long_name = "a" * 200 + ".pdf"
    sanitized = sanitize_filename(long_name)
    assert len(sanitized) == 120
    assert sanitized.endswith(".pdf")


def test_list_batches_and_cleanup_inputs(tmp_path):
    store = BatchStore(tmp_path)
    b1 = store.create_batch([("one.png", b"1")])
    time.sleep(0.01)
    b2 = store.create_batch([("two.png", b"2")])
    # Corrupt directory should be ignored
    corrupt_dir = tmp_path / "deadbeefcafe"
    corrupt_dir.mkdir()
    (corrupt_dir / "batch.json").write_text("{not valid json", encoding="utf-8")

    summaries = store.list_batches(limit=10)
    assert [s["batch_id"] for s in summaries] == [b2.batch_id, b1.batch_id]

    store.cleanup_inputs(b1.batch_id)
    assert not (tmp_path / b1.batch_id / "inputs").exists()
    # Second call is a no-op
    store.cleanup_inputs(b1.batch_id)


def test_export_batch_formats_and_formula_neutralization(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch(
        [("good.png", b"1"), ("dup.png", b"1"), ("bad.png", b"2")]
    )

    def processor(filename: str, data: bytes, options: dict, check) -> str:
        if filename == "bad.png":
            raise RuntimeError("decode failed")
        return "run_good"

    store.run_batch(job.batch_id, processor)
    runs = {"run_good": {"text": "=SUM(A1:A2) hello"}}

    # JSON
    raw_json, media_json, fname_json = store.export_batch(job.batch_id, "json", run_loader=lambda rid: runs[rid])
    assert media_json.startswith("application/json")
    assert fname_json == f"batch_{job.batch_id}.json"
    parsed = json.loads(raw_json.decode("utf-8"))
    assert parsed["state"] == "partial_failure"
    by_name = {i["filename"]: i for i in parsed["items"]}
    assert by_name["good.png"]["text"] == "=SUM(A1:A2) hello"
    assert by_name["dup.png"]["skipped_reason"] == "duplicate_content"
    assert by_name["bad.png"]["state"] == "failed"

    # CSV (with formula neutralization)
    raw_csv, media_csv, fname_csv = store.export_batch(job.batch_id, "csv", run_loader=lambda rid: runs[rid])
    assert media_csv.startswith("text/csv")
    assert fname_csv == f"batch_{job.batch_id}.csv"
    rows = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8"))))
    csv_by_name = {r["filename"]: r for r in rows}
    assert csv_by_name["good.png"]["text"] == "'=SUM(A1:A2) hello"
    assert csv_by_name["dup.png"]["state"] == "skipped"
    assert csv_by_name["bad.png"]["state"] == "failed"

    # TXT
    raw_txt, media_txt, fname_txt = store.export_batch(job.batch_id, "txt", run_loader=lambda rid: runs[rid])
    assert media_txt.startswith("text/plain")
    assert fname_txt == f"batch_{job.batch_id}.txt"
    txt = raw_txt.decode("utf-8")
    assert "=SUM(A1:A2) hello" in txt
    assert "duplicate_content" in txt
    assert "decode failed" in txt

    # Invalid format
    with pytest.raises(InputError):
        store.export_batch(job.batch_id, "xml")


def test_job_is_cancelled_and_concurrent_views():
    job = jobs.register("test_threadsafe_1", "doc.png", 4)
    try:
        assert not job.is_cancelled()
        errors: list[BaseException] = []
        stop = threading.Event()

        def writer() -> None:
            try:
                for i in range(200):
                    job.progress(f"stage_{i % 5}", "start", {"page": i % 4})
                    if stop.is_set():
                        break
            except BaseException as ex:
                errors.append(ex)

        def reader() -> None:
            try:
                for _ in range(200):
                    snapshot = job.view()
                    assert "state" in snapshot and "stage" in snapshot and "page" in snapshot
                    active_list = jobs.active()
                    assert any(entry["run_id"] == "test_threadsafe_1" for entry in active_list)
            except BaseException as ex:
                errors.append(ex)

        tw = threading.Thread(target=writer)
        tr = threading.Thread(target=reader)
        tw.start()
        tr.start()
        tw.join(5.0)
        stop.set()
        tr.join(5.0)
        assert not errors

        assert jobs.cancel("test_threadsafe_1") is True
        assert job.is_cancelled() is True
    finally:
        jobs.finish("test_threadsafe_1")


def test_reserve_run_is_running_and_has_eligible_items(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch([("one.png", b"1"), ("two.png", b"2")])

    assert store.is_running(job.batch_id) is False
    assert store.has_eligible_items(job.batch_id) is True
    assert store.has_eligible_items(job.batch_id, retry_failed_only=True) is False
    with pytest.raises(NotFound):
        store.is_running("../escape")

    ev = store.reserve_run(job.batch_id)
    assert store.is_running(job.batch_id) is True
    with pytest.raises(InputError, match="already running"):
        store.reserve_run(job.batch_id)
    with pytest.raises(InputError, match="already running"):
        store.run_batch(job.batch_id, lambda fn, data, opts, check: "run_x")

    # Wrong/stale reservation is rejected without disturbing the active slot.
    with pytest.raises(InputError, match="reservation"):
        store.run_batch(job.batch_id, lambda fn, data, opts, check: "run_x", reserved_event=threading.Event())
    assert store.is_running(job.batch_id) is True

    # Hand the reserved event to run_batch; it releases the slot on completion.
    finished = store.run_batch(job.batch_id, lambda fn, data, opts, check: f"run_{fn}", reserved_event=ev)
    assert finished.state == "completed"
    assert store.is_running(job.batch_id) is False
    assert store.has_eligible_items(job.batch_id) is False
    assert store.has_eligible_items(job.batch_id, retry_failed_only=True) is False

    # Reserved run on batch with no eligible items still releases cleanly.
    ev2 = store.reserve_run(job.batch_id, retry_failed_only=True)
    noop = store.retry_failed(job.batch_id, lambda fn, data, opts, check: "never", reserved_event=ev2)
    assert noop.state == "completed"
    assert store.is_running(job.batch_id) is False

    # Manual release_run cleans up when spawning a background worker fails.
    ev3 = store.reserve_run(job.batch_id)
    store.release_run(job.batch_id, threading.Event())
    assert store.is_running(job.batch_id) is True
    store.release_run(job.batch_id, ev3)
    assert store.is_running(job.batch_id) is False


def test_per_item_input_cleanup_preserves_failed_for_retry(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch([("ok.png", b"ok"), ("fail.png", b"fail")])
    by_name = {i.filename: i for i in job.items}
    inputs_dir = tmp_path / job.batch_id / "inputs"
    ok_bin = inputs_dir / f"{by_name['ok.png'].item_id}.bin"
    fail_bin = inputs_dir / f"{by_name['fail.png'].item_id}.bin"
    assert ok_bin.exists() and fail_bin.exists()

    def processor(filename: str, data: bytes, options: dict, check) -> str:
        if filename == "fail.png":
            raise RuntimeError("transient error")
        return "run_ok"

    first = store.run_batch(job.batch_id, processor)
    assert first.state == "partial_failure"
    assert not ok_bin.exists()
    assert fail_bin.exists()
    assert inputs_dir.exists()

    retried = store.retry_failed(job.batch_id, lambda fn, data, opts, check: "run_fail")
    assert retried.state == "completed"
    assert not fail_bin.exists()
    assert not inputs_dir.exists()


def test_cancel_batch_does_not_rewrite_terminal_manifest(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch([("only.png", b"1")])
    done = store.run_batch(job.batch_id, lambda fn, data, opts, check: "run_only")
    assert done.state == "completed"

    manifest = tmp_path / job.batch_id / "batch.json"
    before_bytes = manifest.read_bytes()
    after = store.cancel_batch(job.batch_id)
    assert after.state == "completed"
    assert manifest.read_bytes() == before_bytes


def test_export_batch_tolerates_missing_run_and_neutralizes_whitespace_formulas(tmp_path):
    store = BatchStore(tmp_path)
    job = store.create_batch(
        [
            ("gone.png", b"1"),
            ("nl.png", b"2"),
            ("sp.png", b"3"),
            ("tab.png", b"4"),
        ]
    )
    run_map = {"gone.png": "run_missing", "nl.png": "run_nl", "sp.png": "run_sp", "tab.png": "run_tab"}
    store.run_batch(job.batch_id, lambda fn, data, opts, check: run_map[fn])

    payloads = {
        "run_nl": {"text": "\n=1"},
        "run_sp": {"text": " =1+1"},
        "run_tab": {"text": "\t@foo"},
    }

    def loader(run_id: str) -> dict:
        if run_id == "run_missing":
            raise NotFound("Run was deleted.")
        return payloads[run_id]

    raw_json, _, _ = store.export_batch(job.batch_id, "json", run_loader=loader)
    parsed = json.loads(raw_json.decode("utf-8"))
    by_name = {item["filename"]: item for item in parsed["items"]}
    assert by_name["gone.png"]["text"] is None
    assert by_name["gone.png"]["missing_run"] is True
    assert by_name["nl.png"]["text"] == "\n=1"

    raw_csv, _, _ = store.export_batch(job.batch_id, "csv", run_loader=loader)
    rows = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8"))))
    csv_by_name = {row["filename"]: row for row in rows}
    assert csv_by_name["gone.png"]["text"] == ""
    assert csv_by_name["nl.png"]["text"] == "'\n=1"
    assert csv_by_name["sp.png"]["text"] == "' =1+1"
    assert csv_by_name["tab.png"]["text"] == "'\t@foo"

    raw_txt, _, _ = store.export_batch(job.batch_id, "txt", run_loader=loader)
    txt = raw_txt.decode("utf-8")
    assert "gone.png [completed]" in txt
    assert "nl.png [completed]" in txt
