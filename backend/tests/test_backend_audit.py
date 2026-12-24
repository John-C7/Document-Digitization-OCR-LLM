"""Integration tests for Phase 3 backend audit fixes and new API routes."""
from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from docdigitize import api, engines, export, pipeline, runs
from docdigitize.model import Hypothesis, Line


def test_short_engine_hypotheses_padded_without_crash(client, monkeypatch):
    class ShortEngine:
        name = "paddle"
        label = "Short"
        case_aware = True
        error = None

        def ensure_loaded(self):
            return True

        def read(self, prep, lines):
            # Return fewer hypotheses than detected lines (simulates buggy engine output)
            return [Hypothesis(engine="paddle", text="hello world", conf=0.9)]

    two_lines = [
        Line(id=0, box=(10, 10, 200, 40), quad=[[10, 10], [200, 10], [200, 40], [10, 40]]),
        Line(id=1, box=(10, 60, 200, 90), quad=[[10, 60], [200, 60], [200, 90], [10, 90]]),
    ]
    monkeypatch.setitem(engines.REGISTRY, "paddle", ShortEngine())
    monkeypatch.setattr(pipeline, "detect_lines", lambda prep: (two_lines, "fake"))
    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    res = pipeline.run_page(0, img, pipeline.RunOptions(engines=["paddle"], weights={"paddle": 1.0}, profile=True))
    assert len(res.lines) == 2
    assert res.lines[0].hypotheses["paddle"].text == "hello world"
    assert res.lines[1].hypotheses["paddle"].text == ""
    assert res.profile is not None and len(res.profile["stages"]) >= 3


def test_unicode_nfc_normalization_in_pipeline(client, monkeypatch):
    class NFDEngine:
        name = "paddle"
        label = "NFD"
        case_aware = True
        error = None

        def ensure_loaded(self):
            return True

        def read(self, prep, lines):
            return [Hypothesis(engine="paddle", text="cafe\u0301", conf=0.95)]

    one_line = [Line(id=0, box=(10, 10, 200, 40), quad=[[10, 10], [200, 10], [200, 40], [10, 40]])]
    monkeypatch.setitem(engines.REGISTRY, "paddle", NFDEngine())
    monkeypatch.setattr(pipeline, "detect_lines", lambda prep: (one_line, "fake"))
    img = np.full((80, 240, 3), 255, dtype=np.uint8)
    res = pipeline.run_page(0, img, pipeline.RunOptions(engines=["paddle"], weights={"paddle": 1.0}))
    assert res.lines[0].hypotheses["paddle"].text == "caf\u00e9"


def test_cleanup_partial_removes_incomplete_run_dir_only(client):
    incomplete_id = runs.new_id()
    d = runs.run_dir(incomplete_id)
    (d / "pages").mkdir(parents=True, exist_ok=True)
    (d / "pages" / "0_original.jpg").write_bytes(b"fake")
    assert d.exists()
    runs.cleanup_partial(incomplete_id)
    assert not d.exists()

    # Completed run with run.json must not be removed
    complete = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    runs.cleanup_partial(complete["id"])
    assert (runs.run_dir(complete["id"]) / "run.json").exists()


def test_correct_run_locks_human_reviewed_words_and_records_audit(client, monkeypatch):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    run_id = run["id"]
    line0 = run["pages"][0]["lines"][0]
    word_count = len(line0["words"])
    reviewed = client.post(
        f"/api/runs/{run_id}/review",
        json={"ops": [{"page": 0, "line": line0["id"], "word": word_count - 1, "action": "edit", "text": "HUMAN"}]},
    ).json()
    assert reviewed["review"] is not None

    from docdigitize import correct as C
    proposed_words = [w["text"] for w in line0["words"]]
    proposed_words[-1] = "DRIFTED"
    monkeypatch.setattr(C, "_complete", lambda p, req, img: (json.dumps({"lines": [" ".join(proposed_words)]}), "gemini", "m"))
    out = client.post(f"/api/runs/{run_id}/correct", json={"mode": "free"}).json()
    assert out["correction"]["pages"]["0"][0].endswith(line0["words"][-1]["text"])
    assert "DRIFTED" not in out["correction"]["pages"]["0"][0]
    assert out["correction"]["rejected_reasons"].get("human_reviewed", 0) >= 1
    assert out["correction"]["audit"]["0"]


def test_vlm_fallback_endpoint_enforces_consent_and_local_only(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    run_id = run["id"]
    r_no_consent = client.post(
        f"/api/runs/{run_id}/vlm-fallback",
        json={"provider": "gemini", "cloud_consent": False},
    )
    assert r_no_consent.status_code == 422
    assert "consent" in r_no_consent.json()["error"].lower()

    r_local = client.post(
        f"/api/runs/{run_id}/vlm-fallback",
        json={"provider": "gemini", "local_only": True, "cloud_consent": True},
    )
    assert r_local.status_code == 422
    assert "local-only" in r_local.json()["error"].lower()


def test_export_csv_and_alto_box_clamping(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    r = client.get(f"/api/runs/{run['id']}/export/csv")
    assert r.status_code == 404
    assert "no tables" in r.json()["error"].lower()

    # When a table exists, CSV export returns 200 with non-empty text/csv content.
    run["pages"][0]["tables"] = [{
        "id": "t0",
        "box": [0, 0, 100, 50],
        "rows": 2,
        "cols": 2,
        "supported": True,
        "cells": [
            {"row": 0, "col": 0, "text": "Item"},
            {"row": 0, "col": 1, "text": "Amount"},
            {"row": 1, "col": 0, "text": "Tea"},
            {"row": 1, "col": 1, "text": "1.50"},
        ],
    }]
    runs.save(run)
    r_csv = client.get(f"/api/runs/{run['id']}/export/csv")
    assert r_csv.status_code == 200
    assert r_csv.headers["content-type"].startswith("text/csv")
    assert r_csv.text.strip() == "Item,Amount\nTea,1.50"

    # ALTO clamps out-of-bounds/inverted boxes cleanly
    run["pages"][0]["lines"][0]["box"] = [-10, -5, run["pages"][0]["width"] + 50, run["pages"][0]["height"] + 50]
    xml = ET.fromstring(export.to_alto(run))
    ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    tl = xml.find(".//a:TextLine", ns)
    assert tl is not None
    assert int(tl.get("HPOS")) == 0 and int(tl.get("VPOS")) == 0
    assert int(tl.get("WIDTH")) == run["pages"][0]["width"]
    assert int(tl.get("HEIGHT")) == run["pages"][0]["height"]


def test_batch_api_create_status_and_export(client):
    sample_bytes = (Path(api.settings.samples_dir) / "sample_2_line.png").read_bytes()
    r = client.post(
        "/api/batches",
        files=[
            ("files", ("one.png", sample_bytes, "image/png")),
            ("files", ("dup.png", sample_bytes, "image/png")),
        ],
        data={"dedupe": "true"},
    )
    assert r.status_code == 202
    batch_id = r.json()["batch_id"]
    deadline = time.monotonic() + 10.0
    status = None
    while time.monotonic() < deadline:
        status = client.get(f"/api/batches/{batch_id}").json()
        if status["state"] in ("completed", "partial_failure", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert status is not None and status["state"] == "completed"
    assert status["progress"]["completed"] == 1
    assert status["progress"]["skipped"] == 1
    assert any(b["batch_id"] == batch_id for b in client.get("/api/batches").json())
    exp = client.get(f"/api/batches/{batch_id}/export/json")
    assert exp.status_code == 200
    assert json.loads(exp.content)["batch_id"] == batch_id
    exp_csv = client.get(f"/api/batches/{batch_id}/export/csv")
    assert exp_csv.status_code == 200 and exp_csv.headers["content-type"].startswith("text/csv")


def test_batch_api_rejects_malformed_options(client):
    sample_bytes = (Path(api.settings.samples_dir) / "sample_2_line.png").read_bytes()
    r = client.post(
        "/api/batches",
        files=[("files", ("one.png", sample_bytes, "image/png"))],
        data={"options": "{not-json"},
    )
    assert r.status_code == 422
    assert "JSON" in r.json()["error"]


def test_batch_api_cancel_in_flight_and_retry_conflict(client, monkeypatch):
    import threading

    sample_bytes = (Path(api.settings.samples_dir) / "sample_2_line.png").read_bytes()
    started = threading.Event()
    gate = threading.Event()
    calls = 0

    def slow_proc(filename, data, opts, cancel_check):
        nonlocal calls
        calls += 1
        started.set()
        gate.wait(5.0)
        cancel_check()
        return "000000000001"

    monkeypatch.setattr(api, "_process_batch_file", slow_proc)
    r = client.post(
        "/api/batches",
        files=[
            ("files", ("first.png", sample_bytes, "image/png")),
            ("files", ("second.png", sample_bytes + b"\x00", "image/png")),
        ],
        data={"dedupe": "false"},
    )
    assert r.status_code == 202
    batch_id = r.json()["batch_id"]
    assert started.wait(5.0)

    # Retry while running must return 409 (not swallow InputError inside a daemon thread).
    retry_busy = client.post(f"/api/batches/{batch_id}/retry")
    assert retry_busy.status_code == 409

    # Cancel must signal the live thread through the cached BatchStore.
    cancelled = client.post(f"/api/batches/{batch_id}/cancel")
    assert cancelled.status_code == 202
    gate.set()

    deadline = time.monotonic() + 5.0
    status = None
    while time.monotonic() < deadline:
        status = client.get(f"/api/batches/{batch_id}").json()
        if status["state"] in ("completed", "partial_failure", "failed", "cancelled"):
            break
        time.sleep(0.02)
    assert status is not None and status["state"] == "cancelled"
    assert calls == 1

    # Retrying a batch with no failed items is a clean 202 no-op.
    retry_noop = client.post(f"/api/batches/{batch_id}/retry")
    assert retry_noop.status_code == 202
    assert retry_noop.json()["state"] == "cancelled"


def test_batch_api_enforces_max_batch_files(client, monkeypatch):
    import dataclasses

    sample_bytes = (Path(api.settings.samples_dir) / "sample_2_line.png").read_bytes()
    monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, max_batch_files=1))
    r = client.post(
        "/api/batches",
        files=[
            ("files", ("a.png", sample_bytes, "image/png")),
            ("files", ("b.png", sample_bytes, "image/png")),
        ],
    )
    assert r.status_code == 422
    assert "maximum" in r.json()["error"].lower()


def test_options_validation_and_duplicate_engine_dedupe(client):
    for bad_opts in (
        "[1, 2]",
        "123",
        json.dumps({"preprocess": "bad"}),
        json.dumps({"weights": "bad"}),
        json.dumps({"weights": {"paddle": True}}),
        json.dumps({"engines": "paddle"}),
    ):
        r = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": bad_opts})
        assert r.status_code == 422, f"expected 422 for options={bad_opts!r}, got {r.status_code}"

    # Duplicate engine names must be deduplicated preserving order.
    r_ok = client.post(
        "/api/runs",
        data={"sample_id": "sample_2_line", "options": json.dumps({"engines": ["paddle", "paddle"]})},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["options"]["engines"] == ["paddle"]


def test_vlm_fallback_api_model_validation_and_key_isolation(client, monkeypatch):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    run_id = run["id"]

    # Traversal model name rejected even with max_crops_per_page=0 (0 regions selected).
    r_bad = client.post(
        f"/api/runs/{run_id}/vlm-fallback",
        json={"provider": "openai", "model": "../secret", "max_crops_per_page": 0},
    )
    assert r_bad.status_code == 422

    # X-Gemini-Key must NOT be forwarded when provider is openai.
    seen_keys: list[str] = []

    def fake_vlm(lines, page_bgr, policy, api_key=""):
        seen_keys.append(api_key)
        from docdigitize import vlm as V
        return V.VLMFallbackResult(
            provider="openai",
            model="local-model",
            local_only=True,
            cloud_consent=False,
            regions=[],
            usage=V.UsageCostSummary(),
            skipped_regions=0,
            notes=[],
        )

    monkeypatch.setattr(api.vlm, "run_selective_vlm", fake_vlm)
    r_openai = client.post(
        f"/api/runs/{run_id}/vlm-fallback",
        json={"provider": "openai", "local_only": True, "max_crops_per_page": 0},
        headers={"X-Gemini-Key": "super-secret-gemini"},
    )
    assert r_openai.status_code == 200
    assert seen_keys == [""]


def test_alto_clamp_box_handles_non_finite_and_inverted_coords(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    pw, ph = run["pages"][0]["width"], run["pages"][0]["height"]
    run["pages"][0]["lines"][0]["box"] = [100, 50, 20, 10]
    xml = ET.fromstring(export.to_alto(run))
    ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    tl = xml.find(".//a:TextLine", ns)
    assert tl is not None
    assert (int(tl.get("HPOS")), int(tl.get("VPOS")), int(tl.get("WIDTH")), int(tl.get("HEIGHT"))) == (20, 10, 80, 40)

    for bad_box in ([float("nan"), 0, 10, 10], [0, float("inf"), 10, 10], [True, 0, 10, 10], [1, 2]):
        assert export._clamp_box(bad_box, pw, ph) == (0, 0, pw, ph)


def test_runs_build_persists_phase3_options(client):
    opts = json.dumps({
        "engines": ["paddle"],
        "detector": "auto",
        "crop_pad": 8,
        "analyze_structure": False,
        "detect_tables": True,
        "max_workers": 1,
        "profile": True,
    })
    resp = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": opts})
    assert resp.status_code == 200
    run = resp.json()
    saved = run["options"]
    assert saved["detector"] == "auto"
    assert saved["crop_pad"] == 8
    assert saved["analyze_structure"] is False
    assert saved["detect_tables"] is True
    assert saved["max_workers"] == 1
    assert saved["profile"] is True
    assert run["pages"][0]["profile"] is not None

    # Verify non-auto detector value persists cleanly via runs.build().
    built = runs.build(
        runs.new_id(),
        "test.png",
        "upload",
        None,
        pipeline.RunOptions(detector="projection", crop_pad=6, max_workers=2, profile=True),
        [],
        0.1,
        None,
    )
    assert built["options"]["detector"] == "projection"
    assert built["options"]["crop_pad"] == 6
    assert built["options"]["max_workers"] == 2
    assert built["options"]["profile"] is True


def test_run_page_profile_records_peak_mem_kb(client, monkeypatch):
    import tracemalloc

    assert not tracemalloc.is_tracing(), "tracemalloc should not be active before profiling"
    one_line = [Line(id=0, box=(10, 10, 200, 40), quad=[[10, 10], [200, 10], [200, 40], [10, 40]])]
    monkeypatch.setattr(pipeline, "detect_lines", lambda prep: (one_line, "fake"))
    img = np.full((80, 240, 3), 255, dtype=np.uint8)

    # Sequential read path: preprocess, detect, read:paddle, rover, tables all capture peak_mem_kb
    res_seq = pipeline.run_page(
        0,
        img,
        pipeline.RunOptions(engines=["paddle"], weights={"paddle": 1.0}, detect_tables=True, max_workers=1, profile=True),
    )
    assert res_seq.profile is not None
    assert res_seq.profile["peak_mem_kb"] is not None and res_seq.profile["peak_mem_kb"] >= 0.0
    by_stage = {s["stage"]: s for s in res_seq.profile["stages"]}
    for stage in ("preprocess", "detect", "read:paddle", "rover", "tables"):
        assert stage in by_stage
        assert by_stage[stage]["peak_mem_kb"] is not None and by_stage[stage]["peak_mem_kb"] >= 0.0
        assert stage in res_seq.timings_ms
    assert not tracemalloc.is_tracing()

    # Parallel read path: does not race tracemalloc across threads and still captures peak_mem_kb
    res_par = pipeline.run_page(
        0,
        img,
        pipeline.RunOptions(
            engines=["paddle", "crnn"],
            weights={"paddle": 1.0, "crnn": 0.59},
            max_workers=2,
            profile=True,
        ),
    )
    assert res_par.profile is not None
    assert res_par.profile["peak_mem_kb"] is not None and res_par.profile["peak_mem_kb"] >= 0.0
    par_stages = {s["stage"]: s for s in res_par.profile["stages"]}
    for stage in ("preprocess", "detect", "rover"):
        assert par_stages[stage]["peak_mem_kb"] is not None
    assert "read:paddle" in par_stages and "read:crnn" in par_stages
    assert not tracemalloc.is_tracing()




def test_only_one_opencv_build_is_installed():
    """Two OpenCV wheels write the same cv2 folder, so the install order would pick the version."""
    from importlib.metadata import distributions

    names = {(d.metadata["Name"] or "").lower() for d in distributions()}
    assert {n for n in names if n.startswith("opencv")} == {"opencv-contrib-python"}
