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
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")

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
