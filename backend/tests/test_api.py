"""API tests with fake engines: fast, no models needed."""
import json
import xml.etree.ElementTree as ET

from fastapi.testclient import TestClient

from docdigitize import api


def test_SC_004_01_health_lists_engines_and_llm_config(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and {e["name"] for e in h["engines"]} == {"paddle", "crnn", "tesseract"}
    assert "gemini_key_configured" in h["llm"] and "api_key" not in json.dumps(h).lower().replace("gemini_key_configured", "")


def test_SC_004_02_samples_come_with_ground_truth(client):
    s = client.get("/api/samples").json()
    assert [x["id"] for x in s][:1] == ["sample_2_line"] and s[0]["ground_truth"].startswith("The doorman")
    assert client.get(s[0]["image_url"]).headers["content-type"] == "image/png"


def test_SC_004_03_streamed_run_reports_each_stage_then_the_result(client):
    r = client.post("/api/runs?stream=1", data={"sample_id": "sample_2_line"})
    events = [json.loads(x) for x in r.text.strip().split("\n")]
    stages = [(e["stage"], e["status"]) for e in events if e["type"] == "progress"]
    assert ("detect", "done") in stages and ("rover", "done") in stages and ("read:crnn", "done") in stages
    run = events[-1]["run"]
    assert events[-1]["type"] == "result"
    assert run["text"] == "The doorman turned his attention"   # 2 of 3 engines say "attention"
    assert run["metrics"]["consensus"]["cer"] == 0.0            # samples are scored automatically
    assert client.get(run["pages"][0]["images"]["binary"]).status_code == 200


def test_SC_004_04_plain_run_and_history(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line",
                                         "options": json.dumps({"weights": {"tesseract": 0, "crnn": 0}})}).json()
    assert run["options"]["weights"]["tesseract"] == 0.0
    assert run["text"] == "The doorman turned his attentian"     # only PP-OCRv6 votes now
    assert [r["id"] for r in client.get("/api/runs").json()] == [run["id"]]
    assert client.get(f"/api/runs/{run['id']}").json()["id"] == run["id"]
    assert client.delete(f"/api/runs/{run['id']}").status_code == 204
    assert client.get(f"/api/runs/{run['id']}").status_code == 404


def test_SC_004_05_bad_inputs_are_422_with_a_message(client):
    assert client.post("/api/runs", data={}).status_code == 422
    r = client.post("/api/runs", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422 and "Couldn't read" in r.json()["error"]
    r = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": json.dumps({"weights": {"paddle": 99}})})
    assert r.status_code == 422


def test_SC_004_08_run_ids_are_validated(client):
    assert client.get("/api/runs/..%2f..%2fetc").status_code == 404
    assert client.get("/api/runs/zzz/pages/0/original.jpg").status_code == 404


def test_SC_004_06_score_and_correct(client, monkeypatch):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": json.dumps({"weights": {"tesseract": 0, "crnn": 0}})}).json()
    scored = client.post(f"/api/runs/{run['id']}/score", json={"ground_truth": "The doorman turned his attention"}).json()
    assert scored["metrics"]["consensus"]["wer"] == 0.2

    from docdigitize import correct as C
    monkeypatch.setattr(C, "_complete", lambda p, req, img: ('{"lines": ["The doorman turned his attention"]}', "gemini", "m"))
    out = client.post(f"/api/runs/{run['id']}/correct", json={"mode": "free"}, headers={"X-Gemini-Key": "k"}).json()
    assert out["correction"]["pages"]["0"] == ["The doorman turned his attention"]
    assert out["metrics"]["corrected"]["wer"] == 0.0
    assert "k" not in json.dumps(out["correction"]).replace('"k', "")  # the key isn't stored
    assert client.delete(f"/api/runs/{run['id']}/correct").json()["correction"] is None


def test_SC_004_07_exports(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    base = f"/api/runs/{run['id']}/export"
    assert client.get(f"{base}/txt").text.strip() == run["text"]
    assert client.get(f"{base}/md").text.startswith("# Single cursive line")
    assert json.loads(client.get(f"{base}/json").text)["id"] == run["id"]
    alto = ET.fromstring(client.get(f"{base}/alto").content)
    ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    assert [s.get("CONTENT") for s in alto.findall(".//a:String", ns)] == run["text"].split()
    pdf = client.get(f"{base}/pdf")
    assert pdf.content.startswith(b"%PDF") and 'filename="Single_cursive_line.pdf"' in pdf.headers["content-disposition"]
    assert client.get(f"{base}/docx").status_code == 404


def test_SC_004_09_built_studio_is_served(tmp_path, monkeypatch):
    import dataclasses
    import importlib
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>studio</title>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    monkeypatch.setattr("docdigitize.config.settings", dataclasses.replace(api.settings, client_dist=dist))
    fresh = importlib.reload(api)
    try:
        c = TestClient(fresh.app)
        assert "studio" in c.get("/studio/runs/abc").text
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/health").json()["status"] == "ok"
    finally:
        monkeypatch.undo()
        importlib.reload(api)


def test_SC_004_10_cli_writes_a_file(client, tmp_path, capsys):
    import shutil
    from pathlib import Path

    from docdigitize.__main__ import main
    src = Path(api.settings.samples_dir) / "sample_2_line.png"
    img = tmp_path / "line.png"
    shutil.copy(src, img)
    assert main([str(img), "--format", "md", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "line.md").read_text().startswith("# line.png")
    assert "doorman" in capsys.readouterr().out.lower()


def test_SC_004_11_page_xml(client):
    import io
    import zipfile

    from docdigitize import export
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    r = client.get(f"/api/runs/{run['id']}/export/page")
    assert r.headers["content-type"].startswith("application/xml")
    assert 'filename="Single_cursive_line.xml"' in r.headers["content-disposition"]
    ns = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"}
    root = ET.fromstring(r.content)
    page = root.find("p:Page", ns)
    assert (page.get("imageWidth"), page.get("imageHeight")) == (str(run["pages"][0]["width"]), str(run["pages"][0]["height"]))
    [line] = root.findall(".//p:TextLine", ns)
    assert line.find("p:TextEquiv/p:Unicode", ns).text == run["text"]
    assert len(line.find("p:Coords", ns).get("points").split()) == 4
    words = line.findall("p:Word", ns)
    assert [w.find("p:TextEquiv/p:Unicode", ns).text for w in words] == run["text"].split()
    assert float(words[-1].find("p:TextEquiv", ns).get("conf")) == run["pages"][0]["lines"][0]["words"][-1]["conf"]

    two = json.loads(json.dumps(run))
    two["pages"].append({**two["pages"][0], "index": 1})
    body, media, name = export.to_page(two, "notes")
    assert media == "application/zip" and name == "notes_page.zip"
    assert zipfile.ZipFile(io.BytesIO(body)).namelist() == ["notes_p1.xml", "notes_p2.xml"]


def test_zero_weight_engines_are_skipped_by_default(client):
    from docdigitize import engines
    run = client.post(
        "/api/runs?stream=1",
        data={"sample_id": "sample_2_line", "options": json.dumps({"weights": {"tesseract": 0, "crnn": 0}})},
    )
    events = [json.loads(x) for x in run.text.strip().split("\n")]
    skipped = [e["stage"] for e in events if e.get("type") == "progress" and e.get("status") == "skip"]
    assert "read:tesseract" in skipped and "read:crnn" in skipped
    final = events[-1]["run"]
    assert final["engines_used"] == ["paddle"]
    assert engines.REGISTRY["tesseract"].state == "idle"
    assert engines.REGISTRY["crnn"].state == "idle"


def test_zero_weight_engine_runs_when_explicitly_enabled(client):
    run = client.post(
        "/api/runs",
        data={
            "sample_id": "sample_2_line",
            "options": json.dumps({"weights": {"tesseract": 0, "crnn": 0}, "run_zero_weight": True}),
        },
    ).json()
    assert set(run["engines_used"]) == {"paddle", "crnn", "tesseract"}
    assert run["text"] == "The doorman turned his attentian"


def test_run_page_checks_cancel_between_stages(client):
    import numpy as np
    import pytest

    from docdigitize import pipeline

    class Stop(Exception):
        pass

    calls = 0

    def cancel_check():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise Stop("cancelled")

    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(Stop):
        pipeline.run_page(0, img, pipeline.RunOptions(), cancel_check=cancel_check)
    assert calls == 2


def test_lines_of_preserves_word_box_and_hypotheses(client, monkeypatch):
    captured = {}
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    run["pages"][0]["lines"][0]["words"][0]["box"] = [12, 14, 48, 38]
    from docdigitize import runs
    runs.save(run)

    def fake_correct(lines, req, image=None):
        captured["lines"] = lines
        return {
            "mode": req.mode,
            "provider": "gemini",
            "model": "test",
            "lines": [line.text for line in lines],
            "reverted": 0,
            "changed_words": 0,
            "flagged_words": 0,
            "line_count_ok": True,
            "note": None,
            "diff": [],
        }

    monkeypatch.setattr(api, "correct", fake_correct)
    r = client.post(f"/api/runs/{run['id']}/correct", json={"mode": "constrained"})
    assert r.status_code == 200
    line0 = captured["lines"][0]
    assert line0.words[0].box == (12, 14, 48, 38)
    assert "paddle" in line0.hypotheses and line0.hypotheses["paddle"].text


def test_correct_model_rejects_path_traversal(client):
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    for bad in ("../secret", "models/../../etc/passwd", "foo..bar", "/abs/model", "org/model"):
        r = client.post(f"/api/runs/{run['id']}/correct", json={"model": bad})
        assert r.status_code == 422, f"expected 422 for model={bad!r}, got {r.status_code}"


def test_runs_options_persists_run_zero_weight(client):
    opts = json.dumps({"engines": ["paddle", "crnn"], "weights": {"paddle": 1.0, "crnn": 0.59}, "run_zero_weight": True})
    run = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": opts}).json()
    assert run["options"]["run_zero_weight"] is True


def test_runs_save_utf8_and_no_leftover_tmp(client):
    from docdigitize import runs
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    run["ground_truth"] = "café — naïve «quote» ⟦ok⟧"
    runs.save(run)
    loaded = runs.load(run["id"])
    assert loaded["ground_truth"] == "café — naïve «quote» ⟦ok⟧"
    d = runs.run_dir(run["id"])
    assert not list(d.glob("*.tmp"))


def test_pdf_export_prefers_deskewed_and_falls_back_to_original(client, monkeypatch):
    from docdigitize import export, runs
    run = client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()
    seen_stages = []
    real_page_image = runs.page_image

    def spy_page_image(run_id, index, stage):
        seen_stages.append(stage)
        return real_page_image(run_id, index, stage)

    monkeypatch.setattr(runs, "page_image", spy_page_image)
    r = client.get(f"/api/runs/{run['id']}/export/pdf?mode=searchable")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert seen_stages == ["deskewed"]

    # Remove deskewed image and verify fallback to original
    real_page_image(run["id"], 0, "deskewed").unlink()
    seen_stages.clear()
    r2 = client.get(f"/api/runs/{run['id']}/export/pdf?mode=searchable")
    assert r2.status_code == 200 and r2.content.startswith(b"%PDF")
    assert seen_stages == ["deskewed", "original"]

    # Verify to_pdf handles images whose dimensions differ from recorded page dimensions
    img_bytes = real_page_image(run["id"], 0, "original").read_bytes()
    scaled_run = json.loads(json.dumps(run))
    scaled_run["pages"][0]["width"] = run["pages"][0]["width"] * 2
    scaled_run["pages"][0]["height"] = run["pages"][0]["height"] * 2
    pdf_bytes = export.to_pdf(scaled_run, [img_bytes])
    assert pdf_bytes.startswith(b"%PDF")


def test_non_streaming_create_run_cancels_on_client_disconnect(client, monkeypatch):
    import asyncio
    import threading

    from conftest import FakeEngine

    from docdigitize import engines, jobs

    class GatedEngine(FakeEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.entered = threading.Event()
            self.gate = threading.Event()

        def _read(self, prep, lines):
            self.entered.set()
            self.gate.wait(5.0)
            return super()._read(prep, lines)

    gated = GatedEngine("paddle", ["The doorman turned his attention"])
    monkeypatch.setitem(engines.REGISTRY, "paddle", gated)

    class DisconnectingRequest:
        async def is_disconnected(self) -> bool:
            return gated.entered.is_set()

    async def invoke():
        return await api.create_run(
            DisconnectingRequest(),
            stream=False,
            file=None,
            sample_id="sample_2_line",
            options=None,
            ground_truth=None,
        )

    try:
        resp = asyncio.run(invoke())
        assert resp.status_code == 409
        payload = json.loads(resp.body)
        run_id = payload["run_id"]
    finally:
        # Release the worker thread even if an assertion fails above.
        gated.gate.set()
    # Wait briefly for the worker thread to hit the next cooperative cancel check and release slot.
    import time
    end = time.monotonic() + 5.0
    while time.monotonic() < end and jobs.active():
        time.sleep(0.02)
    assert jobs.active() == []
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    # Semaphore slot must be released so a subsequent run succeeds cleanly.
    assert jobs.slot.acquire(blocking=False)
    jobs.slot.release()

