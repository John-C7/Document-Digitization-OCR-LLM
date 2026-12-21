"""API integration tests for Phase 4 endpoints (search, extraction, scripts)."""
from __future__ import annotations

from docdigitize import runs


def _make_sample_run(client) -> dict:
    return client.post("/api/runs", data={"sample_id": "sample_2_line"}).json()


def test_collection_search_modes_filters_and_sync(client):
    run = _make_sample_run(client)
    rid = run["id"]

    # Lexical search finds the word and returns jump locations
    res = client.get("/api/search", params={"q": "doorman", "mode": "lexical"})
    assert res.status_code == 200
    body = res.json()
    assert body["total_indexed"] >= 1
    hit = next(r for r in body["results"] if r["id"] == rid)
    assert hit["locations"] and hit["locations"][0]["page"] == 0
    assert hit["locations"][0]["line_id"] == run["pages"][0]["lines"][0]["id"]

    # Semantic search tolerates an OCR-style typo
    sem = client.get("/api/search", params={"q": "doormen", "mode": "semantic"})
    assert sem.status_code == 200
    assert any(r["id"] == rid for r in sem.json()["results"])

    # Review edits synchronize automatically to the search index
    rev = client.post(
        f"/api/runs/{rid}/review",
        json={"ops": [{"page": 0, "line": 0, "word": 1, "action": "edit", "text": "gatekeeper"}]},
    )
    assert rev.status_code == 200
    assert not any(
        r["id"] == rid
        for r in client.get("/api/search", params={"q": "doorman", "mode": "lexical"}).json()["results"]
    )
    after_rev = client.get("/api/search", params={"q": "gatekeeper", "mode": "lexical", "reviewed": "true"}).json()
    assert any(r["id"] == rid for r in after_rev["results"])

    # Filters: reviewed=false excludes it; bad mode returns 422
    unrev = client.get("/api/search", params={"q": "gatekeeper", "reviewed": "false"}).json()
    assert not any(r["id"] == rid for r in unrev["results"])
    assert client.get("/api/search", params={"mode": "bogus"}).status_code == 422

    # Explicit reindex succeeds
    reidx = client.post("/api/search/reindex")
    assert reidx.status_code == 200 and reidx.json()["indexed"] >= 1

    # Deleting a run removes it from the index
    assert client.delete(f"/api/runs/{rid}").status_code == 204
    after_del = client.get("/api/search", params={"q": "gatekeeper", "mode": "lexical"}).json()
    assert not any(r["id"] == rid for r in after_del["results"])


def test_extract_and_verify_endpoints(client):
    run = _make_sample_run(client)
    rid = run["id"]

    # Inject structured lines into the run and save
    run["pages"][0]["lines"][0]["text"] = "Invoice INV-2026-042"
    run["pages"][0]["lines"][0]["words"] = [
        {"text": "Invoice", "conf": 0.92, "votes": {}, "support": [], "box": [10, 10, 80, 30], "flagged": False},
        {"text": "INV-2026-042", "conf": 0.88, "votes": {}, "support": [], "box": [90, 10, 220, 30], "flagged": False},
    ]
    runs.save(run)

    # Extract built-in + custom regex field
    ext = client.post(
        f"/api/runs/{rid}/extract",
        json={
            "include_tables": True,
            "custom_fields": [{"label": "Year", "pattern": r"\b20\d{2}\b"}],
        },
    )
    assert ext.status_code == 200
    data = ext.json()
    assert data["extraction"]["summary"]["total"] >= 1
    fields = data["extraction"]["fields"]
    ref = next(f for f in fields if f["field_type"] == "reference_number")
    assert "INV-2026-042" in ref["value"]

    # Invalid custom regex fails safely with 422
    bad = client.post(
        f"/api/runs/{rid}/extract",
        json={"custom_fields": [{"label": "Bad", "pattern": r"[unclosed"}]},
    )
    assert bad.status_code == 422

    # Verify / edit / persist across reload
    ver = client.post(
        f"/api/runs/{rid}/extract/verify",
        json={"field_id": ref["field_id"], "status": "edited", "value": "INV-2026-042-A"},
    )
    assert ver.status_code == 200
    reloaded = client.get(f"/api/runs/{rid}").json()
    saved_ref = next(f for f in reloaded["extraction"]["fields"] if f["field_id"] == ref["field_id"])
    assert saved_ref["verification_status"] == "edited"
    assert saved_ref["verified_value"] == "INV-2026-042-A"

    # Unknown field_id fails with 422
    miss = client.post(
        f"/api/runs/{rid}/extract/verify",
        json={"field_id": "f_missing00000", "status": "verified"},
    )
    assert miss.status_code == 422


def test_scripts_endpoint_latin_and_kannada(client):
    run = _make_sample_run(client)
    rid = run["id"]

    latin = client.get(f"/api/runs/{rid}/scripts")
    assert latin.status_code == 200
    lbody = latin.json()
    assert lbody["primary_script"] == "Latin"
    assert "scripts" in lbody and "recommended_engines" in lbody

    # Inject Kannada text and verify CRNN is excluded and experimental flag is set
    run["pages"][0]["lines"][0]["text"] = "ಕನ್ನಡ ದಾಖಲೆ"
    runs.save(run)
    kn = client.get(f"/api/runs/{rid}/scripts")
    assert kn.status_code == 200
    kbody = kn.json()
    assert kbody["primary_script"] == "Kannada"
    assert kbody["experimental"] is True
    assert any(item["engine"] == "crnn" for item in kbody["excluded_engines"])


def test_scripts_endpoint_uses_reviewed_final_text(client):
    run = _make_sample_run(client)
    rid = run["id"]

    # Raw OCR line is Latin, but reviewer edits words to Kannada (Rule 9: One final text)
    orig_words = run["pages"][0]["lines"][0]["words"]
    assert orig_words
    rev = client.post(
        f"/api/runs/{rid}/review",
        json={
            "ops": [
                {"page": 0, "line": run["pages"][0]["lines"][0]["id"], "word": i, "action": "edit", "text": "ಕನ್ನಡ" if i % 2 == 0 else "ದಾಖಲೆ"}
                for i in range(len(orig_words))
            ]
        },
    )
    assert rev.status_code == 200

    res = client.get(f"/api/runs/{rid}/scripts")
    assert res.status_code == 200
    body = res.json()
    assert body["primary_script"] == "Kannada"
    assert body["experimental"] is True
    assert any(item["engine"] == "crnn" for item in body["excluded_engines"])
