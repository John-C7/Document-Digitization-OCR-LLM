"""Spec 008: proofreading. Fake engines (conftest), so no models are needed.

With Tesseract's weight at 0, PP-OCRv6 reads "attentian" and the CRNN "ATTENTION": the dictionary
spelling wins with a low share of the vote, so the last word is the one flagged word.
"""
import json
import xml.etree.ElementTree as ET

from docdigitize import review

GT = "The doorman turned his attention"


def _run(client, **form):
    return client.post("/api/runs", data={"sample_id": "sample_2_line",
                                          "options": json.dumps({"weights": {"tesseract": 0}}), **form}).json()


def _review(client, run, *ops):
    return client.post(f"/api/runs/{run['id']}/review", json={"ops": list(ops)})


def _op(run, word, action, text=None, page=0):
    line = run["pages"][0]["lines"][0]["id"]
    return {"page": page, "line": line, "word": word, "action": action} | ({} if text is None else {"text": text})


def test_SC_008_01_decisions_are_saved_on_the_run(client):
    run = _run(client)
    words = run["pages"][0]["lines"][0]["words"]
    assert [w["text"] for w in words] == GT.split() and [w["flagged"] for w in words] == [False] * 4 + [True]
    assert run["review"] is None and run["final"] == {"0": [GT.split()]}
    lid = run["pages"][0]["lines"][0]["id"]

    out = _review(client, run, _op(run, 4, "accept"), _op(run, 1, "edit", " doormen ")).json()
    d = out["review"]["decisions"]
    assert {k: (v["action"], v["text"]) for k, v in d.items()} == {f"0:{lid}:4": ("accept", "attention"),
                                                                   f"0:{lid}:1": ("edit", "doormen")}
    assert out["review"]["summary"] == {"decided": 2, "changed": 1, "flagged": 1, "flagged_decided": 1}
    assert out["final"]["0"][0][1] == "doormen"
    assert client.get(f"/api/runs/{run['id']}").json()["review"] == out["review"]      # on disk

    cleared = _review(client, run, _op(run, 1, "clear")).json()
    assert list(cleared["review"]["decisions"]) == [f"0:{lid}:4"]
    assert client.delete(f"/api/runs/{run['id']}/review").json()["review"] is None


def test_SC_008_02_ops_are_checked_before_anything_is_written(client):
    run = _run(client)
    bad = [[_op(run, 9, "accept")], [_op(run, 0, "accept", page=1)], [_op(run, 0, "burn")],
           [_op(run, 0, "edit")], [_op(run, 0, "edit", "a\nb")], [_op(run, 0, "edit", "x" * 101)],
           [_op(run, 0, "edit", "ok"), _op(run, 99, "accept")]]
    for ops in bad:
        r = _review(client, run, *ops)
        assert r.status_code == 422 and r.json()["error"], ops
    assert "no word 9 in line" in _review(client, run, *bad[0]).json()["error"]
    assert client.get(f"/api/runs/{run['id']}").json()["review"] is None             # nothing was saved


def test_SC_008_03_word_map_reproduces_the_corrected_line():
    cons = ["te", "the", "nest", "red-eyed", "emerger"]
    for corrected in ["to the next red-eyed emerger", "to the next red eyed emerger", "the nest red-eyed",
                      "and to the nest red-eyed emerger now", "x", "", "te  the   nest red-eyed emerger"]:
        m = review.word_map(cons, corrected)
        assert len(m) == len(cons)
        assert " ".join(x for x in m if x) == " ".join(corrected.split()), corrected
    assert review.word_map(cons, "to the next red eyed emerger") == ["to", "the", "next", "red eyed", "emerger"]
    assert review.word_map([], "added") == ["added"]


def test_SC_008_03_final_text_follows_decision_then_correction_then_consensus():
    w = lambda t: {"text": t, "conf": 0.5, "flagged": True}  # noqa: E731
    page = {"index": 0, "lines": [{"id": 0, "text": "te the nest", "words": [w("te"), w("the"), w("nest")]},
                                  {"id": 3, "text": "red-eyed emerger", "words": [w("red-eyed"), w("emerger")]}]}
    run = {"pages": [page], "correction": None, "review": None}
    assert review.final_lines(run, page) == ["te the nest", "red-eyed emerger"]
    run["correction"] = {"pages": {"0": ["to the next", "red eyed emerger"]}}
    assert review.final_lines(run, page) == ["to the next", "red eyed emerger"]
    review.apply(run, [{"page": 0, "line": 0, "word": 2, "action": "edit", "text": "nest"},
                       {"page": 0, "line": 3, "word": 0, "action": "edit", "text": ""},
                       {"page": 0, "line": 0, "word": 0, "action": "accept"}])
    assert review.final_lines(run, page) == ["to the nest", "emerger"]
    assert run["review"]["decisions"]["0:0:0"]["text"] == "to"          # accepting takes the LLM's reading
    assert run["final"]["0"] == [["to", "the", "nest"], ["", "emerger"]]
    assert run["review"]["summary"] == {"decided": 3, "changed": 2, "flagged": 5, "flagged_decided": 3}


def test_SC_008_04_exports_and_scores_use_the_reviewed_text(client):
    run = _run(client, ground_truth=GT)
    assert run["metrics"]["reviewed"] is None
    out = _review(client, run, _op(run, 1, "edit", ""), _op(run, 4, "accept")).json()
    assert out["metrics"]["reviewed"]["wer"] == 0.2 and out["metrics"]["consensus"]["wer"] == 0.0
    base = f"/api/runs/{run['id']}/export"
    assert client.get(f"{base}/txt").text == "The turned his attention\n"
    md = client.get(f"{base}/md").text
    assert "- Reviewed: 2 words, 1 changed (1 of 1 flagged words checked)" in md and "The turned his attention" in md
    alto = ET.fromstring(client.get(f"{base}/alto").content)
    ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    assert [s.get("CONTENT") for s in alto.findall(".//a:String", ns)] == ["The", "turned", "his", "attention"]
    assert len(alto.findall(".//a:SP", ns)) == 3
    assert client.get("/api/runs").json()[0]["reviewed"] == [1, 1]
