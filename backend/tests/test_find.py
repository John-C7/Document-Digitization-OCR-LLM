"""Spec 010: searching run history by its final text, with a snippet."""
import json

from docdigitize import find


def _run(client):
    return client.post("/api/runs", data={"sample_id": "sample_2_line",
                                          "options": json.dumps({"weights": {"tesseract": 0}})}).json()


def test_SC_010_01_history_search_matches_final_text_with_a_snippet(client):
    a, b = _run(client), _run(client)
    lid = a["pages"][0]["lines"][0]["id"]
    client.post(f"/api/runs/{a['id']}/review",
                json={"ops": [{"page": 0, "line": lid, "word": 3, "action": "edit", "text": "Statión’s"}]})
    hits = client.get("/api/runs", params={"q": "STATION'S"}).json()
    assert [h["id"] for h in hits] == [a["id"]]
    assert hits[0]["match"] == {"before": "The doorman turned ", "hit": "Statión’s", "after": " attention"}
    assert hits[0]["hits"] == 1
    assert {h["id"] for h in client.get("/api/runs", params={"q": "  doorman "}).json()} == {a["id"], b["id"]}
    assert len(client.get("/api/runs").json()) == 2 and "match" not in client.get("/api/runs").json()[0]
    assert client.get("/api/runs", params={"q": "nowhere"}).json() == []
    r = client.get("/api/runs", params={"q": "x" * 101})
    assert r.status_code == 422 and r.json()["error"]


def test_SC_010_01_snippets_are_trimmed_to_words_and_count_every_hit():
    text = ("one two three " * 20) + "the station\n\nand the Station again " + ("four five six " * 20)
    s = find.search(text, "station")
    assert s["hits"] == 2 and s["match"]["hit"] == "station"
    snippet = s["match"]["before"] + s["match"]["hit"] + s["match"]["after"]
    assert len(snippet) <= find.SNIPPET + 2 and snippet.startswith("…") and snippet.endswith("…")
    assert "\n" not in snippet and not s["match"]["before"].startswith("… ")
    assert find.search("Straße", "STRASSE")["match"]["hit"] == "Straße"
    assert find.search("abc", "") is None
