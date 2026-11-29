"""Spec 009: runs have an id from the first event, can be cancelled on the server, and are listed
while they run or wait. A gated fake engine holds a run in its read until the test lets it go."""
import json
import threading
import time

from conftest import FakeEngine

from docdigitize import engines


class Gated(FakeEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.entered, self.gate = threading.Event(), threading.Event()

    def _read(self, prep, lines):
        self.entered.set()
        self.gate.wait(10)
        return super()._read(prep, lines)


def _gate(monkeypatch) -> Gated:
    g = Gated("paddle", ["The doorman turned his attentian"])
    monkeypatch.setitem(engines.REGISTRY, "paddle", g)
    return g


def _start(client, out: dict, key: str) -> threading.Thread:
    def go():
        out[key] = client.post("/api/runs?stream=1", data={"sample_id": "sample_2_line"})
    t = threading.Thread(target=go)
    t.start()
    return t


def _events(resp) -> list[dict]:
    return [json.loads(x) for x in resp.text.strip().split("\n")]


def _wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_SC_009_01_the_first_event_names_the_run(client):
    events = _events(client.post("/api/runs?stream=1", data={"sample_id": "sample_2_line"}))
    assert events[0] == {"type": "accepted", "run_id": events[-1]["run"]["id"]}
    assert events[1]["stage"] == "queued" and events[-1]["type"] == "result"
    assert client.get("/api/runs/active").json() == []


def test_SC_009_02_cancel_stops_a_running_run_and_saves_nothing(client, monkeypatch):
    gate, out = _gate(monkeypatch), {}
    t = _start(client, out, "a")
    assert gate.entered.wait(10)
    [job] = client.get("/api/runs/active").json()
    assert job["state"] == "running" and job["stage"].startswith("read:") and job["name"] == "Single cursive line"
    assert client.post(f"/api/runs/{job['run_id']}/cancel").status_code == 202
    gate.gate.set()
    t.join(10)
    events = _events(out["a"])
    assert events[-1] == {"type": "cancelled", "run_id": job["run_id"]}
    assert ("rover", "start") not in [(e.get("stage"), e.get("status")) for e in events]
    assert client.get("/api/runs").json() == [] and client.get("/api/runs/active").json() == []
    r = client.post(f"/api/runs/{job['run_id']}/cancel")
    assert r.status_code == 404 and r.json()["error"]


def test_SC_009_03_waiting_runs_are_listed_and_cancelled_before_they_start(client, monkeypatch):
    gate, out = _gate(monkeypatch), {}
    ta = _start(client, out, "a")
    assert gate.entered.wait(10)
    tb = _start(client, out, "b")
    jobs = _wait_for(lambda: (j if len(j := client.get("/api/runs/active").json()) == 2 else None))
    assert [j["state"] for j in jobs] == ["running", "waiting"] and jobs[1]["stage"] == "queued"
    assert jobs[1]["pages"] == 1
    assert client.post(f"/api/runs/{jobs[1]['run_id']}/cancel").status_code == 202
    tb.join(10)
    b = _events(out["b"])
    assert [e["type"] for e in b] == ["accepted", "cancelled"]          # never started: no progress at all
    gate.gate.set()
    ta.join(10)
    a = _events(out["a"])
    assert a[-1]["type"] == "result" and [r["id"] for r in client.get("/api/runs").json()] == [a[-1]["run"]["id"]]
