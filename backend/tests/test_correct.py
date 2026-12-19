import dataclasses
import json

import pytest

from docdigitize import correct as C
from docdigitize.errors import InputError
from docdigitize.model import ConsensusLine, Word


def line(i, words):
    ws = [Word(text=t, conf=0.4 if flag else 0.95, votes={"paddle": t, "crnn": alt}, support=["paddle"], flagged=flag)
          for t, flag, alt in words]
    return ConsensusLine(i, (0, 0, 1, 1), [], {}, ws, " ".join(w.text for w in ws), 0.8)


LINES = [line(0, [("te", True, "TO"), ("the", False, "THE"), ("nest", True, "NEXT")]),
         line(1, [("dark;", False, "DARK"), ("and", False, "AND")])]


def fake(monkeypatch, reply, seen=None):
    def _complete(prompt, req, image):
        if seen is not None:
            seen.append(prompt)
        return json.dumps(reply), "gemini", "test-model"
    monkeypatch.setattr(C, "_complete", _complete)


def test_SC_003_01_flagged_words_are_marked_with_alternatives():
    assert C.marked_lines(LINES) == ["⟦te|TO⟧ the ⟦nest|NEXT⟧", "dark; and"]


def test_SC_003_02_changes_to_unflagged_words_are_reverted(monkeypatch):
    fake(monkeypatch, {"lines": ["to the next", "Dark; and then"]})
    res = C.correct(LINES, C.CorrectionRequest())
    assert res["lines"] == ["to the next", "dark; and"]
    assert res["reverted"] == 2 and res["changed_words"] == 2 and res["flagged_words"] == 2


def test_SC_003_03_a_different_line_count_changes_nothing(monkeypatch):
    fake(monkeypatch, {"lines": ["to the next dark; and"]})
    res = C.correct(LINES, C.CorrectionRequest())
    assert res["lines"] == ["te the nest", "dark; and"] and not res["line_count_ok"] and res["note"]


def test_SC_003_06_free_mode_applies_everything(monkeypatch):
    fake(monkeypatch, {"lines": ["to the next", "Dark, and"]})
    res = C.correct(LINES, C.CorrectionRequest(mode="free"))
    assert res["lines"] == ["to the next", "Dark, and"] and res["reverted"] == 0


def test_SC_003_01_unresolved_markers_take_the_first_option(monkeypatch):
    fake(monkeypatch, {"lines": ["⟦te|TO⟧ the next", "dark; and"]})
    assert C.correct(LINES, C.CorrectionRequest())["lines"][0] == "te the next"


def test_SC_003_01_nothing_flagged_means_no_llm_call(monkeypatch):
    def boom(*a):
        raise AssertionError("LLM should not be called")
    monkeypatch.setattr(C, "_complete", boom)
    res = C.correct([LINES[1]], C.CorrectionRequest())
    assert res["lines"] == ["dark; and"] and res["note"]


def test_SC_003_04_gemini_key_goes_in_a_header_not_the_url(monkeypatch):
    sent = {}

    class R:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": '{"lines": ["x"]}'}]}}]}

    def post(url, headers=None, json=None, timeout=None):
        sent.update(url=url, headers=headers)
        return R()
    monkeypatch.setattr(C.httpx, "post", post)
    C._complete("p", C.CorrectionRequest(provider="gemini", api_key="secret-key-123"), None)
    assert "secret-key-123" not in sent["url"] and sent["headers"]["x-goog-api-key"] == "secret-key-123"


def test_SC_003_07_missing_key_is_a_clear_input_error(monkeypatch):
    monkeypatch.setattr(C, "settings", dataclasses.replace(C.settings, gemini_api_key=""))
    with pytest.raises(InputError, match="Gemini API key"):
        C._complete("p", C.CorrectionRequest(provider="gemini"), None)


def test_SC_003_05_openai_compatible_needs_a_model(monkeypatch):
    monkeypatch.setattr(C, "settings", dataclasses.replace(C.settings, openai_model=""))
    with pytest.raises(InputError, match="OPENAI_MODEL"):
        C._complete("p", C.CorrectionRequest(provider="openai"), None)


def test_SC_003_08_presets_change_only_the_document_description(monkeypatch):
    prompts = []
    fake(monkeypatch, {"lines": ["te the nest", "dark; and"]}, prompts)
    C.correct(LINES, C.CorrectionRequest(preset="historical"))
    assert "archaic spellings" in prompts[0] and "You may change ONLY marked words" in prompts[0]


def test_prompt_includes_votes_and_confidence_without_leaking_key(monkeypatch):
    from docdigitize.model import Hypothesis
    lines = [
        ConsensusLine(
            0,
            (0, 0, 100, 20),
            [],
            {"paddle": Hypothesis("paddle", "te the nest", 0.72), "crnn": Hypothesis("crnn", "TO THE NEXT", 0.65)},
            LINES[0].words,
            LINES[0].text,
            0.7,
        ),
        LINES[1],
    ]
    prompts = []
    fake(monkeypatch, {"lines": ["to the next", "dark; and"]}, prompts)
    C.correct(lines, C.CorrectionRequest(api_key="super-secret-xyz"))
    p = prompts[0]
    assert "Flagged word evidence:" in p
    assert "conf=0.40" in p
    assert 'paddle="te"' in p and 'crnn="TO"' in p
    assert "paddle=0.72" in p and "crnn=0.65" in p
    assert "super-secret-xyz" not in p


def test_enforce_rejects_hallucinated_paragraph_and_unrelated_word():
    para_lines, reverted = C.enforce(
        LINES,
        ["This is a completely hallucinated paragraph about something else the nest", "dark; and"],
    )
    assert para_lines == ["te the nest", "dark; and"]
    assert reverted > 0

    long_lines, reverted2 = C.enforce(
        LINES,
        ["supercalifragilisticexpialidocious the nest", "dark; and"],
    )
    assert long_lines == ["te the nest", "dark; and"]
    assert reverted2 >= 1

    unrelated_lines, reverted3 = C.enforce(
        LINES,
        ["elephant the nest", "dark; and"],
    )
    assert unrelated_lines == ["te the nest", "dark; and"]
    assert reverted3 >= 1

    ok_lines, reverted4 = C.enforce(LINES, ["to the next", "dark; and"])
    assert ok_lines == ["to the next", "dark; and"]
    assert reverted4 == 0


def test_leading_numbered_list_prefix_preserved(monkeypatch):
    list_lines = [
        line(0, [("1.", False, "1."), ("Buy", False, "BUY"), ("mllk", True, "MILK")]),
        line(1, [("2.", False, "2."), ("Call", False, "CALL"), ("Bob", False, "BOB")]),
    ]
    fake(monkeypatch, {"lines": ["1. Buy milk", "2. Call Bob"]})
    res_free = C.correct(list_lines, C.CorrectionRequest(mode="free"))
    assert res_free["lines"] == ["1. Buy milk", "2. Call Bob"]

    res_constrained = C.correct(list_lines, C.CorrectionRequest(mode="constrained"))
    assert res_constrained["lines"] == ["1. Buy milk", "2. Call Bob"]

    # Doubled echoed prefix in constrained mode strips only the prompt's line number
    fake(monkeypatch, {"lines": ["1. 1. Buy milk", "2. 2. Call Bob"]})
    res_doubled = C.correct(list_lines, C.CorrectionRequest(mode="constrained"))
    assert res_doubled["lines"] == ["1. Buy milk", "2. Call Bob"]


def test_free_mode_line_count_mismatch_keeps_consensus(monkeypatch):
    fake(monkeypatch, {"lines": ["merged into a single line"]})
    res = C.correct(LINES, C.CorrectionRequest(mode="free"))
    assert res["lines"] == ["te the nest", "dark; and"]
    assert not res["line_count_ok"]
    assert res["note"] and "not applied" in res["note"]


def test_parse_lines_guards_malformed_fallback_json():
    with pytest.raises(InputError, match="valid JSON"):
        C._parse_lines("here is output: {not: valid json} thanks")


def test_retry_backoff_on_transient_errors(monkeypatch):
    sleeps = []
    calls = []

    class Resp:
        def __init__(self, code, payload=None, headers=None):
            self.status_code = code
            self._payload = payload or {}
            self.headers = headers or {}
            self.text = json.dumps(self._payload)

        def json(self):
            return self._payload

    responses = [
        Resp(503, {"error": {"message": "busy"}}),
        Resp(429, {"error": {"message": "rate"}}, headers={"Retry-After": "0.25"}),
        Resp(200, {"candidates": [{"content": {"parts": [{"text": '{"lines": ["ok"]}'}]}}]}),
    ]

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        return responses.pop(0)

    monkeypatch.setattr(C.httpx, "post", fake_post)
    monkeypatch.setattr(C.time, "sleep", lambda s: sleeps.append(s))
    text, provider, model = C._complete("p", C.CorrectionRequest(provider="gemini", api_key="k"), None)
    assert text == '{"lines": ["ok"]}' and provider == "gemini"
    assert len(calls) == 3
    assert sleeps == [0.5, 0.25]


def test_retry_stops_on_non_retryable_status(monkeypatch):
    calls = []
    sleeps = []

    class Resp:
        status_code = 400
        headers = {}
        text = '{"error": {"message": "bad request"}}'

        def json(self):
            return {"error": {"message": "bad request"}}

    monkeypatch.setattr(C.httpx, "post", lambda *a, **k: calls.append(1) or Resp())
    monkeypatch.setattr(C.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(InputError, match="HTTP 400"):
        C._complete("p", C.CorrectionRequest(provider="gemini", api_key="k"), None)
    assert len(calls) == 1 and sleeps == []


def test_complete_rejects_model_path_traversal():
    for bad in ("../secret", "models/../../x", "bad?q=1", "bad#frag", "org/model"):
        with pytest.raises(InputError, match="Invalid model name"):
            C._complete("p", C.CorrectionRequest(provider="gemini", api_key="k", model=bad), None)


def test_replacement_is_plausible_short_swaps_voted_and_stutter():
    # Classic short OCR swaps without shared characters are allowed.
    assert C._replacement_is_plausible(["1"], ["I"], set())
    assert C._replacement_is_plausible(["rn"], ["m"], set())
    assert C._replacement_is_plausible(["cl"], ["d"], set())
    # Engine-voted replacements bypass strict length/word-count caps.
    assert C._replacement_is_plausible(["at"], ["attention"], {"at", "attention"})
    assert C._replacement_is_plausible(["intheway"], ["in", "the", "way"], {"intheway", "in the way"})
    # Stuttered duplicates are rejected unless voted as a multi-token span.
    assert not C._replacement_is_plausible(["the"], ["to", "to"], {"the", "to"})


def test_retry_delay_guards_non_finite_and_read_timeout_does_not_retry(monkeypatch):
    class Resp:
        headers = {"Retry-After": "nan"}

    assert C._retry_delay(0, Resp()) == 0.5
    assert C._retry_delay(1, Resp()) == 1.0

    calls = []

    def raise_read_timeout(*_a, **_k):
        calls.append(1)
        raise C.httpx.ReadTimeout("timed out")

    monkeypatch.setattr(C.httpx, "post", raise_read_timeout)
    with pytest.raises(InputError, match="timed out"):
        C._complete("p", C.CorrectionRequest(provider="gemini", api_key="k"), None)
    assert len(calls) == 1
