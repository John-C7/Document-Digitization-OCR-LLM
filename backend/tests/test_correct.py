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
