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


def test_disabled_mode_skips_llm_and_returns_audit(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("LLM must not be called in disabled mode")

    monkeypatch.setattr(C, "_complete", boom)
    res = C.correct(LINES, C.CorrectionRequest(mode="disabled"))
    assert res["mode"] == "disabled"
    assert res["provider"] is None and res["model"] is None
    assert res["lines"] == ["te the nest", "dark; and"]
    assert res["reverted"] == 0 and res["changed_words"] == 0
    assert res["audit"] == [] and res["rejected_reasons"] == {}
    assert res["strategy"] == "default"
    assert res["note"] == "Correction disabled."


def test_enforce_with_audit_schema_provenance_and_no_k_leak(monkeypatch):
    fake(monkeypatch, {"lines": ["to the next", "Dark; and extra"]})
    res = C.correct(LINES, C.CorrectionRequest(mode="constrained"))
    assert res["lines"] == ["to the next", "dark; and"]
    assert res["strategy"] == "default"
    assert res["rejected_reasons"]["unflagged_word"] == 1
    assert res["rejected_reasons"]["unauthorized_insertion"] == 1
    assert len(res["audit"]) >= 4

    expected_keys = {
        "word_id",
        "line_id",
        "word_index",
        "original",
        "alternatives",
        "suggested",
        "applied",
        "source",
        "provider",
        "model",
        "correction_conf",
        "ocr_conf",
        "status",
        "rejection_reason",
    }
    for entry in res["audit"]:
        assert set(entry.keys()) == expected_keys
        assert entry["source"] == "llm"
        assert entry["provider"] == "gemini"
        assert entry["model"] == "test-model"
        assert entry["correction_conf"] is None
        assert isinstance(entry["ocr_conf"], float)
        assert entry["status"] in ("accepted", "rejected", "unchanged", "pending_review")

    # Verify the default audit keys, statuses, reasons, and strategy contain no lowercase 'k'.
    k_checked = {
        "audit": res["audit"],
        "rejected_reasons": res["rejected_reasons"],
        "strategy": res["strategy"],
        "mode": res["mode"],
        "note": res["note"],
    }
    # Strip dynamic text payloads (original/alternatives/suggested/applied) which can hold document words like "dark;".
    sanitized_audit = [
        {k: v for k, v in e.items() if k not in ("original", "alternatives", "suggested", "applied")}
        for e in k_checked["audit"]
    ]
    dumped = json.dumps({**k_checked, "audit": sanitized_audit}).replace('"k', "")
    assert "k" not in dumped


def test_locked_words_protected_in_constrained_and_free_modes(monkeypatch):
    fake(monkeypatch, {"lines": ["to the next", "dark; and"]})
    res_c = C.correct(LINES, C.CorrectionRequest(mode="constrained", locked_words={(0, 0)}))
    assert res_c["lines"] == ["te the next", "dark; and"]
    assert res_c["rejected_reasons"]["human_reviewed"] == 1
    locked_entry = next(e for e in res_c["audit"] if e["line_id"] == 0 and e["word_index"] == 0)
    assert locked_entry["status"] == "rejected"
    assert locked_entry["rejection_reason"] == "human_reviewed"

    # Free mode also protects locked words from replace and delete.
    fake(monkeypatch, {"lines": ["to the", "Dark; and"]})
    res_f = C.correct(LINES, C.CorrectionRequest(mode="free", locked_words={(0, 2), (1, 0)}))
    assert res_f["lines"] == ["to the nest", "dark; and"]
    assert res_f["rejected_reasons"]["human_reviewed"] == 2
    assert res_f["reverted"] == 2


def test_number_date_and_proper_noun_safeguards():
    lines_num = [
        line(0, [("2024-01-15", True, "2024-01-15"), ("total", False, "total"), ("10O", True, "10O")]),
    ]
    out, reverted, audit = C.enforce_with_audit(
        lines_num,
        ["2025-01-15 total 100"],
        provider="gemini",
        model="m",
    )
    # 2024->2025 is rejected; 10O->100 is an OCR O/0 confusion and is allowed.
    assert out == ["2024-01-15 total 100"]
    assert reverted == 1
    date_entry = next(e for e in audit if e["word_index"] == 0)
    amt_entry = next(e for e in audit if e["word_index"] == 2)
    assert date_entry["rejection_reason"] == "number_or_date_protected"
    assert amt_entry["status"] == "accepted"

    lines_pn = [
        line(0, [("Visit", False, "Visit"), ("London", True, "London"), ("soon", False, "soon")]),
    ]
    out_pn, rev_pn, audit_pn = C.enforce_with_audit(
        lines_pn,
        ["Visit Lisbon soon"],
        provider="gemini",
        model="m",
    )
    assert out_pn == ["Visit London soon"]
    assert rev_pn == 1
    pn_entry = next(e for e in audit_pn if e["word_index"] == 1)
    assert pn_entry["rejection_reason"] == "proper_noun_protected"


def test_votes_only_strategy_rejects_non_voted_changes(monkeypatch):
    fake(monkeypatch, {"lines": ["ta the NEXT", "dark; and"]})
    res = C.correct(LINES, C.CorrectionRequest(mode="constrained", strategy="votes_only"))
    assert res["lines"] == ["te the NEXT", "dark; and"]
    assert res["strategy"] == "votes_only"
    assert res["rejected_reasons"]["not_in_ocr_votes"] == 1
    assert any(
        e["word_index"] == 0 and e["rejection_reason"] == "not_in_ocr_votes"
        for e in res["audit"]
    )


def test_complete_privacy_retries_timeout_and_truncation(monkeypatch):
    with pytest.raises(InputError, match="local-only"):
        C._complete("p", C.CorrectionRequest(provider="gemini", api_key="secret-1234", local_only=True), None)

    with pytest.raises(InputError, match="consent"):
        C._complete("p", C.CorrectionRequest(provider="gemini", api_key="secret-1234", cloud_consent=False), None)

    calls = []
    seen_timeouts = []

    class Resp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload
            self.headers = {}
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def retry_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        seen_timeouts.append(timeout)
        return Resp(503, {"error": {"message": "key secret-1234 failed"}})

    monkeypatch.setattr(C.httpx, "post", retry_post)
    monkeypatch.setattr(C.time, "sleep", lambda _s: None)
    with pytest.raises(InputError) as exc:
        C._complete(
            "p",
            C.CorrectionRequest(provider="gemini", api_key="secret-1234", max_retries=1, timeout_s=7.5),
            None,
        )
    assert len(calls) == 2
    assert seen_timeouts == [7.5, 7.5]
    assert "secret-1234" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)

    # Truncated Gemini finishReason
    monkeypatch.setattr(
        C.httpx,
        "post",
        lambda *a, **k: Resp(200, {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"lines": ["a'}]}}]}),
    )
    with pytest.raises(InputError, match="truncated"):
        C._complete("p", C.CorrectionRequest(provider="gemini", api_key="secret-1234"), None)

    # Truncated OpenAI finish_reason
    monkeypatch.setattr(
        C,
        "settings",
        dataclasses.replace(C.settings, openai_base_url="http://localhost:11434/v1", openai_model="llama3"),
    )
    client_kwargs = []

    class FakeClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def post(self, *_a, **_k):
            return Resp(200, {"choices": [{"finish_reason": "length", "message": {"content": '{"lines": ["a'}}]})

    monkeypatch.setattr(C.httpx, "Client", FakeClient)
    with pytest.raises(InputError, match="truncated"):
        C._complete("p", C.CorrectionRequest(provider="openai", local_only=True), None)
    assert client_kwargs == [{"trust_env": False, "follow_redirects": False}]

    # Truncated raw JSON parser check
    with pytest.raises(InputError, match="truncated"):
        C._parse_lines('{"lines": ["hello world')
    with pytest.raises(InputError, match="truncated"):
        C._parse_lines('{"lines": ["hello"]')


def test_error_message_handles_non_dict_bodies_and_redacts():
    class Resp:
        def __init__(self, payload, text):
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    assert "str-err" in C._error_message(Resp({"error": "str-err"}, "raw"))
    assert "raw-none" in C._error_message(Resp({"error": None}, "raw-none"))
    assert "raw-list" in C._error_message(Resp([{"error": 1}], "raw-list"))
    redacted = C._error_message(Resp({"error": "x-goog-api-key: mysecretvalue999"}, "raw"))
    assert "mysecretvalue999" not in redacted
    assert "[REDACTED]" in redacted


def test_safe_timeout_rejects_non_finite_and_out_of_range():
    assert C._safe_timeout(float("nan"), 60.0) == 60.0
    assert C._safe_timeout(float("inf"), 60.0) == 60.0
    assert C._safe_timeout(0.0, 60.0) == 60.0
    assert C._safe_timeout(-1.0, 60.0) == 60.0
    assert C._safe_timeout(301.0, 60.0) == 60.0
    assert C._safe_timeout(True, 60.0) == 60.0
    assert C._safe_timeout(15.0, 60.0) == 15.0


def test_connect_error_strips_userinfo_query_and_fragment_from_base_url(monkeypatch):
    monkeypatch.setattr(
        C,
        "settings",
        dataclasses.replace(
            C.settings,
            openai_base_url="http://user:topsecret@localhost:11434/v1?api_key=qsecret#frag",
            openai_model="llama3",
        ),
    )

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def post(self, *_a, **_k):
            raise C.httpx.ConnectError("refused")

    monkeypatch.setattr(C.httpx, "Client", FakeClient)
    with pytest.raises(InputError) as exc:
        C._complete("p", C.CorrectionRequest(provider="openai", local_only=True), None)
    msg = str(exc.value)
    assert "http://localhost:11434" in msg
    assert "user" not in msg
    assert "topsecret" not in msg
    assert "qsecret" not in msg
    assert "frag" not in msg


def test_span_votes_and_alts_isolates_multiword_votes():
    w0 = Word(text="foo", conf=0.4, votes={"paddle": "foo", "crnn": "f00", "easyocr": "fooo"}, support=["paddle"], flagged=True)
    w1 = Word(text="bar", conf=0.4, votes={"paddle": "bar", "crnn": None, "easyocr": "barr"}, support=["paddle"], flagged=True)
    votes, alts = C._span_votes_and_alts([w0, w1], "foo bar")
    assert votes == {"foo bar", "fooo barr"}
    assert "foo" not in votes
    assert "f00" not in votes
    assert alts == ["fooo barr"]


def test_number_protection_decimals_signs_fractions_and_digit_to_letter():
    assert C._is_number_or_date_change_rejected(["2024"], ["ZOZ4"], {"2024"}) is True
    assert C._is_number_or_date_change_rejected(["10O"], ["100"], {"10o"}) is False
    assert C._is_number_or_date_change_rejected(["1.O"], ["1.0"], {"1.o"}) is False
    assert C._is_number_or_date_change_rejected(["$10.50"], ["10.50"], {"$10.50"}) is True
    assert C._is_number_or_date_change_rejected(["$10.50"], ["$1050"], {"$10.50"}) is True
    assert C._is_number_or_date_change_rejected(["-10"], ["10"], {"-10"}) is True
    assert C._is_number_or_date_change_rejected(["+5"], ["5"], {"+5"}) is True
    assert C._is_number_or_date_change_rejected(["1/2"], ["12"], {"1/2"}) is True
    assert C._is_number_or_date_change_rejected(["hello"], ["h3llo"], {"hello"}) is True
    assert C._is_number_or_date_change_rejected(["hello"], ["h3llo"], {"hello", "h3llo"}) is False


def test_proper_noun_protection_on_delete_lowercasing_and_multiword_replace():
    # Delete mid-sentence proper noun is rejected.
    pn_del_line = [
        ConsensusLine(
            0, (0, 0, 10, 10), [], {},
            [
                Word(text="Visit", conf=0.95, votes={"paddle": "Visit", "crnn": "Visit"}, support=["paddle"], flagged=False),
                Word(text="London", conf=0.40, votes={"paddle": "London", "crnn": None}, support=["paddle"], flagged=True),
                Word(text="soon", conf=0.95, votes={"paddle": "soon", "crnn": "soon"}, support=["paddle"], flagged=False),
            ],
            "Visit London soon",
            0.7,
        )
    ]
    out, rev, audit = C.enforce_with_audit(pn_del_line, ["Visit soon"], strategy="votes_only")
    assert out == ["Visit London soon"]
    assert rev == 1
    assert audit[0]["rejection_reason"] == "proper_noun_protected"

    # Lowercasing a proper noun without exact-case vote is rejected.
    pn_case_line = [
        ConsensusLine(
            0, (0, 0, 10, 10), [], {},
            [
                Word(text="Visit", conf=0.95, votes={"paddle": "Visit", "crnn": "Visit"}, support=["paddle"], flagged=False),
                Word(text="London", conf=0.40, votes={"paddle": "London", "crnn": "London"}, support=["paddle"], flagged=True),
            ],
            "Visit London",
            0.7,
        )
    ]
    out2, rev2, audit2 = C.enforce_with_audit(pn_case_line, ["Visit london"])
    assert out2 == ["Visit London"]
    assert rev2 == 1
    assert audit2[0]["rejection_reason"] == "proper_noun_protected"

    # Multi-word replace with mid-sentence proper noun change is rejected.
    mw_line = [
        ConsensusLine(
            0, (0, 0, 10, 10), [], {},
            [
                Word(text="Visit", conf=0.95, votes={"paddle": "Visit", "crnn": "Visit"}, support=["paddle"], flagged=False),
                Word(text="London", conf=0.40, votes={"paddle": "London", "crnn": "London"}, support=["paddle"], flagged=True),
                Word(text="City", conf=0.40, votes={"paddle": "City", "crnn": "City"}, support=["paddle"], flagged=True),
            ],
            "Visit London City",
            0.6,
        )
    ]
    out3, rev3, audit3 = C.enforce_with_audit(mw_line, ["Visit Paris Town"])
    assert out3 == ["Visit London City"]
    assert rev3 == 2
    assert audit3[0]["rejection_reason"] == "proper_noun_protected"


def test_votes_only_multiword_delete_requires_all_words_nullable():
    mw_line = [
        ConsensusLine(
            0, (0, 0, 10, 10), [], {},
            [
                Word(text="Keep", conf=0.95, votes={"paddle": "Keep", "crnn": "Keep"}, support=["paddle"], flagged=False),
                Word(text="um", conf=0.40, votes={"paddle": "um", "crnn": None}, support=["paddle"], flagged=True),
                Word(text="er", conf=0.40, votes={"paddle": "er", "crnn": "or"}, support=["paddle"], flagged=True),
            ],
            "Keep um er",
            0.6,
        )
    ]
    out, rev, audit = C.enforce_with_audit(mw_line, ["Keep"], strategy="votes_only")
    assert out == ["Keep um er"]
    assert rev == 2
    assert all(e["rejection_reason"] == "not_in_ocr_votes" for e in audit)

    # When every word has a None vote, deletion is allowed.
    mw_line[0].words[2].votes["crnn"] = None
    out2, rev2, audit2 = C.enforce_with_audit(mw_line, ["Keep"], strategy="votes_only")
    assert out2 == ["Keep"]
    assert rev2 == 0
    assert all(e["status"] == "accepted" for e in audit2)


def test_insert_audit_entry_uses_distinct_word_id():
    out_c, rev_c, audit_c = C.enforce_with_audit([LINES[1]], ["dark; extra and"])
    assert out_c == ["dark; and"]
    assert rev_c == 1
    assert audit_c[0]["word_id"] == "line_1_ins_1"

    out_f, rev_f, audit_f = C._apply_free_mode([LINES[1]], ["dark; extra and"])
    assert out_f == ["dark; extra and"]
    assert rev_f == 0
    assert audit_f[0]["word_id"] == "line_1_ins_1"


def test_complete_rejects_malformed_provider_json_shapes(monkeypatch):
    class Resp:
        status_code = 200
        headers = {}
        text = ""

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    for bad in (
        [],
        {"candidates": None},
        {"candidates": [None]},
        {"candidates": [{"content": {"parts": "oops"}}]},
        {"candidates": [{"content": {"parts": [{"text": 123}]}}]},
    ):
        monkeypatch.setattr(C.httpx, "post", lambda *_a, _b=bad, **_k: Resp(_b))
        with pytest.raises(InputError):
            C._complete("p", C.CorrectionRequest(provider="gemini", api_key="k"), None)

    monkeypatch.setattr(
        C,
        "settings",
        dataclasses.replace(C.settings, openai_base_url="http://localhost:11434/v1", openai_model="llama3"),
    )
    for bad in (
        [],
        {"choices": []},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"content": None}}]},
    ):
        class FakeClient:
            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def post(self, *_a, _b=bad, **_k):
                return Resp(_b)

        monkeypatch.setattr(C.httpx, "Client", FakeClient)
        with pytest.raises(InputError):
            C._complete("p", C.CorrectionRequest(provider="openai", local_only=True), None)


def test_complete_normalizes_provider_and_base_url_whitespace(monkeypatch):
    monkeypatch.setattr(
        C,
        "settings",
        dataclasses.replace(C.settings, openai_base_url="  http://localhost:11434/v1  ", openai_model="llama3"),
    )
    seen_urls = []

    class Resp:
        status_code = 200
        headers = {}
        text = "{}"

        def json(self):
            return {"choices": [{"finish_reason": "stop", "message": {"content": '{"lines": ["ok"]}'}}]}

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def post(self, url, **_k):
            seen_urls.append(url)
            return Resp()

    monkeypatch.setattr(C.httpx, "Client", FakeClient)
    text, provider, model = C._complete("p", C.CorrectionRequest(provider="  OpenAI ", local_only=True), None)
    assert text == '{"lines": ["ok"]}'
    assert provider == "openai"
    assert model == "llama3"
    assert seen_urls == ["http://localhost:11434/v1/chat/completions"]
