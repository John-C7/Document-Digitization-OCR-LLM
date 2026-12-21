import copy
import dataclasses
import json

import numpy as np
import pytest

from docdigitize import vlm as V
from docdigitize.errors import InputError
from docdigitize.model import ConsensusLine, Word


def _word(
    text: str,
    conf: float,
    *,
    votes: dict[str, str | None] | None = None,
    box: tuple[int, int, int, int] | None = (10, 10, 50, 30),
    flagged: bool = False,
    risk_score: float = 0.0,
) -> Word:
    return Word(
        text=text,
        conf=conf,
        votes=votes if votes is not None else {"paddle": text},
        support=["paddle"],
        box=box,
        flagged=flagged,
        risk_score=risk_score,
    )


def _line(
    line_id: int,
    words: list[Word],
    *,
    box: tuple[int, int, int, int] = (0, 0, 200, 40),
    conf: float = 0.8,
) -> ConsensusLine:
    return ConsensusLine(
        id=line_id,
        box=box,
        quad=[],
        hypotheses={},
        words=words,
        text=" ".join(w.text for w in words),
        conf=conf,
    )


def _blank_page(h: int = 120, w: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


def test_is_cloud_provider_classification():
    assert V.is_cloud_provider("gemini") is True
    assert V.is_cloud_provider("gemini", "http://localhost:11434/v1") is True
    assert V.is_cloud_provider("openai", "http://localhost:11434/v1") is False
    assert V.is_cloud_provider("openai", "http://127.0.0.1:8080/v1") is False
    assert V.is_cloud_provider("openai", "http://[::1]:11434/v1") is False
    assert V.is_cloud_provider("openai", "https://api.openai.com/v1") is True
    assert V.is_cloud_provider("openai", "") is True
    assert V.is_cloud_provider("openai", "localhost:11434/v1") is True
    assert V.is_cloud_provider("openai", "http://[::1") is True
    assert V.is_cloud_provider("unknown", "http://localhost:11434/v1") is True


def test_classify_region_tier_all_branches():
    policy = V.FallbackPolicy(tier_normal_min_conf=0.75, tier_vlm_below_conf=0.50, min_risk_score=0.55)
    assert V.classify_region_tier(0.90, policy=policy) == "ensemble"
    assert V.classify_region_tier(0.65, policy=policy) == "contextual"
    assert V.classify_region_tier(0.85, flagged=True, policy=policy) == "contextual"
    assert V.classify_region_tier(0.49, policy=policy) == "vlm_fallback"
    assert V.classify_region_tier(0.80, risk_score=0.55, policy=policy) == "vlm_fallback"
    assert V.classify_region_tier(0.30, vlm_attempted=True, vlm_accepted=True, policy=policy) == "vlm_accepted"
    assert V.classify_region_tier(0.30, vlm_attempted=True, vlm_accepted=False, policy=policy) == "human_review"


def test_select_difficult_regions_grouping_ordering_capping_and_boxes():
    line0 = _line(
        0,
        [
            _word(
                "flrst",
                0.42,
                votes={"paddle": "flrst", "crnn": "first", "tesseract": "FIRST", "easyocr": "f1rst"},
                box=(10, 10, 40, 30),
                flagged=True,
                risk_score=0.30,
            ),
            _word(
                "w0rd",
                0.40,
                votes={"paddle": "w0rd", "crnn": "word", "tesseract": "WORD"},
                box=(45, 8, 90, 32),
                flagged=True,
                risk_score=0.60,
            ),
            _word("ok", 0.95, box=(95, 10, 120, 30)),
            _word("highrisk", 0.80, box=None, risk_score=0.90),
        ],
        box=(5, 5, 190, 38),
        conf=0.60,
    )
    # No individually eligible words, but line.conf < tier_vlm_below_conf -> full-line fallback.
    line1 = _line(
        1,
        [
            _word("alpha", 0.65, votes={"paddle": "alpha", "crnn": "alpa"}, box=(10, 50, 50, 70)),
            _word("beta", 0.66, votes={"paddle": "beta", "crnn": "bela"}, box=(55, 50, 95, 70)),
        ],
        box=(8, 48, 100, 72),
        conf=0.45,
    )
    line2 = _line(
        2,
        [_word("clean", 0.92, box=(10, 85, 60, 105))],
        box=(8, 82, 65, 108),
        conf=0.92,
    )

    policy = V.FallbackPolicy(max_crops_per_page=2)
    selected = V.select_difficult_regions([line0, line1, line2], policy)
    assert len(selected) == 2
    # Highest risk_score first (line0 word 3), then contiguous span (line0 words 0..1).
    assert selected[0].region_id == "line_0_w3"
    assert selected[0].risk_score == 0.90
    assert selected[0].box == line0.box  # missing word box falls back to line.box
    assert selected[1].region_id == "line_0_w0_1"
    assert selected[1].box == (10, 8, 90, 32)  # union of word boxes
    assert selected[1].ocr_conf == 0.40
    assert selected[1].alternatives == ["first word", "f1rst"]

    # Full-line fallback appears when cap allows all 3.
    all_regions = V.select_difficult_regions([line0, line1, line2], V.FallbackPolicy(max_crops_per_page=10))
    assert len(all_regions) == 3
    assert all_regions[2].region_id == "line_1_line"
    assert all_regions[2].word_indices == [0, 1]
    assert all_regions[2].alternatives == ["alpa bela"]


def test_crop_region_jpeg_clamping_and_errors():
    page = _blank_page(h=50, w=80)
    jpeg = V.crop_region_jpeg(page, (-5, -5, 20, 15), pad=8)
    assert jpeg.startswith(b"\xff\xd8")

    with pytest.raises(InputError, match="empty page"):
        V.crop_region_jpeg(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 10, 10))
    with pytest.raises(InputError, match="degenerate"):
        V.crop_region_jpeg(page, (10, 10, 10, 20))
    with pytest.raises(InputError, match="empty after clamping"):
        V.crop_region_jpeg(page, (200, 200, 220, 220), pad=4)


def test_validate_vlm_response_rules():
    assert V.validate_vlm_response("tezt", ["text"], "text", confidence=0.88) == (True, None)
    assert V.validate_vlm_response("at", ["attention"], "attention", confidence=0.9) == (True, None)
    assert V.validate_vlm_response("word", [], "word") == (True, None)

    assert V.validate_vlm_response("word", [], "")[0] is False
    assert V.validate_vlm_response("word", [], "   ")[0] is False
    assert V.validate_vlm_response("word", [], "word\nnext")[1] == "control_characters"
    assert V.validate_vlm_response("word", [], "word\r")[1] == "control_characters"
    assert V.validate_vlm_response("word", [], "word\x00")[1] == "control_characters"
    assert V.validate_vlm_response("word", [], "This is a completely hallucinated sentence")[1] == "hallucinated_prose"
    assert V.validate_vlm_response("word", [], "supercalifragilistic")[1] == "length_divergence"
    assert V.validate_vlm_response("invoice", [], "banana")[1] == "low_similarity"
    assert V.validate_vlm_response("word", [], "word", confidence=1.5)[1] == "invalid_confidence"
    assert V.validate_vlm_response("word", [], "word", confidence=float("nan"))[1] == "invalid_confidence"
    assert V.validate_vlm_response("word", [], "word", confidence=-0.1)[1] == "invalid_confidence"
    assert V.validate_vlm_response("word", [], "word", confidence=True)[1] == "invalid_confidence"


def test_run_selective_vlm_privacy_guards():
    lines = [_line(0, [_word("mllk", 0.30, box=(10, 10, 60, 30), flagged=True, risk_score=0.8)])]
    page = _blank_page()

    with pytest.raises(InputError, match="local-only"):
        V.run_selective_vlm(
            lines,
            page,
            V.FallbackPolicy(provider="gemini", local_only=True, cloud_consent=True),
            api_key="secret-key-1234",
        )

    with pytest.raises(InputError, match="consent"):
        V.run_selective_vlm(
            lines,
            page,
            V.FallbackPolicy(provider="gemini", local_only=False, cloud_consent=False),
            api_key="secret-key-1234",
        )


def test_run_selective_vlm_no_eligible_regions_skips_transport():
    lines = [_line(0, [_word("clear", 0.95, box=(10, 10, 60, 30))])]

    def boom(*_args):
        raise AssertionError("transport should not be called")

    res = V.run_selective_vlm(
        lines,
        _blank_page(),
        V.FallbackPolicy(provider="gemini", cloud_consent=True),
        transport=boom,
    )
    assert res.regions == []
    assert res.usage.requests == 0
    assert res.skipped_regions == 0
    assert res.notes


def test_run_selective_vlm_gemini_header_isolation_redaction_cost_and_immutability():
    lines = [
        _line(
            0,
            [_word("mllk", 0.30, votes={"paddle": "mllk", "crnn": "milk"}, box=(10, 10, 60, 30), flagged=True, risk_score=0.9)],
        ),
        _line(
            1,
            [_word("br0wn", 0.32, votes={"paddle": "br0wn", "crnn": "brown"}, box=(10, 50, 70, 70), flagged=True, risk_score=0.8)],
        ),
        _line(
            2,
            [_word("skipped", 0.35, box=(10, 85, 80, 105), flagged=True, risk_score=0.7)],
        ),
    ]
    before = copy.deepcopy(lines)
    sent: list[dict] = []
    secret = "gemini-secret-token-999"

    def fake_transport(provider, url, headers, body, timeout):
        sent.append({"provider": provider, "url": url, "headers": headers, "body": body, "timeout": timeout})
        if len(sent) == 1:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '```json\n{"text": "milk", "confidence": 0.92, "reasoning": "clear dot on i"}\n```'}
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
            }
        raise RuntimeError(f"upstream failed with key {secret}")

    policy = V.FallbackPolicy(
        provider="gemini",
        model="gemini-2.5-flash",
        cloud_consent=True,
        max_crops_per_page=2,
        cost_per_1k_input_tokens=0.001,
        cost_per_1k_output_tokens=0.002,
        cost_per_image=0.0005,
    )
    result = V.run_selective_vlm(lines, _blank_page(), policy, api_key=secret, transport=fake_transport)

    # Input lines are never mutated.
    assert lines == before
    assert result.skipped_regions == 1
    assert len(result.regions) == 2

    # Key only in header, never in URL or serialized result.
    assert all(secret not in call["url"] for call in sent)
    assert all(call["headers"]["x-goog-api-key"] == secret for call in sent)

    r0, r1 = result.regions
    assert r0.accepted is True
    assert r0.suggested_text == "milk"
    assert r0.final_tier == "vlm_accepted"
    assert r0.vlm_conf == 0.92
    assert r0.reasoning == "clear dot on i"

    assert r1.accepted is False
    assert r1.final_tier == "human_review"
    assert r1.rejection_reason == "error"
    assert r1.error is not None
    assert secret not in r1.error
    assert "[REDACTED]" in r1.error

    # Cost and usage summary
    assert result.usage.requests == 2
    assert result.usage.crops_sent == 2
    assert result.usage.succeeded == 1
    assert result.usage.failed == 1
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 20
    expected_cost = round((100 / 1000) * 0.001 + (20 / 1000) * 0.002 + 2 * 0.0005, 8)
    assert result.usage.estimated_cost_usd == expected_cost

    serialized = V.vlm_result_to_dict(result)
    dumped = json.dumps(serialized)
    assert secret not in dumped
    assert isinstance(serialized["regions"][0]["box"], list)


def test_run_selective_vlm_local_openai_and_truncation(monkeypatch):
    monkeypatch.setattr(V, "settings", dataclasses.replace(V.settings, openai_base_url="http://localhost:11434/v1"))
    lines = [_line(0, [_word("helo", 0.35, box=(10, 10, 60, 30), flagged=True, risk_score=0.8)])]

    def fake_truncated(provider, url, headers, body, timeout):
        assert provider == "openai"
        assert url == "http://localhost:11434/v1/chat/completions"
        return {
            "choices": [{"finish_reason": "length", "message": {"content": '{"text": "hel'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        }

    # Loopback OpenAI-compatible provider works with local_only=True and cloud_consent=False.
    res = V.run_selective_vlm(
        lines,
        _blank_page(),
        V.FallbackPolicy(provider="openai", model="llava", local_only=True, cloud_consent=False),
        transport=fake_truncated,
    )
    assert len(res.regions) == 1
    assert res.regions[0].accepted is False
    assert res.regions[0].final_tier == "human_review"
    assert res.regions[0].error is not None and "truncated" in res.regions[0].error


def test_run_selective_vlm_default_http_retries_and_missing_key(monkeypatch):
    monkeypatch.setattr(V, "settings", dataclasses.replace(V.settings, gemini_api_key=""))
    lines = [_line(0, [_word("te", 0.30, box=(10, 10, 40, 30), flagged=True, risk_score=0.8)])]

    with pytest.raises(InputError, match="Gemini API key"):
        V.run_selective_vlm(lines, _blank_page(), V.FallbackPolicy(provider="gemini", cloud_consent=True))

    calls = []
    sleeps = []

    class Resp:
        def __init__(self, code, payload, headers=None):
            self.status_code = code
            self._payload = payload
            self.headers = headers or {}
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    responses = [
        Resp(503, {"error": {"message": "temporary"}}),
        Resp(
            200,
            {
                "candidates": [
                    {"content": {"parts": [{"text": '{"text": "to", "confidence": 0.8}'}]}, "finishReason": "STOP"}
                ]
            },
        ),
    ]

    monkeypatch.setattr(V.httpx, "post", lambda *a, **k: calls.append(1) or responses.pop(0))
    monkeypatch.setattr(V.time, "sleep", lambda s: sleeps.append(s))

    res = V.run_selective_vlm(
        lines,
        _blank_page(),
        V.FallbackPolicy(provider="gemini", cloud_consent=True, max_retries=2),
        api_key="test-key-12345",
    )
    assert len(calls) == 2
    assert sleeps == [0.5]
    assert res.regions[0].accepted is True
    assert res.regions[0].suggested_text == "to"
