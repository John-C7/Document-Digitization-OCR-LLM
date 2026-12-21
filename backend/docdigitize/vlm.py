"""Selective Vision-Language Model (VLM) fallback for low-confidence OCR regions.

Routes only hard/high-risk spans to a multimodal provider (Gemini or OpenAI-compatible
endpoint) instead of sending whole pages. Enforces local-only and explicit cloud-consent
guards, keeps API keys out of URLs and error messages, validates candidate outputs against
hallucination/prose drift, and records token/cost usage per page without mutating inputs.
"""
from __future__ import annotations

import base64
import difflib
import json
import math
import re
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import httpx
import numpy as np

from . import imaging
from .config import settings
from .errors import InputError
from .model import Box, ConsensusLine, Word

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_ALTERNATIVES = 6


@dataclass
class FallbackPolicy:
    tier_normal_min_conf: float = 0.75
    tier_vlm_below_conf: float = 0.50
    min_risk_score: float = 0.55
    max_crops_per_page: int = 10
    crop_pad: int = 8
    provider: str = ""
    model: str = ""
    local_only: bool = False
    cloud_consent: bool = False
    timeout_s: float = 30.0
    max_retries: int = 2
    cost_per_1k_input_tokens: float = 0.00015
    cost_per_1k_output_tokens: float = 0.0006
    cost_per_image: float = 0.0002


@dataclass
class DifficultRegion:
    region_id: str
    line_id: int
    word_indices: list[int]
    box: Box
    original_text: str
    alternatives: list[str]
    ocr_conf: float
    risk_score: float
    tier: str


@dataclass
class VLMRegionResult:
    region_id: str
    line_id: int
    word_indices: list[int]
    box: Box
    original_text: str
    alternatives: list[str]
    ocr_conf: float
    suggested_text: str | None
    vlm_conf: float | None
    accepted: bool
    rejection_reason: str | None
    final_tier: str
    reasoning: str | None
    error: str | None
    provider: str | None
    model: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass
class UsageCostSummary:
    requests: int = 0
    succeeded: int = 0
    failed: int = 0
    crops_sent: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_ms: float = 0.0


@dataclass
class VLMFallbackResult:
    provider: str | None
    model: str | None
    local_only: bool
    cloud_consent: bool
    regions: list[VLMRegionResult]
    usage: UsageCostSummary
    skipped_regions: int = 0
    notes: list[str] = field(default_factory=list)


def is_cloud_provider(provider: str, base_url: str = "") -> bool:
    """Return True if sending requests to (provider, base_url) leaves the local machine."""
    p = (provider or "").strip().lower()
    if p == "gemini":
        return True
    if p == "openai":
        raw = (base_url or "").strip()
        if not raw:
            return True
        try:
            parsed = urllib.parse.urlparse(raw)
        except ValueError:
            return True
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return True
        return parsed.hostname.lower() not in _LOOPBACK_HOSTS
    return True


def classify_region_tier(
    conf: float,
    *,
    flagged: bool = False,
    risk_score: float = 0.0,
    vlm_attempted: bool = False,
    vlm_accepted: bool = False,
    policy: FallbackPolicy | None = None,
) -> str:
    """Map word/region confidence and fallback status onto its routing tier."""
    pol = policy if policy is not None else FallbackPolicy()
    if vlm_attempted:
        return "vlm_accepted" if vlm_accepted else "human_review"
    if conf < pol.tier_vlm_below_conf or risk_score >= pol.min_risk_score:
        return "vlm_fallback"
    if flagged or conf < pol.tier_normal_min_conf:
        return "contextual"
    return "ensemble"


def _is_valid_box(box: Box | None) -> bool:
    return (
        box is not None
        and len(box) == 4
        and box[2] > box[0]
        and box[3] > box[1]
    )


def _union_box(words: list[Word], fallback_box: Box) -> Box:
    if words and all(_is_valid_box(w.box) for w in words):
        boxes = [w.box for w in words if w.box is not None]
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
    return fallback_box


def _extract_alternatives(words: list[Word], original_text: str) -> list[str]:
    orig_cf = original_text.strip().casefold()
    seen: set[str] = {orig_cf} if orig_cf else set()
    alts: list[str] = []
    if len(words) == 1:
        candidates = [v for v in words[0].votes.values() if v]
    else:
        engines: list[str] = []
        for w in words:
            for eng in w.votes:
                if eng not in engines:
                    engines.append(eng)
        candidates = []
        for eng in engines:
            joined = " ".join(w.votes[eng] for w in words if w.votes.get(eng))
            if joined:
                candidates.append(joined)
    for raw in candidates:
        cleaned = raw.strip()
        cf = cleaned.casefold()
        if cleaned and cf not in seen:
            seen.add(cf)
            alts.append(cleaned)
            if len(alts) >= _MAX_ALTERNATIVES:
                break
    return alts


def _collect_difficult_regions(
    lines: list[ConsensusLine],
    policy: FallbackPolicy,
) -> list[DifficultRegion]:
    regions: list[DifficultRegion] = []
    for line in lines:
        if not line.words:
            continue
        eligible: list[int] = [
            idx
            for idx, w in enumerate(line.words)
            if classify_region_tier(
                w.conf,
                flagged=w.flagged,
                risk_score=float(getattr(w, "risk_score", 0.0) or 0.0),
                policy=policy,
            )
            == "vlm_fallback"
        ]
        if eligible:
            spans: list[list[int]] = []
            cur = [eligible[0]]
            for idx in eligible[1:]:
                if idx == cur[-1] + 1:
                    cur.append(idx)
                else:
                    spans.append(cur)
                    cur = [idx]
            spans.append(cur)
            for span in spans:
                span_words = [line.words[i] for i in span]
                orig_text = " ".join(w.text for w in span_words)
                region_id = (
                    f"line_{line.id}_w{span[0]}"
                    if len(span) == 1
                    else f"line_{line.id}_w{span[0]}_{span[-1]}"
                )
                ocr_conf = float(min(w.conf for w in span_words))
                risk_score = float(max(getattr(w, "risk_score", 0.0) or 0.0 for w in span_words))
                regions.append(
                    DifficultRegion(
                        region_id=region_id,
                        line_id=line.id,
                        word_indices=list(span),
                        box=_union_box(span_words, line.box),
                        original_text=orig_text,
                        alternatives=_extract_alternatives(span_words, orig_text),
                        ocr_conf=ocr_conf,
                        risk_score=risk_score,
                        tier="vlm_fallback",
                    )
                )
        elif line.conf < policy.tier_vlm_below_conf:
            span = list(range(len(line.words)))
            orig_text = " ".join(w.text for w in line.words)
            risk_score = float(max(getattr(w, "risk_score", 0.0) or 0.0 for w in line.words))
            regions.append(
                DifficultRegion(
                    region_id=f"line_{line.id}_line",
                    line_id=line.id,
                    word_indices=span,
                    box=line.box,
                    original_text=orig_text,
                    alternatives=_extract_alternatives(line.words, orig_text),
                    ocr_conf=float(line.conf),
                    risk_score=risk_score,
                    tier="vlm_fallback",
                )
            )
    regions.sort(key=lambda r: (-r.risk_score, r.ocr_conf, r.line_id))
    return regions


def select_difficult_regions(
    lines: list[ConsensusLine],
    policy: FallbackPolicy,
) -> list[DifficultRegion]:
    """Select up to max_crops_per_page highest-risk regions eligible for VLM fallback."""
    return _collect_difficult_regions(lines, policy)[: max(0, policy.max_crops_per_page)]


def crop_region_jpeg(page_bgr: np.ndarray, box: Box, pad: int = 8) -> bytes:
    """Crop a region box with padding clamped to page bounds and return JPEG bytes."""
    if page_bgr is None or page_bgr.size == 0 or page_bgr.ndim < 2:
        raise InputError("Cannot crop region from an empty page image.")
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        raise InputError("Region box is degenerate.")
    h, w = page_bgr.shape[:2]
    pad_px = max(0, int(pad))
    cx0 = max(0, int(math.floor(x0)) - pad_px)
    cy0 = max(0, int(math.floor(y0)) - pad_px)
    cx1 = min(w, int(math.ceil(x1)) + pad_px)
    cy1 = min(h, int(math.ceil(y1)) + pad_px)
    if cx1 <= cx0 or cy1 <= cy0:
        raise InputError("Region crop is empty after clamping to page bounds.")
    crop = page_bgr[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        raise InputError("Region crop is empty.")
    return imaging.encode(crop, ".jpg")


def validate_vlm_response(
    original: str,
    alternatives: list[str],
    candidate: str,
    *,
    confidence: float | None = None,
) -> tuple[bool, str | None]:
    """Validate a VLM region transcription against hallucination and drift."""
    if confidence is not None:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not (0.0 <= float(confidence) <= 1.0)
        ):
            return False, "invalid_confidence"
    if not isinstance(candidate, str):
        return False, "invalid_type"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return False, "control_characters"
    cand = candidate.strip()
    if not cand:
        return False, "empty_response"
    orig = (original or "").strip()
    orig_cf = orig.casefold()
    cand_cf = cand.casefold()
    if cand_cf == orig_cf:
        return True, None
    alt_cf = {a.strip().casefold() for a in alternatives if isinstance(a, str) and a.strip()}
    if cand_cf in alt_cf:
        return True, None
    orig_words = orig.split()
    cand_words = cand.split()
    max_words = max(len(orig_words) * 2, len(orig_words) + 2)
    if len(cand_words) > max_words:
        return False, "hallucinated_prose"
    orig_len = len(orig_cf)
    cand_len = len(cand_cf)
    max_len = max(orig_len * 2 + 2, orig_len + 4)
    min_len = max(1, orig_len // 2 - 1) if orig_len > 0 else 1
    if cand_len > max_len or cand_len < min_len:
        return False, "length_divergence"
    if orig_len > 3:
        sim = difflib.SequenceMatcher(None, orig_cf, cand_cf).ratio()
        if sim < 0.40:
            return False, "low_similarity"
    return True, None


def _redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4 and secret in out:
            out = out.replace(secret, "[REDACTED]")
    return out


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    base = 0.5 * (2**attempt)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        raw = headers.get("Retry-After")
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val):
                    return min(max(val, 0.0), 5.0)
            except ValueError:
                pass
    return base


def _http_error_message(r: httpx.Response, secrets: tuple[str, ...]) -> str:
    try:
        msg = str(r.json().get("error", {}).get("message", r.text))[:300]
    except ValueError:
        msg = r.text[:300]
    return _redact_secrets(msg, secrets)


def _make_default_transport(max_retries: int, secrets: tuple[str, ...]) -> Callable:
    retries = max(0, min(max_retries, 5))

    def _send(provider: str, url: str, headers: dict, body: dict, timeout: float) -> dict:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = httpx.post(url, headers=headers, json=body, timeout=timeout)
            except httpx.ReadTimeout as ex:
                raise InputError(f"VLM request timed out: {type(ex).__name__}") from ex
            except (httpx.TimeoutException, httpx.ReadError, httpx.RemoteProtocolError) as ex:
                last_exc = ex
                if attempt < retries:
                    time.sleep(_retry_delay(attempt))
                    continue
                raise InputError(
                    f"VLM request failed after {retries + 1} attempts: {type(ex).__name__}"
                ) from ex
            except httpx.ConnectError as ex:
                raise InputError(f"Couldn't reach {provider} VLM endpoint.") from ex
            if r.status_code in _RETRY_STATUSES and attempt < retries:
                time.sleep(_retry_delay(attempt, r))
                continue
            if r.status_code != 200:
                raise InputError(
                    f"{provider.capitalize()} returned HTTP {r.status_code}: "
                    f"{_http_error_message(r, secrets)}"
                )
            return r.json()
        raise InputError(f"VLM request failed after {retries + 1} attempts: {last_exc}")

    return _send


def _is_truncated_json(raw: str) -> bool:
    in_string = False
    escape = False
    braces = 0
    brackets = 0
    for ch in raw:
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
    return in_string or braces > 0 or brackets > 0


def _parse_json_object(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        raise InputError("The VLM returned an empty response.")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as ex:
        if _is_truncated_json(cleaned):
            raise InputError("The VLM response appears truncated (incomplete JSON).") from ex
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            raise InputError("The VLM didn't return JSON.") from ex
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as ex2:
            if _is_truncated_json(m.group(0)):
                raise InputError("The VLM response appears truncated (incomplete JSON).") from ex2
            raise InputError("The VLM didn't return valid JSON.") from ex2
    if not isinstance(data, dict):
        raise InputError("The VLM response must be a JSON object.")
    return data


def _build_prompt(region: DifficultRegion) -> str:
    alts = ", ".join(json.dumps(a) for a in region.alternatives) if region.alternatives else "none"
    return (
        "Read the exact handwritten or printed text visible in this cropped OCR region.\n"
        f"Current OCR consensus: {json.dumps(region.original_text)}\n"
        f"Other OCR engine readings: {alts}\n"
        "Rules:\n"
        "- Transcribe ONLY the text visible in the image crop.\n"
        "- Do not add explanations or extra words outside JSON.\n"
        "- If the current reading is already accurate, keep it.\n"
        'Return JSON: {"text": "...", "confidence": 0.0, "reasoning": "..."}'
    )


def _extract_tokens(usage: dict | None, prompt: str, raw_text: str) -> tuple[int, int]:
    if isinstance(usage, dict):
        p_raw = usage.get("promptTokenCount", usage.get("prompt_tokens"))
        c_raw = usage.get("candidatesTokenCount", usage.get("completion_tokens"))
        if isinstance(p_raw, (int, float)) and not isinstance(p_raw, bool) and p_raw >= 0:
            p_tok = int(p_raw)
        else:
            p_tok = max(1, len(prompt) // 4)
        if isinstance(c_raw, (int, float)) and not isinstance(c_raw, bool) and c_raw >= 0:
            c_tok = int(c_raw)
        else:
            c_tok = max(1, len(raw_text) // 4) if raw_text else 0
        return p_tok, c_tok
    return max(1, len(prompt) // 4), (max(1, len(raw_text) // 4) if raw_text else 0)


def _parse_vlm_payload(
    payload: dict,
    prompt: str,
) -> tuple[str | None, float | None, str | None, int, int]:
    if not isinstance(payload, dict):
        raise InputError("The VLM transport returned a non-object payload.")
    if "candidates" in payload:
        try:
            cand = payload["candidates"][0]
        except (KeyError, IndexError, TypeError) as ex:
            raise InputError("Gemini VLM returned no candidates.") from ex
        if cand.get("finishReason") == "MAX_TOKENS":
            raise InputError("The VLM response was truncated (token limit reached).")
        try:
            raw_text = "".join(p.get("text", "") for p in cand["content"]["parts"])
        except (KeyError, TypeError) as ex:
            raise InputError("Gemini VLM returned no text.") from ex
        parsed = _parse_json_object(raw_text)
        p_tok, c_tok = _extract_tokens(payload.get("usageMetadata"), prompt, raw_text)
    elif "choices" in payload:
        try:
            choice = payload["choices"][0]
        except (KeyError, IndexError, TypeError) as ex:
            raise InputError("OpenAI-compatible VLM returned no choices.") from ex
        if choice.get("finish_reason") == "length":
            raise InputError("The VLM response was truncated (token limit reached).")
        raw_text = choice.get("message", {}).get("content", "")
        if not isinstance(raw_text, str):
            raise InputError("OpenAI-compatible VLM returned invalid message content.")
        parsed = _parse_json_object(raw_text)
        p_tok, c_tok = _extract_tokens(payload.get("usage"), prompt, raw_text)
    else:
        parsed = payload
        raw_text = json.dumps(payload.get("text", ""))
        p_tok, c_tok = _extract_tokens(payload.get("usage"), prompt, raw_text)

    suggested = parsed.get("text")
    conf = parsed.get("confidence")
    reasoning = parsed.get("reasoning")
    reasoning_out = reasoning if isinstance(reasoning, str) else None
    conf_out: float | None = None
    if conf is not None:
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            # Let validate_vlm_response reject via a sentinel out-of-range value
            conf_out = float("nan")
        else:
            conf_out = float(conf)
    return suggested, conf_out, reasoning_out, p_tok, c_tok


def _build_request(
    provider: str,
    model: str,
    prompt: str,
    jpeg_bytes: bytes,
    api_key: str,
) -> tuple[str, dict[str, str], dict]:
    b64 = base64.b64encode(jpeg_bytes).decode()
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key} if api_key else {}
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        return url, headers, body
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                ],
            }
        ],
    }
    return url, headers, body


def run_selective_vlm(
    lines: list[ConsensusLine],
    page_bgr: np.ndarray,
    policy: FallbackPolicy,
    *,
    api_key: str = "",
    transport: Callable | None = None,
) -> VLMFallbackResult:
    """Run selective VLM fallback on difficult regions without mutating input lines."""
    from .correct import _validate_model_name

    provider = (policy.provider or settings.llm_provider).strip().lower()
    if provider not in ("gemini", "openai"):
        raise InputError(f"Unknown VLM provider {provider!r} (use gemini or openai).")

    cloud = is_cloud_provider(provider, settings.openai_base_url)
    if policy.local_only and cloud:
        raise InputError("Cloud VLM processing is disabled in local-only mode.")
    if cloud and policy.cloud_consent is not True:
        raise InputError("Cloud VLM processing requires explicit consent.")

    raw_model = policy.model or (settings.gemini_model if provider == "gemini" else settings.openai_model)
    all_eligible = _collect_difficult_regions(lines, policy)
    selected = all_eligible[: max(0, policy.max_crops_per_page)]
    skipped = max(0, len(all_eligible) - len(selected))

    if not selected:
        return VLMFallbackResult(
            provider=provider,
            model=raw_model or None,
            local_only=policy.local_only,
            cloud_consent=policy.cloud_consent,
            regions=[],
            usage=UsageCostSummary(),
            skipped_regions=skipped,
            notes=["No regions met the VLM fallback threshold."],
        )

    if provider == "openai" and not raw_model and transport is None:
        raise InputError("Set OPENAI_MODEL (or policy.model) to use an OpenAI-compatible VLM.")
    model = _validate_model_name(raw_model, provider) if raw_model else ""

    if provider == "gemini":
        effective_key = api_key or settings.gemini_api_key
        if not effective_key and transport is None:
            raise InputError(
                "No Gemini API key. Set GEMINI_API_KEY in backend/.env, or provide api_key."
            )
    else:
        effective_key = api_key or settings.openai_api_key

    secrets = tuple(
        s for s in (api_key, settings.gemini_api_key, settings.openai_api_key) if s and len(s) >= 4
    )
    timeout = policy.timeout_s if policy.timeout_s > 0 else settings.llm_timeout_s
    send = transport if transport is not None else _make_default_transport(policy.max_retries, secrets)

    usage = UsageCostSummary()
    results: list[VLMRegionResult] = []
    notes: list[str] = []
    if skipped > 0:
        notes.append(f"Skipped {skipped} lower-priority region(s) due to max_crops_per_page cap.")

    for region in selected:
        t0 = time.perf_counter()
        prompt = _build_prompt(region)
        usage.requests += 1
        try:
            jpeg_bytes = crop_region_jpeg(page_bgr, region.box, pad=policy.crop_pad)
            url, headers, body = _build_request(provider, model, prompt, jpeg_bytes, effective_key)
            usage.crops_sent += 1
            payload = send(provider, url, headers, body, timeout)
            suggested, vlm_conf, reasoning, p_tok, c_tok = _parse_vlm_payload(payload, prompt)
            usage.prompt_tokens += p_tok
            usage.completion_tokens += c_tok
            ok, reason = validate_vlm_response(
                region.original_text,
                region.alternatives,
                suggested if suggested is not None else "",
                confidence=vlm_conf,
            )
            final_tier = classify_region_tier(
                region.ocr_conf,
                risk_score=region.risk_score,
                vlm_attempted=True,
                vlm_accepted=ok,
                policy=policy,
            )
            usage.succeeded += 1
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            usage.total_ms += latency_ms
            results.append(
                VLMRegionResult(
                    region_id=region.region_id,
                    line_id=region.line_id,
                    word_indices=list(region.word_indices),
                    box=region.box,
                    original_text=region.original_text,
                    alternatives=list(region.alternatives),
                    ocr_conf=region.ocr_conf,
                    suggested_text=suggested if isinstance(suggested, str) else None,
                    vlm_conf=vlm_conf if (vlm_conf is not None and math.isfinite(vlm_conf)) else None,
                    accepted=ok,
                    rejection_reason=reason,
                    final_tier=final_tier,
                    reasoning=reasoning,
                    error=None,
                    provider=provider,
                    model=model or None,
                    latency_ms=latency_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
            )
        except Exception as ex:
            usage.failed += 1
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            usage.total_ms += latency_ms
            err_msg = _redact_secrets(
                str(ex) if isinstance(ex, InputError) else f"{type(ex).__name__}: {ex}",
                secrets,
            )
            results.append(
                VLMRegionResult(
                    region_id=region.region_id,
                    line_id=region.line_id,
                    word_indices=list(region.word_indices),
                    box=region.box,
                    original_text=region.original_text,
                    alternatives=list(region.alternatives),
                    ocr_conf=region.ocr_conf,
                    suggested_text=None,
                    vlm_conf=None,
                    accepted=False,
                    rejection_reason="error",
                    final_tier="human_review",
                    reasoning=None,
                    error=err_msg,
                    provider=provider,
                    model=model or None,
                    latency_ms=latency_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            )

    usage.total_ms = round(usage.total_ms, 2)
    usage.estimated_cost_usd = round(
        (usage.prompt_tokens / 1000.0) * policy.cost_per_1k_input_tokens
        + (usage.completion_tokens / 1000.0) * policy.cost_per_1k_output_tokens
        + usage.crops_sent * policy.cost_per_image,
        8,
    )
    return VLMFallbackResult(
        provider=provider,
        model=model or None,
        local_only=policy.local_only,
        cloud_consent=policy.cloud_consent,
        regions=results,
        usage=usage,
        skipped_regions=skipped,
        notes=notes,
    )


def vlm_result_to_dict(result: VLMFallbackResult) -> dict:
    """Serialize a VLMFallbackResult into a JSON-safe dictionary (never containing keys)."""
    data = asdict(result)
    for region in data.get("regions", []):
        if isinstance(region.get("box"), tuple):
            region["box"] = list(region["box"])
    return data
