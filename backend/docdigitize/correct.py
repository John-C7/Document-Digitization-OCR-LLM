"""LLM post-correction of the ROVER consensus, in two modes.

constrained (default): the model sees every line, with low-confidence words marked and the other
    engines' readings offered as alternatives, e.g. `te⟦to|ro⟧`. It may change only marked
    words and must return the same number of lines as JSON. Any change to an unmarked word is
    reverted and counted, so the output can't drift far from the ink: an LLM's fluent
    rewrite is the most common way post-correction makes a transcription *less* faithful.
free: v2's behaviour, where the model rewrites the text however it likes. Kept for comparison;
    eval/ reports both.

Providers: Gemini (REST, key in the x-goog-api-key header, never in the URL, so it can't leak into
proxy or server logs) and any OpenAI-compatible server (Ollama, LM Studio, vLLM) for fully
offline runs. The key is never stored in a run or written to a log.
"""
from __future__ import annotations

import base64
import difflib
import json
import logging
import math
import re
import time
from dataclasses import dataclass

import httpx

from .config import settings
from .errors import InputError
from .model import ConsensusLine, Word

log = logging.getLogger("docdigitize.correct")

PRESETS = {
    "standard": "a handwritten note, letter or page of prose in modern English",
    "historical": "a historical manuscript; keep archaic spellings, abbreviations and capitalisation as written",
    "form": "a filled-in form; keep labels and the handwritten values next to them, one per line",
    "tabular": "a handwritten table or ledger; keep each row on its own line and keep numbers exactly",
}

CONSTRAINED_PROMPT = """You are correcting the output of a handwriting OCR ensemble. The document is {preset}.

Each input line is the ensemble's reading. Words it is unsure about are marked like ⟦word|alt1|alt2⟧:
the first option is the ensemble's choice, the others are what other OCR engines read.

Rules:
- You may change ONLY marked words. Copy every unmarked word exactly, including its case and punctuation.
- For a marked word, pick one of the options or write the word you believe is on the page{vision}.
- Never add, remove, merge or reorder lines. Never add words that aren't on the page. Don't modernise spelling.
- If a marked word already looks right, keep it.

Return JSON: {{"lines": ["corrected line 1", "corrected line 2", ...]}} with exactly {n} lines.

Lines:
{lines}"""

FREE_PROMPT = """You are restoring the text of {preset}, read by a handwriting OCR ensemble.
Correct misrecognised words and punctuation using context{vision}. Keep the original meaning and
line breaks, don't add content that isn't there.
Return JSON: {{"lines": ["line 1", "line 2", ...]}}.

OCR text:
{lines}"""


@dataclass
class CorrectionRequest:
    mode: str = "constrained"        # constrained | free | disabled
    preset: str = "standard"
    provider: str = ""               # gemini | openai; "" = settings.llm_provider
    model: str = ""                  # "" = the provider's configured default
    vision: bool = False             # also send the page image (needs a multimodal model)
    api_key: str = ""                # per-request Gemini key from the studio; never persisted
    max_retries: int | None = None
    timeout_s: float | None = None
    local_only: bool = False
    cloud_consent: bool | None = None
    strategy: str = "default"        # default | votes_only
    locked_words: set[tuple[int, int]] | None = None


def marked_lines(lines: list[ConsensusLine]) -> list[str]:
    out = []
    for line in lines:
        parts = []
        for w in line.words:
            if w.flagged:
                alts = []
                for v in w.votes.values():
                    if v and v.casefold() != w.text.casefold() and v.casefold() not in (a.casefold() for a in alts):
                        alts.append(v)
                parts.append("⟦" + "|".join([w.text, *alts[:3]]) + "⟧")
            else:
                parts.append(w.text)
        out.append(" ".join(parts))
    return out


def flagged_context(lines: list[ConsensusLine]) -> str:
    """Concise confidence and per-engine vote context for flagged words (no secrets)."""
    rows: list[str] = []
    for i, line in enumerate(lines, start=1):
        flagged_words = [w for w in line.words if w.flagged]
        if not flagged_words:
            continue
        entries = []
        for w in flagged_words:
            votes = ", ".join(
                f"{eng}={json.dumps(v)}" if v is not None else f"{eng}=∅"
                for eng, v in w.votes.items()
            )
            detail = f'"{w.text}" (conf={w.conf:.2f}'
            if votes:
                detail += f"; votes: {votes}"
            detail += ")"
            entries.append(detail)
        hyp_confs = [
            f"{eng}={h.conf:.2f}"
            for eng, h in line.hypotheses.items()
            if h.conf is not None
        ]
        line_meta = f" [engine conf: {', '.join(hyp_confs)}]" if hyp_confs else ""
        rows.append(f"Line {i}{line_meta}: " + "; ".join(entries))
    if not rows:
        return ""
    return "Flagged word evidence:\n" + "\n".join(rows)


_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 2


_MODEL_RE = re.compile(r"^[A-Za-z0-9_.:/\-]{1,100}$")
_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}$")


def _validate_model_name(model: str, provider: str) -> str:
    if ".." in model or model.startswith("/") or "\\" in model:
        raise InputError("Invalid model name.")
    if provider == "gemini":
        model = model.removeprefix("models/")
        if not _GEMINI_MODEL_RE.match(model):
            raise InputError("Invalid model name.")
    elif not _MODEL_RE.match(model):
        raise InputError("Invalid model name.")
    return model


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    base = 0.5 * (2 ** attempt)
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


def _post_with_retry(
    url: str,
    *,
    headers: dict,
    json_body: dict,
    timeout: float,
    max_retries: int = _MAX_RETRIES,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            r = httpx.post(url, headers=headers, json=json_body, timeout=timeout)
        except httpx.ReadTimeout as ex:
            raise InputError(f"LLM request timed out: {type(ex).__name__}") from ex
        except (httpx.TimeoutException, httpx.ReadError, httpx.RemoteProtocolError) as ex:
            last_exc = ex
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                continue
            raise InputError(f"LLM request failed after {max_retries + 1} attempts: {type(ex).__name__}") from ex
        if r.status_code in _RETRY_STATUSES and attempt < max_retries:
            time.sleep(_retry_delay(attempt, r))
            continue
        return r
    raise InputError(f"LLM request failed after {max_retries + 1} attempts: {last_exc}")


def _redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4 and secret in out:
            out = out.replace(secret, "[REDACTED]")
    return out


def _complete(prompt: str, req: CorrectionRequest, image_jpeg: bytes | None) -> tuple[str, str, str]:
    from .vlm import is_cloud_provider

    provider = req.provider or settings.llm_provider
    if provider not in ("gemini", "openai"):
        raise InputError(f"Unknown LLM provider {provider!r} (use gemini or openai).")

    cloud = is_cloud_provider(provider, settings.openai_base_url)
    if req.local_only and cloud:
        raise InputError("Cloud LLM processing is disabled in local-only mode.")
    if cloud and (
        req.cloud_consent is False
        or (getattr(settings, "require_cloud_consent", False) and req.cloud_consent is not True)
    ):
        raise InputError("Cloud LLM processing requires explicit consent.")

    max_retries = min(max(0, req.max_retries), 5) if req.max_retries is not None else _MAX_RETRIES
    timeout = req.timeout_s if (req.timeout_s is not None and req.timeout_s > 0) else settings.llm_timeout_s

    if provider == "gemini":
        key = req.api_key or settings.gemini_api_key
        if not key:
            raise InputError("No Gemini API key. Set GEMINI_API_KEY in backend/.env, or paste a key in the studio.")
        model = _validate_model_name(req.model or settings.gemini_model, "gemini")
        parts: list[dict] = []
        if image_jpeg:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_jpeg).decode()}})
        parts.append({"text": prompt})
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        r = _post_with_retry(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json_body=body,
            timeout=timeout,
            max_retries=max_retries,
        )
        if r.status_code != 200:
            raise InputError(
                f"Gemini returned HTTP {r.status_code}: "
                f"{_error_message(r, redact=(key, settings.gemini_api_key, settings.openai_api_key))}"
            )
        data = r.json()
        finish = _finish(data)
        if finish == "MAX_TOKENS":
            raise InputError("The LLM response was truncated (token limit reached).")
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as ex:
            raise InputError(f"Gemini returned no text (finish reason: {finish}).") from ex
        return text, "gemini", model
    model = req.model or settings.openai_model
    if not model:
        raise InputError("Set OPENAI_MODEL (e.g. an Ollama model you have pulled) to use a local LLM.")
    model = _validate_model_name(model, "openai")
    content: list[dict] | str = prompt
    if image_jpeg:
        content = [{"type": "text", "text": prompt},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()}}]
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"} if settings.openai_api_key else {}
    try:
        r = _post_with_retry(
            settings.openai_base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            json_body={"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                       "messages": [{"role": "user", "content": content}]},
            timeout=timeout,
            max_retries=max_retries,
        )
    except httpx.ConnectError as ex:
        raise InputError(f"Couldn't reach {settings.openai_base_url}. Is Ollama (or your server) running?") from ex
    if r.status_code != 200:
        raise InputError(
            f"LLM server returned HTTP {r.status_code}: "
            f"{_error_message(r, redact=(settings.openai_api_key, settings.gemini_api_key))}"
        )
    choice = r.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise InputError("The LLM response was truncated (token limit reached).")
    return choice["message"]["content"], "openai", model


def _error_message(r: httpx.Response, redact: tuple[str, ...] = ()) -> str:
    try:
        msg = str(r.json().get("error", {}).get("message", r.text))[:300]
    except ValueError:
        msg = r.text[:300]
    return _redact_secrets(msg, redact)


def _finish(data: dict) -> str:
    try:
        return data["candidates"][0].get("finishReason", "unknown")
    except (KeyError, IndexError):
        return str(data.get("promptFeedback", {}).get("blockReason", "unknown"))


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


def _parse_lines(raw: str) -> list[str]:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as ex:
        if _is_truncated_json(raw):
            raise InputError("The LLM response appears truncated (incomplete JSON).") from ex
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise InputError("The LLM didn't return JSON.") from ex
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as ex2:
            if _is_truncated_json(m.group(0)):
                raise InputError("The LLM response appears truncated (incomplete JSON).") from ex2
            raise InputError("The LLM didn't return valid JSON.") from ex2
    lines = data.get("lines") if isinstance(data, dict) else data
    if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
        raise InputError("The LLM's JSON had no list of lines.")
    return [x.strip() for x in lines]


def _replacement_is_plausible(old_span: list[str], new_span: list[str], votes: set[str]) -> bool:
    """Reject hallucinated paragraphs or unrelated words on flagged replacement slots."""
    if not new_span:
        return True
    old_cf = " ".join(old_span).casefold()
    new_cf = " ".join(new_span).casefold()
    if old_cf == new_cf:
        return True
    old_len, new_len = len(old_cf), len(new_cf)
    # Allow exact engine-voted replacements under a generous sanity cap (handles truncated/merged winners).
    if new_cf in votes and new_len <= max(old_len * 4 + 8, 24) and len(new_span) <= max(len(old_span) * 3, 4):
        return True
    max_words = max(len(old_span) * 2, len(old_span) + 1)
    if len(new_span) > max_words:
        return False
    # Allow classic short OCR swaps like 1->I, rn->m, cl->d.
    if len(old_span) == 1 and len(new_span) == 1 and old_len <= 2 and new_len <= 2:
        return True
    max_len = max(old_len * 2 + 2, old_len + 4)
    min_len = max(1, old_len // 2 - 1)
    if new_len > max_len or new_len < min_len:
        return False
    sim = difflib.SequenceMatcher(None, old_cf, new_cf).ratio()
    if old_len <= 3:
        return sim >= 0.30 or (abs(old_len - new_len) <= 1 and len(set(old_cf) & set(new_cf)) >= 1)
    return sim >= 0.45


def _strip_line_prefix(index: int, proposed: str, original: str) -> str:
    """Strip an echoed prompt line-number prefix (e.g. '1. ') without stripping real list items."""
    pat = re.compile(rf"^{index + 1}\.\s+")
    if not pat.match(proposed):
        return proposed
    if not pat.match(original):
        return pat.sub("", proposed, count=1)
    remainder = pat.sub("", proposed, count=1)
    if pat.match(remainder):
        return remainder
    return proposed


_OCR_CHAR_MAP = {
    "0": "0", "o": "0", "O": "0",
    "1": "1", "l": "1", "I": "1", "i": "1", "|": "1",
    "2": "2", "z": "2", "Z": "2",
    "5": "5", "s": "5", "S": "5",
    "8": "8", "b": "8", "B": "8",
}


def _is_ocr_digit_confusion(old_text: str, new_text: str) -> bool:
    if len(old_text) != len(new_text):
        return False
    for c1, c2 in zip(old_text, new_text):
        if c1 == c2:
            continue
        g1 = _OCR_CHAR_MAP.get(c1)
        g2 = _OCR_CHAR_MAP.get(c2)
        if g1 is None or g1 != g2:
            return False
    return True


def _is_number_or_date_change_rejected(
    old_span: list[str],
    new_span: list[str],
    span_votes: set[str],
) -> bool:
    old_text = " ".join(old_span)
    old_digits = re.findall(r"\d", old_text)
    if not old_digits:
        return False
    new_text = " ".join(new_span)
    new_digits = re.findall(r"\d", new_text)
    if old_digits == new_digits:
        return False
    if new_text.casefold() in span_votes:
        return False
    if new_span and _is_ocr_digit_confusion(old_text, new_text):
        return False
    return True


def _is_proper_noun_change_rejected(
    old_span: list[str],
    new_span: list[str],
    word_index: int,
    span_votes: set[str],
) -> bool:
    if len(old_span) != 1 or len(new_span) != 1 or word_index <= 0:
        return False
    orig_clean = old_span[0].strip(".,;:!?\"'()[]{}")
    new_clean = new_span[0].strip(".,;:!?\"'()[]{}")
    if len(orig_clean) < 3 or not orig_clean[0].isupper() or orig_clean.isupper():
        return False
    if new_span[0].casefold() in span_votes or new_clean.casefold() in span_votes:
        return False
    sim = difflib.SequenceMatcher(None, orig_clean.casefold(), new_clean.casefold()).ratio()
    return sim < 0.70


def _span_votes_and_alts(span_words: list[Word], orig_text: str) -> tuple[set[str], list[str]]:
    votes = {v.casefold() for w in span_words for v in w.votes.values() if v}
    engines: list[str] = []
    for w in span_words:
        for eng in w.votes:
            if eng not in engines:
                engines.append(eng)
    joined_candidates: list[str] = []
    for eng in engines:
        joined = " ".join(w.votes[eng] for w in span_words if w.votes.get(eng))
        if joined:
            votes.add(joined.casefold())
            joined_candidates.append(joined)
    orig_cf = orig_text.casefold()
    alts: list[str] = []
    seen: set[str] = {orig_cf}
    sources = (
        [v for v in span_words[0].votes.values() if v]
        if len(span_words) == 1
        else joined_candidates
    )
    for cand in sources:
        cf = cand.casefold()
        if cf not in seen:
            seen.add(cf)
            alts.append(cand)
    return votes, alts


def _audit_entry(
    line: ConsensusLine,
    word_index: int,
    *,
    original: str,
    alternatives: list[str],
    suggested: str,
    applied: str,
    source: str,
    provider: str | None,
    model: str | None,
    status: str,
    rejection_reason: str | None,
    ocr_conf: float,
    correction_conf: float | None = None,
) -> dict:
    return {
        "word_id": f"line_{line.id}_word_{word_index}",
        "line_id": line.id,
        "word_index": word_index,
        "original": original,
        "alternatives": alternatives,
        "suggested": suggested,
        "applied": applied,
        "source": source,
        "provider": provider,
        "model": model,
        "correction_conf": correction_conf,
        "ocr_conf": ocr_conf,
        "status": status,
        "rejection_reason": rejection_reason,
    }


def _tally_rejections(audit: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in audit:
        reason = entry.get("rejection_reason")
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def enforce_with_audit(
    lines: list[ConsensusLine],
    proposed: list[str],
    *,
    locked_words: set[tuple[int, int]] | None = None,
    strategy: str = "default",
    source: str = "llm",
    provider: str | None = None,
    model: str | None = None,
) -> tuple[list[str], int, list[dict]]:
    """Apply constrained LLM edits with safeguards and return (lines, reverted, audit)."""
    locked = locked_words or set()
    out: list[str] = []
    reverted = 0
    audit: list[dict] = []
    for line, new in zip(lines, proposed):
        old = [w.text for w in line.words]
        flagged = [w.flagged for w in line.words]
        new_words = new.split()
        result: list[str] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new_words, autojunk=False).get_opcodes():
            if tag == "equal":
                result += old[i1:i2]
                for wi in range(i1, i2):
                    if flagged[wi] or (line.id, wi) in locked:
                        w = line.words[wi]
                        _, alts = _span_votes_and_alts([w], w.text)
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=alts,
                            suggested=w.text,
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="unchanged",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
            elif tag == "replace":
                old_span = old[i1:i2]
                new_span = new_words[j1:j2]
                span_words = line.words[i1:i2]
                span_votes, span_alts = _span_votes_and_alts(span_words, " ".join(old_span))
                new_joined = " ".join(new_span)
                reason: str | None = None
                if any((line.id, wi) in locked for wi in range(i1, i2)):
                    reason = "human_reviewed"
                elif not all(flagged[i1:i2]):
                    reason = "unflagged_word"
                elif strategy == "votes_only" and new_joined.casefold() not in span_votes:
                    reason = "not_in_ocr_votes"
                elif _is_number_or_date_change_rejected(old_span, new_span, span_votes):
                    reason = "number_or_date_protected"
                elif _is_proper_noun_change_rejected(old_span, new_span, i1, span_votes):
                    reason = "proper_noun_protected"
                elif not _replacement_is_plausible(old_span, new_span, span_votes):
                    reason = "grammar_rewrite_rejected"

                if reason is None:
                    result += new_span
                    same_len = len(old_span) == len(new_span)
                    for offset, wi in enumerate(range(i1, i2)):
                        w = line.words[wi]
                        word_alts = _span_votes_and_alts([w], w.text)[1] if same_len else span_alts
                        sug = new_span[offset] if same_len else new_joined
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=word_alts,
                            suggested=sug,
                            applied=sug,
                            source=source,
                            provider=provider,
                            model=model,
                            status="accepted",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
                else:
                    result += old_span
                    reverted += max(i2 - i1, j2 - j1)
                    same_len = len(old_span) == len(new_span)
                    for offset, wi in enumerate(range(i1, i2)):
                        w = line.words[wi]
                        word_alts = _span_votes_and_alts([w], w.text)[1] if same_len else span_alts
                        sug = new_span[offset] if same_len else new_joined
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=word_alts,
                            suggested=sug,
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="rejected",
                            rejection_reason=reason,
                            ocr_conf=w.conf,
                        ))
            elif tag == "delete":
                old_span = old[i1:i2]
                span_words = line.words[i1:i2]
                span_votes, span_alts = _span_votes_and_alts(span_words, " ".join(old_span))
                reason = None
                if any((line.id, wi) in locked for wi in range(i1, i2)):
                    reason = "human_reviewed"
                elif not all(flagged[i1:i2]):
                    reason = "unflagged_word"
                elif _is_number_or_date_change_rejected(old_span, [], span_votes):
                    reason = "number_or_date_protected"
                elif strategy == "votes_only" and not any(
                    v is None for w in span_words for v in w.votes.values()
                ):
                    reason = "not_in_ocr_votes"

                if reason is None:
                    for wi in range(i1, i2):
                        w = line.words[wi]
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=span_alts if len(old_span) > 1 else _span_votes_and_alts([w], w.text)[1],
                            suggested="",
                            applied="",
                            source=source,
                            provider=provider,
                            model=model,
                            status="accepted",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
                else:
                    result += old_span
                    reverted += max(i2 - i1, j2 - j1)
                    for wi in range(i1, i2):
                        w = line.words[wi]
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=span_alts if len(old_span) > 1 else _span_votes_and_alts([w], w.text)[1],
                            suggested="",
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="rejected",
                            rejection_reason=reason,
                            ocr_conf=w.conf,
                        ))
            else:  # tag == "insert"
                new_span = new_words[j1:j2]
                reverted += j2 - j1
                anchor = min(i1, len(line.words) - 1) if line.words else 0
                ocr_conf = line.words[anchor].conf if line.words else 0.0
                audit.append(_audit_entry(
                    line,
                    anchor,
                    original="",
                    alternatives=[],
                    suggested=" ".join(new_span),
                    applied="",
                    source=source,
                    provider=provider,
                    model=model,
                    status="rejected",
                    rejection_reason="unauthorized_insertion",
                    ocr_conf=ocr_conf,
                ))
        out.append(" ".join(result))
    return out, reverted, audit


def _apply_free_mode(
    lines: list[ConsensusLine],
    proposed: list[str],
    *,
    locked_words: set[tuple[int, int]] | None = None,
    source: str = "llm",
    provider: str | None = None,
    model: str | None = None,
) -> tuple[list[str], int, list[dict]]:
    locked = locked_words or set()
    out: list[str] = []
    reverted = 0
    audit: list[dict] = []
    for line, new in zip(lines, proposed):
        old = [w.text for w in line.words]
        new_words = new.split()
        result: list[str] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new_words, autojunk=False).get_opcodes():
            if tag == "equal":
                result += old[i1:i2]
                for wi in range(i1, i2):
                    if (line.id, wi) in locked:
                        w = line.words[wi]
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=_span_votes_and_alts([w], w.text)[1],
                            suggested=w.text,
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="unchanged",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
            elif tag == "replace":
                old_span = old[i1:i2]
                new_span = new_words[j1:j2]
                span_words = line.words[i1:i2]
                _, span_alts = _span_votes_and_alts(span_words, " ".join(old_span))
                new_joined = " ".join(new_span)
                is_locked = any((line.id, wi) in locked for wi in range(i1, i2))
                same_len = len(old_span) == len(new_span)
                if is_locked:
                    result += old_span
                    reverted += max(i2 - i1, j2 - j1)
                    for offset, wi in enumerate(range(i1, i2)):
                        w = line.words[wi]
                        sug = new_span[offset] if same_len else new_joined
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=_span_votes_and_alts([w], w.text)[1] if same_len else span_alts,
                            suggested=sug,
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="rejected",
                            rejection_reason="human_reviewed",
                            ocr_conf=w.conf,
                        ))
                else:
                    result += new_span
                    for offset, wi in enumerate(range(i1, i2)):
                        w = line.words[wi]
                        sug = new_span[offset] if same_len else new_joined
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=_span_votes_and_alts([w], w.text)[1] if same_len else span_alts,
                            suggested=sug,
                            applied=sug,
                            source=source,
                            provider=provider,
                            model=model,
                            status="accepted",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
            elif tag == "delete":
                old_span = old[i1:i2]
                is_locked = any((line.id, wi) in locked for wi in range(i1, i2))
                if is_locked:
                    result += old_span
                    reverted += max(i2 - i1, j2 - j1)
                    for wi in range(i1, i2):
                        w = line.words[wi]
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=_span_votes_and_alts([w], w.text)[1],
                            suggested="",
                            applied=w.text,
                            source=source,
                            provider=provider,
                            model=model,
                            status="rejected",
                            rejection_reason="human_reviewed",
                            ocr_conf=w.conf,
                        ))
                else:
                    for wi in range(i1, i2):
                        w = line.words[wi]
                        audit.append(_audit_entry(
                            line,
                            wi,
                            original=w.text,
                            alternatives=_span_votes_and_alts([w], w.text)[1],
                            suggested="",
                            applied="",
                            source=source,
                            provider=provider,
                            model=model,
                            status="accepted",
                            rejection_reason=None,
                            ocr_conf=w.conf,
                        ))
            else:  # tag == "insert"
                new_span = new_words[j1:j2]
                result += new_span
                anchor = min(i1, len(line.words) - 1) if line.words else 0
                ocr_conf = line.words[anchor].conf if line.words else 0.0
                audit.append(_audit_entry(
                    line,
                    anchor,
                    original="",
                    alternatives=[],
                    suggested=" ".join(new_span),
                    applied=" ".join(new_span),
                    source=source,
                    provider=provider,
                    model=model,
                    status="accepted",
                    rejection_reason=None,
                    ocr_conf=ocr_conf,
                ))
        out.append(" ".join(result))
    return out, reverted, audit


def enforce(lines: list[ConsensusLine], proposed: list[str]) -> tuple[list[str], int]:
    """Keep the LLM's changes to flagged words only, guarding against hallucinated replacements.
    Returns (lines, reverted_count)."""
    out, reverted, _ = enforce_with_audit(lines, proposed)
    return out, reverted


def word_diff(before: str, after: str) -> list[dict]:
    a, b = before.split(), after.split()
    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            ops.append({"op": "equal", "text": " ".join(a[i1:i2])})
        elif tag == "replace":
            ops.append({"op": "replace", "before": " ".join(a[i1:i2]), "after": " ".join(b[j1:j2])})
        elif tag == "delete":
            ops.append({"op": "delete", "before": " ".join(a[i1:i2])})
        else:
            ops.append({"op": "insert", "after": " ".join(b[j1:j2])})
    return ops


def correct(lines: list[ConsensusLine], req: CorrectionRequest, image_jpeg: bytes | None = None) -> dict:
    if req.mode not in ("constrained", "free", "disabled"):
        raise InputError("mode must be constrained, free or disabled")
    if req.strategy not in ("default", "votes_only"):
        raise InputError("strategy must be default or votes_only")
    consensus = [line.text for line in lines]
    if req.mode == "disabled":
        return {"mode": req.mode, "provider": None, "model": None, "lines": consensus, "reverted": 0,
                "changed_words": 0, "flagged_words": sum(w.flagged for line in lines for w in line.words),
                "line_count_ok": True, "note": "Correction disabled.", "diff": [],
                "audit": [], "rejected_reasons": {}, "strategy": req.strategy}
    if not any(line.words for line in lines):
        raise InputError("There is no text to correct.")
    preset = PRESETS.get(req.preset, PRESETS["standard"])
    vision = " and the attached page image" if (req.vision and image_jpeg) else ""
    if req.mode == "constrained":
        marked = marked_lines(lines)
        if not any("⟦" in m for m in marked):
            return {"mode": req.mode, "provider": None, "model": None, "lines": consensus, "reverted": 0,
                    "changed_words": 0, "flagged_words": 0, "line_count_ok": True,
                    "note": "No low-confidence words, so there was nothing to correct.", "diff": [],
                    "audit": [], "rejected_reasons": {}, "strategy": req.strategy}
        prompt = CONSTRAINED_PROMPT.format(preset=preset, vision=vision, n=len(lines),
                                           lines="\n".join(f"{i + 1}. {m}" for i, m in enumerate(marked)))
        ctx = flagged_context(lines)
        if ctx:
            prompt = f"{prompt}\n\n{ctx}"
    else:
        prompt = FREE_PROMPT.format(preset=preset, vision=vision, lines="\n".join(consensus))
    raw, provider, model = _complete(prompt, req, image_jpeg if req.vision else None)
    proposed = _parse_lines(raw)
    if req.mode == "constrained" and len(proposed) == len(consensus):
        proposed = [_strip_line_prefix(i, x, orig) for i, (x, orig) in enumerate(zip(proposed, consensus))]
    # a model that echoes a marker unresolved ("⟦te|to⟧") gets its first option
    proposed = [re.sub(r"⟦([^|⟧]*)[^⟧]*⟧", r"\1", p) for p in proposed]
    line_count_ok = len(proposed) == len(lines)
    reverted = 0
    audit: list[dict] = []
    if not line_count_ok:  # can't map lines back safely in either mode: keep the consensus, say so
        proposed = consensus
    elif req.mode == "constrained":
        proposed, reverted, audit = enforce_with_audit(
            lines,
            proposed,
            locked_words=req.locked_words,
            strategy=req.strategy,
            source="llm",
            provider=provider,
            model=model,
        )
    else:
        proposed, reverted, audit = _apply_free_mode(
            lines,
            proposed,
            locked_words=req.locked_words,
            source="llm",
            provider=provider,
            model=model,
        )
    before, after = "\n".join(consensus), "\n".join(proposed)
    diff = word_diff(before, after)
    changed = sum(max(len(d.get("before", "").split()), len(d.get("after", "").split()))
                  for d in diff if d["op"] != "equal")
    return {"mode": req.mode, "provider": provider, "model": model, "lines": proposed, "reverted": reverted,
            "changed_words": changed, "flagged_words": sum(w.flagged for line in lines for w in line.words),
            "line_count_ok": line_count_ok,
            "note": None if line_count_ok else "The LLM returned a different number of lines; its changes were not applied.",
            "diff": diff, "audit": audit, "rejected_reasons": _tally_rejections(audit),
            "strategy": req.strategy}
