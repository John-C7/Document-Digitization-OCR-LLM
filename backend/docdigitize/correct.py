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
import re
from dataclasses import dataclass

import httpx

from .config import settings
from .errors import InputError
from .model import ConsensusLine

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
    mode: str = "constrained"        # constrained | free
    preset: str = "standard"
    provider: str = ""               # gemini | openai; "" = settings.llm_provider
    model: str = ""                  # "" = the provider's configured default
    vision: bool = False             # also send the page image (needs a multimodal model)
    api_key: str = ""                # per-request Gemini key from the studio; never persisted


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


def _complete(prompt: str, req: CorrectionRequest, image_jpeg: bytes | None) -> tuple[str, str, str]:
    provider = req.provider or settings.llm_provider
    if provider == "gemini":
        key = req.api_key or settings.gemini_api_key
        if not key:
            raise InputError("No Gemini API key. Set GEMINI_API_KEY in backend/.env, or paste a key in the studio.")
        model = req.model or settings.gemini_model
        parts: list[dict] = []
        if image_jpeg:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_jpeg).decode()}})
        parts.append({"text": prompt})
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                       headers={"x-goog-api-key": key}, json=body, timeout=settings.llm_timeout_s)
        if r.status_code != 200:
            raise InputError(f"Gemini returned HTTP {r.status_code}: {_error_message(r)}")
        data = r.json()
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as ex:
            raise InputError(f"Gemini returned no text (finish reason: {_finish(data)}).") from ex
        return text, "gemini", model
    if provider == "openai":
        model = req.model or settings.openai_model
        if not model:
            raise InputError("Set OPENAI_MODEL (e.g. an Ollama model you have pulled) to use a local LLM.")
        content: list[dict] | str = prompt
        if image_jpeg:
            content = [{"type": "text", "text": prompt},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()}}]
        headers = {"Authorization": f"Bearer {settings.openai_api_key}"} if settings.openai_api_key else {}
        try:
            r = httpx.post(settings.openai_base_url.rstrip("/") + "/chat/completions", headers=headers,
                           json={"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                                 "messages": [{"role": "user", "content": content}]},
                           timeout=settings.llm_timeout_s)
        except httpx.ConnectError as ex:
            raise InputError(f"Couldn't reach {settings.openai_base_url}. Is Ollama (or your server) running?") from ex
        if r.status_code != 200:
            raise InputError(f"LLM server returned HTTP {r.status_code}: {_error_message(r)}")
        return r.json()["choices"][0]["message"]["content"], "openai", model
    raise InputError(f"Unknown LLM provider {provider!r} (use gemini or openai).")


def _error_message(r: httpx.Response) -> str:
    try:
        return str(r.json().get("error", {}).get("message", r.text))[:300]
    except ValueError:
        return r.text[:300]


def _finish(data: dict) -> str:
    try:
        return data["candidates"][0].get("finishReason", "unknown")
    except (KeyError, IndexError):
        return str(data.get("promptFeedback", {}).get("blockReason", "unknown"))


def _parse_lines(raw: str) -> list[str]:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as ex:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise InputError("The LLM didn't return JSON.") from ex
        data = json.loads(m.group(0))
    lines = data.get("lines") if isinstance(data, dict) else data
    if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
        raise InputError("The LLM's JSON had no list of lines.")
    return [x.strip() for x in lines]


def enforce(lines: list[ConsensusLine], proposed: list[str]) -> tuple[list[str], int]:
    """Keep the LLM's changes to flagged words only. Returns (lines, reverted_count)."""
    out, reverted = [], 0
    for line, new in zip(lines, proposed):
        old = [w.text for w in line.words]
        flagged = [w.flagged for w in line.words]
        new_words = new.split()
        result: list[str] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new_words, autojunk=False).get_opcodes():
            if tag == "equal":
                result += old[i1:i2]
            elif tag == "replace" and all(flagged[i1:i2]):
                result += new_words[j1:j2]
            elif tag == "delete" and all(flagged[i1:i2]):
                pass
            else:  # an insertion, or a change touching an unmarked word: keep the original
                result += old[i1:i2]
                reverted += max(i2 - i1, j2 - j1)
        out.append(" ".join(result))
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
    if req.mode not in ("constrained", "free"):
        raise InputError("mode must be constrained or free")
    if not any(line.words for line in lines):
        raise InputError("There is no text to correct.")
    preset = PRESETS.get(req.preset, PRESETS["standard"])
    vision = " and the attached page image" if (req.vision and image_jpeg) else ""
    consensus = [line.text for line in lines]
    if req.mode == "constrained":
        marked = marked_lines(lines)
        if not any("⟦" in m for m in marked):
            return {"mode": req.mode, "provider": None, "model": None, "lines": consensus, "reverted": 0,
                    "changed_words": 0, "flagged_words": 0, "line_count_ok": True,
                    "note": "No low-confidence words, so there was nothing to correct.", "diff": []}
        prompt = CONSTRAINED_PROMPT.format(preset=preset, vision=vision, n=len(lines),
                                           lines="\n".join(f"{i + 1}. {m}" for i, m in enumerate(marked)))
    else:
        prompt = FREE_PROMPT.format(preset=preset, vision=vision, lines="\n".join(consensus))
    raw, provider, model = _complete(prompt, req, image_jpeg if req.vision else None)
    proposed = [re.sub(r"^\d+\.\s*", "", x) for x in _parse_lines(raw)]
    # a model that echoes a marker unresolved ("⟦te|to⟧") gets its first option
    proposed = [re.sub(r"⟦([^|⟧]*)[^⟧]*⟧", r"\1", p) for p in proposed]
    line_count_ok = len(proposed) == len(lines)
    reverted = 0
    if req.mode == "constrained":
        if not line_count_ok:  # can't map lines back safely: keep the consensus, say so
            proposed = consensus
        proposed, reverted = enforce(lines, proposed)
    before, after = "\n".join(consensus), "\n".join(proposed)
    diff = word_diff(before, after)
    changed = sum(max(len(d.get("before", "").split()), len(d.get("after", "").split()))
                  for d in diff if d["op"] != "equal")
    return {"mode": req.mode, "provider": provider, "model": model, "lines": proposed, "reverted": reverted,
            "changed_words": changed, "flagged_words": sum(w.flagged for line in lines for w in line.words),
            "line_count_ok": line_count_ok,
            "note": None if line_count_ok else "The LLM returned a different number of lines; its changes were not applied.",
            "diff": diff}
