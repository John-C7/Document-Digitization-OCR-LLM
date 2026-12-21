"""Structured information extraction from finalized OCR runs (Section 16).

Extracts names, dates, addresses, reference numbers, titles, key-value pairs, table
summaries, and validated custom regex fields strictly from `review.final_words` /
`review.final_lines` (Rule 9: "One final text").

Every extracted field carries exact source coordinates (`page`, `line_id`, `word_indices`,
union `box`), confidence, uncertainty (`1.0 - confidence`), deterministic `field_id`, and
human verification state preserved across re-extractions.
"""
from __future__ import annotations

import hashlib
import re
import time

from . import review
from .errors import InputError

FIELD_TYPES = ("name", "date", "address", "reference_number", "title", "table", "key_value", "custom")
VERIFICATION_STATUSES = ("unverified", "verified", "rejected", "edited")
MAX_CUSTOM_SPECS = 20
MAX_LABEL_LEN = 80
MAX_PATTERN_LEN = 200
MAX_CUSTOM_MATCHES_PER_PAGE = 25
MAX_CUSTOM_LINE_CHARS = 2000
MAX_VERIFIED_VALUE_LEN = 500

_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
)
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"),
    re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:\d{4}|\d{2})\b"),
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS},?\s+\d{{4}}\b", re.IGNORECASE),
]
_REF_PATTERNS = [
    re.compile(r"\bINV-[A-Z0-9][A-Z0-9/_-]{1,}\b", re.IGNORECASE),
    re.compile(r"\bRef(?:erence)?\s*[:#]\s*[A-Z0-9][A-Z0-9/_-]{2,}\b", re.IGNORECASE),
    re.compile(r"\bRef(?:erence)?\s+(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}\b", re.IGNORECASE),
    re.compile(r"\bOrder\s*(?:#|No\.?)\s*[A-Z0-9][A-Z0-9/_-]*\b", re.IGNORECASE),
    re.compile(r"\bOrder\s+(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}\b", re.IGNORECASE),
    re.compile(r"\bCase\s*(?:#|No\.?)\s*[A-Z0-9][A-Z0-9/_-]*\b", re.IGNORECASE),
    re.compile(r"\bCase\s+(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}\b", re.IGNORECASE),
    re.compile(r"\bID\s*[:#]\s*[A-Z0-9][A-Z0-9/_-]{1,}\b", re.IGNORECASE),
    re.compile(r"\bNo\.\s*[A-Z0-9][A-Z0-9/_-]{2,}\b", re.IGNORECASE),
]
_ADDRESS_PATTERNS = [
    re.compile(
        r"\b\d{1,5}\s+[A-Z0-9][A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,3}\s+"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct|Place|Pl)\.?"
        r"(?:,?\s*(?:Apt|Suite|Ste|Unit|#)\.?\s*[A-Za-z0-9-]+)?"
        r"(?:,\s*[A-Za-z .'-]+(?:,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?)?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}\b"),
    re.compile(r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b"),
    re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"),
]
_HONORIFIC_NAME_RE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")
_LABELED_NAME_RE = re.compile(
    r"\b(?:Name|From|To|Signed|Author)\s*:\s*([A-Z][a-zA-Z.'-]*(?:\s+[A-Z][a-zA-Z.'-]*){0,3})"
)
_KV_RE = re.compile(r"^\s*([A-Za-z][A-Za-z _-]{0,40}?)\s*:\s*(.+?)\s*$")
_SKIP_KV_LABELS = frozenset({"http", "https", "ftp", "mailto", "tel"})
_QUANT_CHARS = frozenset({"+", "*"})


def _quantifier_info(pattern: str, idx: int) -> tuple[bool, bool, int]:
    """Inspect a quantifier starting at idx.

    Returns ``(is_multi_repeat, is_unbounded, end_idx)`` where ``end_idx`` is the
    first index after the quantifier (and an optional lazy ``?`` modifier).
    """
    n = len(pattern)
    if idx >= n:
        return False, False, idx
    ch = pattern[idx]
    if ch in _QUANT_CHARS:
        end = idx + 1
        if end < n and pattern[end] == "?":
            end += 1
        return True, True, end
    if ch == "{":
        m = re.match(r"\{(\d+)(?:,(\d*))?\}", pattern[idx:])
        if m:
            lo = int(m.group(1))
            has_comma = "," in m.group(0)
            hi_raw = m.group(2)
            end = idx + m.end()
            if end < n and pattern[end] == "?":
                end += 1
            if not has_comma:
                return lo >= 2, False, end
            if hi_raw == "":
                return True, True, end
            return int(hi_raw) >= 2, False, end
    return False, False, idx


def _is_quantified_at(pattern: str, idx: int) -> bool:
    """Return True if a repeat quantifier (+, *, or {m,n} with max >= 2 / unbounded) starts at idx."""
    is_multi, _, _ = _quantifier_info(pattern, idx)
    return is_multi


def _split_top_level_alternations(body: str) -> list[str]:
    """Split a group body on unescaped top-level '|' outside character classes."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_class = False
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            buf.append(body[i:i + 2])
            i += 2
            continue
        if in_class:
            buf.append(c)
            if c == "]":
                in_class = False
            i += 1
            continue
        if c == "[":
            in_class = True
            buf.append(c)
        elif c == "(":
            depth += 1
            buf.append(c)
        elif c == ")":
            depth = max(0, depth - 1)
            buf.append(c)
        elif c == "|" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(c)
        i += 1
    parts.append("".join(buf))
    return parts


def _branches_overlap(branches: list[str]) -> bool:
    """Conservative overlap check for alternations inside a quantified group."""
    if len(branches) < 2:
        return False
    # If any branch is empty, or contains a quantifier/wildcard, treat as overlapping under repetition
    first_tokens: list[str] = []
    for br in branches:
        stripped = br.strip()
        if not stripped:
            return True
        if any(tok in stripped for tok in (".", "+", "*", "?", "{", "\\", "[")):
            return True
        first_tokens.append(stripped[0].casefold())
    # Common starting character (e.g. (a|aa)+, (a|ab)+) indicates prefix overlap
    return len(set(first_tokens)) < len(first_tokens)


def _check_redos(pattern: str) -> None:
    """Reject regex patterns with obvious catastrophic-backtracking structures."""
    stack: list[dict] = []  # each frame: {"start": int, "has_quant": bool, "has_alt": bool, "has_backref": bool, "open": int}
    in_class = False
    class_start = -1
    unbounded_count = 0
    prev_quant_end = -1
    i = 0
    n = len(pattern)

    def _record_quant(atom_start: int, quant_idx: int) -> int:
        nonlocal unbounded_count, prev_quant_end
        is_multi, is_unbounded, q_end = _quantifier_info(pattern, quant_idx)
        if not is_multi:
            return quant_idx
        if is_unbounded:
            unbounded_count += 1
            if unbounded_count > 3:
                raise InputError("Custom regex pattern rejected: too many unbounded quantifiers.")
        if atom_start == prev_quant_end:
            raise InputError("Custom regex pattern rejected: adjacent quantifiers may cause catastrophic backtracking.")
        prev_quant_end = q_end
        if stack:
            stack[-1]["has_quant"] = True
        return q_end

    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            if not in_class:
                nxt = pattern[i + 1]
                atom_start = i
                if "1" <= nxt <= "9":
                    if _is_quantified_at(pattern, i + 2):
                        raise InputError("Custom regex pattern rejected: quantified backreference may cause catastrophic backtracking.")
                    if stack:
                        stack[-1]["has_backref"] = True
                q_end = _record_quant(atom_start, i + 2)
                if q_end > i + 2:
                    i = q_end
                    continue
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
                q_end = _record_quant(class_start, i + 1)
                if q_end > i + 1:
                    i = q_end
                    continue
            i += 1
            continue
        if ch == "[":
            in_class = True
            class_start = i
            i += 1
            continue
        if ch == "(":
            # Named backreference (?P=name)
            if i + 3 < n and pattern[i + 1] == "?" and pattern[i + 2] == "P" and pattern[i + 3] == "=":
                close = pattern.find(")", i + 4)
                if close >= 0:
                    if _is_quantified_at(pattern, close + 1):
                        raise InputError("Custom regex pattern rejected: quantified backreference may cause catastrophic backtracking.")
                    if stack:
                        stack[-1]["has_backref"] = True
                    i = close + 1
                    continue
            # Skip group header prefix (?:, (?P<name>, (?i:, etc.)
            start = i + 1
            if i + 2 < n and pattern[i + 1] == "?":
                if pattern[i + 2] == ":":
                    start = i + 3
                elif pattern[i + 2] in ("=", "!"):
                    start = i + 3
                elif pattern[i + 2] == "<" and i + 3 < n and pattern[i + 3] in ("=", "!"):
                    start = i + 4
                elif pattern[i + 2] == "P" and i + 3 < n and pattern[i + 3] == "<":
                    gt = pattern.find(">", i + 4)
                    if gt >= 0:
                        start = gt + 1
                elif pattern[i + 2] in "aiLmsux-":
                    colon = pattern.find(":", i + 2)
                    paren = pattern.find(")", i + 2)
                    if colon >= 0 and (paren < 0 or colon < paren):
                        if re.match(r"^[aiLmsux-]+$", pattern[i + 2:colon]):
                            start = colon + 1
            stack.append({"start": start, "has_quant": False, "has_alt": False, "has_backref": False, "open": i})
            i = start
            continue
        if ch == ")":
            if stack:
                frame = stack.pop()
                body = pattern[frame["start"]:i]
                outer_is_multi, outer_is_unbounded, q_end = _quantifier_info(pattern, i + 1)
                if outer_is_multi:
                    if frame["has_backref"]:
                        raise InputError("Custom regex pattern rejected: backreference inside quantified group may cause catastrophic backtracking.")
                    if frame["has_quant"]:
                        raise InputError("Custom regex pattern rejected: nested quantifiers may cause catastrophic backtracking.")
                    if frame["has_alt"]:
                        branches = _split_top_level_alternations(body)
                        if _branches_overlap(branches):
                            raise InputError("Custom regex pattern rejected: quantified overlapping alternation may cause catastrophic backtracking.")
                    if outer_is_unbounded:
                        unbounded_count += 1
                        if unbounded_count > 3:
                            raise InputError("Custom regex pattern rejected: too many unbounded quantifiers.")
                    if frame["open"] == prev_quant_end:
                        raise InputError("Custom regex pattern rejected: adjacent quantifiers may cause catastrophic backtracking.")
                    prev_quant_end = q_end
                    if stack:
                        stack[-1]["has_quant"] = True
                    i = q_end
                    continue
                if stack:
                    if frame["has_quant"]:
                        stack[-1]["has_quant"] = True
                    if frame["has_backref"]:
                        stack[-1]["has_backref"] = True
            i += 1
            continue
        if ch == "|" and stack:
            stack[-1]["has_alt"] = True
            i += 1
            continue
        # Ordinary single-character atom: check if followed by a quantifier
        q_end = _record_quant(i, i + 1)
        if q_end > i + 1:
            i = q_end
            continue
        i += 1


def _validate_custom_specs(custom_fields: list[dict] | None) -> list[dict]:
    """Validate and normalize custom regex extraction specifications."""
    if not custom_fields:
        return []
    if not isinstance(custom_fields, list):
        raise InputError("custom_fields must be a list of specification objects.")
    if len(custom_fields) > MAX_CUSTOM_SPECS:
        raise InputError(f"At most {MAX_CUSTOM_SPECS} custom extraction fields are allowed.")

    normalized: list[dict] = []
    for idx, spec in enumerate(custom_fields):
        if not isinstance(spec, dict):
            raise InputError(f"custom_fields[{idx}] must be an object.")
        label = spec.get("label")
        pattern = spec.get("pattern")
        field_type = spec.get("field_type", "custom")

        if not isinstance(label, str) or not label.strip() or len(label.strip()) > MAX_LABEL_LEN:
            raise InputError(f"custom_fields[{idx}].label must be a non-empty string up to {MAX_LABEL_LEN} characters.")
        if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_PATTERN_LEN:
            raise InputError(f"custom_fields[{idx}].pattern must be a non-empty string up to {MAX_PATTERN_LEN} characters.")
        if field_type not in FIELD_TYPES:
            raise InputError(f"custom_fields[{idx}].field_type must be one of {FIELD_TYPES}.")

        _check_redos(pattern)
        try:
            re.compile(pattern)
        except re.error as exc:
            raise InputError(f"custom_fields[{idx}].pattern is not a valid regular expression: {exc}") from exc

        normalized.append({
            "label": label.strip(),
            "pattern": pattern,
            "field_type": field_type,
        })
    return normalized


def _union_box(boxes: list[list[float] | tuple[float, ...] | None]) -> list[float] | None:
    valid = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
    if not valid:
        return None
    return [
        min(float(b[0]) for b in valid),
        min(float(b[1]) for b in valid),
        max(float(b[2]) for b in valid),
        max(float(b[3]) for b in valid),
    ]


def _clamp_conf(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def _field_id(field_type: str, page: int, line_id: int | None, label: str, value: str, word_indices: list[int]) -> str:
    payload = f"{field_type}|{page}|{line_id}|{label}|{value}|{word_indices}"
    return "f_" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _build_line_data(run: dict, page: dict) -> list[dict]:
    fwords_per_line = review.final_words(run, page)
    flines = review.final_lines(run, page)
    out: list[dict] = []
    for li, line in enumerate(page.get("lines") or []):
        orig_words = line.get("words") or []
        fwords = fwords_per_line[li] if li < len(fwords_per_line) else []
        kept: list[tuple[int, int, int, str, dict]] = []  # (s0, s1, wi, text, orig_word)
        parts: list[str] = []
        pos = 0
        for wi, (orig_w, w_text) in enumerate(zip(orig_words, fwords)):
            cleaned = " ".join((w_text or "").split())
            if not cleaned:
                continue
            if parts:
                pos += 1
            s0 = pos
            s1 = pos + len(cleaned)
            parts.append(cleaned)
            kept.append((s0, s1, wi, cleaned, orig_w))
            pos = s1
        if parts:
            text = " ".join(parts)
        elif li < len(flines):
            text = " ".join((flines[li] or "").split())
        else:
            text = ""
        if not text:
            continue
        out.append({
            "page": page["index"],
            "line_id": line.get("id"),
            "li": li,
            "text": text,
            "box": list(line["box"]) if isinstance(line.get("box"), (list, tuple)) and len(line["box"]) == 4 else None,
            "conf": float(line.get("conf", 0.0)),
            "spans": kept,
        })
    return out


def _span_location(ldata: dict, start: int, end: int) -> tuple[list[int], list[float] | None, float, float]:
    matched = [item for item in ldata["spans"] if item[1] > start and item[0] < end]
    if matched:
        word_indices = [item[2] for item in matched]
        box = _union_box([item[4].get("box") for item in matched]) or ldata["box"]
        confs = [float(item[4].get("conf", ldata["conf"])) for item in matched]
        conf = _clamp_conf(sum(confs) / len(confs))
    else:
        word_indices = []
        box = ldata["box"]
        conf = _clamp_conf(ldata["conf"])
    uncertainty = round(1.0 - conf, 3)
    return word_indices, box, conf, uncertainty


def _make_field(
    field_type: str,
    label: str,
    value: str,
    page: int,
    line_id: int | None,
    word_indices: list[int],
    box: list[float] | None,
    conf: float,
    extraction_method: str,
    source_text: str = "",
) -> dict:
    conf = _clamp_conf(conf)
    uncertainty = round(1.0 - conf, 3)
    fid = _field_id(field_type, page, line_id, label, value, word_indices)
    return {
        "field_id": fid,
        "field_type": field_type,
        "label": label,
        "value": value,
        "confidence": conf,
        "uncertainty": uncertainty,
        "extraction_method": extraction_method,
        "source_text": source_text,
        "source_location": {
            "page": page,
            "line_id": line_id,
            "word_indices": word_indices,
            "box": box,
        },
        "verification_status": "unverified",
        "verified_value": None,
    }


def _compute_summary(fields: list[dict]) -> dict:
    counts = {s: 0 for s in VERIFICATION_STATUSES}
    by_type: dict[str, int] = {}
    for f in fields:
        st = f.get("verification_status", "unverified")
        counts[st] = counts.get(st, 0) + 1
        ft = f.get("field_type", "custom")
        by_type[ft] = by_type.get(ft, 0) + 1
    return {
        "total": len(fields),
        "verified": counts["verified"],
        "rejected": counts["rejected"],
        "edited": counts["edited"],
        "unverified": counts["unverified"],
        "by_type": by_type,
    }


def _looks_like_date(text: str) -> bool:
    return any(p.fullmatch(text.strip()) for p in _DATE_PATTERNS)


def _looks_like_kv(text: str) -> bool:
    m = _KV_RE.match(text)
    if not m:
        return False
    label = " ".join(m.group(1).split())
    return 1 <= len(label.split()) <= 4 and label.lower() not in _SKIP_KV_LABELS


def _heading_line_ids(page: dict) -> list[int]:
    struct = page.get("structure")
    if not isinstance(struct, dict):
        return []
    regions = [r for r in (struct.get("regions") or []) if isinstance(r, dict)]
    ordered = sorted(regions, key=lambda r: 0 if r.get("reading_order") is None else r["reading_order"])
    out: list[int] = []
    for r in ordered:
        if r.get("region_type") == "heading":
            for lid in r.get("line_ids") or []:
                if isinstance(lid, int):
                    out.append(lid)
    return out


def _add_regex_matches(
    out: list[dict],
    ldata: dict,
    patterns: list[re.Pattern[str]],
    field_type: str,
    label: str,
    method: str,
) -> None:
    text = ldata["text"]
    taken: list[tuple[int, int]] = []
    for pat in patterns:
        for m in pat.finditer(text):
            s0, s1 = m.span()
            if s1 <= s0:
                continue
            if any(not (s1 <= a or s0 >= b) for a, b in taken):
                continue
            val = m.group(0).strip()
            if not val:
                continue
            taken.append((s0, s1))
            wi, box, conf, _ = _span_location(ldata, s0, s1)
            out.append(_make_field(field_type, label, val, ldata["page"], ldata["line_id"], wi, box, conf, method, ldata["text"]))


def extract_run(
    run: dict,
    *,
    custom_fields: list[dict] | None = None,
    include_tables: bool = True,
) -> dict:
    """Extract structured fields from a run using finalized review/correction/OCR text."""
    specs = _validate_custom_specs(custom_fields)
    compiled_specs = [(spec, re.compile(spec["pattern"])) for spec in specs]

    prev_verified: dict[str, tuple[str, str | None]] = {}
    for prev_f in (run.get("extraction") or {}).get("fields") or []:
        if not isinstance(prev_f, dict):
            continue
        pfid = prev_f.get("field_id")
        pst = prev_f.get("verification_status")
        if pfid and pst in VERIFICATION_STATUSES and pst != "unverified":
            prev_verified[pfid] = (pst, prev_f.get("verified_value"))

    fields: list[dict] = []
    pages = run.get("pages") or []
    found_heading_title = False
    p0_lines: list[dict] = []

    for p_pos, page in enumerate(pages):
        p_idx = page.get("index", 0)
        line_items = _build_line_data(run, page)
        if p_pos == 0:
            p0_lines = line_items
        by_lid = {item["line_id"]: item for item in line_items if item["line_id"] is not None}

        # Title: first heading region line on page
        if not found_heading_title:
            for lid in _heading_line_ids(page):
                if lid in by_lid:
                    ld = by_lid[lid]
                    wi, box, conf, _ = _span_location(ld, 0, len(ld["text"]))
                    fields.append(_make_field("title", "Title", ld["text"], p_idx, ld["line_id"], wi, box, conf, "structure_heading", ld["text"]))
                    found_heading_title = True
                    break

        custom_counts = [0] * len(compiled_specs)

        for ld in line_items:
            text = ld["text"]

            # Dates
            _add_regex_matches(fields, ld, _DATE_PATTERNS, "date", "Date", "regex")

            # Reference numbers
            _add_regex_matches(fields, ld, _REF_PATTERNS, "reference_number", "Reference Number", "regex")

            # Addresses
            _add_regex_matches(fields, ld, _ADDRESS_PATTERNS, "address", "Address", "regex")

            # Names: honorifics + explicit labels
            taken_name_spans: list[tuple[int, int]] = []
            for m in _HONORIFIC_NAME_RE.finditer(text):
                s0, s1 = m.span()
                taken_name_spans.append((s0, s1))
                wi, box, conf, _ = _span_location(ld, s0, s1)
                fields.append(_make_field("name", "Name", m.group(0).strip(), p_idx, ld["line_id"], wi, box, conf, "regex_honorific", text))
            for m in _LABELED_NAME_RE.finditer(text):
                s0, s1 = m.span(1)
                if any(not (s1 <= a or s0 >= b) for a, b in taken_name_spans):
                    continue
                val = m.group(1).strip()
                if not val:
                    continue
                taken_name_spans.append((s0, s1))
                wi, box, conf, _ = _span_location(ld, s0, s1)
                fields.append(_make_field("name", "Name", val, p_idx, ld["line_id"], wi, box, conf, "regex_label", text))

            # Key-value pairs
            kv_match = _KV_RE.match(text)
            if kv_match:
                raw_label = " ".join(kv_match.group(1).split())
                raw_val = kv_match.group(2).strip()
                if (
                    raw_val
                    and not raw_val.startswith("//")
                    and 1 <= len(raw_label.split()) <= 4
                    and raw_label.lower() not in _SKIP_KV_LABELS
                ):
                    wi, box, conf, _ = _span_location(ld, 0, len(text))
                    fields.append(_make_field("key_value", raw_label, raw_val, p_idx, ld["line_id"], wi, box, conf, "key_value_line", text))

            # Custom regex specs
            custom_text = text[:MAX_CUSTOM_LINE_CHARS]
            for s_idx, (spec, compiled) in enumerate(compiled_specs):
                if custom_counts[s_idx] >= MAX_CUSTOM_MATCHES_PER_PAGE:
                    continue
                for m in compiled.finditer(custom_text):
                    if custom_counts[s_idx] >= MAX_CUSTOM_MATCHES_PER_PAGE:
                        break
                    s0, s1 = m.span()
                    if s1 <= s0:
                        continue
                    val = m.group(0).strip()
                    if not val:
                        continue
                    wi, box, conf, _ = _span_location(ld, s0, s1)
                    fields.append(_make_field(
                        spec["field_type"],
                        spec["label"],
                        val,
                        p_idx,
                        ld["line_id"],
                        wi,
                        box,
                        conf,
                        "custom_regex",
                        text,
                    ))
                    custom_counts[s_idx] += 1

        # Tables
        if include_tables:
            for t_idx, tbl in enumerate(page.get("tables") or []):
                rows = int(tbl.get("rows") or 0)
                cols = int(tbl.get("cols") or 0)
                preview_cells: list[str] = []
                for cell in tbl.get("cells") or []:
                    if int(cell.get("row", -1)) == 0:
                        ct = str(cell.get("text") or "").strip()
                        if ct:
                            preview_cells.append(ct)
                if preview_cells:
                    preview = " | ".join(preview_cells[:4])
                    val = f"{rows}x{cols} table: {preview}"
                else:
                    val = f"{rows}x{cols} table"
                raw_box = tbl.get("box")
                box = list(raw_box) if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4 else None
                raw_conf = tbl.get("conf")
                conf = float(raw_conf) if isinstance(raw_conf, (int, float)) else (0.8 if tbl.get("supported", True) else 0.5)
                fields.append(_make_field("table", f"Table {t_idx + 1}", val, p_idx, None, [], box, conf, "table_detector", val))

    # Fallback title on page 0 when no heading region was found
    if not found_heading_title and pages:
        for ld in p0_lines:
            wc = len(ld["text"].split())
            if 2 <= wc <= 12 and not _looks_like_date(ld["text"]) and not _looks_like_kv(ld["text"]):
                wi, box, conf, _ = _span_location(ld, 0, len(ld["text"]))
                fields.insert(0, _make_field("title", "Title", ld["text"], pages[0].get("index", 0), ld["line_id"], wi, box, conf, "top_line_heuristic", ld["text"]))
                break

    # Deduplicate by field_id and restore human verification status
    deduped: list[dict] = []
    seen_ids: set[str] = set()
    for f in fields:
        fid = f["field_id"]
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        if fid in prev_verified:
            st, val = prev_verified[fid]
            f["verification_status"] = st
            f["verified_value"] = val
        deduped.append(f)

    return {
        "fields": deduped,
        "custom_specs": specs,
        "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": _compute_summary(deduped),
    }


def verify_field(run: dict, field_id: str, status: str, value: str | None = None) -> dict:
    """Update the verification status of an extracted field on `run`."""
    if status not in VERIFICATION_STATUSES:
        raise InputError(f"Unknown verification status {status!r}; use one of {VERIFICATION_STATUSES}.")
    cleaned_value: str | None = None
    if status == "edited":
        if not isinstance(value, str):
            raise InputError("An edited verification status requires a string value.")
        cleaned_value = value.strip()
        if not cleaned_value or len(cleaned_value) > MAX_VERIFIED_VALUE_LEN:
            raise InputError(f"Edited value must be 1 to {MAX_VERIFIED_VALUE_LEN} characters.")

    extraction = run.get("extraction")
    if not isinstance(extraction, dict) or not isinstance(extraction.get("fields"), list):
        raise InputError("This run has no extracted fields to verify.")

    target = next((f for f in extraction["fields"] if f.get("field_id") == field_id), None)
    if target is None:
        raise InputError(f"No extracted field with id {field_id!r}.")

    target["verification_status"] = status
    target["verified_value"] = cleaned_value if status == "edited" else None
    extraction["summary"] = _compute_summary(extraction["fields"])
    return extraction
