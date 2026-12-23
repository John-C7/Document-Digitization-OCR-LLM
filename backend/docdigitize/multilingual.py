"""Multilingual OCR readiness and scaffolding (Section 17).

IMPORTANT — EXPERIMENTAL RESEARCH SCAFFOLDING:
Non-Latin and multilingual recognition (including Kannada + English mixed documents)
is **experimental** and NOT complete until backed by suitable labeled datasets,
language-specific model weights, and benchmark evaluations. Only the English (`en`)
pack is currently evaluated against benchmarks in this repository.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .errors import InputError

_HSPACE_RE = re.compile(r"[ \t\u00A0\u200B\uFEFF]+")


@dataclass(frozen=True)
class LanguagePack:
    code: str
    label: str
    scripts: tuple[str, ...]
    evaluated: bool
    experimental: bool
    supports_crnn: bool
    notes: str


LANGUAGE_PACKS: dict[str, LanguagePack] = {
    "en": LanguagePack(
        code="en",
        label="English",
        scripts=("Latin",),
        evaluated=True,
        experimental=False,
        supports_crnn=True,
        notes="Evaluated baseline pack (Latin ASCII + IAM CRNN vocabulary).",
    ),
    "kn": LanguagePack(
        code="kn",
        label="Kannada",
        scripts=("Kannada",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental scaffolding only: requires Kannada OCR weights and benchmark evaluation.",
    ),
    "en+kn": LanguagePack(
        code="en+kn",
        label="Kannada + English",
        scripts=("Kannada", "Latin"),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental scaffolding only: mixed Kannada/English requires dedicated datasets and evaluation.",
    ),
    "hi": LanguagePack(
        code="hi",
        label="Hindi (Devanagari)",
        scripts=("Devanagari",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental scaffolding only: requires Devanagari OCR weights and evaluation.",
    ),
    "fr": LanguagePack(
        code="fr",
        label="French",
        scripts=("Latin",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental: accented Latin characters are outside the IAM CRNN vocabulary.",
    ),
    "de": LanguagePack(
        code="de",
        label="German",
        scripts=("Latin",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental: umlauts and ß are outside the IAM CRNN vocabulary.",
    ),
    "es": LanguagePack(
        code="es",
        label="Spanish",
        scripts=("Latin",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental: accented Latin characters and ñ are outside the IAM CRNN vocabulary.",
    ),
    "ru": LanguagePack(
        code="ru",
        label="Russian (Cyrillic)",
        scripts=("Cyrillic",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental scaffolding only: requires Cyrillic OCR weights and evaluation.",
    ),
    "ar": LanguagePack(
        code="ar",
        label="Arabic",
        scripts=("Arabic",),
        evaluated=False,
        experimental=True,
        supports_crnn=False,
        notes="Experimental scaffolding only: requires RTL layout handling, Arabic weights, and evaluation.",
    ),
}

_CRNN_EXCLUDED_REASON = (
    "The IAM CRNN model uses a 42-symbol uppercase English vocabulary and cannot "
    "recognize non-Latin, mixed-script, or accented/non-English text."
)

# Minimum share of script characters required before a secondary script triggers
# experimental routing or excludes CRNN. Filters isolated OCR hallucinations
# (e.g. 3 stray Han chars at 0.92% on an English 1860 ledger) while preserving
# real non-Latin text detection.
MIN_NON_LATIN_RATIO = 0.02


def _significant_scripts(detection: dict, min_ratio: float = MIN_NON_LATIN_RATIO) -> set[str]:
    raw = detection.get("scripts") or {}
    primary = detection.get("primary_script")
    out: set[str] = set()
    for name, info in raw.items():
        ratio = info.get("ratio", 0.0) if isinstance(info, dict) else 0.0
        if ratio >= min_ratio or name == primary:
            out.add(name)
    return out


def _classify_char(ch: str) -> str | None:
    cp = ord(ch)
    if ch.isspace():
        return None
    # Ignore ASCII digits
    if 0x30 <= cp <= 0x39:
        return None
    cat = unicodedata.category(ch)
    # Filter punctuation, symbols, separators, controls, and numbers before script blocks
    # so e.g. ×, ÷, Devanagari danda ।, and Arabic comma ، are not counted as script chars,
    # while Indic matras/viramas (category M) still count accurately.
    if cat.startswith(("P", "S", "Z", "C", "N")):
        return None
    # Script-specific Unicode blocks
    if 0x0C80 <= cp <= 0x0CFF:
        return "Kannada"
    if 0x0900 <= cp <= 0x097F:
        return "Devanagari"
    if (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
    ):
        return "Arabic"
    if 0x0400 <= cp <= 0x04FF or 0x0500 <= cp <= 0x052F:
        return "Cyrillic"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "Greek"
    if 0x3040 <= cp <= 0x309F:
        return "Hiragana"
    if 0x30A0 <= cp <= 0x30FF:
        return "Katakana"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return "Hangul"
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return "Han"
    if (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "Latin"

    if cat.startswith("L"):
        return "Other"
    return None


def _has_accented_latin(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF) and unicodedata.category(ch).startswith("L"):
            return True
    return False


def detect_scripts(text: str) -> dict:
    """Classify characters in `text` into Unicode script buckets."""
    counts: dict[str, int] = {}
    for ch in text or "":
        script = _classify_char(ch)
        if script is not None:
            counts[script] = counts.get(script, 0) + 1

    total = sum(counts.values())
    if total == 0:
        return {
            "primary_script": "Unknown",
            "mixed_script": False,
            "total_script_chars": 0,
            "scripts": {},
        }

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    scripts = {
        name: {"chars": count, "ratio": round(count / total, 4)}
        for name, count in ordered
    }
    significant = [name for name, count in ordered if count / total >= 0.10]
    return {
        "primary_script": ordered[0][0],
        "mixed_script": len(significant) >= 2,
        "total_script_chars": total,
        "scripts": scripts,
    }


def normalize_unicode(text: str, script: str | None = None) -> str:
    """Apply NFC normalization and tidy horizontal whitespace without losing script content.

    Preserves combining marks, Indic matras/viramas, ZWJ/ZWNJ, and line breaks.
    """
    _ = script  # Reserved for script-specific rules when benchmarked packs are added
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HSPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    return "\n".join(lines)


def _infer_pack(detection: dict) -> str | None:
    scripts = _significant_scripts(detection)
    primary = detection.get("primary_script")
    if "Kannada" in scripts and "Latin" in scripts:
        return "en+kn"
    if primary == "Kannada":
        return "kn"
    if primary == "Devanagari":
        return "hi"
    if primary == "Arabic":
        return "ar"
    if primary == "Cyrillic":
        return "ru"
    if primary == "Latin":
        return "en"
    return None


def route_engines_for_script(
    detection: dict,
    available_engines: list[str],
    language_pack: str | None = None,
) -> dict:
    """Recommend compatible OCR engines and explain exclusions for detected scripts."""
    if language_pack is not None and language_pack not in LANGUAGE_PACKS:
        raise InputError(f"Unknown language pack {language_pack!r}; valid packs: {sorted(LANGUAGE_PACKS)}.")

    suggested_pack = language_pack if language_pack is not None else _infer_pack(detection)
    pack = LANGUAGE_PACKS.get(suggested_pack) if suggested_pack else None
    scripts = _significant_scripts(detection)
    non_latin = bool(scripts - {"Latin"})
    mixed = bool(detection.get("mixed_script"))
    non_english_pack = pack is not None and not pack.supports_crnn

    recommended: list[str] = []
    excluded: list[dict[str, str]] = []
    notes: list[str] = []

    if non_latin or mixed or non_english_pack:
        notes.append(
            "Experimental research scaffolding: non-Latin and multilingual recognition "
            "is not complete until backed by suitable datasets and evaluations."
        )
    if pack is not None and pack.experimental:
        notes.append(pack.notes)

    for engine in available_engines:
        if engine == "crnn" and (non_latin or mixed or non_english_pack):
            excluded.append({"engine": engine, "reason": _CRNN_EXCLUDED_REASON})
            continue
        recommended.append(engine)

    if "Kannada" in scripts and any(e in recommended for e in ("paddle", "tesseract", "easyocr")):
        notes.append(
            "Kannada script requires dedicated language weights (e.g. Tesseract 'kan' "
            "traineddata or experimental multilingual models) before production accuracy."
        )
    if "Arabic" in scripts:
        notes.append("Arabic script requires right-to-left (RTL) reading-order support, which is not yet evaluated.")

    return {
        "recommended_engines": recommended,
        "excluded_engines": excluded,
        "suggested_pack": suggested_pack,
        "notes": notes,
    }


def evaluate_multilingual_readiness(
    pages: list[dict],
    available_engines: list[str] | None = None,
    *,
    final_text: str | None = None,
) -> dict:
    """Assess scripts across page lines (or finalized text) and return experimental readiness guidance."""
    engines = list(available_engines) if available_engines is not None else ["paddle", "crnn", "tesseract", "easyocr"]
    if final_text is not None:
        full_text = normalize_unicode(final_text)
    else:
        chunks: list[str] = []
        for p in pages or []:
            for line in p.get("lines") or []:
                txt = line.get("text")
                if isinstance(txt, str) and txt.strip():
                    chunks.append(txt)
        full_text = normalize_unicode("\n".join(chunks))
    detection = detect_scripts(full_text)
    accented = _has_accented_latin(full_text)
    scripts = _significant_scripts(detection)
    has_non_latin = bool(scripts - {"Latin"})
    experimental = bool(detection["mixed_script"] or has_non_latin or accented)

    routing = route_engines_for_script(detection, engines, language_pack=None)
    recommended = list(routing["recommended_engines"])
    excluded = list(routing["excluded_engines"])
    notes = list(routing["notes"])

    # If accented Latin was found without a non-English pack explicitly set, still exclude CRNN
    if accented and "crnn" in recommended:
        recommended.remove("crnn")
        excluded.append({"engine": "crnn", "reason": _CRNN_EXCLUDED_REASON})
        notes.append("Accented Latin characters detected; experimental multilingual handling applies.")

    return {
        "primary_script": detection["primary_script"],
        "mixed_script": detection["mixed_script"],
        "experimental": experimental,
        "scripts": detection["scripts"],
        "recommended_engines": recommended,
        "excluded_engines": excluded,
        "notes": notes,
    }
