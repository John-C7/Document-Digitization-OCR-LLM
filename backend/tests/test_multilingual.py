"""Tests for docdigitize.multilingual (Section 17) and non-Latin export round-trips."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from docdigitize import export, multilingual, review
from docdigitize.errors import InputError


def test_detect_scripts_single_and_mixed() -> None:
    kn = multilingual.detect_scripts("ಕನ್ನಡ ದಾಖಲೆ 123!")
    assert kn["primary_script"] == "Kannada"
    assert kn["mixed_script"] is False
    assert kn["scripts"]["Kannada"]["ratio"] == 1.0

    mixed = multilingual.detect_scripts("ಕನ್ನಡ ದಾಖಲೆ English Document")
    assert mixed["mixed_script"] is True
    assert set(mixed["scripts"].keys()) == {"Kannada", "Latin"}

    deva = multilingual.detect_scripts("हिन्दी दस्तावेज़")
    assert deva["primary_script"] == "Devanagari"

    cyr = multilingual.detect_scripts("Привет мир")
    assert cyr["primary_script"] == "Cyrillic"

    arab = multilingual.detect_scripts("مرحبا بالعالم")
    assert arab["primary_script"] == "Arabic"

    empty = multilingual.detect_scripts("12345 !?.,")
    assert empty["primary_script"] == "Unknown"
    assert empty["total_script_chars"] == 0
    assert empty["mixed_script"] is False


def test_normalize_unicode_preserves_scripts_and_newlines() -> None:
    # Decomposed Latin 'e' + combining acute should compose to NFC 'é'
    decomposed = "cafe\u0301   Strasse\r\n  next\t\tline  "
    norm = multilingual.normalize_unicode(decomposed)
    assert norm == "café Strasse\nnext line"

    # Kannada combining vowel signs and virama preserved
    kannada = "ಕನ್ನಡ   ದಾಖಲೆ\nಬೆಂಗಳೂರು"
    assert multilingual.normalize_unicode(kannada, script="Kannada") == "ಕನ್ನಡ ದಾಖಲೆ\nಬೆಂಗಳೂರು"

    # Devanagari matras preserved
    devanagari = "हिन्दी   दस्तावेज़"
    assert multilingual.normalize_unicode(devanagari, script="Devanagari") == "हिन्दी दस्तावेज़"


def test_language_packs_mark_non_english_experimental() -> None:
    assert multilingual.LANGUAGE_PACKS["en"].evaluated is True
    assert multilingual.LANGUAGE_PACKS["en"].experimental is False
    assert multilingual.LANGUAGE_PACKS["en"].supports_crnn is True

    for code in ("kn", "en+kn", "hi", "fr", "de", "es", "ru", "ar"):
        pack = multilingual.LANGUAGE_PACKS[code]
        assert pack.experimental is True
        assert pack.evaluated is False
        assert pack.supports_crnn is False


def test_route_engines_excludes_crnn_for_non_latin_and_non_english() -> None:
    engines = ["paddle", "crnn", "tesseract", "easyocr"]

    det_en = multilingual.detect_scripts("Hello World")
    res_en = multilingual.route_engines_for_script(det_en, engines)
    assert "crnn" in res_en["recommended_engines"]
    assert res_en["excluded_engines"] == []
    assert res_en["suggested_pack"] == "en"

    det_kn = multilingual.detect_scripts("ಕನ್ನಡ ದಾಖಲೆ English text")
    res_kn = multilingual.route_engines_for_script(det_kn, engines)
    assert "crnn" not in res_kn["recommended_engines"]
    assert any(e["engine"] == "crnn" for e in res_kn["excluded_engines"])
    assert res_kn["suggested_pack"] == "en+kn"
    assert any("experimental" in n.lower() for n in res_kn["notes"])

    # Explicit non-English Latin pack excludes CRNN
    res_fr = multilingual.route_engines_for_script(det_en, engines, language_pack="fr")
    assert "crnn" not in res_fr["recommended_engines"]
    assert res_fr["suggested_pack"] == "fr"

    with pytest.raises(InputError):
        multilingual.route_engines_for_script(det_en, engines, language_pack="zz")


def test_evaluate_multilingual_readiness() -> None:
    pages_en = [{"lines": [{"text": "Plain English OCR line"}]}]
    r_en = multilingual.evaluate_multilingual_readiness(pages_en)
    assert r_en["primary_script"] == "Latin"
    assert r_en["mixed_script"] is False
    assert r_en["experimental"] is False
    assert "crnn" in r_en["recommended_engines"]

    pages_accent = [{"lines": [{"text": "café Straße"}]}]
    r_acc = multilingual.evaluate_multilingual_readiness(pages_accent)
    assert r_acc["experimental"] is True
    assert "crnn" not in r_acc["recommended_engines"]

    pages_kn = [{"lines": [{"text": "ಕನ್ನಡ ದಾಖಲೆ"}]}]
    r_kn = multilingual.evaluate_multilingual_readiness(pages_kn)
    assert r_kn["primary_script"] == "Kannada"
    assert r_kn["experimental"] is True
    assert "crnn" not in r_kn["recommended_engines"]

    # NFD decomposed accented Latin ("cafe\u0301") must normalize to NFC and exclude crnn
    pages_nfd = [{"lines": [{"text": "cafe\u0301"}]}]
    r_nfd = multilingual.evaluate_multilingual_readiness(pages_nfd)
    assert r_nfd["experimental"] is True
    assert "crnn" not in r_nfd["recommended_engines"]

    # Math symbols × (U+00D7) and ÷ (U+00F7) stay non-experimental and are not counted as script chars
    for text, expected_script in (("Page 2116 × 2016 px", "Latin"), ("10 ÷ 2 = 5", "Unknown")):
        r_math = multilingual.evaluate_multilingual_readiness([{"lines": [{"text": text}]}])
        assert r_math["primary_script"] == expected_script
        assert r_math["experimental"] is False
        assert "crnn" in r_math["recommended_engines"]
    det_mul = multilingual.detect_scripts("× ÷")
    assert det_mul["total_script_chars"] == 0
    assert det_mul["primary_script"] == "Unknown"

    # Devanagari danda । and Arabic comma ، are punctuation and not counted as script chars
    det_punct = multilingual.detect_scripts("। ،")
    assert det_punct["total_script_chars"] == 0
    assert det_punct["primary_script"] == "Unknown"


def test_tiny_ratio_spurious_non_latin_noise_does_not_exclude_crnn() -> None:
    # Mirrors 03_ledger_table_1860.jpg: 3 stray Han chars among 323 Latin letters (~0.92% ratio).
    noisy_english = ("Ledger entry for goods received and delivered " * 8)[:323]
    noisy_english = " ".join(noisy_english.split()) + " 漢字漢"
    det = multilingual.detect_scripts(noisy_english)
    assert det["primary_script"] == "Latin"
    assert det["scripts"]["Han"]["chars"] == 3
    assert det["scripts"]["Han"]["ratio"] < multilingual.MIN_NON_LATIN_RATIO

    res = multilingual.evaluate_multilingual_readiness([{"lines": [{"text": noisy_english}]}])
    assert res["primary_script"] == "Latin"
    assert res["mixed_script"] is False
    assert res["experimental"] is False
    assert "crnn" in res["recommended_engines"]
    assert res["excluded_engines"] == []

    # Tiny stray Kannada (<2%) must not suggest en+kn or emit Kannada warning notes.
    stray_kn = ("Plain English accounting line item total value " * 6) + " ಕ"
    det_kn = multilingual.detect_scripts(stray_kn)
    assert det_kn["scripts"]["Kannada"]["ratio"] < multilingual.MIN_NON_LATIN_RATIO
    routed_kn = multilingual.route_engines_for_script(det_kn, ["paddle", "crnn", "tesseract"])
    assert routed_kn["suggested_pack"] == "en"
    assert "crnn" in routed_kn["recommended_engines"]
    assert not any("kannada" in n.lower() for n in routed_kn["notes"])

    # Meaningful non-Latin presence (>=2%) still triggers experimental routing and excludes CRNN.
    real_mixed = ("English header line " * 5) + "ಕನ್ನಡ"  # ~6% Kannada
    res_mixed = multilingual.evaluate_multilingual_readiness([{"lines": [{"text": real_mixed}]}])
    assert res_mixed["experimental"] is True
    assert "crnn" not in res_mixed["recommended_engines"]

    # Armenian manuscript (>2% Other script) still triggers experimental warning and excludes CRNN.
    armenian = "Հայերեն ձեռագիր տեքստ"
    res_arm = multilingual.evaluate_multilingual_readiness([{"lines": [{"text": armenian}]}])
    assert res_arm["experimental"] is True
    assert "crnn" not in res_arm["recommended_engines"]



@pytest.mark.parametrize(
    "sample_text",
    [
        "ಕನ್ನಡ ದಾಖಲೆ",
        "हिन्दी दस्तावेज़",
        "café Straße",
        "Привет мир",
    ],
)
def test_non_latin_export_round_trip(sample_text: str) -> None:
    words = [
        {"text": tok, "conf": 0.91, "box": [10 + i * 100, 20, 90 + i * 100, 60], "flagged": False, "votes": {}}
        for i, tok in enumerate(sample_text.split())
    ]
    run = {
        "id": "deadbeef1234",
        "version": "3.1.0",
        "created_at": "2026-12-21T10:00:00",
        "source": {"name": "multilingual.png", "kind": "upload", "sample_id": None, "pages": 1},
        "engines_used": ["tesseract"],
        "pages": [
            {
                "index": 0,
                "width": 800,
                "height": 600,
                "skew_deg": 0.0,
                "detector": "db",
                "timings_ms": {},
                "images": {"original": "/api/runs/deadbeef1234/pages/0/original.jpg"},
                "lines": [
                    {
                        "id": 0,
                        "box": [10, 20, 400, 60],
                        "quad": [[10, 20], [400, 20], [400, 60], [10, 60]],
                        "text": sample_text,
                        "conf": 0.91,
                        "hypotheses": {"tesseract": {"text": sample_text, "conf": 0.91}},
                        "words": words,
                    }
                ],
            }
        ],
        "summary": {"lines": 1, "words": len(words), "flagged": 0, "mean_conf": 0.91, "seconds": 0.5},
        "text": sample_text,
        "correction": None,
        "review": None,
    }
    review.refresh(run)

    # Plain text
    txt = export.to_text(run)
    assert sample_text in txt

    # Markdown
    md = export.to_markdown(run)
    assert sample_text in md

    # JSON round-trip
    parsed_json = json.loads(export.to_json(run))
    assert parsed_json["pages"][0]["lines"][0]["text"] == sample_text

    # ALTO XML round-trip
    alto_xml = export.to_alto(run)
    alto_root = ET.fromstring(alto_xml)
    alto_ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    alto_words = [el.attrib["CONTENT"] for el in alto_root.findall(".//a:String", alto_ns)]
    assert " ".join(alto_words) == sample_text

    # PAGE XML round-trip
    page_xml = export.to_page_xml(run, run["pages"][0], "multilingual.png")
    page_root = ET.fromstring(page_xml)
    page_ns = {"p": export.PAGE_NS}
    line_unicode = page_root.find(".//p:TextLine/p:TextEquiv/p:Unicode", page_ns)
    assert line_unicode is not None and line_unicode.text == sample_text
    word_unicodes = [el.text for el in page_root.findall(".//p:Word/p:TextEquiv/p:Unicode", page_ns)]
    assert " ".join(word_unicodes) == sample_text
