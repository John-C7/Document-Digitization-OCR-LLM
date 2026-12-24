"""Tests for the 3-tier persistent local scan cache and ephemeral session lexicon."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from docdigitize import api, cache, config, correct, engines, pipeline
from docdigitize.cache import (
    CacheStats,
    LocalScanCache,
    SessionLexiconCollector,
    compute_dhash,
    compute_ink_density,
    compute_ssim,
    deserialize_hypotheses,
    deserialize_lines,
    hamming_distance,
    is_static_region_candidate,
    make_tier1_key,
    make_tier3_key,
    position_bucket,
    serialize_hypotheses,
    serialize_lines,
)
from docdigitize.engines.base import Engine
from docdigitize.layout import group_lines
from docdigitize.model import ConsensusLine, Hypothesis, Line, Token, Word
from docdigitize.pipeline import RunOptions, run_page


def _draw_text_page(
    header: str,
    fill_text: str,
    *,
    width: int = 800,
    height: int = 240,
    header_box: tuple[int, int, int, int] = (40, 20, 720, 90),
    fill_box: tuple[int, int, int, int] = (40, 130, 720, 200),
) -> np.ndarray:
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Draw fixed printed form header text and fill-in text cleanly inside the line boxes.
    cv2.putText(img, header, (header_box[0] + 16, header_box[1] + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 2)
    if fill_text:
        cv2.putText(img, fill_text, (fill_box[0] + 16, fill_box[1] + 48), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, (20, 20, 20), 2)
    return img


class CropReadingEngine(Engine):
    """Fake engine that reads each line by matching its cropped grayscale image."""

    case_aware = True

    def __init__(self, name: str, *, version: str = "1.0", model_hash: str = "abc", delay_s: float = 0.0):
        super().__init__()
        self.name = name
        self.label = name.title()
        self.version = version
        self.model = "crop-fake"
        self.model_hash = model_hash
        self.delay_s = delay_s
        self.calls: list[list[int]] = []
        self._templates: list[tuple[np.ndarray, str]] = []

    def register(self, crop_gray: np.ndarray, text: str) -> None:
        self._templates.append((crop_gray.copy(), text))

    def _load(self) -> None:
        pass

    def _match(self, crop_gray: np.ndarray) -> str:
        best_text = ""
        best_err = float("inf")
        for tmpl, txt in self._templates:
            g = crop_gray
            if g.shape != tmpl.shape:
                g = cv2.resize(g, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA)
            err = float(np.mean(np.abs(g.astype(np.float32) - tmpl.astype(np.float32))))
            if err < best_err:
                best_err = err
                best_text = txt
        return best_text

    def _read(self, prep, lines):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.calls.append([line.id for line in lines])
        hyps = []
        for line in lines:
            x0, y0, x1, y1 = line.crop_box or line.box
            crop = prep.gray[y0:y1, x0:x1]
            txt = self._match(crop)
            toks = [Token(w, 0.94, (x0, y0, x1, y1)) for w in txt.split()]
            hyps.append(
                Hypothesis(
                    engine=self.name,
                    text=txt,
                    conf=0.94,
                    tokens=toks,
                    ms=12.5,
                    alternatives=[(txt.upper(), -0.12), (txt.lower(), -0.45)],
                )
            )
        return hyps


class CountingEngine(Engine):
    case_aware = True

    def __init__(self, name: str, text: str, *, version: str = "1.0", model_hash: str = "h1", delay_s: float = 0.0):
        super().__init__()
        self.name = name
        self.label = name.title()
        self.text = text
        self.version = version
        self.model = "fake"
        self.model_hash = model_hash
        self.delay_s = delay_s
        self.calls = 0

    def _load(self) -> None:
        pass

    def _read(self, prep, lines):
        self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return [
            Hypothesis(
                engine=self.name,
                text=self.text,
                conf=0.93,
                tokens=[Token(w, 0.93, line.box) for w in self.text.split()],
                ms=round(self.delay_s * 1000, 3) if self.delay_s else 5.0,
                alternatives=[(self.text, -0.05), ("ALT TEXT", -0.82)],
            )
            for line in lines
        ]


def test_tier1_zero_drift_hypothesis_and_line_roundtrip(tmp_path):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    try:
        orig_hyps = [
            Hypothesis(
                engine="paddle",
                text="Invoice INV-2026-001",
                conf=0.9472,
                tokens=[
                    Token("Invoice", 0.96, (10, 20, 120, 50)),
                    Token("INV-2026-001", 0.93, (128, 20, 310, 50)),
                ],
                ms=18.25,
                alternatives=[("Invoice INV-2026-001", -0.04), ("lnvoice INV-2026-001", -0.71)],
            )
        ]
        key = make_tier1_key(b"raw-image-bytes", {"deskew": True}, "paddle:3.7", "sha-model-a", {"beam": 1})
        assert store.get_tier1(key) is None
        assert store.put_tier1(key, serialize_hypotheses(orig_hyps), compute_ms=18.25) is True

        stats = CacheStats()
        hit = store.get_tier1(key, stats=stats)
        assert hit is not None
        raw, saved_ms = hit
        assert saved_ms == pytest.approx(18.25)
        restored = deserialize_hypotheses(raw)
        assert restored == orig_hyps
        assert stats.tier1_hits == 1
        assert stats.saved_ms == pytest.approx(18.25)

        orig_lines = [
            Line(
                id=3,
                box=(10, 20, 300, 60),
                quad=[[10, 20], [300, 20], [300, 60], [10, 60]],
                segments=[{"box": (10, 20, 300, 60), "words": [("Invoice", (10, 20, 120, 60))]}],
                crop_box=(6, 16, 304, 64),
                flags=[],
                region_id="r0",
                reading_order=0,
            )
        ]
        det_key = make_tier1_key(b"det-bytes", {"detector": "auto"}, "detect:auto", "det-sig", {})
        store.put_tier1(det_key, serialize_lines(orig_lines, "fake det"), compute_ms=9.5)
        det_hit = store.get_tier1(det_key)
        assert det_hit is not None
        restored_lines, restored_det = deserialize_lines(det_hit[0])
        assert restored_det == "fake det"
        assert restored_lines == orig_lines
    finally:
        store.close()


def test_tier2_static_region_hits_and_rejects_different_fills(tmp_path):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    try:
        header_box = (40, 20, 720, 90)
        fill_box = (40, 130, 720, 200)
        form_a = _draw_text_page("ACME FORM 104", "Alice Smith", header_box=header_box, fill_box=fill_box)
        form_b = _draw_text_page("ACME FORM 104", "Bob Jones", header_box=header_box, fill_box=fill_box)
        blank_fill = _draw_text_page("ACME FORM 104", "", header_box=header_box, fill_box=fill_box)

        hdr_a = form_a[header_box[1]:header_box[3], header_box[0]:header_box[2]]
        hdr_b = form_b[header_box[1]:header_box[3], header_box[0]:header_box[2]]
        fill_a = form_a[fill_box[1]:fill_box[3], fill_box[0]:fill_box[2]]
        fill_b = form_b[fill_box[1]:fill_box[3], fill_box[0]:fill_box[2]]
        fill_empty = blank_fill[fill_box[1]:fill_box[3], fill_box[0]:fill_box[2]]

        assert is_static_region_candidate(hdr_a, "ACME FORM 104") is True
        assert is_static_region_candidate(fill_a, "Alice Smith", is_handwritten=True) is False
        assert is_static_region_candidate(fill_empty, "_____") is False

        # Sanity-check verification primitives.
        assert hamming_distance(compute_dhash(hdr_a), compute_dhash(hdr_b)) == 0
        assert compute_ssim(hdr_a, hdr_b) >= 0.999
        assert position_bucket(header_box, 800, 240) != position_bucket(fill_box, 800, 240)

        # Store static boilerplate header and verify Form B hits Tier 2.
        hdr_payload = serialize_hypotheses([Hypothesis("paddle", "ACME FORM 104", 0.97)])
        assert store.put_tier2(
            hdr_a, header_box, 800, 240, hdr_payload, engine_name="paddle:3.7", model_artifact_sha256="m1", compute_ms=14.0
        )
        t2_stats = CacheStats()
        hdr_hit = store.get_tier2(
            hdr_b, header_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1", stats=t2_stats
        )
        assert hdr_hit is not None
        assert deserialize_hypotheses(hdr_hit[0])[0].text == "ACME FORM 104"
        assert t2_stats.tier2_hits == 1
        assert t2_stats.saved_ms == pytest.approx(14.0)

        # Seed a fill box into Tier 2 to confirm Gate 1/2 strictly reject different fills and blanks.
        fill_payload = serialize_hypotheses([Hypothesis("paddle", "Alice Smith", 0.92)])
        store.put_tier2(
            fill_a, fill_box, 800, 240, fill_payload, engine_name="paddle:3.7", model_artifact_sha256="m1", compute_ms=11.0
        )
        reject_stats = CacheStats()
        assert store.get_tier2(
            fill_b, fill_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1", stats=reject_stats
        ) is None
        assert reject_stats.tier2_hits == 0
        assert reject_stats.tier2_rejects >= 1

        # Blank box vs filled box must also be rejected (ink-density parity check).
        blank_stats = CacheStats()
        assert compute_ink_density(fill_empty) != compute_ink_density(fill_a)
        assert store.get_tier2(
            fill_empty, fill_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1", stats=blank_stats
        ) is None
        assert blank_stats.tier2_rejects >= 1

        # Different aspect ratio (> 2%) must be rejected even with similar position bucket.
        squashed_hdr = cv2.resize(hdr_a, (hdr_a.shape[1], max(10, int(hdr_a.shape[0] * 0.85))))
        squashed_box = (header_box[0], header_box[1], header_box[2], header_box[1] + squashed_hdr.shape[0])
        aspect_stats = CacheStats()
        assert store.get_tier2(
            squashed_hdr, squashed_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1",
            max_hamming=64, stats=aspect_stats,
        ) is None
        assert aspect_stats.tier2_rejects >= 1

        # Slight pixel noise keeping dHash identical but dropping SSIM < 0.96 must be rejected.
        rng = np.random.default_rng(7)
        noisy = np.clip(hdr_a.astype(np.int16) + rng.integers(-65, 66, size=hdr_a.shape), 0, 255).astype(np.uint8)
        assert compute_ssim(hdr_a, noisy) < 0.96
        ssim_stats = CacheStats()
        assert store.get_tier2(
            noisy, header_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1",
            max_hamming=64, max_ink_diff=1.0, max_ink_rel_diff=1.0, max_ink_xor=1.0, stats=ssim_stats,
        ) is None
        assert ssim_stats.tier2_rejects >= 1

        # Single-digit difference (100 vs 700) can pass dHash <= 2 and global SSIM >= 0.96,
        # so the ink-XOR parity check MUST reject it to prevent silent numeric poisoning.
        amt_box = (40, 20, 720, 90)
        amt_100 = _draw_text_page("Amount: USD 100.00", "", header_box=amt_box)[20:90, 40:720]
        amt_700 = _draw_text_page("Amount: USD 700.00", "", header_box=amt_box)[20:90, 40:720]
        assert hamming_distance(compute_dhash(amt_100), compute_dhash(amt_700)) <= 2
        assert compute_ssim(amt_100, amt_700) >= 0.96
        amt_store = LocalScanCache(tmp_path / "amt_cache", enabled=True, max_mb=16, ttl_days=7)
        try:
            amt_store.put_tier2(
                amt_100, amt_box, 800, 240, serialize_hypotheses([Hypothesis("paddle", "Amount: USD 100.00", 0.98)]),
                engine_name="paddle:3.7", model_artifact_sha256="m1",
            )
            amt_stats = CacheStats()
            assert amt_store.get_tier2(
                amt_700, amt_box, 800, 240, engine_name="paddle:3.7", model_artifact_sha256="m1", stats=amt_stats
            ) is None
            assert amt_stats.tier2_hits == 0
            assert amt_stats.tier2_rejects == 1
        finally:
            amt_store.close()

        # Localized tiled check catches single-digit edits in wide form lines
        # ("Department of Revenue Form 1040-EZ Ref: 100001" vs "...100007")
        # even when global dHash, SSIM, and global ink-XOR are relaxed, while
        # still allowing genuine JPEG q=60 re-encoding of the same line to hit.
        ref_box = (0, 20, 960, 90)
        ref1_full = np.full((120, 960), 255, dtype=np.uint8)
        ref7_full = np.full((120, 960), 255, dtype=np.uint8)
        cv2.putText(ref1_full, "Department of Revenue Form 1040-EZ Ref: 100001", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 10, 2)
        cv2.putText(ref7_full, "Department of Revenue Form 1040-EZ Ref: 100007", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 10, 2)
        ref1 = ref1_full[ref_box[1]:ref_box[3], ref_box[0]:ref_box[2]]
        ref7 = ref7_full[ref_box[1]:ref_box[3], ref_box[0]:ref_box[2]]
        ok, jpg_buf = cv2.imencode(".jpg", ref1, [cv2.IMWRITE_JPEG_QUALITY, 60])
        assert ok
        ref1_j60 = cv2.imdecode(jpg_buf, cv2.IMREAD_GRAYSCALE)
        ref_store = LocalScanCache(tmp_path / "ref_cache", enabled=True, max_mb=16, ttl_days=7)
        try:
            ref_store.put_tier2(
                ref1, ref_box, 960, 120,
                serialize_hypotheses([Hypothesis("paddle", "Department of Revenue Form 1040-EZ Ref: 100001", 0.98)]),
                engine_name="paddle:3.7", model_artifact_sha256="m1",
            )
            # JPEG q=60 copy of the exact same line still hits Tier 2.
            j60_stats = CacheStats()
            assert ref_store.get_tier2(
                ref1_j60, ref_box, 960, 120, engine_name="paddle:3.7", model_artifact_sha256="m1", stats=j60_stats
            ) is not None
            assert j60_stats.tier2_hits == 1

            # Ref 100007 must be rejected by the localized tile gate even with max_ink_xor=1.0.
            ref7_stats = CacheStats()
            assert ref_store.get_tier2(
                ref7, ref_box, 960, 120, engine_name="paddle:3.7", model_artifact_sha256="m1",
                max_ink_xor=1.0, stats=ref7_stats,
            ) is None
            assert ref7_stats.tier2_hits == 0
            assert ref7_stats.tier2_rejects == 1
        finally:
            ref_store.close()
    finally:
        store.close()


def test_pipeline_zero_cross_form_poisoning_with_tier2_header_reuse(tmp_path, monkeypatch):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    header_box = (40, 20, 720, 90)
    fill_box = (40, 130, 720, 200)
    form_a = _draw_text_page("TEMPLATE HEADER", "Alice Smith", header_box=header_box, fill_box=fill_box)
    form_b = _draw_text_page("TEMPLATE HEADER", "Bob Jones", header_box=header_box, fill_box=fill_box)

    eng = CropReadingEngine("paddle")
    eng.register(cv2.cvtColor(form_a[header_box[1]:header_box[3], header_box[0]:header_box[2]], cv2.COLOR_BGR2GRAY), "TEMPLATE HEADER")
    eng.register(cv2.cvtColor(form_a[fill_box[1]:fill_box[3], fill_box[0]:fill_box[2]], cv2.COLOR_BGR2GRAY), "Alice Smith")
    eng.register(cv2.cvtColor(form_b[fill_box[1]:fill_box[3], fill_box[0]:fill_box[2]], cv2.COLOR_BGR2GRAY), "Bob Jones")
    monkeypatch.setattr(engines, "REGISTRY", {"paddle": eng})

    def fake_detect(prep):
        segs = [
            {"box": header_box, "quad": [[40, 20], [720, 20], [720, 90], [40, 90]], "text": "", "score": 0.99, "words": []},
            {"box": fill_box, "quad": [[40, 130], [720, 130], [720, 200], [40, 200]], "text": "", "score": 0.99, "words": []},
        ]
        return group_lines(segs), "form det"

    monkeypatch.setattr(pipeline, "detect_lines", fake_detect)
    opts = RunOptions(engines=["paddle"], weights={"paddle": 1.0}, analyze_structure=False, profile=True)
    try:
        res_a = run_page(0, form_a, opts, cache=store)
        res_b = run_page(0, form_b, opts, cache=store)

        assert [ln.text for ln in res_a.lines] == ["TEMPLATE HEADER", "Alice Smith"]
        assert [ln.text for ln in res_b.lines] == ["TEMPLATE HEADER", "Bob Jones"]
        # Form B must reuse header via Tier 2 and only invoke engine on the fill line (id 1).
        assert res_b.cache_stats is not None
        assert res_b.cache_stats["tier2_hits"] == 1
        assert res_b.cache_stats["tier2_rejects"] >= 1
        assert len(eng.calls) == 2
        assert eng.calls[0] == [0, 1]
        assert eng.calls[1] == [1]
        assert res_b.profile is not None and res_b.profile["cache_stats"] == res_b.cache_stats
    finally:
        store.close()


def test_model_hash_and_engine_version_invalidation(tmp_path, monkeypatch):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    img = _draw_text_page("HEADER", "HELLO WORLD")
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep: (
            group_lines([{"box": (40, 20, 720, 90), "quad": [[40, 20], [720, 20], [720, 90], [40, 90]], "text": "", "score": 0.9, "words": []}]),
            "fake det",
        ),
    )

    e1 = CountingEngine("paddle", "VERSION ONE", version="1.0", model_hash="sha-aaa")
    monkeypatch.setattr(engines, "REGISTRY", {"paddle": e1})
    opts = RunOptions(engines=["paddle"], weights={"paddle": 1.0}, analyze_structure=False)
    try:
        r1 = run_page(0, img, opts, cache=store)
        r2 = run_page(0, img, opts, cache=store)
        assert r1.lines[0].text == "VERSION ONE"
        assert r2.lines[0].text == "VERSION ONE"
        assert e1.calls == 1
        assert r2.cache_stats is not None and r2.cache_stats["tier1_hits"] >= 1

        # Change model_artifact_sha256 -> must miss Tier 1 and re-run engine.
        e2 = CountingEngine("paddle", "VERSION TWO", version="1.0", model_hash="sha-bbb")
        monkeypatch.setattr(engines, "REGISTRY", {"paddle": e2})
        r3 = run_page(0, img, opts, cache=store)
        assert r3.lines[0].text == "VERSION TWO"
        assert e2.calls == 1

        # Change engine version -> must miss Tier 1 and re-run engine.
        e3 = CountingEngine("paddle", "VERSION THREE", version="2.0", model_hash="sha-bbb")
        monkeypatch.setattr(engines, "REGISTRY", {"paddle": e3})
        r4 = run_page(0, img, opts, cache=store)
        assert r4.lines[0].text == "VERSION THREE"
        assert e3.calls == 1

        # Fresh unloaded engine instance whose _load() populates a new model_hash must
        # invalidate Tier 1 before its first read() rather than hitting an empty fingerprint.
        class LazyModelEngine(Engine):
            case_aware = True

            def __init__(self, new_hash: str, text: str):
                super().__init__()
                self.name = "paddle"
                self.label = "Paddle"
                self.model_hash: str | None = None
                self._new_hash = new_hash
                self._text = text
                self.calls = 0

            def _load(self):
                self.version = "2.0"
                self.model = "lazy-model"
                self.model_hash = self._new_hash

            def _read(self, prep, lines):
                self.calls += 1
                return [Hypothesis("paddle", self._text, 0.95, [Token(self._text, 0.95, lines[0].box)]) for _ in lines]

        e4 = LazyModelEngine("sha-ccc", "FRESH LAZY MODEL")
        assert e4.state == "idle" and e4.model_hash is None
        monkeypatch.setattr(engines, "REGISTRY", {"paddle": e4})
        r5 = run_page(0, img, opts, cache=store)
        assert r5.lines[0].text == "FRESH LAZY MODEL"
        assert e4.calls == 1
        # Second run on another fresh unloaded instance with the same hash hits Tier 1 with 0 reads.
        e5 = LazyModelEngine("sha-ccc", "SHOULD NOT RUN")
        monkeypatch.setattr(engines, "REGISTRY", {"paddle": e5})
        r6 = run_page(0, img, opts, cache=store)
        assert r6.lines[0].text == "FRESH LAZY MODEL"
        assert e5.calls == 0
    finally:
        store.close()


def test_concurrency_lru_eviction_and_ttl_pruning(tmp_path):
    # Byte budget of 3000 bytes enforces eviction as entries accumulate.
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_bytes=3000, ttl_days=1)
    try:
        def worker(idx: int) -> None:
            for j in range(10):
                k = make_tier1_key(f"item-{idx}-{j}".encode(), {}, "paddle:1", "m1", {})
                payload = json.dumps({"text": f"entry-{idx}-{j}-" + ("x" * 350)})
                store.put_tier1(k, payload, compute_ms=5.0)
                store.get_tier1(k)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(6)))

        st = store.stats()
        assert st["size_bytes"] <= 3000
        assert st["entries"] > 0

        # Deterministic LRU eviction order check.
        lru_store = LocalScanCache(tmp_path / "lru", enabled=True, max_bytes=1200, ttl_days=30)
        try:
            k_a = make_tier1_key(b"a", {}, "e", "m", {})
            k_b = make_tier1_key(b"b", {}, "e", "m", {})
            k_c = make_tier1_key(b"c", {}, "e", "m", {})
            p500 = "x" * 500
            lru_store.put_tier1(k_a, p500)
            time.sleep(0.01)
            lru_store.put_tier1(k_b, p500)
            time.sleep(0.01)
            # Touch k_a so k_b becomes least recently used.
            assert lru_store.get_tier1(k_a) is not None
            time.sleep(0.01)
            lru_store.put_tier1(k_c, p500)
            assert lru_store.get_tier1(k_b) is None
            assert lru_store.get_tier1(k_a) is not None
            assert lru_store.get_tier1(k_c) is not None

            # TTL pruning removes expired rows.
            expired_key = make_tier1_key(b"expired", {}, "e", "m", {})
            lru_store.put_tier1(expired_key, '"old"')
            old_ts = time.time() - (31 * 86400.0)
            with sqlite3.connect(str(lru_store.db_path)) as conn:
                conn.execute("UPDATE tier1_entries SET created_at = ? WHERE cache_key = ?", (old_ts, expired_key))
                conn.commit()
            assert lru_store.prune_expired() == 1
            assert lru_store.get_tier1(expired_key) is None
        finally:
            lru_store.close()
    finally:
        store.close()


def test_zero_retention_mode_never_creates_db_or_dir(tmp_path):
    cache_dir = tmp_path / "never_created"
    store = LocalScanCache(cache_dir, enabled=False)
    assert store.put_tier1("k1", '"val"', compute_ms=10.0) is False
    assert store.get_tier1("k1") is None
    dummy_img = np.full((32, 120), 255, dtype=np.uint8)
    cv2.putText(dummy_img, "STATIC", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
    assert store.put_tier2(dummy_img, (0, 0, 120, 32), 800, 600, '"val"', engine_name="paddle") is False
    assert store.get_tier2(dummy_img, (0, 0, 120, 32), 800, 600, engine_name="paddle") is None
    assert store.put_tier3("k3", '"val"') is False
    assert store.get_tier3("k3") is None
    st = store.stats()
    assert st["enabled"] is False and st["entries"] == 0 and st["size_bytes"] == 0
    assert store.clear() == {"cleared": True, "removed_entries": 0, "size_bytes": 0}
    assert not cache_dir.exists()
    assert not (cache_dir / cache.DB_FILENAME).exists()


def test_tier3_secret_scrubbing_and_llm_correct_cache(tmp_path, monkeypatch):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    try:
        key = make_tier3_key("line-sig", [["a", "b"]], "gemini:2.5-flash", "standard", "constrained", "v1")
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"api_key": "sk-secret"}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"nested": {"Authorization": "Bearer xyz"}}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"Cookie": "session=abc"}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"set-cookie": "sid=1"}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"x-api-key": "12345"}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"access-token": "abc"}) is False
        assert store.put_tier3(key, json.dumps({"ok": True}), metadata={"refresh-token": "def"}) is False
        assert store.put_tier3(key, json.dumps({"token": "leak-me"})) is False
        assert store.put_tier3(key, json.dumps({"client_secret": "leak"})) is False
        # Value-level credential prefix scanning (JSON and raw non-JSON strings).
        assert store.put_tier3(key, json.dumps({"note": "Bearer eyJhbGciOiJIUzI1NiJ9"})) is False
        assert store.put_tier3(key, json.dumps({"note": "key sk-proj-123456"})) is False
        assert store.put_tier3(key, json.dumps({"note": "AIzaSyD1234567890"})) is False
        assert store.put_tier3(key, json.dumps({"note": "Cookie: sid=xyz"})) is False
        assert store.put_tier3(key, "raw payload with sk-abcdef1234") is False
        assert store.get_tier3(key) is None

        # Verify correct.py caches LLM decisions without storing the API key.
        lines = [
            ConsensusLine(
                0,
                (0, 0, 100, 20),
                [],
                {},
                [Word("te", 0.4, {"paddle": "te", "crnn": "TO"}, ["paddle"], flagged=True)],
                "te",
                0.4,
            )
        ]
        calls = 0

        def fake_complete(prompt, req, img):
            nonlocal calls
            calls += 1
            return json.dumps({"lines": ["to"]}), "gemini", "test-model"

        monkeypatch.setattr(correct, "_complete", fake_complete)
        req = correct.CorrectionRequest(mode="constrained", provider="gemini", model="test-model", api_key="SUPER-SECRET-KEY")
        r1 = correct.correct(lines, req, cache=store)
        r2 = correct.correct(lines, req, cache=store)
        assert r1["lines"] == ["to"]
        assert r2["lines"] == ["to"]
        assert calls == 1
        r3 = correct.correct(lines, req, cache=store, bypass_cache=True)
        assert r3["lines"] == ["to"]
        assert calls == 2

        with sqlite3.connect(str(store.db_path)) as conn:
            blob = " ".join(str(r) for r in conn.execute("SELECT cache_key, payload, metadata FROM tier3_entries").fetchall())
        assert "SUPER-SECRET-KEY" not in blob
        assert "api_key" not in blob.lower()
    finally:
        store.close()


def test_session_lexicon_collector_is_ephemeral_and_thresholded():
    job_a = SessionLexiconCollector(min_conf=0.90, min_count=2)
    job_b = SessionLexiconCollector(min_conf=0.90, min_count=2)

    p1 = ConsensusLine(
        0,
        (0, 0, 100, 20),
        [],
        {},
        [
            Word("Abernathy", 0.95, {}, [], flagged=False),
            Word("INV-2026-88", 0.93, {}, [], flagged=False),
            Word("2026-04-12", 0.92, {}, [], flagged=False),
            Word("LowConfName", 0.72, {}, [], flagged=False),  # below min_conf
            Word("SingleSeen", 0.98, {}, [], flagged=False),   # count == 1
        ],
        "",
        0.9,
    )
    p2 = ConsensusLine(
        1,
        (0, 25, 100, 45),
        [],
        {},
        [
            Word("Abernathy", 0.91, {}, [], flagged=False),
            Word("INV-2026-88", 0.96, {}, [], flagged=False),
            Word("2026-04-12", 0.94, {}, [], flagged=False),
            Word("LowConfName", 0.80, {}, [], flagged=False),
        ],
        "",
        0.9,
    )

    job_a.observe_lines([p1])
    assert job_a.lexicon() == frozenset()
    job_a.observe_lines([p2])
    lex_a = job_a.lexicon()
    assert "abernathy" in lex_a
    assert "inv-2026-88" in lex_a
    assert "2026-04-12" in lex_a
    assert "lowconfname" not in lex_a
    assert "singleseen" not in lex_a
    # No cross-job leakage.
    assert job_b.lexicon() == frozenset()


def test_multipage_cold_vs_warm_speedup(tmp_path, monkeypatch):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    pages = [
        _draw_text_page(f"REPORT HEADER {i}", f"Page Body Line {i}")
        for i in range(3)
    ]
    eng = CountingEngine("paddle", "REPORT LINE", version="1.0", model_hash="perf-1", delay_s=0.05)
    monkeypatch.setattr(engines, "REGISTRY", {"paddle": eng})
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep: (
            group_lines([{"box": (40, 20, 720, 90), "quad": [[40, 20], [720, 20], [720, 90], [40, 90]], "text": "", "score": 0.95, "words": []}]),
            "fake det",
        ),
    )
    opts = RunOptions(engines=["paddle"], weights={"paddle": 1.0}, analyze_structure=False, profile=True)
    try:
        t0 = time.perf_counter()
        cold = [run_page(i, img, opts, cache=store) for i, img in enumerate(pages)]
        cold_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        warm = [run_page(i, img, opts, cache=store) for i, img in enumerate(pages)]
        warm_ms = (time.perf_counter() - t1) * 1000

        assert eng.calls == 3
        assert warm_ms < cold_ms
        assert [r.lines[0].text for r in warm] == [r.lines[0].text for r in cold]
        assert sum(r.cache_stats["tier1_hits"] for r in warm if r.cache_stats) >= 6
        assert sum(r.cache_stats["saved_ms"] for r in warm if r.cache_stats) > 100.0
    finally:
        store.close()


def test_cache_api_stats_clear_and_bypass(client, tmp_path, monkeypatch):
    # Ensure initial stats match the exact contract.
    st0 = client.get("/api/cache/stats").json()
    assert set(st0.keys()) == {
        "enabled",
        "db_path",
        "entries",
        "size_bytes",
        "size_mb",
        "max_mb",
        "ttl_days",
        "tier1_hits",
        "tier1_misses",
        "tier2_hits",
        "tier2_rejects",
        "tier3_hits",
        "tier3_misses",
        "tier4_lexicon_boosts",
        "tier4_proto_hits",
        "tier4_proto_rejects",
        "tier4_cascade_skips",
        "tier4_saved_ms",
        "saved_ms",
        "hit_rate",
    }
    assert st0["enabled"] is True
    assert st0["entries"] == 0

    # First run populates cache.
    r1 = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": json.dumps({"profile": True})}).json()
    assert "cache_stats" in r1["pages"][0]
    assert r1["pages"][0]["cache_stats"]["tier1_misses"] >= 1
    assert r1["pages"][0]["profile"]["cache_stats"] == r1["pages"][0]["cache_stats"]

    # Second run hits Tier 1 cache.
    r2 = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": json.dumps({"profile": True})}).json()
    assert r2["pages"][0]["cache_stats"]["tier1_hits"] >= 1
    assert r2["text"] == r1["text"]

    # bypass_cache=True skips cache completely.
    r3 = client.post(
        "/api/runs",
        data={"sample_id": "sample_2_line", "options": json.dumps({"bypass_cache": True, "profile": True})},
    ).json()
    assert r3["options"]["bypass_cache"] is True
    assert r3["pages"][0]["cache_stats"]["tier1_hits"] == 0
    assert r3["pages"][0]["cache_stats"]["tier1_misses"] == 0

    st1 = client.get("/api/cache/stats").json()
    assert st1["entries"] > 0
    assert st1["tier1_hits"] >= 1
    assert st1["hit_rate"] > 0.0
    assert "api_key" not in json.dumps(st1).lower()

    cleared = client.delete("/api/cache").json()
    assert cleared["cleared"] is True
    assert cleared["removed_entries"] == st1["entries"]
    assert cleared["size_bytes"] == 0

    st2 = client.get("/api/cache/stats").json()
    assert st2["entries"] == 0
    assert st2["size_bytes"] == 0

    # Verify config settings honor env-disabled zero-retention mode cleanly.
    s_off = dataclasses.replace(api.settings, ocr_cache_enabled=False, ocr_cache_dir=tmp_path / "disabled_dir")
    monkeypatch.setattr(config, "settings", s_off)
    st_off = client.get("/api/cache/stats").json()
    assert st_off["enabled"] is False
    assert not (tmp_path / "disabled_dir").exists()


def test_tier2_skips_htr_and_low_conf_and_checks_cancel(tmp_path, monkeypatch):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=7)
    header_box = (40, 20, 720, 90)
    fill_box = (40, 130, 720, 200)
    page = _draw_text_page("STATIC HEADER", "Handwritten Line", header_box=header_box, fill_box=fill_box)

    def fake_detect(prep):
        segs = [
            {"box": header_box, "quad": [[40, 20], [720, 20], [720, 90], [40, 90]], "text": "", "score": 0.99, "words": []},
            {"box": fill_box, "quad": [[40, 130], [720, 130], [720, 200], [40, 200]], "text": "", "score": 0.99, "words": []},
        ]
        return group_lines(segs), "form det"

    monkeypatch.setattr(pipeline, "detect_lines", fake_detect)

    class ConfEngine(Engine):
        def __init__(self, name: str, conf: float | None, case_aware: bool = True):
            super().__init__()
            self.name = name
            self.label = name.title()
            self.case_aware = case_aware
            self._conf = conf
            self.version = "1.0"
            self.model = "fake"

        def _load(self):
            pass

        def _read(self, prep, lines):
            return [
                Hypothesis(self.name, "TEXT", self._conf, [Token("TEXT", self._conf, line.box)])
                for line in lines
            ]

    try:
        # CRNN (HTR-only), conf=None, and conf=0.80 must NOT seed Tier 2.
        monkeypatch.setattr(engines, "REGISTRY", {"crnn": ConfEngine("crnn", 0.99, case_aware=False)})
        run_page(0, page, RunOptions(engines=["crnn"], weights={"crnn": 1.0}, analyze_structure=False), cache=store)

        monkeypatch.setattr(engines, "REGISTRY", {"paddle": ConfEngine("paddle", None)})
        run_page(0, page, RunOptions(engines=["paddle"], weights={"paddle": 1.0}, analyze_structure=False), cache=store)

        monkeypatch.setattr(engines, "REGISTRY", {"tesseract": ConfEngine("tesseract", 0.80)})
        run_page(0, page, RunOptions(engines=["tesseract"], weights={"tesseract": 1.0}, analyze_structure=False), cache=store)

        with sqlite3.connect(str(store.db_path)) as conn:
            t2_count = conn.execute("SELECT COUNT(*) FROM tier2_regions").fetchone()[0]
        assert t2_count == 0

        # Cancellation check must fire inside the Tier 2 per-line lookup loop.
        class CancelExc(Exception):
            pass

        calls = 0

        def cancel_on_tier2():
            nonlocal calls
            calls += 1
            if calls >= 5:
                raise CancelExc()

        monkeypatch.setattr(engines, "REGISTRY", {"paddle": ConfEngine("paddle", 0.96)})
        with pytest.raises(CancelExc):
            run_page(
                0,
                page,
                RunOptions(engines=["paddle"], weights={"paddle": 1.0}, analyze_structure=False, bypass_cache=False),
                cancel_check=cancel_on_tier2,
                cache=store,
            )
    finally:
        store.close()


def test_stats_prunes_expired_entries_and_excludes_tier2_rejects_from_hit_rate(tmp_path):
    store = LocalScanCache(tmp_path / "cache", enabled=True, max_mb=16, ttl_days=1)
    try:
        k1 = make_tier1_key(b"live", {}, "paddle:1", "m1", {})
        k2 = make_tier1_key(b"stale", {}, "paddle:1", "m1", {})
        store.put_tier1(k1, '"live"')
        store.put_tier1(k2, '"stale"')
        old_ts = time.time() - (2 * 86400.0)
        with sqlite3.connect(str(store.db_path)) as conn:
            conn.execute("UPDATE tier1_entries SET created_at = ? WHERE cache_key = ?", (old_ts, k2))
            conn.execute("UPDATE cache_meta SET value = 1.0 WHERE key = 'tier1_hits'")
            conn.execute("UPDATE cache_meta SET value = 1.0 WHERE key = 'tier1_misses'")
            conn.execute("UPDATE cache_meta SET value = 10.0 WHERE key = 'tier2_rejects'")
            conn.commit()

        st = store.stats()
        assert st["entries"] == 1
        assert st["tier2_rejects"] == 10
        # hit_rate = 1 / (1 + 1) = 0.5, NOT distorted by 10 candidate-level tier2_rejects.
        assert st["hit_rate"] == pytest.approx(0.5)
    finally:
        store.close()
