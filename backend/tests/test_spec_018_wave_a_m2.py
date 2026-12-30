"""Tests for Spec 018 (Wave A Milestone 2): router, parallel pages, ORT tuning, downloads & Wave B prep."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "models"))

from docdigitize import onnx_det, parallel_pages, pipeline, router, rover  # noqa: E402
from docdigitize.cache import SessionLexiconCollector  # noqa: E402
from docdigitize.imaging import Prepared  # noqa: E402
from docdigitize.jobs import Cancelled  # noqa: E402
from docdigitize.model import Hypothesis, Line, Token  # noqa: E402


def _make_prep(gray: np.ndarray) -> Prepared:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return Prepared(color, color, g, g, g, g)


def _render_synthetic_line(text: str, *, wobble: bool = False) -> np.ndarray:
    img = Image.new("L", (460, 64), 250)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    if not wobble:
        draw.text((16, 22), text, fill=20, font=font)
    else:
        rng = random.Random(7)
        x = 16
        for ch in text:
            dy = rng.randint(-9, 9)
            draw.text((x, 22 + dy), ch, fill=20, font=font)
            x += rng.randint(6, 13)
    return np.asarray(img, dtype=np.uint8)


def test_SC_018_01_router_features_smoothing_override_and_three_way_cascade(monkeypatch):
    # Feature extraction sanity
    printed_crop = _render_synthetic_line("The quick brown fox jumps over", wobble=False)
    wavy_crop = _render_synthetic_line("The quick brown fox jumps over", wobble=True)
    fp = router.extract_line_features(printed_crop)
    fw = router.extract_line_features(wavy_crop)
    assert fp.n_components >= 4
    assert fw.n_components >= 4
    assert fw.baseline_wobble > fp.baseline_wobble

    # Degenerate <4 components must abstain to htr_first
    abstain = router.classify_line_probabilities([0.999], [2])[0]
    assert abstain.route == "htr_first"
    assert abstain.raw_p_printed == 0.5

    # Neighborhood smoothing pulls ambiguous line toward neighbors,
    # while strong-line override protects confident handwriting (<=0.04) and print (>=0.99).
    decs = router.classify_line_probabilities(
        [0.995, 0.02, 0.995, 0.85, 0.995],
        [10, 10, 10, 10, 10],
    )
    assert decs[0].route == "printed_only"
    assert decs[1].route == "htr_first" and decs[1].p_printed == 0.02  # strong-line override
    assert decs[2].route == "printed_only"
    # Middle ambiguous line smoothed upward by two strong printed neighbors: 0.7*0.85 + 0.15*0.995 + 0.15*0.995 = 0.8935
    assert 0.89 < decs[3].p_printed < 0.90
    assert decs[3].route == "ensemble"

    # 3-way routing inside run_page: printed_only skips CRNN, htr_first high-conf skips Paddle, ensemble runs both.
    page = np.full((240, 460), 255, dtype=np.uint8)
    page[20:55, 10:450] = 0
    page[90:125, 10:450] = 0
    page[160:195, 10:450] = 0
    lines = [
        Line(0, (10, 20, 450, 55), [[10, 20], [450, 20], [450, 55], [10, 55]]),
        Line(1, (10, 90, 450, 125), [[10, 90], [450, 90], [450, 125], [10, 125]]),
        Line(2, (10, 160, 450, 195), [[10, 160], [450, 160], [450, 195], [10, 195]]),
    ]
    crnn_seen: list[list[int]] = []
    paddle_seen: list[list[int]] = []

    class FakeCRNN:
        name = "crnn"
        label = "CRNN"
        case_aware = True
        granularity = "line"
        version = "4.1"
        model = "v4.1"
        model_hash = "h1"
        decoder = "prefix_beam_search"
        beam_width = 20
        top_k_beams = 5
        state = "ready"
        error = None

        def ensure_loaded(self):
            return True

        def read(self, _prep, in_lines, cancel_check=None):
            crnn_seen.append([ln.id for ln in in_lines])
            out = []
            for ln in in_lines:
                if ln.id == 1:
                    out.append(Hypothesis(
                        "crnn", "the cat sat", 0.99,
                        [Token("the", 0.99), Token("cat", 0.98), Token("sat", 0.99)],
                        beam_margin=0.45, beam_margin_scale="acoustic",
                    ))
                else:
                    out.append(Hypothesis(
                        "crnn", "unclear", 0.80,
                        [Token("unclear", 0.80)],
                        beam_margin=0.05, beam_margin_scale="acoustic",
                    ))
            return out

    class FakePaddle:
        name = "paddle"
        label = "PP-OCRv6"
        case_aware = True
        version = "3.7.0"
        model = "paddle"
        model_hash = "p1"
        state = "ready"
        error = None

        def ensure_loaded(self):
            return True

        def detect_only(self, _prep):
            return lines

        def read_lines(self, _prep, in_lines):
            paddle_seen.append([ln.id for ln in in_lines])
            return [Hypothesis("paddle", f"pad{ln.id}", 0.97, [Token(f"pad{ln.id}", 0.97)]) for ln in in_lines]

    fake_reg = {"crnn": FakeCRNN(), "paddle": FakePaddle()}
    monkeypatch.setattr(pipeline.engines, "get", lambda n: fake_reg.get(n))
    monkeypatch.setattr(pipeline, "detect_lines", lambda *a, **kw: (lines, "fake_det"))
    monkeypatch.setattr(
        router,
        "classify_page_lines",
        lambda *_a, **_kw: [
            router.RouteDecision(0, 0.995, 0.005, "printed_only", 0.995, 12),
            router.RouteDecision(1, 0.01, 0.99, "htr_first", 0.01, 12),
            router.RouteDecision(2, 0.50, 0.50, "ensemble", 0.50, 12),
        ],
    )
    res = pipeline.run_page(
        0,
        cv2.cvtColor(page, cv2.COLOR_GRAY2BGR),
        pipeline.RunOptions(
            engines=["crnn", "paddle"],
            routing_mode="cascade",
            bypass_cache=True,
            analyze_structure=False,
        ),
    )
    assert crnn_seen == [[1, 2]]     # line 0 (printed_only) skipped CRNN completely!
    assert paddle_seen == [[0, 2]]   # line 1 (htr_first + high conf) skipped Paddle completely!
    assert res.timings_ms["routed_printed_only"] == 1
    assert res.timings_ms["routed_htr_only"] == 1
    assert res.timings_ms["routed_ensemble"] == 1
    assert res.timings_ms["cascade_skip_ratio"] == pytest.approx(round(2 / 3, 1), abs=1e-6)
    assert "router_ms" in res.timings_ms


def test_SC_018_02_rover_word_level_calibration_voting():
    t_fit = rover.fit_temperature([0.99, 0.95, 0.90, 0.20, 0.30], [True, True, True, False, False])
    assert 0.2 <= t_fit <= 5.0
    hyps = {
        "crnn": Hypothesis("crnn", "hello", 0.92, [Token("hello", 0.92)]),
        "paddle": Hypothesis("paddle", "helo", 0.95, [Token("helo", 0.95)]),
    }
    words = rover.vote(
        hyps,
        {"crnn": 0.9, "paddle": 0.5},
        {"crnn": True, "paddle": True},
        frozenset({"hello"}),
        engine_calibrators={
            "crnn": lambda c: rover.calibrate_confidence(c, temperature=1.0),
            "paddle": lambda c: rover.calibrate_confidence(c, temperature=2.5),
        },
    )
    assert len(words) == 1 and words[0].text == "hello"


def test_SC_018_03_parallel_pages_ram_guard_replay_and_cancel(monkeypatch):
    # RAM guard forces 1 worker when free RAM is below threshold
    monkeypatch.setattr(parallel_pages, "available_ram_mb", lambda: 512.0)
    assert parallel_pages.choose_page_workers(4, 2, min_ram_mb=1536) == 1
    monkeypatch.setattr(parallel_pages, "available_ram_mb", lambda: 8192.0)
    assert parallel_pages.choose_page_workers(1, 2) == 1
    assert parallel_pages.choose_page_workers(6, 4) == 2  # capped at 2

    # Sequential run_pages preserves order and replays SessionLexiconCollector
    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(
        parallel_pages,
        "run_page",
        lambda i, bgr, opts, *_a, **_kw: pipeline.PageResult(
            index=i,
            width=200,
            height=60,
            skew_deg=0.0,
            detector="fake",
            lines=[],
            timings_ms={},
            prepared=_make_prep(bgr),
        ),
    )
    sess = SessionLexiconCollector()
    pages = parallel_pages.run_pages(
        [img, img, img],
        pipeline.RunOptions(bypass_cache=True, page_workers=1),
        session_lexicon=sess,
    )
    assert [p.index for p in pages] == [0, 1, 2]

    # Cooperative cancellation fires before launching work
    with pytest.raises(Cancelled):
        parallel_pages.run_pages(
            [img, img],
            pipeline.RunOptions(bypass_cache=True, page_workers=2),
            cancel_check=lambda: (_ for _ in ()).throw(Cancelled("stop")),
        )


def test_SC_018_04_ort_threads_env_honored_in_reader_and_onnx_det(monkeypatch):
    from htr_pipeline import reader as reader_mod

    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "3")
    assert reader_mod._resolve_ort_threads() == 3
    assert onnx_det._resolve_ort_threads() == 3
    assert reader_mod._resolve_ort_threads(2) == 2
    assert onnx_det._resolve_ort_threads(2) == 2

    # Invalid value falls back to positive physical core cap
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "not-an-int")
    assert 1 <= reader_mod._resolve_ort_threads() <= 4
    assert 1 <= onnx_det._resolve_ort_threads() <= 4

    sess_opts = reader_mod._build_session_options(3)
    assert sess_opts.intra_op_num_threads == 3
    assert sess_opts.inter_op_num_threads == 1


def test_SC_018_05_download_models_det_checksum_and_cleanup(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("download_models", REPO / "scripts" / "download_models.py")
    assert spec and spec.loader
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)

    payload = b"fake-onnx-detector-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(dl.DET_MODELS["small"], "sha256", good_sha)

    class _FakeResp:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def read(self):
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(payload))
    assert dl.download_det("small", models_dir=tmp_path) == 0
    assert (tmp_path / dl.DET_MODELS["small"]["filename"]).read_bytes() == payload

    # Second call skips download because SHA-256 already matches
    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not refetch")))
    assert dl.download_det("small", models_dir=tmp_path) == 0

    # Bad checksum deletes corrupted file
    bad_dir = tmp_path / "bad"
    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(b"corrupted"))
    assert dl.download_det("small", models_dir=bad_dir) == 1
    assert not (bad_dir / dl.DET_MODELS["small"]["filename"]).exists()


def test_SC_018_06_wave_b_preresize_gnhk_crops_and_v42_synthetic():
    import htr_datasets as hd

    # Pre-resize in augment_handwriting_v3 keeps output near target_height
    tall = np.full((256, 1024), 240, dtype=np.uint8)
    tall[100:150, 80:940] = 30
    aug = hd.augment_handwriting_v3(tall, rng=random.Random(1), target_height=64)
    assert aug.ndim == 2 and 48 <= aug.shape[0] <= 72

    # build_gnhk_line_crops groups by line_index, sorts by x, filters markers & printed-only
    page = np.full((300, 600), 245, dtype=np.uint8)
    page[60:95, 40:320] = 30
    anns = [
        {"line_index": 0, "text": "world", "type": "H", "polygon": [[160, 60], [260, 62], [260, 96], [160, 94]]},
        {"line_index": 0, "text": "hello", "type": "H", "polygon": [[40, 58], [140, 60], [140, 94], [40, 92]]},
        {"line_index": 1, "text": "%math%", "type": "H", "polygon": [[40, 120], [140, 120], [140, 150], [40, 150]]},
        {"line_index": 2, "text": "PRINTED", "type": "P", "polygon": [[40, 170], [180, 170], [180, 200], [40, 200]]},
        {"line_index": 3, "text": "bad\nline", "type": "H", "polygon": [[40, 220], [180, 220], [180, 250], [40, 250]]},
        {"line_index": 4, "text": "%NA%", "type": "H", "polygon": [[40, 260], [140, 260], [140, 290], [40, 290]]},
    ]
    crops = hd.build_gnhk_line_crops(page, anns, page_id="p01")
    assert len(crops) == 1
    assert crops[0]["text"] == "hello world"
    assert crops[0]["writer_id"] == "p01" and crops[0]["writer_id_known"] is True
    assert crops[0]["dataset"] == "gnhk"

    # SyntheticHandwritingDataset v42_mix enforces holdouts and CTC-safe short-cell padding
    ds = hd.SyntheticHandwritingDataset(
        size=300,
        seed=99,
        target_height=64,
        v42_mix=True,
        sentences=["Review the notes.", "Migrating to AngularJS tomorrow.", "Speed was 5 m/s."],
    )
    short_checked = 0
    for i in range(len(ds)):
        rec = ds[i]
        for h_tok in hd.HOLDOUT_TECH_TOKENS:
            assert h_tok not in rec["text"]
        if rec["is_word_crop"] and 1 <= len(rec["text"]) <= 3:
            assert rec["image"].shape[1] >= 4 * (2 * len(rec["text"]) + 1)
            short_checked += 1
    assert short_checked >= 5


def test_SC_018_07_parallel_line_workers_exact_parity_and_order(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from docdigitize.engines import crnn as crnn_mod
    from docdigitize.engines.crnn import CRNNEngine
    from docdigitize.model import Line

    def _make_engine():
        eng = CRNNEngine(decoder="best_path")
        eng.granularity = "line"
        eng.case_aware = True
        eng.providers = ["CPUExecutionProvider"]
        eng.input_height = 64
        eng.beam_lexicon_rescore = False
        eng._chars = ["a", "b", "c", " "]
        eng._transform = lambda img, target_height=64: np.zeros((target_height, img.shape[1]), dtype=np.float32)
        eng._read_word = eng._default_read
        return eng

    widths = [120, 480, 200, 360, 160, 520]
    prep_img = np.full((600, 600), 255, dtype=np.uint8)
    prep = _make_prep(np.stack([prep_img] * 3, axis=-1))
    lines = [
        Line(
            id=i,
            box=(10, i * 80 + 10, 10 + w, i * 80 + 60),
            quad=[[10, i * 80 + 10], [10 + w, i * 80 + 10], [10 + w, i * 80 + 60], [10, i * 80 + 60]],
            segments=[],
        )
        for i, w in enumerate(widths)
    ]

    dispatch_widths: list[int] = []
    dispatch_lock = threading.Lock()

    class _ThreadSafeFakeSession:
        def get_inputs(self):
            class _In:
                name = "input"
            return [_In()]

        def run(self, _outputs, feed):
            batch = feed["input"]
            w = int(batch.shape[3])
            with dispatch_lock:
                dispatch_widths.append(w)
            time.sleep(0.005)
            b = int(batch.shape[0])
            t = max(8, w // 40)
            # Deterministic width-dependent logits for exact parity comparison.
            probs = np.full((t, b, 5), 0.01, dtype=np.float32)
            probs[:, :, 4] = 0.85  # blank
            probs[1, :, (w // 40) % 3] = 0.90
            probs[1, :, 4] = 0.05
            probs[3, :, (w // 80) % 3] = 0.88
            probs[3, :, 4] = 0.05
            return [probs]

    fake_sess = _ThreadSafeFakeSession()
    eng_seq = _make_engine()
    eng_seq._session = fake_sess
    monkeypatch.setenv("CRNN_LINE_WORKERS", "1")
    seq_out = eng_seq.read(prep, lines)

    dispatch_widths.clear()
    submitted_widths: list[int] = []

    class _RecordingExecutor(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            if args:
                submitted_widths.append(int(args[0][0][2].shape[1]))
            return super().submit(fn, *args, **kwargs)

    eng_par = _make_engine()
    eng_par._session = fake_sess
    eng_par._parallel_session = fake_sess
    monkeypatch.setattr(crnn_mod, "ThreadPoolExecutor", _RecordingExecutor)
    monkeypatch.setenv("CRNN_LINE_WORKERS", "4")
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "4")
    par_out = eng_par.read(prep, lines)

    assert len(par_out) == len(seq_out) == len(lines)
    # Tasks must be submitted in exact widest-first (LPT) order, independent of thread scheduling.
    assert len(submitted_widths) == len(lines)
    assert submitted_widths == sorted(submitted_widths, reverse=True)
    assert sorted(dispatch_widths) == sorted(submitted_widths)
    for s_h, p_h in zip(seq_out, par_out):
        assert p_h.text == s_h.text
        assert p_h.conf == s_h.conf
        assert [(t.text, t.conf, t.box) for t in p_h.tokens] == [(t.text, t.conf, t.box) for t in s_h.tokens]


def test_SC_018_07_parallel_line_workers_budget_threshold_and_cancel(monkeypatch):
    import threading

    from docdigitize.engines.crnn import CRNNEngine
    from docdigitize.model import Line

    eng = CRNNEngine(decoder="best_path")
    eng.granularity = "line"
    eng.case_aware = True
    eng.providers = ["CPUExecutionProvider"]
    eng.input_height = 64
    eng.beam_lexicon_rescore = False
    eng._chars = ["a", "b", " "]
    eng._transform = lambda img, target_height=64: np.zeros((target_height, img.shape[1]), dtype=np.float32)
    eng._read_word = eng._default_read

    monkeypatch.setenv("CRNN_LINE_WORKERS", "0")
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "4")
    assert eng._resolve_line_workers(1) == 1
    assert eng._resolve_line_workers(2) == 1
    assert eng._resolve_line_workers(6) == 4

    # parallel_pages.py sets DOCDIGITIZE_ORT_THREADS=2 -> caps line workers to 2.
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "2")
    assert eng._resolve_line_workers(6) == 2

    # Multi-page worker initializer disables nested line concurrency to avoid duplicate ORT sessions / RAM pressure.
    monkeypatch.setenv("CRNN_LINE_WORKERS", "0")
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "4")
    parallel_pages._init_page_worker(2, {})
    assert os.environ["DOCDIGITIZE_ORT_THREADS"] == "2"
    assert os.environ["CRNN_LINE_WORKERS"] == "1"
    assert eng._resolve_line_workers(6) == 1

    # Explicit opt-out forces sequential.
    monkeypatch.setenv("CRNN_LINE_WORKERS", "1")
    monkeypatch.setenv("DOCDIGITIZE_ORT_THREADS", "4")
    assert eng._resolve_line_workers(6) == 1

    # Non-CPU provider stays sequential.
    monkeypatch.setenv("CRNN_LINE_WORKERS", "0")
    eng.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert eng._resolve_line_workers(6) == 1

    # Cooperative cancellation propagates Cancelled cleanly.
    eng.providers = ["CPUExecutionProvider"]
    calls = 0
    call_lock = threading.Lock()

    class _SlowFakeSession:
        def get_inputs(self):
            class _In:
                name = "input"
            return [_In()]

        def run(self, _outputs, feed):
            nonlocal calls
            with call_lock:
                calls += 1
            import time
            time.sleep(0.01)
            b = int(feed["input"].shape[0])
            probs = np.full((8, b, 4), 0.01, dtype=np.float32)
            probs[:, :, 3] = 0.9
            return [probs]

    eng._session = _SlowFakeSession()
    eng._parallel_session = _SlowFakeSession()
    prep_img = np.full((400, 600), 255, dtype=np.uint8)
    prep = _make_prep(np.stack([prep_img] * 3, axis=-1))
    lines = [
        Line(
            id=i,
            box=(10, i * 60 + 10, 10 + (120 + i * 60), i * 60 + 50),
            quad=[[10, i * 60 + 10], [10 + (120 + i * 60), i * 60 + 10], [10 + (120 + i * 60), i * 60 + 50], [10, i * 60 + 50]],
            segments=[],
        )
        for i in range(6)
    ]

    checks = 0

    def _cancel_after_first():
        nonlocal checks
        checks += 1
        if checks >= 3:
            raise Cancelled("stop line batch")

    with pytest.raises(Cancelled):
        eng.read(prep, lines, cancel_check=_cancel_after_first)
