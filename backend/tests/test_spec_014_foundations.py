"""Spec 014, part 1: checkpoints, leakage report, the shared detokenizer, tuning splits."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from docdigitize.detok import detokenize, join_flags, split_punctuation
from docdigitize.engines.textnorm import detokenize_text, detokenize_tokens
from docdigitize.model import Token

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "models")]

import fetch_iam_lines  # noqa: E402
import htr_datasets  # noqa: E402
import run_eval  # noqa: E402
import score_reader  # noqa: E402
import splits  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


# --- SC-014-01 --------------------------------------------------------------------------------------


@pytest.fixture()
def tiny_training(monkeypatch, tmp_path):
    """train_htr.main on a handful of generated lines, with scripted validation scores."""
    if not HAS_TORCH:
        pytest.skip("needs torch")
    import torch
    import train_htr

    torch.set_num_threads(2)
    recs = [
        {"id": f"r{i}", "writer_id": f"w{i}", "text": "ab c", "dataset": "t", "is_word_crop": False,
         "image": np.full((64, 160), 255 - i, np.uint8)}
        for i in range(4)
    ]
    monkeypatch.setattr(train_htr, "_load_multi_datasets", lambda *a, **k: (recs[:2], recs[2:3], recs[3:]))
    scores: list[float] = []
    monkeypatch.setattr(train_htr, "_evaluate", lambda *a, **k: (0.0, scores.pop(0), 0.5))
    monkeypatch.setattr(train_htr, "calibrate_temperature", lambda *a, **k: 1.37)
    exported: list[dict] = []

    def fake_export(model, out, **kw):
        exported.append(kw)
        return {"architecture": kw["architecture"]}

    monkeypatch.setattr(train_htr, "export_onnx_and_meta", fake_export)
    base = ["--arch", "conformer_ctc", "--datasets", "iam", "--output-dir", str(tmp_path), "--batch-size", "2",
            "--num-workers", "0", "--d-model", "16", "--nhead", "2", "--num-layers", "1", "--dim-feedforward", "16",
            "--no-augment", "--scheduler", "cosine"]

    def run(*extra: str, val: list[float]) -> None:
        scores[:] = [*val, 0.9]  # the last value is the test evaluation
        assert train_htr.main([*base, *extra]) == 0

    def load(name: str) -> dict:
        return torch.load(tmp_path / name, map_location="cpu", weights_only=False)

    return run, load, exported, tmp_path


def test_SC_014_01_resume_after_an_improving_epoch_keeps_the_best_checkpoint(tiny_training):
    run, load, _, out = tiny_training
    run("--epochs", "1", val=[0.10])
    last = load("last_htr_v3.pt")
    assert last["best_cer"] == 0.10 and last["best_wer"] == 0.5 and last["bad_epochs"] == 0
    best = (out / "best_htr_v3.pt").read_bytes()

    run("--epochs", "2", "--resume", str(out / "last_htr_v3.pt"), val=[0.20])
    assert (out / "best_htr_v3.pt").read_bytes() == best
    last = load("last_htr_v3.pt")
    assert last["epoch"] == 1 and last["best_cer"] == 0.10 and last["bad_epochs"] == 1


def test_SC_014_01_a_stale_last_file_from_before_the_fix_does_not_lose_the_best(tiny_training):
    import torch

    run, load, _, out = tiny_training
    run("--epochs", "1", val=[0.10])
    last = load("last_htr_v3.pt")
    last["best_cer"] = float("inf")  # what the old trainer saved
    del last["bad_epochs"]
    torch.save(last, out / "last_htr_v3.pt")
    best = (out / "best_htr_v3.pt").read_bytes()
    run("--epochs", "2", "--resume", str(out / "last_htr_v3.pt"), val=[0.20])
    assert (out / "best_htr_v3.pt").read_bytes() == best


def test_SC_014_01_patience_survives_a_resume(tiny_training):
    run, load, _, out = tiny_training
    run("--epochs", "2", "--patience", "2", val=[0.10, 0.20])
    run("--epochs", "9", "--patience", "2", "--resume", str(out / "last_htr_v3.pt"), val=[0.30])
    assert load("last_htr_v3.pt")["epoch"] == 2  # one more bad epoch, then stop
    run("--epochs", "9", "--patience", "2", "--resume", str(out / "last_htr_v3.pt"), val=[])
    assert load("last_htr_v3.pt")["epoch"] == 2  # already stopped: no further training


def test_SC_014_01_export_only_uses_the_fitted_temperature(tiny_training):
    run, load, exported, out = tiny_training
    run("--epochs", "1", "--calibrate-temp", val=[0.10])
    assert load("best_htr_v3.pt")["temperature"] == 1.37
    run("--export-only", "--resume", str(out / "best_htr_v3.pt"), val=[])
    assert [e["temperature"] for e in exported] == [1.37, 1.37]
    assert exported[-1]["cer"] == 0.10


# --- SC-014-02 --------------------------------------------------------------------------------------


def _split(name: str, rows: list[dict]) -> list[dict]:
    return htr_datasets._normalize_hf_split(rows, dataset_name="d", split_name=name)


def test_SC_014_02_made_up_writer_ids_are_unverifiable_not_a_pass(capsys):
    def row(v: int, **extra) -> dict:
        return {"image": np.full((8, 40), v, np.uint8), "text": "hello", **extra}

    report = htr_datasets.verify_zero_leakage(_split("train", [row(1)]), _split("val", [row(2)]), _split("test", [row(3)]))
    assert report["ok"] is None and report["writer_check"] == "unverifiable"
    assert report["unknown_writers"] == {"train": 1, "val": 1, "test": 1}
    assert "cannot be checked" in capsys.readouterr().out

    named = [_split(s, [row(v, writer_id=f"w{v}")]) for s, v in (("train", 1), ("val", 2), ("test", 3))]
    assert htr_datasets.verify_zero_leakage(*named)["ok"] is True
    # one unnamed row is enough to lose the claim, and images are still compared
    mixed = [named[0] + _split("train", [row(9)]), *named[1:]]
    assert htr_datasets.verify_zero_leakage(*mixed)["ok"] is None
    with pytest.raises(ValueError, match="Image SHA-256"):
        htr_datasets.verify_zero_leakage(_split("train", [row(1)]), _split("val", [row(1)]), [])


# --- SC-014-03 --------------------------------------------------------------------------------------

CASES = [
    ("affairs . The", "affairs. The"),
    ("I don ' t know , he said", "I don't know, he said"),
    ("I can' t , we 've", "I can't, we've"),
    ("DON ' T PANIC", "DON'T PANIC"),
    ("he does n't", "he doesn't"),
    ("Smith & Sons", "Smith & Sons"),
    ("a + b = c", "a + b = c"),
    ("yes --- no - maybe", "yes --- no - maybe"),
    ("50 % of ( it )", "50% of (it)"),
    ("Paid $1,000.50 at 12:30 , 3.14 kg", "Paid $1,000.50 at 12:30, 3.14 kg"),
    ("cost .50 more", "cost .50 more"),
    ("mail x@y.org ; see https://a.com/b", "mail x@y.org; see https://a.com/b"),
    ('" But I want it ! " she said .', '"But I want it!" she said.'),
    ("He shouted ' M is missing '", "He shouted 'M is missing'"),
    ("Peasants ' Revolt", "Peasants' Revolt"),
    ("\u201c wait \u2026 \u201d", "\u201cwait\u2026\u201d"),
    ("don \u2019 t", "don\u2019t"),
    ('said "...wait" twice', 'said "...wait" twice'),
    ("", ""),
]


@pytest.mark.parametrize(("spaced", "joined"), CASES)
def test_SC_014_03_training_runtime_and_eval_join_punctuation_alike(spaced, joined):
    assert detokenize(spaced) == joined
    assert detokenize(joined) == joined
    assert detokenize_text(spaced) == joined
    assert " ".join(t.text for t in detokenize_tokens([Token(w) for w in spaced.split()])) == joined
    assert fetch_iam_lines.detokenize(spaced) == joined
    assert htr_datasets.join_label(spaced) == joined


def test_SC_014_03_joining_only_removes_spaces_and_is_idempotent():
    rng = random.Random(3)
    pieces = ["a", "Bob", "dogs", "3.14", "$5", ".", ",", "!", "?", "'", '"', "(", ")", "[", "]", "-", "--", "&",
              "+", "%", "s", "t", "re", "\u201c", "\u201d", "\u2019", "\u2026", "...", '."', "'s", "n't", "50"]
    for _ in range(3000):
        words = rng.choices(pieces, k=rng.randint(1, 9))
        out = detokenize(" ".join(words))
        assert out.replace(" ", "") == "".join(words)
        assert detokenize(out) == out, words
        flags = join_flags(words)
        rebuilt = "".join(w if g or i == 0 else f" {w}" for i, (w, g) in enumerate(zip(words, flags)))
        assert rebuilt == out


# --- SC-014-04 --------------------------------------------------------------------------------------


def test_SC_014_04_the_validation_split_is_fixed_and_leaves_no_row_out():
    parts = splits.load_validation_split()
    assert parts == splits.make_validation_split()
    assert len(parts["a"]) == len(parts["b"]) == 488
    assert sorted(parts["a"] + parts["b"]) == list(range(976))
    assert len(splits.final_test_rows()) == 2815
    assert splits.HARD_ASCII_VALIDATION_SEED - splits.HARD_ASCII_TEST_SEED > 60_000 + 200
    assert "text" not in json.loads(splits.SPLIT_FILE.read_text(encoding="utf-8"))


def test_SC_014_04_tuning_code_refuses_test_rows():
    line = {"paddle": {"text": "a", "conf": 0.9, "tokens": [["a", 0.9]]}}
    cache = {"x": {"id": "x", "seconds": 1, "lines": [line]}}
    for split in ({"split": "iam_test"}, {"split": "samples"}, {}):
        with pytest.raises(splits.TestDataInTuning):
            run_eval.search_weights([{"id": "x", "gt": "a", **split}], cache)
    assert run_eval.search_weights([{"id": "x", "gt": "a", "split": "iam_val_b"}], cache)
    assert all(it["split"] != "iam_val_b" for items in run_eval.datasets().values() for it in items)


def test_SC_014_04_both_text_views_are_scored_apart():
    ref = "affairs . The \" end \" ."
    # a spaced reader is right in both views, a joined one too
    for hyp, spaced in ((ref, True), ('affairs. The "end".', False)):
        views = score_reader.score_views([ref], [hyp], hyp_spaced=spaced)
        assert views["joined"]["cer"] == 0.0 and views["spaced"]["cer"] == 0.0
    assert split_punctuation('(word, "it\'s" 3.14 a@b.co... 12:30!') == '( word , " it\'s " 3.14 a@b.co ... 12:30 !'
    assert split_punctuation("...") == "..."
