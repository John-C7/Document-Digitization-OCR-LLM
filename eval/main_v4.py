"""The full-length v4 training run (SC-014-22, SC-014-23): its two stages, its cost, and the rule that decides if v4 replaces v3.

    python eval/main_v4.py compare --old <folder with v3's reader> --new <folder with v4's reader> --fonts-dir <fonts>

Stage 1 learns from all data at a high learning rate; stage 2 continues from its best checkpoint on English lines only,
as v3 did. The model is the one Gate 3 kept. Checkpoints and the temperature are chosen on half A of IAM validation, the
comparison reads half B, and no test line is read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import ablate_v4
import numpy as np
from splits import BLOCK
from tune_lm import change_interval, edit_counts, rates

CAP = 35.0  # compute units for the whole run: setup, smoke test and both stages, over all sessions
STAGES = {
    "stage1": {"epochs": 25, "steps_per_epoch": 2000, "options": {
        "--datasets": "iam,bentham,rimes", "--dataset-shares": "iam=0.30,bentham=0.25,rimes=0.15,synthetic=0.30",
        "--synthetic-count": "60000", "--lr": "1e-3"}},
    "stage2": {"epochs": 20, "steps_per_epoch": 1000, "options": {
        "--datasets": "iam,bentham", "--dataset-shares": "iam=0.50,bentham=0.40,synthetic=0.10",
        "--synthetic-count": "20000", "--lr": "1.5e-4", "--word-crop-prob": "0.15"}},
}
MAX_CPU_RISE = 0.25  # v4 may take at most this much longer per line than v3
MAX_HARD_ASCII_RISE = 0.005  # and lose at most this much CER on dates, prices and codes


def command(stage: str, model: str, folder: Path, fonts_dir: Path, *, smoke_steps: int = 0) -> list[str]:
    """Training command of one stage of ablation run ``model`` ("B" or "C"). ``folder`` holds both stages."""
    if model not in ("B", "C"):
        raise ValueError(f"the main run trains v4 as in run B or C, got {model!r}")
    spec = STAGES[stage]
    out = Path(folder) / stage
    cmd = ablate_v4.command(model, out, fonts_dir, steps_per_epoch=smoke_steps or spec["steps_per_epoch"],
                            epochs=1 if smoke_steps else spec["epochs"])
    for option, value in {**spec["options"], "--run-name": f"v4-main-{model}-{stage}"}.items():
        if option in cmd:
            cmd[cmd.index(option) + 1] = value
        else:
            cmd += [option, value]
    if stage == "stage2":
        cmd += ["--calibrate-temp", "--quantize"]
        if "--resume" not in cmd:  # a resumed run already has its own weights
            start = Path(folder) / "stage1" / "best_htr_v4.pt"
            if not start.is_file():  # train_htr would silently start from random weights
                raise FileNotFoundError(f"stage 2 needs {start}")
            cmd += ["--init-weights", str(start)]
    return cmd


def remaining_units(smoke: dict[str, dict], done: dict[str, int], *, cu_per_hour: float) -> float:
    """Units still needed. ``done`` is the number of finished epochs per stage."""
    total = 0.0
    for stage, spec in STAGES.items():
        left = spec["epochs"] - done.get(stage, 0)
        plan = {"epochs": left, "steps_per_epoch": spec["steps_per_epoch"]}
        total += ablate_v4.forecast(smoke[stage], plan, cu_per_hour=cu_per_hour)
    return total


def epochs_done(folder: Path) -> int:
    try:
        return len(json.loads((folder / "history.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return 0


def by_block(ids: list[str], counts: np.ndarray) -> np.ndarray:
    """Sum the counts of neighbouring rows, which are often one writer's, so that the interval resamples whole blocks."""
    blocks: dict[int, np.ndarray] = {}
    for item, row in zip(ids, counts, strict=True):
        block = int(item[-4:]) // BLOCK
        blocks[block] = blocks.get(block, 0) + row
    return np.array(list(blocks.values()))


def decide(cer_change_95: tuple[float, float], cpu_change: float, hard_ascii_change: float) -> dict:
    """v4 replaces v3 only if all three hold."""
    checks = {"cer_clearly_lower": bool(cer_change_95[1] < 0), "fast_enough": bool(cpu_change <= MAX_CPU_RISE),
              "hard_ascii_kept": bool(hard_ascii_change <= MAX_HARD_ASCII_RISE)}
    return {**checks, "replace_v3": all(checks.values())}


def compare(old: Path, new: Path, fonts_dir: Path) -> dict:
    """Greedy decoding, joined punctuation; the two readers take turns, so other load on the machine hits both."""
    from score_reader import Reader, load_items

    from docdigitize.detok import detokenize
    from htr_pipeline.reader.ctc import ctc_best_path

    readers = {"old": Reader(old), "new": Reader(new)}
    report: dict = {"decoder": "greedy", "view": "joined", "sha256": {n: r.sha for n, r in readers.items()}}
    model_files = {n: r.path.name for n, r in readers.items() if hasattr(r, "path")}
    if model_files:
        report["model_file"] = model_files
    counts: dict[str, dict] = {}
    ids: dict[str, list[str]] = {}
    speed: dict[str, dict] = {}
    for name in ("iam_val_b", "hard_ascii_val"):
        items = load_items(name, fonts_dir)
        for reader in readers.values():
            list(reader.probs(items[:5]))
        texts, times = {n: [] for n in readers}, {n: [] for n in readers}
        for k, item in enumerate(items):
            for n in (("old", "new") if k % 2 else ("new", "old")):
                t0 = time.perf_counter()
                probs = next(iter(readers[n].probs([item])))
                times[n].append(time.perf_counter() - t0)
                texts[n].append(detokenize(ctc_best_path(probs, readers[n].chars)[0].strip()))
        ids[name] = [it["id"] for it in items]
        counts[name] = {n: edit_counts([it["raw"] for it in items], texts[n]) for n in readers}
        speed[name] = {n: float(np.median(times[n])) for n in readers}
        report[name] = {n: {"cer": round(rates(counts[name][n])[0], 5), "wer": round(rates(counts[name][n])[1], 5),
                            "ms_per_line": round(speed[name][n] * 1000, 1)} for n in readers}
    ms, h = speed["iam_val_b"], counts["hard_ascii_val"]
    interval = change_interval(*(by_block(ids["iam_val_b"], counts["iam_val_b"][n]) for n in ("old", "new")), column=0)
    report["cer_change_95"] = [round(float(v), 5) for v in interval]
    report["decision"] = decide(interval, ms["new"] / ms["old"] - 1,
                                rates(h["new"])[0] - rates(h["old"])[0])
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("compare",))
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--fonts-dir", type=Path, required=True)
    args = ap.parse_args()
    report = compare(args.old, args.new, args.fonts_dir)
    (args.new / "comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
