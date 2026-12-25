"""The four short v4 runs of Spec 014 part 4: their commands, their length, and Gate 3.

    python eval/ablate_v4.py compare --runs <folder with A-s42, B-s42, ...>

A  v3 architecture on v4's labels and sampling
B  A with layers that ignore padding
C  B with self-conditioning
D  C with a ConvNeXt stem

Runs with one seed get the same lines in the same order with the same augmentation, for the same number of steps.
Everything is decided on half A of IAM validation. Short runs give a direction, not a proof.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline"), str(ROOT / "eval"), str(ROOT / "models")]

import numpy as np  # noqa: E402
from tune_lm import change_interval, edit_counts, rates  # noqa: E402

RUNS = {
    "A": ["--arch", "conformer_ctc", "--v4-data"],
    "B": ["--arch", "masked_conformer_ctc", "--no-self-condition"],
    "C": ["--arch", "masked_conformer_ctc"],
    "D": ["--arch", "masked_conformer_ctc", "--stem", "convnext"],
}
CHECKPOINT = {"A": "last_htr_v3.pt", "B": "last_htr_v4.pt", "C": "last_htr_v4.pt", "D": "last_htr_v4.pt"}
RECIPE = [
    "--datasets", "iam,bentham,rimes", "--dataset-shares", "iam=0.30,bentham=0.25,rimes=0.15,synthetic=0.30",
    "--synthetic-count", "20000", "--batch-size", "32", "--grad-accum", "2",
    "--lr", "1e-3", "--weight-decay", "3e-2", "--dropout", "0.15", "--drop-path", "0.15",
    "--d-model", "320", "--nhead", "8", "--num-layers", "6", "--dim-feedforward", "1280",
    "--scheduler", "cosine", "--warmup-ratio", "0.08", "--augment-v3", "--amp", "--num-workers", "4",
]
EPOCHS = 8
MIN_STEPS = 3000  # below this the runs are too short to rank models
SAFETY = 0.85  # share of the remaining budget that is planned

MIN_CER_GAIN = 0.0010
MAX_CPU_RISE = 0.15
CLOSE = 0.0005  # a CER gain this near the limit needs a second seed


def command(run: str, out_dir: Path, fonts_dir: Path, *, steps_per_epoch: int, epochs: int = EPOCHS,
            seed: int = 42, python: str = "python") -> list[str]:
    """Training command of one run; it continues an interrupted one."""
    cmd = [python, "models/train_htr.py", *RUNS[run], *RECIPE, "--fonts-dir", str(fonts_dir),
           "--output-dir", str(out_dir), "--run-name", f"v4-ablation-{run}-s{seed}", "--seed", str(seed),
           "--epochs", str(epochs), "--steps-per-epoch", str(steps_per_epoch),
           "--patience", str(epochs + 1)]  # no early stop: every run has the same number of steps
    last = Path(out_dir) / CHECKPOINT[run]
    return cmd + (["--resume", str(last)] if last.is_file() else [])


def plan(smoke: dict[str, dict], *, cu_per_hour: float, cu_used: float, cap: float = 12.0) -> dict:
    """Steps per epoch that let every run fit in what is left of the cap.

    ``smoke`` has per run ``step_seconds``, ``val_seconds`` and ``overhead_seconds`` (loading, rendering, export).
    """
    if set(smoke) != set(RUNS):
        raise ValueError(f"need smoke timings for {sorted(RUNS)}, got {sorted(smoke)}")
    if cu_per_hour <= 0 or cu_used < 0:
        raise ValueError("cu_per_hour must be positive and cu_used not negative")
    seconds = max(0.0, cap - cu_used) * SAFETY / cu_per_hour * 3600
    fixed = sum(t["overhead_seconds"] + EPOCHS * t["val_seconds"] for t in smoke.values())
    per_step = sum(t["step_seconds"] for t in smoke.values())
    steps = int((seconds - fixed) / per_step // EPOCHS)
    if steps * EPOCHS < MIN_STEPS:
        raise ValueError(f"only {max(0, steps * EPOCHS)} steps per run fit in the budget, fewer than {MIN_STEPS}: "
                         "do not start; compare fewer runs or raise the cap")
    hours = (fixed + per_step * steps * EPOCHS) / 3600
    return {"epochs": EPOCHS, "steps_per_epoch": steps, "hours": round(hours, 2),
            "cu_forecast": round(hours * cu_per_hour, 2), "cu_cap": cap, "cu_used_before": cu_used,
            "cu_per_hour": cu_per_hour}


def _change(base: dict, new: dict) -> dict:
    """CER and CPU change over the seeds both runs have. ``counts`` is {seed: edit counts per line}."""
    seeds = sorted(set(base["counts"]) & set(new["counts"]))
    if not seeds:
        raise ValueError("the two runs have no seed in common")
    b, n = (sum(r["counts"][s] for s in seeds) for r in (base, new))
    return {"seeds": seeds, "cer": [rates(b)[0], rates(n)[0]], "cer_change": rates(n)[0] - rates(b)[0],
            "cer_change_95": list(change_interval(b, n, column=0)), "cpu_change": new["ms"] / base["ms"] - 1}


def gate3(runs: dict[str, dict]) -> dict:
    """Which parts of v4 to keep. Each run has ``counts`` ({seed: counts}) and ``ms`` (CPU time per line)."""
    out: dict = {}
    b = _change(runs["A"], runs["B"])
    # B is a correctness fix, so it stays unless the harm is clear.
    out["B"] = {**b, "keep": bool(b["cer_change_95"][0] <= 0), "needs_second_seed": False}
    best = "B"
    for run in ("C", "D"):  # D contains C, so it is measured against the best kept so far
        if run not in runs:
            continue
        r = _change(runs[best], runs[run])
        gain = -r["cer_change"]
        fast = r["cpu_change"] <= MAX_CPU_RISE
        close = bool(fast and abs(gain - MIN_CER_GAIN) <= CLOSE and len(r["seeds"]) < 2)
        out[run] = {**r, "against": best, "keep": bool(fast and gain >= MIN_CER_GAIN and not close), "needs_second_seed": close}
        if out[run]["keep"]:
            best = run
    out["model"] = best if out["B"]["keep"] else None
    out["final"] = not any(out[r]["needs_second_seed"] for r in ("C", "D") if r in out)
    return out


def read_runs(folder: Path) -> dict[str, dict]:
    """Greedy validation-A counts and CPU time of every exported run, timed line by line in turn."""
    from score_reader import Reader, load_items

    from htr_pipeline.reader.ctc import ctc_best_path

    items = load_items("iam_val_a")
    readers = {d.name: Reader(d) for d in sorted(folder.glob("[A-D]-s*")) if (d / "reader.onnx").is_file()}
    texts: dict[str, list[str]] = {name: [] for name in readers}
    times: dict[str, list[float]] = {name: [] for name in readers}
    for item in items:
        for name, reader in readers.items():
            t0 = time.perf_counter()
            probs = next(iter(reader.probs([item])))
            times[name].append(time.perf_counter() - t0)
            texts[name].append(ctc_best_path(probs, reader.chars)[0].strip())
    refs = [it["raw"] for it in items]
    runs: dict[str, dict] = {}
    for name in readers:
        run, seed = name.split("-s")
        entry = runs.setdefault(run, {"counts": {}, "all_ms": []})
        entry["counts"][int(seed)] = edit_counts(refs, texts[name])
        entry["all_ms"].append(float(np.median(times[name])) * 1000)
    for entry in runs.values():
        entry["ms"] = float(np.mean(entry.pop("all_ms")))
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("compare",))
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    runs = read_runs(args.runs)
    missing = {"A", "B", "C"} - set(runs)
    if missing:
        raise SystemExit(f"no exported model for run {sorted(missing)} in {args.runs}")
    result = gate3(runs)
    table = {run: {"cer": round(rates(sum(r["counts"].values()))[0], 5), "wer": round(rates(sum(r["counts"].values()))[1], 5),
                   "cpu_ms_per_line": round(r["ms"], 1), "seeds": sorted(r["counts"])} for run, r in runs.items()}
    report = {"set": "iam_val_a", "view": "joined", "decoder": "greedy", "runs": table, "gate3": result}
    (args.runs / "gate3.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
