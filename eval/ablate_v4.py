"""The four short v4 runs of Spec 014 part 4: their commands, their length, and Gate 3.

    python eval/ablate_v4.py compare --runs <folder with A-s42, B-s42, ...>

A  v3 architecture on v4's labels and sampling
B  A with layers that ignore padding
C  B with self-conditioning
D  C with a ConvNeXt stem

C also changes the auxiliary CTC loss, which belongs to self-conditioning: two outputs weighted 0.2 instead of one
weighted 0.3. B against C measures both together.

Runs with one seed get the same lines in the same order with the same augmentation, for the same number of steps.
The first set (2026-12-26) had a faulty stem in B, C and D. Its repeat reuses run A and trains B, then C (SC-014-20).
Checkpoints are chosen on half A of IAM validation, so Gate 3 is decided on half B. Short runs give a direction, not a proof.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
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
# Steps are batches of 32: with --grad-accum 2, two of them make one optimizer update.
MIN_STEPS = 3000  # 1,500 updates; below this the runs are too short to rank models
SAFETY = 0.85  # share of the remaining budget that is planned
CAP = 12.0  # compute units for everything: setup, smoke test, all runs of all seeds, Gate 3
RESERVE = 0.5  # units kept back for copying results to Drive and releasing the GPU
GATE3_CU = 0.5  # units kept for Gate 3 and a reconnect after the training runs
IDLE_SECONDS = 20 * 60

MIN_CER_GAIN = 0.0010
MAX_CPU_RISE = 0.15
CLOSE = 0.0005  # a CER gain this near the limit needs a second seed


def command(run: str, out_dir: Path, fonts_dir: Path, *, steps_per_epoch: int, epochs: int = EPOCHS,
            seed: int = 42, python: str = "python") -> list[str]:
    """Training command of one run; it continues an interrupted one."""
    cmd = [python, "models/train_htr.py", *RUNS[run], *RECIPE, "--fonts-dir", str(fonts_dir),
           "--synthetic-cache", str(Path(fonts_dir).parent / "synthetic-cache"),
           "--output-dir", str(out_dir), "--run-name", f"v4-ablation-{run}-s{seed}", "--seed", str(seed),
           "--epochs", str(epochs), "--steps-per-epoch", str(steps_per_epoch),
           "--patience", str(epochs + 1)]  # no early stop: every run has the same number of steps
    last = Path(out_dir) / CHECKPOINT[run]
    return cmd + (["--resume", str(last)] if last.is_file() else [])


def plan(smoke: dict[str, dict], *, cu_per_hour: float, cu_used: float, cap: float = CAP) -> dict:
    """Steps per epoch that let every run fit in what is left of the cap.

    ``smoke`` has per run ``step_seconds``, ``val_seconds`` and ``overhead_seconds`` (loading, rendering, export).
    """
    if set(smoke) != set(RUNS):
        raise ValueError(f"need smoke timings for {sorted(RUNS)}, got {sorted(smoke)}")
    if cu_per_hour <= 0 or cu_used < 0:
        raise ValueError("cu_per_hour must be positive and cu_used not negative")
    seconds = max(0.0, cap - RESERVE - GATE3_CU - cu_used) * SAFETY / cu_per_hour * 3600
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


STOP_EPOCH, STOP_CER = 3, 0.65  # run A had 51% validation CER after epoch 3, the collapsed runs 76% to 90%


def failing(history: list[dict]) -> str:
    """Why a run is not worth finishing, or an empty string."""
    for row in history:
        if row["epoch"] == STOP_EPOCH and not row["val_cer"] <= STOP_CER:  # also true for nan
            return f"validation CER is {row['val_cer']:.1%} after epoch {STOP_EPOCH}, above {STOP_CER:.0%}: the model is not learning"
    return ""


def failing_run(folder: Path) -> str:
    try:
        return failing(json.loads((folder / "history.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):  # not there yet, or being written
        return ""


def forecast(timing: dict, plan: dict, *, cu_per_hour: float) -> float:
    """Units for one run with the steps of an earlier plan."""
    seconds = timing["overhead_seconds"] + plan["epochs"] * (timing["val_seconds"] + plan["steps_per_epoch"] * timing["step_seconds"])
    return seconds / 3600 * cu_per_hour


def fits(cu: float, *, left: float) -> bool:
    return cu + GATE3_CU <= left


def reuse(source: Path, target: Path) -> None:
    """Copy a finished run's exported model, so that later runs can be compared with it."""
    names = ("reader.onnx", "history.json", "reader.json")  # reader.json last: it marks a finished run
    missing = [n for n in names if not (source / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{source} has no {', '.join(missing)}")
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, target / name)


def write_json(path: Path, value) -> None:
    """A kill during the write leaves the old file, not half of a new one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class Budget:
    """Units used by all sessions, kept in ``file``. Releases the GPU at the cap or when nothing has run for a while.

    ``balance`` is what Colab shows at the start of the session; the higher of the two counts of use is kept.
    ``release`` must end the session.
    """

    def __init__(self, file: Path, *, balance: float, cu_per_hour: float, release: Callable[[], None], cap: float = CAP,
                 idle_seconds: float = IDLE_SECONDS, clock: Callable[[], float] = time.monotonic):
        if cu_per_hour <= 0 or balance < 0:
            raise ValueError("cu_per_hour must be positive and the balance not negative")
        saved = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {"first_balance": balance, "used": 0.0}
        self.first_balance = float(saved["first_balance"])
        self.used = max(float(saved["used"]), self.first_balance - balance)
        self.file, self.cu_per_hour, self.cap, self.idle_seconds = file, cu_per_hour, cap, idle_seconds
        self._release, self._clock = release, clock
        self._last = self._active = clock()
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self.stopped = ""
        write_json(file, {"first_balance": self.first_balance, "used": self.used})
        if self.left <= 0:
            self.stop("the budget is used up")

    @property
    def left(self) -> float:
        return self.cap - RESERVE - self.used

    def tick(self) -> None:
        with self._lock:
            if self.stopped:
                return
            now = self._clock()
            self.used += (now - self._last) * self.cu_per_hour / 3600
            self._last = now
            if self._process is not None and self._process.poll() is None:
                self._active = now
            reason = ("the budget is used up" if self.left <= 0
                      else "nothing has run for a while" if now - self._active > self.idle_seconds else "")
            if not reason:
                write_json(self.file, {"first_balance": self.first_balance, "used": self.used})
        if reason:
            self.stop(reason)

    def stop(self, reason: str) -> None:
        """Kill the running command, record why, and release the GPU. Only the first call does anything."""
        with self._lock:
            if self.stopped:
                return
            self.stopped = reason
        print(f"Releasing the GPU: {reason}", flush=True)
        self.kill()
        try:
            with self._lock:
                write_json(self.file, {"first_balance": self.first_balance, "used": self.used, "stopped": reason})
        finally:  # a full Drive must not keep the GPU
            self._release()

    def watch(self, every: float = 20.0) -> None:
        """Count time in the background, also between cells."""
        def loop() -> None:
            while not self.stopped:
                time.sleep(every)
                try:
                    self.tick()
                except OSError as exc:  # Drive hiccup: keep counting
                    print(f"could not save the budget: {exc}", flush=True)

        threading.Thread(target=loop, daemon=True).start()

    def start(self, command: list[str], log: Path) -> subprocess.Popen:
        """Run in its own process group with all output added to ``log``."""
        if self.stopped:
            raise RuntimeError(f"stopped: {self.stopped}")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as out:
            self._process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        return self._process

    def kill(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()

    def run(self, command: list[str], log: Path, check: Callable[[], str] | None = None, every: float = 10.0) -> None:
        """Run to the end; an error shows the end of the log. The command is killed once ``check`` gives a reason."""
        process = self.start(command, log)
        try:
            while check is not None and process.poll() is None:
                if reason := check():
                    raise RuntimeError(reason)
                time.sleep(every)
            code = process.wait()
        finally:
            self.kill()
        with self._lock:
            self._active = self._clock()
        if code != 0:
            tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"exit code {code}; {self.stopped or 'end of ' + str(log)}:\n{tail}")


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
    for run in ("C", "D"):  # both contain B, so they go if it goes; D contains C, so it is measured against the best so far
        if run not in runs:
            continue
        r = _change(runs[best], runs[run])
        gain = -r["cer_change"]
        fast = r["cpu_change"] <= MAX_CPU_RISE
        close = bool(out["B"]["keep"] and fast and abs(gain - MIN_CER_GAIN) <= CLOSE and len(r["seeds"]) < 2)
        out[run] = {**r, "against": best, "needs_second_seed": close,
                    "keep": bool(out["B"]["keep"] and fast and gain >= MIN_CER_GAIN and not close)}
        if out[run]["keep"]:
            best = run
    out["model"] = best if out["B"]["keep"] else None
    out["final"] = not any(out[r]["needs_second_seed"] for r in ("C", "D") if r in out)
    return out


def finished(folder: Path) -> list[Path]:
    """Folders of exported runs. reader.json is written last, so an interrupted export is left out."""
    return [d for d in sorted(folder.glob("[A-D]-s*")) if (d / "reader.json").is_file()]


def read_runs(folder: Path) -> dict[str, dict]:
    """Greedy validation-B counts and CPU time of every exported run, timed line by line in turn."""
    from score_reader import Reader, load_items

    from htr_pipeline.reader.ctc import ctc_best_path

    items = load_items("iam_val_b")
    readers = {d.name: Reader(d) for d in finished(folder)}
    for reader in readers.values():  # the first calls allocate memory and are slower
        list(reader.probs(items[:5]))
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


def hard_ascii_cer(folder: Path, fonts_dir: Path) -> dict[str, float]:
    """Greedy CER on the Hard-ASCII validation set (dates, prices, codes). Reported next to Gate 3, not part of it."""
    from score_reader import Reader, load_items

    from htr_pipeline.reader.ctc import ctc_best_path

    items = load_items("hard_ascii_val", fonts_dir)
    out = {}
    for d in finished(folder):
        reader = Reader(d)
        texts = [ctc_best_path(p, reader.chars)[0].strip() for p in reader.probs(items)]
        out[d.name] = round(rates(edit_counts([it["raw"] for it in items], texts))[0], 5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("compare",))
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--fonts-dir", type=Path, help="also report CER on the Hard-ASCII validation set")
    args = ap.parse_args()
    runs = read_runs(args.runs)
    missing = {"A", "B"} - set(runs)
    if missing:
        raise SystemExit(f"no exported model for run {sorted(missing)} in {args.runs}")
    result = gate3(runs)
    table = {run: {"cer": round(rates(sum(r["counts"].values()))[0], 5), "wer": round(rates(sum(r["counts"].values()))[1], 5),
                   "cpu_ms_per_line": round(r["ms"], 1), "seeds": sorted(r["counts"])} for run, r in runs.items()}
    report = {"set": "iam_val_b", "view": "joined", "decoder": "greedy", "runs": table, "gate3": result}
    if args.fonts_dir:
        report["hard_ascii_val_cer"] = hard_ascii_cer(args.runs, args.fonts_dir)
    (args.runs / "gate3.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
