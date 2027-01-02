"""The next round of v4 experiments on a Colab GPU, inside a compute-unit cap (spec 031).

    uv --directory backend run python ../eval/next_run.py run --base <v4.1.pt> --bundles <dir> --fonts-dir <dir> \
        --out <drive dir> --cu-per-hour <rate> --max-cu <cap> [--arms 1,2,3] [--dry-run]
    uv --directory backend run python ../eval/next_run.py final-score --model-dir <dir> --fonts-dir <dir>

Arms: 1 score v4.1 again (normal and line-mode export), 2 fast student, 3 fast student with distillation, 4 best model
plus CTC-only steps, 5 best model plus MWER steps, 6 no bundle, font bundle and neural bundle. Give absolute paths.
`run` reads no test line's score; only `final-score` scores test sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline"), str(ROOT / "eval"), str(ROOT / "models")]

import ablate_v4  # noqa: E402
import main_v4  # noqa: E402
from splits import TUNING_SPLITS  # noqa: E402
from tune_lm import change_interval, edit_counts  # noqa: E402

from docdigitize.detok import detokenize  # noqa: E402

SEP = "\\" if sys.platform == "win32" else "/"
ARMS = {1: ("v41",), 2: ("student",), 3: ("student-kd",), 4: ("control",), 5: ("mwer",),
        6: ("control", "bundle-font", "bundle-neural")}  # the control is the "no bundle" run
STUDENTS = ("student", "student-kd")
STUDENT_FLAGS = ["--stem", "slim", "--mid-stride", "2"]
FINETUNE_LR = "1e-5"
BUNDLE_SHARES = "iam=0.25,bentham=0.20,rimes=0.10,synthetic=0.25,bundle=0.20"
SETS = ("iam_val_b", "hard_ascii_val")  # the only sets `run` scores
assert set(SETS) <= TUNING_SPLITS


class Refused(Exception):
    """The run cannot or may not start."""


class Stopped(Exception):
    """The budget released the GPU."""


class EarlyStop(Exception):
    """The runaway check ended a training; not a crash."""


@dataclass
class Step:
    name: str
    kind: str
    commands: list[list[str]] = field(default_factory=list)


def _arms(text: str) -> list[int]:
    try:
        numbers = sorted(ARMS if text == "all" else {int(part) for part in text.split(",")})
    except ValueError:
        numbers = []
    if not numbers or set(numbers) - set(ARMS):
        raise argparse.ArgumentTypeError("--arms is 'all' or a list of numbers from 1 to 6")
    return numbers


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="the arms, on a GPU")
    run.add_argument("--base", type=Path, required=True, help="v4.1 trainer checkpoint")
    run.add_argument("--bundles", type=Path, help="folder with font/ and neural/ synthetic bundles (arm 6)")
    run.add_argument("--fonts-dir", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True, help="results folder (on Drive, so a later session resumes)")
    run.add_argument("--cu-per-hour", type=float, required=True, help="as Colab shows it")
    run.add_argument("--max-cu", type=float, required=True, help="cap for all sessions of this --out")
    run.add_argument("--balance", type=float, help="units Colab shows now; also counts time spent before this command")
    run.add_argument("--arms", type=_arms, default=_arms("1,2,3"))
    run.add_argument("--student-epochs", type=int, default=20)
    run.add_argument("--student-steps", type=int, default=1000)
    run.add_argument("--finetune-epochs", type=int, default=4)
    run.add_argument("--finetune-steps", type=int, default=500)
    run.add_argument("--smoke-steps", type=int, default=100)
    run.add_argument("--min-free-gb", type=float, default=25.0)
    run.add_argument("--dry-run", action="store_true", help="print every command; run and write nothing")
    final = actions.add_parser("final-score", help="score one chosen model on the test sets")
    final.add_argument("--model-dir", type=Path, required=True)
    final.add_argument("--fonts-dir", type=Path, required=True)
    final.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for name in ("base", "bundles", "fonts_dir", "out", "model_dir"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if args.action == "run" and min(args.cu_per_hour, args.max_cu, args.student_epochs, args.student_steps,
                                    args.finetune_epochs, args.finetune_steps, args.smoke_steps) <= 0:
        parser.error("rates, caps, epochs and steps must be positive")
    return args


# --- commands ---------------------------------------------------------------------------------------------------------

def _set(cmd: list[str], options: dict[str, str]) -> list[str]:
    for option, value in options.items():
        if option in cmd:
            cmd[cmd.index(option) + 1] = value
        else:
            cmd += [option, value]
    return cmd


def self_conditioned(base: Path) -> bool:
    """Whether the base checkpoint was trained as ablation run C (true) or B. Without a readable file: C."""
    if not base.is_file():
        return True
    try:
        import train_htr

        ckpt = train_htr._torch_load_checkpoint(base, map_location="cpu")
        return "condition.weight" in ckpt.get("ema_state_dict", ckpt["model_state_dict"])
    except Exception:  # preflight refuses an unreadable checkpoint with its own message
        return True


def _script(name: str) -> str:
    return str(ROOT / name)


def _arch(options: argparse.Namespace, *, student: bool) -> list[str]:
    recipe = ablate_v4.RECIPE
    size = [x for flag in ("--d-model", "--nhead", "--num-layers", "--dim-feedforward")
            for x in (flag, recipe[recipe.index(flag) + 1])]
    run = "C" if self_conditioned(options.base) else "B"
    return [*ablate_v4.RUNS[run], *size, *(STUDENT_FLAGS if student else [])]


def _length(options: argparse.Namespace, name: str) -> tuple[int, int]:
    """(epochs, steps per epoch) of one training arm."""
    if name in STUDENTS:
        return options.student_epochs, options.student_steps
    return options.finetune_epochs, options.finetune_steps


def train_command(options: argparse.Namespace, name: str, folder: Path, *, start: Path | None = None,
                  start_is_student: bool = False, smoke_steps: int = 0) -> list[str]:
    epochs, steps = _length(options, name)
    run = "C" if self_conditioned(options.base) else "B"
    cmd = ablate_v4.command(run, folder, options.fonts_dir, steps_per_epoch=smoke_steps or steps,
                            epochs=1 if smoke_steps else epochs)
    cmd[1] = _script(cmd[1])
    _set(cmd, {"--run-name": f"next-{name}"})
    if name in STUDENTS:
        cmd += STUDENT_FLAGS
        if name == "student-kd":
            cmd += ["--teacher-checkpoint", str(options.base)]
    else:
        _set(cmd, {"--lr": FINETUNE_LR, "--dropout": "0", "--drop-path": "0"})
        if start_is_student:
            cmd += STUDENT_FLAGS
        if "--resume" not in cmd:  # a resumed run has its own weights
            cmd += ["--init-weights", str(start or options.base)]
        if name == "mwer":
            cmd += ["--post-train", "mwer"]
        if name.startswith("bundle-"):
            _set(cmd, {"--dataset-shares": BUNDLE_SHARES})
            cmd += ["--synth-bundle", str((options.bundles or Path("bundles")) / name.removeprefix("bundle-"))]
    return [*cmd, "--calibrate-temp", "--quantize"]


def export_command(options: argparse.Namespace, checkpoint: Path, folder: Path, *, line: bool, student: bool) -> list[str]:
    return ["python", _script("models/train_htr.py"), *_arch(options, student=student), "--export-only", "--resume",
            str(checkpoint), "--output-dir", str(folder), "--quantize", *(["--export-line-mode"] if line else [])]


def score_command(name: str, model_dir: Path, fonts_dir: Path) -> list[str]:
    cmd = ["python", _script("eval/score_reader.py"), "--set", name, "--model-dir", str(model_dir)]
    return cmd + (["--fonts-dir", str(fonts_dir)] if name.startswith("hard_ascii") else [])


def fetch_command(split: str) -> list[str]:
    return ["python", _script("eval/fetch_iam_lines.py"), "--split", split]


def profile_command(models: dict[str, Path], out: Path) -> list[str]:
    named = [x for name, path in models.items() for x in ("--model", f"{name}={path}")]
    return ["python", _script("eval/profile_reader.py"), *named, "--out", str(out / "profile.json")]


def pareto_command(out: Path, scores: Sequence[Path]) -> list[str]:
    return ["python", _script("eval/pareto_report.py"), str(out / "profile.json"), "--eval", *map(str, scores),
            "--set", "iam_val_b"]


def final_commands(options: argparse.Namespace) -> list[list[str]]:
    """The only commands that name a test set."""
    return [fetch_command("test"), *(score_command(s, options.model_dir, options.fonts_dir)
                                     for s in ("iam_test", "hard_ascii"))]


def arm_names(options: argparse.Namespace) -> list[str]:
    return list(dict.fromkeys(name for number in options.arms for name in ARMS[number]))


def plan_steps(options: argparse.Namespace) -> list[Step]:
    """Every command of a run from an empty --out. The fine-tuning start is shown as --base: the real run takes the
    best scored model of arms 1 to 3."""
    out, names = options.out, arm_names(options)
    steps = [Step("fetch-validation", "fetch", [fetch_command("validation")])]
    steps += [Step(n, "smoke", [train_command(options, n, out / "smoke" / n, smoke_steps=options.smoke_steps)])
              for n in names if n != "v41"]
    exports: list[Path] = []
    for name in names:
        student = name in STUDENTS
        if name == "v41":
            steps.append(Step(name, "export", [export_command(options, options.base, out / n, line=n != name, student=False)
                                               for n in (name, f"{name}-line")]))
        else:
            steps.append(Step(name, "train", [train_command(options, name, out / name)]))
            steps.append(Step(name, "export", [export_command(options, out / name / "best_htr_v4.pt", out / f"{name}-line",
                                                              line=True, student=student)]))
        pair = [out / name, out / f"{name}-line"]
        exports += pair
        steps.append(Step(name, "score", [score_command(s, d, options.fonts_dir) for d in pair for s in SETS]))
    models = {d.name: d / "reader_int8.onnx" for d in exports}
    scores = [out / "eval" / f"{d.name}-iam_val_b.json" for d in exports]
    steps.append(Step("profile", "profile", [profile_command(models, out)]))
    steps.append(Step("report", "report", [pareto_command(out, scores)]))
    return steps


def show(cmd: list[str]) -> str:
    """One command line, as typed in the repository root."""
    cmd = [cmd[0], Path(cmd[1]).relative_to(ROOT).as_posix(), *cmd[2:]]
    return "$ " + (subprocess.list2cmdline(cmd) if sys.platform == "win32" else shlex.join(cmd))


# --- preflight --------------------------------------------------------------------------------------------------------

def has_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def check_base(options: argparse.Namespace) -> None:
    """The checkpoint must load into the model the commands build."""
    import train_htr

    try:
        ckpt = train_htr._torch_load_checkpoint(options.base, map_location="cpu")
        if ckpt.get("arch") != train_htr.V4_MODEL_ARCHITECTURE:
            raise ValueError(f"not a v4 trainer checkpoint (arch={ckpt.get('arch')!r})")
        args = train_htr.parse_args([*_arch(options, student=False), "--export-only"])
        model, _, _ = train_htr._build_model_from_args(args, target_height=train_htr.V3_TARGET_HEIGHT)
        train_htr._check_variant(ckpt, model)
        model.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
    except Exception as exc:
        raise Refused(f"--base {options.base.name}: {str(exc)[:500]}") from exc


def bundle_hashes(folder: Path) -> set[str]:
    """Load one bundle, which verifies it against its manifest, and hash its images."""
    import htr_datasets

    try:
        records = htr_datasets.load_synth_bundle(folder)
    except ValueError as exc:
        raise Refused(f"bundle {folder.name}: {exc}") from exc
    return {htr_datasets._record_image_sha256(r) for r in records}


def held_hashes(fonts_dir: Path) -> set[str]:
    """Pixel hashes of the validation lines and of the frozen real sets."""
    import cv2
    from freeze_real_set import exact_hash, read_image
    from score_reader import load_items

    found: set[str] = set()
    for name in ("iam_val_a", *SETS):
        for item in load_items(name, fonts_dir):
            image = item["image"]
            if isinstance(image, Path):
                image = read_image(image)
            elif image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            found.add(exact_hash(image))
    for manifest in sorted((ROOT / "eval" / "data" / "real").glob("*.json")):
        found.update(re.findall(r"\b[0-9a-f]{64}\b", manifest.read_text(encoding="utf-8")))
    return found


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the run ----------------------------------------------------------------------------------------------------------

class Run:
    def __init__(self, options, *, budget, runner, clock, cache, checks):
        self.o, self.budget, self.runner, self.clock, self.cache, self.checks = options, budget, runner, clock, cache, checks
        self.out = options.out
        self.used_at_start = budget.used
        saved = self.out / "report.json"
        self.report = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {"arms": {}}

    def save(self) -> None:
        ablate_v4.write_json(self.out / "report.json", self.report)

    def call(self, cmd: list[str], log: str, check: Callable[[], str] | None = None) -> None:
        if self.budget.stopped:
            raise Stopped(self.budget.stopped)
        full = [sys.executable, *cmd[1:]]
        print(show(cmd), flush=True)
        try:
            if self.runner is None:
                self.budget.run(full, self.out / "logs" / f"{log}.log", check=check)
            else:
                self.runner(full, self.out / "logs" / f"{log}.log", check)
        finally:
            self.budget.touch()
            if self.budget.stopped:
                raise Stopped(self.budget.stopped)

    def preflight(self) -> None:
        o = self.o
        if not self.checks["gpu"]():
            raise Refused("no GPU: choose a GPU runtime")
        if (free := self.checks["free_gb"](self.out)) < o.min_free_gb:
            raise Refused(f"only {free:.1f} GB free for --out, --min-free-gb is {o.min_free_gb:g}: free some space. On Drive, "
                          "empty the bin: replaced checkpoints can count until it is emptied")
        if not o.base.is_file():
            raise Refused(f"--base {o.base.name} does not exist")
        plan = {"base_sha256": _sha(o.base), "student_epochs": o.student_epochs, "student_steps": o.student_steps,
                "finetune_epochs": o.finetune_epochs, "finetune_steps": o.finetune_steps, "finetune_lr": FINETUNE_LR}
        saved = self.out / "plan.json"
        if saved.is_file():
            before = json.loads(saved.read_text(encoding="utf-8"))
            if changed := [k for k in plan if before.get(k) != plan[k]]:
                raise Refused(f"--out holds a run with another {', '.join(changed)}; give the same settings or a new --out")
        self.checks["check_base"](o)
        if not any(o.fonts_dir.glob("*.[to]tf")):
            raise Refused("--fonts-dir has no .ttf or .otf fonts")
        bundles: set[str] = set()
        if 6 in o.arms:
            for kind in ("font", "neural"):
                if o.bundles is None or not (o.bundles / kind).is_dir():
                    raise Refused(f"arm 6 needs --bundles with a {kind}/ bundle")
                bundles |= self.checks["bundle_hashes"](o.bundles / kind)
        ablate_v4.write_json(saved, plan)
        self.call(fetch_command("validation"), "fetch")
        if bundles and (leaked := bundles & self.checks["held_hashes"](o.fonts_dir)):
            raise Refused(f"{len(leaked)} bundle images are validation or frozen-set images")

    def available(self) -> float:
        """Units that may still be spent: under the cap and, if --balance was given, in the account."""
        if self.o.balance is None:
            return self.budget.left
        account = self.o.balance - ablate_v4.RESERVE - (self.budget.used - self.used_at_start)
        return min(self.budget.left, account)

    def runaway(self, name: str) -> str:
        """Why the runaway check ends this student's training, or an empty string."""
        if name not in STUDENTS or not ablate_v4.failing_run(self.out / name):
            return ""
        rows = json.loads((self.out / name / "history.json").read_text(encoding="utf-8"))
        cer = next(r["val_cer"] for r in rows if r["epoch"] == ablate_v4.STOP_EPOCH)
        return (f"validation CER is {cer:.1%} after epoch {ablate_v4.STOP_EPOCH}, above the limit of {ablate_v4.STOP_CER:.0%}. "
                "This is not a crash. The limit was set for the full-size reader, and this small student may only be slow "
                f"to start: look at history.json and logs/{name}.log before judging it")

    def finished(self, name: str) -> bool:
        return (self.out / name / "reader.json").is_file()

    def fail(self, name: str, exc: Exception) -> None:
        print(f"Arm {name} failed: {exc}", flush=True)
        self.report["arms"][name] = {"status": "failed", "error": str(exc)[-3000:]}
        self.save()

    def smoke(self, names: list[str]) -> dict[str, dict]:
        saved = self.out / "smoke.json"
        timing = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
        for name in names:
            if name == "v41" or self.finished(name) or name in timing:
                continue
            folder = self.out / "smoke" / name
            if folder.is_dir():
                shutil.rmtree(folder)  # half of an earlier smoke test
            try:
                start = self.clock()
                self.call(train_command(self.o, name, folder, smoke_steps=self.o.smoke_steps), f"smoke-{name}")
                wall = self.clock() - start
                row = json.loads((folder / "history.json").read_text(encoding="utf-8"))[-1]
                timing[name] = {"step_seconds": row["train_seconds"] / self.o.smoke_steps, "val_seconds": row["val_seconds"],
                                "overhead_seconds": max(0.0, wall - row["train_seconds"] - row["val_seconds"])}
                ablate_v4.write_json(saved, timing)
            except (RuntimeError, OSError, ValueError, KeyError, IndexError) as exc:
                self.fail(name, exc)
            finally:
                for weights in folder.glob("*.pt"):
                    weights.unlink()
        return timing

    def cost(self, name: str, timing: dict[str, dict]) -> float:
        if name == "v41" or self.finished(name) or name not in timing or self.runaway(name):
            return 0.0
        epochs, steps = _length(self.o, name)
        left = max(0, epochs - main_v4.epochs_done(self.out / name))
        return ablate_v4.forecast(timing[name], {"epochs": left, "steps_per_epoch": steps}, cu_per_hour=self.o.cu_per_hour)

    def score(self, model_dir: Path, name: str) -> None:
        target = self.out / "eval" / f"{model_dir.name}-{name}.json"
        shas = [_sha(p) for p in (model_dir / "reader_int8.onnx", model_dir / "reader.onnx") if p.is_file()]
        if target.is_file() and json.loads(target.read_text(encoding="utf-8")).get("model_sha256") in shas:
            return
        self.call(score_command(name, model_dir, self.o.fonts_dir), f"score-{model_dir.name}")
        for sha in shas:
            cached = self.cache / f"{sha[:8]}-{name}.json"
            if cached.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, target)
                return
        raise RuntimeError(f"score_reader left no result for {model_dir.name} on {name}")

    def best(self) -> str:
        """The scored model of arms 1 to 3 with the lowest CER on validation B; chosen once."""
        if "best" not in self.report:
            cers = {}
            for name in ("v41", *STUDENTS):
                path = self.out / "eval" / f"{name}-iam_val_b.json"
                if path.is_file():
                    cers[name] = json.loads(path.read_text(encoding="utf-8"))["greedy"]["joined"]["cer"]
            self.report["best"] = min(cers, key=cers.get) if cers else "v41"
            self.save()
        return self.report["best"]

    def arm(self, name: str) -> None:
        o, folder = self.o, self.out / name
        student = name in STUDENTS
        if name == "v41":
            for target, line in ((folder, False), (self.out / f"{name}-line", True)):
                if not (target / "reader.json").is_file():
                    self.call(export_command(o, o.base, target, line=line, student=False), name)
        else:
            start, best = None, None
            if not student:
                best = self.best()
                start = o.base if best == "v41" else self.out / best / "best_htr_v4.pt"
                student = best in STUDENTS
            if not self.finished(name):
                cmd = train_command(o, name, folder, start=start, start_is_student=student and start is not None)
                if why := self.runaway(name):  # an earlier session's training
                    raise EarlyStop(why)
                try:
                    self.call(cmd, name, (lambda: self.runaway(name)) if name in STUDENTS else None)
                except RuntimeError as exc:
                    if why := self.runaway(name):
                        raise EarlyStop(why) from exc
                    raise
            line = self.out / f"{name}-line"
            if not (line / "reader.json").is_file():
                self.call(export_command(o, folder / "best_htr_v4.pt", line, line=True, student=student), name)
        for model_dir in (folder, self.out / f"{name}-line"):
            for split in SETS:
                self.score(model_dir, split)

    def arms(self) -> None:
        names = arm_names(self.o)
        timing = self.smoke(names)
        names = [n for n in names if self.report["arms"].get(n, {}).get("status") != "failed" or n in timing
                 or n == "v41" or self.finished(n)]
        total = sum(self.cost(n, timing) for n in names)
        limit = f"--max-cu {self.o.max_cu:g}" + ("" if self.o.balance is None else f" and the balance {self.o.balance:g}")
        print(f"Forecast: {total:.2f} CU to train {', '.join(names)}; {self.available():.2f} CU may be spent under {limit}",
              flush=True)
        if not ablate_v4.fits(total, left=self.available()):
            raise Refused(f"the forecast of {total:.2f} CU does not fit in the {self.available():.2f} CU that may be spent "
                          f"under {limit}: choose fewer --arms or raise the limit")
        for name in names:
            if not ablate_v4.fits(self.cost(name, timing), left=self.available()):
                self.report["arms"][name] = {"status": "not run", "error": "no longer fits in the units left"}
                self.save()
                continue
            try:
                self.arm(name)
                self.report["arms"][name] = {"status": "done"}
                self.save()
            except EarlyStop as exc:
                print(f"Arm {name} stopped early: {exc}", flush=True)
                self.report["arms"][name] = {"status": "stopped early", "error": str(exc)}
                self.save()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                self.fail(name, exc)

    def compare(self) -> None:
        """comparison.json, the profile and the Pareto table of every exported and scored model."""
        exports = [self.out / f"{n}{suffix}" for n in ("v41", "student", "student-kd", "control", "mwer", "bundle-font",
                                                        "bundle-neural") for suffix in ("", "-line")]
        exports = [d for d in exports if (d / "reader.json").is_file()
                   and (self.out / "eval" / f"{d.name}-iam_val_b.json").is_file()]
        if not exports:
            return
        table: dict[str, dict] = {}
        counts: dict[str, object] = {}
        for d in exports:
            table[d.name] = {}
            for split in SETS:
                path = self.out / "eval" / f"{d.name}-{split}.json"
                if not path.is_file():
                    continue
                result = json.loads(path.read_text(encoding="utf-8"))
                table[d.name][split] = result["greedy"]["joined"]
                if split == "iam_val_b":
                    rows = result["predictions"]
                    counts[d.name] = main_v4.by_block(
                        [r["id"] for r in rows],
                        edit_counts([r["ref"] for r in rows], [detokenize(r["greedy"]) for r in rows]))
        for name, row in table.items():
            if "v41" in counts and name in counts:
                row["cer_change_95_against_v41"] = [
                    round(float(v), 5) for v in change_interval(counts["v41"], counts[name], column=0)]
        ablate_v4.write_json(self.out / "comparison.json", table)
        models = {d.name: next(p for p in (d / "reader_int8.onnx", d / "reader.onnx") if p.is_file()) for d in exports}
        try:
            self.call(profile_command(models, self.out), "profile")
            report = self.out / "pareto.md"
            report.unlink(missing_ok=True)
            scores = [self.out / "eval" / f"{d.name}-iam_val_b.json" for d in exports]
            cmd = pareto_command(self.out, scores)
            if self.runner is None:  # its printed table is the report
                self.budget.run([sys.executable, *cmd[1:]], report)
            else:
                self.call(cmd, "pareto")
        except (RuntimeError, OSError) as exc:
            self.fail("profile", exc)


class _Budget(ablate_v4.Budget):
    def touch(self) -> None:
        """A command has just ended: count its time."""
        with self._lock:
            self._active = self._clock()
        self.tick()


def run(options: argparse.Namespace, *, release: Callable[[], None], runner=None, clock=time.monotonic, cache=None,
        on_budget=None, **checks) -> int:
    import score_reader

    checks = {"gpu": has_gpu, "free_gb": free_gb, "check_base": check_base, "bundle_hashes": bundle_hashes,
              "held_hashes": held_hashes, **checks}
    options.out.mkdir(parents=True, exist_ok=True)
    saved = options.out / "budget.json"
    balance = options.balance
    if balance is None:  # no reading of Colab's counter: only the time counted by earlier sessions
        balance = (lambda s: s["first_balance"] - s["used"])(json.loads(saved.read_text(encoding="utf-8"))) \
            if saved.is_file() else options.max_cu
    budget = _Budget(saved, balance=max(0.0, balance), cu_per_hour=options.cu_per_hour, cap=options.max_cu,
                     release=release, clock=clock)
    try:
        if budget.stopped:
            print(f"Refused: {budget.used:.2f} CU are used, the cap --max-cu is {options.max_cu:g}")
            return 2
        if runner is None:
            budget.watch()
        job = Run(options, budget=budget, runner=runner, clock=clock, cache=cache or score_reader.CACHE, checks=checks)
        if on_budget:  # the budget now guards the GPU, so a caller's own timer can go
            on_budget(budget)
        try:
            job.preflight()
            job.arms()
            job.compare()
        except Refused as exc:
            print(f"Refused: {exc}")
            return 2
        except Stopped as exc:
            print(f"Stopped: {exc}. Run the same command again to continue.")
            return 3
        bad = {n: a for n, a in job.report["arms"].items() if a["status"] != "done"}
        print(f"Results in {options.out}: " + "; ".join(f"{a['status']}: {n}" for n, a in job.report["arms"].items()))
        return 1 if bad else 0
    finally:
        budget.stop("the run has ended")


def _remind() -> None:
    print("Release the GPU now: Runtime, then Disconnect and delete runtime.")


def main(argv: Sequence[str] | None = None, *, release: Callable[[], None] = _remind, **hooks) -> int:
    options = parse_args(argv)
    if options.action == "final-score":
        for cmd in final_commands(options):
            print(show(cmd), flush=True)
            if not options.dry_run:
                subprocess.run([sys.executable, *cmd[1:]], check=True)
        return 0
    if options.dry_run:
        print(f"Dry run, from the repository root: nothing is run or written. Arms {','.join(map(str, options.arms))} of 1-6 (--arms all for all).")
        for step in plan_steps(options):
            print(f"# {step.kind}: {step.name}")
            for cmd in step.commands:
                print(show(cmd))
        return 0
    return run(options, release=release, **hooks)


if __name__ == "__main__":
    raise SystemExit(main())
