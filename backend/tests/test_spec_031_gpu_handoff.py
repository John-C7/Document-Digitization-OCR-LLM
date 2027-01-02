"""Spec 031: the GPU handoff. Fake commands and tiny random models only; nothing here uses a GPU or the network."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "eval"), str(REPO / "HTRPipeline")]

import next_run  # noqa: E402

TEST_SETS = {"iam_test", "iam_subset", "hard_ascii"}


def _argv(tmp_path, *extra, arms="all", out=None):
    return ["run", "--base", str(tmp_path / "base.pt"), "--bundles", str(tmp_path / "bundles"),
            "--fonts-dir", str(tmp_path / "fonts"), "--out", str(out or tmp_path / "out"),
            "--cu-per-hour", "2", "--max-cu", "30", "--arms", arms, *extra]


class Fake:
    """Stands in for the scripts: writes the files a finished command would write."""

    def __init__(self, cache: Path, *, fail=(), step_seconds=0.01, cer=None, die_after=None):
        self.cache, self.fail, self.step_seconds, self.cer = cache, fail, step_seconds, cer or {}
        self.die_after, self.commands, self.seconds, self.released = die_after, [], 0.0, 0

    def clock(self) -> float:
        return self.seconds

    def release(self) -> None:
        self.released += 1

    def __call__(self, cmd, log, check=None):
        self.commands.append(cmd)
        script = Path(cmd[1]).name
        if any(text in " ".join(cmd) for text in self.fail):
            raise RuntimeError("exit code 1; boom")
        if script == "train_htr.py":
            self._train(cmd)
        elif script == "score_reader.py":
            self._score(cmd)
        elif script == "profile_reader.py":
            Path(cmd[cmd.index("--out") + 1]).write_text("[]", encoding="utf-8")

    def _value(self, cmd, flag, default=None):
        return cmd[cmd.index(flag) + 1] if flag in cmd else default

    def _train(self, cmd):
        out = Path(self._value(cmd, "--output-dir"))
        out.mkdir(parents=True, exist_ok=True)
        if "--export-only" not in cmd:
            steps, epochs = int(self._value(cmd, "--steps-per-epoch")), int(self._value(cmd, "--epochs"))
            train = steps * self.step_seconds
            self.seconds += epochs * (train + 1.0) + 5.0
            history = [{"epoch": e + 1, "val_cer": 0.2, "train_seconds": train, "val_seconds": 1.0}
                       for e in range(epochs)]
            (out / "history.json").write_text(json.dumps(history), encoding="utf-8")
            for name in ("best_htr_v4.pt", "last_htr_v4.pt"):
                (out / name).write_bytes(b"weights")
            if self.die_after and self.die_after in str(out) and "smoke" not in str(out):
                self.die_after = None
                raise KeyboardInterrupt
        (out / "reader.onnx").write_bytes(str(out).encode())
        (out / "reader.json").write_text("{}", encoding="utf-8")

    def _score(self, cmd):
        folder, name = Path(self._value(cmd, "--model-dir")), self._value(cmd, "--set")
        sha = hashlib.sha256((folder / "reader.onnx").read_bytes()).hexdigest()
        cer = next((v for k, v in self.cer.items() if folder.name == k), 0.1)
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache / f"{sha[:8]}-{name}.json").write_text(json.dumps({
            "set": name, "model_sha256": sha, "greedy": {"joined": {"cer": cer, "wer": 2 * cer}},
            "predictions": [{"id": f"iam_validation_{i:04d}", "ref": "abc", "greedy": "abd", "beam": "abd"}
                            for i in range(0, 64, 4)]}), encoding="utf-8")


def _setup(tmp_path):
    (tmp_path / "base.pt").write_bytes(b"base")
    (tmp_path / "fonts").mkdir(exist_ok=True)
    (tmp_path / "fonts" / "a.ttf").write_bytes(b"")
    for name in ("font", "neural"):
        (tmp_path / "bundles" / name).mkdir(parents=True, exist_ok=True)


def _run(tmp_path, fake, *extra, arms="1,2,3", **overrides):
    checks = {"gpu": lambda: True, "check_base": lambda *a: None, "bundle_hashes": lambda folder: {folder.name},
              "held_hashes": lambda fonts: set(), "free_gb": lambda path: 100.0, **overrides}
    return next_run.main(_argv(tmp_path, *extra, arms=arms), release=fake.release, runner=fake, clock=fake.clock,
                         cache=fake.cache, **checks)


def _report(tmp_path):
    return json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))


def _trainings(fake, folder):
    return [c for c in fake.commands if "--export-only" not in c and "--output-dir" in c
            and Path(c[c.index("--output-dir") + 1]) == folder]


def _planned(tmp_path, capsys, arms="all"):
    assert next_run.main(_argv(tmp_path, "--dry-run", arms=arms)) == 0
    return [line[2:] for line in capsys.readouterr().out.splitlines() if line.startswith("$ ")]


def test_SC_031_01_a_dry_run_prints_every_command_and_does_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a dry run ran something"))
    lines = _planned(tmp_path, capsys)
    assert list(tmp_path.iterdir()) == []
    text = "\n".join(lines)
    for part in ("fetch_iam_lines.py --split validation", "--teacher-checkpoint", "--post-train mwer",
                 "--export-line-mode", "--synth-bundle", "score_reader.py --set iam_val_b",
                 "score_reader.py --set hard_ascii_val", "profile_reader.py", "pareto_report.py"):
        assert part in text
    for name in ("student", "student-kd", "control", "mwer", "bundle-font", "bundle-neural"):
        assert any(f"smoke{next_run.SEP}{name}" in line for line in lines), name


def test_SC_031_02_every_command_is_accepted_by_its_script(tmp_path, monkeypatch):
    import fetch_iam_lines
    import pareto_report
    import profile_reader
    import score_reader
    import train_htr

    class Parsed(Exception):
        pass

    original = argparse.ArgumentParser.parse_args

    def parse_and_stop(self, args=None, namespace=None):
        original(self, args, namespace)
        raise Parsed

    options = next_run.parse_args(_argv(tmp_path, arms="all"))
    final = next_run.parse_args(["final-score", "--model-dir", str(tmp_path), "--fonts-dir", str(tmp_path)])
    commands = [c for step in next_run.plan_steps(options) for c in step.commands] + next_run.final_commands(final)
    modules = {"fetch_iam_lines.py": fetch_iam_lines, "score_reader.py": score_reader,
               "profile_reader.py": profile_reader, "pareto_report.py": pareto_report}
    seen = set()
    for cmd in commands:
        script = Path(cmd[1]).name
        assert Path(cmd[1]).is_file()
        seen.add(script)
        if script == "train_htr.py":
            train_htr.parse_args(cmd[2:])
            continue
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", cmd[1:])
            m.setattr(argparse.ArgumentParser, "parse_args", parse_and_stop)
            with pytest.raises(Parsed):
                modules[script].main()
    assert seen == {"train_htr.py", *modules}


def test_SC_031_03_run_never_names_a_test_set(tmp_path, capsys):
    lines = _planned(tmp_path, capsys)
    words = {w for line in lines for w in line.split()}
    assert not words & TEST_SETS and "test" not in words and "final-score" not in words
    assert {line.split("--set ")[1].split()[0] for line in lines if "score_reader" in line} == \
        {"iam_val_b", "hard_ascii_val"}
    assert next_run.main(["final-score", "--model-dir", str(tmp_path), "--fonts-dir", str(tmp_path),
                          "--dry-run"]) == 0
    final = capsys.readouterr().out
    assert "--set iam_test" in final and "--set hard_ascii " in final


def test_SC_031_04_a_forecast_above_the_cap_trains_no_arm(tmp_path, capsys):
    _setup(tmp_path)
    fake = Fake(tmp_path / "cache", step_seconds=100.0)
    assert _run(tmp_path, fake) != 0
    trained = [c for c in fake.commands if "train_htr" in c[1] and "--export-only" not in c]
    assert trained and all("smoke" in c[c.index("--output-dir") + 1] for c in trained)
    out = capsys.readouterr().out
    assert "30" in out and "forecast" in out.lower()
    assert fake.released == 1


def test_SC_031_04_a_used_up_cap_runs_nothing(tmp_path):
    _setup(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "budget.json").write_text(json.dumps({"first_balance": 100, "used": 30}), encoding="utf-8")
    fake = Fake(tmp_path / "cache")
    assert _run(tmp_path, fake) != 0
    assert fake.commands == [] and fake.released == 1


def test_SC_031_04_the_forecast_must_also_fit_the_balance(tmp_path, capsys):
    _setup(tmp_path)
    fake = Fake(tmp_path / "cache", step_seconds=1.0)  # about 23 units: inside the cap of 30, not in 10
    assert _run(tmp_path, fake, "--balance", "10") != 0
    assert not [c for c in fake.commands if "--output-dir" in c and "--export-only" not in c
                and "smoke" not in c[c.index("--output-dir") + 1]]
    assert "balance" in capsys.readouterr().out
    (tmp_path / "out" / "budget.json").unlink()
    assert _run(tmp_path, Fake(tmp_path / "cache", step_seconds=1.0), "--balance", "100") == 0


def test_SC_031_05_a_half_finished_arm_is_resumed(tmp_path):
    _setup(tmp_path)
    first = Fake(tmp_path / "cache", die_after="student")
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, first)
    assert first.released == 1
    second = Fake(tmp_path / "cache")
    assert _run(tmp_path, second) == 0
    folder = tmp_path / "out" / "student"
    # the interrupted export left no reader.json, so the trainer is called again, from the last checkpoint
    [again] = _trainings(second, folder)
    assert again[again.index("--resume") + 1] == str(folder / "last_htr_v4.pt")
    assert not [c for c in second.commands if "smoke" in " ".join(c)]
    third = Fake(tmp_path / "cache")
    assert _run(tmp_path, third) == 0
    assert not [c for c in third.commands if "train_htr" in c[1] or "score_reader" in c[1]]
    assert _run(tmp_path, Fake(tmp_path / "cache"), "--student-epochs", "3") != 0
    (tmp_path / "base.pt").write_bytes(b"another")
    assert _run(tmp_path, Fake(tmp_path / "cache")) != 0


def test_SC_031_06_a_failed_arm_is_reported(tmp_path, capsys):
    _setup(tmp_path)
    fake = Fake(tmp_path / "cache", fail=("--run-name next-student ",))
    assert _run(tmp_path, fake) == 1
    arms = _report(tmp_path)["arms"]
    assert arms["student"]["status"] == "failed" and "boom" in arms["student"]["error"]
    assert arms["student-kd"]["status"] == "done" and arms["v41"]["status"] == "done"
    assert "failed: student" in capsys.readouterr().out


def test_SC_031_06_a_student_stopped_early_says_why(tmp_path, capsys):
    class SlowStart(Fake):
        def __call__(self, cmd, log, check=None):
            super().__call__(cmd, log, check)
            if "--run-name next-student " in " ".join(cmd) + " " and "smoke" not in str(log):
                folder = Path(self._value(cmd, "--output-dir"))
                (folder / "reader.json").unlink()
                rows = [{"epoch": e, "val_cer": 0.9, "train_seconds": 1.0, "val_seconds": 1.0} for e in (1, 2, 3)]
                (folder / "history.json").write_text(json.dumps(rows), encoding="utf-8")
                if check and (reason := check()):
                    raise RuntimeError(reason)

    _setup(tmp_path)
    assert _run(tmp_path, SlowStart(tmp_path / "cache")) == 1
    arms = _report(tmp_path)["arms"]
    assert arms["student"]["status"] == "stopped early" and arms["student-kd"]["status"] == "done"
    out = capsys.readouterr().out
    assert "stopped early: student" in out and "90.0%" in out and "slow" in out
    again = Fake(tmp_path / "cache")
    assert _run(tmp_path, again) == 1
    assert not _trainings(again, tmp_path / "out" / "student")
    assert _report(tmp_path)["arms"]["student"]["status"] == "stopped early"


def test_SC_031_07_the_gpu_is_released_once(tmp_path):
    _setup(tmp_path)
    done = Fake(tmp_path / "cache")
    assert _run(tmp_path, done) == 0 and done.released == 1
    broken = Fake(tmp_path / "cache2")

    def boom(*args):
        raise OSError("disk")

    (tmp_path / "out" / "plan.json").unlink()
    with pytest.raises(OSError):
        _run(tmp_path, broken, free_gb=boom)
    assert broken.released == 1 and broken.commands == []


def test_SC_031_07_nothing_starts_after_the_units_are_used_up(tmp_path):
    _setup(tmp_path)

    class Spending(Fake):
        def __call__(self, cmd, log, check=None):
            super().__call__(cmd, log, check)
            if "v41" in " ".join(cmd):
                self.budget.stop("the budget is used up")

    fake = Spending(tmp_path / "cache")
    assert _run(tmp_path, fake, on_budget=lambda b: setattr(fake, "budget", b)) != 0
    assert fake.released == 1
    assert sum("v41" in " ".join(c) for c in fake.commands) == 1


@pytest.mark.parametrize("problem", ["gpu", "disk", "base", "fonts", "bundle", "leak"])
def test_SC_031_08_preflight_refuses(tmp_path, capsys, problem):
    _setup(tmp_path)
    overrides = {}
    if problem == "gpu":
        overrides["gpu"] = lambda: False
    elif problem == "disk":
        overrides["free_gb"] = lambda path: 0.1
    elif problem == "base":
        (tmp_path / "base.pt").unlink()
    elif problem == "fonts":
        (tmp_path / "fonts" / "a.ttf").unlink()
    elif problem == "bundle":
        (tmp_path / "bundles" / "neural").rmdir()
    else:
        overrides["held_hashes"] = lambda fonts: {"font"}
    fake = Fake(tmp_path / "cache")
    assert _run(tmp_path, fake, arms="all", **overrides) != 0
    assert not [c for c in fake.commands if "train_htr" in c[1]] and fake.released == 1
    assert "refused" in capsys.readouterr().out.lower()


def test_SC_031_08_the_real_checks_read_files(tmp_path):
    torch = pytest.importorskip("torch")
    options = next_run.parse_args(_argv(tmp_path))
    torch.save({"model_state_dict": {"head.weight": torch.zeros(2, 2)}}, tmp_path / "base.pt")
    with pytest.raises(next_run.Refused):
        next_run.check_base(options)
    with pytest.raises(next_run.Refused):
        next_run.bundle_hashes(tmp_path)


def test_SC_031_08_the_disk_must_hold_the_checkpoints(tmp_path, capsys):
    _setup(tmp_path)
    fake = Fake(tmp_path / "cache")
    assert _run(tmp_path, fake, free_gb=lambda path: 20.0) != 0
    assert fake.commands == [] and fake.released == 1
    assert "bin" in capsys.readouterr().out


def test_SC_031_09_the_arms_compare_like_with_like(tmp_path):
    options = next_run.parse_args(_argv(tmp_path, arms="all"))
    train = {s.name: s.commands[0][2:] for s in next_run.plan_steps(options) if s.kind == "train"}

    def without(name, *flags):
        cmd = list(train[name])
        for flag in ("--output-dir", "--run-name", *flags):
            if flag in cmd:
                i = cmd.index(flag)
                del cmd[i:i + (1 if flag in ("--calibrate-temp",) else 2)]
        return cmd

    assert without("student") == without("student-kd", "--teacher-checkpoint")
    assert without("control") == without("mwer", "--post-train")
    for name in ("bundle-font", "bundle-neural"):
        assert without(name, "--synth-bundle", "--dataset-shares") == without("control", "--dataset-shares")
        assert "bundle=" in train[name][train[name].index("--dataset-shares") + 1]
    assert ["--stem", "slim", "--mid-stride", "2"] == train["student"][train["student"].index("--stem"):][:4]


def test_SC_031_09_the_best_scored_model_is_the_start_of_fine_tuning(tmp_path):
    _setup(tmp_path)
    fake = Fake(tmp_path / "cache", cer={"student-kd": 0.01})
    assert _run(tmp_path, fake, arms="1,2,3,5") == 0
    [mwer] = _trainings(fake, tmp_path / "out" / "mwer")
    assert mwer[mwer.index("--init-weights") + 1] == str(tmp_path / "out" / "student-kd" / "best_htr_v4.pt")
    assert "--stem" in mwer and _report(tmp_path)["best"] == "student-kd"


def test_SC_031_10_the_results_are_written_down(tmp_path):
    _setup(tmp_path)
    assert _run(tmp_path, Fake(tmp_path / "cache", cer={"student": 0.3})) == 0
    out = tmp_path / "out"
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    for name in ("v41", "v41-line", "student", "student-line", "student-kd", "student-kd-line"):
        assert set(comparison[name]) >= {"iam_val_b", "hard_ascii_val"}, name
        assert (out / "eval" / f"{name}-iam_val_b.json").is_file()
    assert comparison["student"]["iam_val_b"]["cer"] == 0.3
    assert len(comparison["student"]["cer_change_95_against_v41"]) == 2
    assert (out / "profile.json").is_file() and (out / "pareto.md").parent == out


def test_SC_031_11_the_notebook_starts_this_command():
    cells = json.loads((REPO / "notebooks" / "train_htr_next_l4_colab.ipynb").read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in code:
        compile("\n".join(x for x in source.splitlines() if not x.lstrip().startswith(("!", "%"))), "cell", "exec")
    text = "\n".join(code)
    assert "next_run.main(" in text and "release=release" in text
    assert not any(f"'{name}'" in text or f'"{name}"' in text for name in (*TEST_SETS, "final-score"))


def test_SC_031_11_the_budget_takes_over_from_the_fallback_timer(tmp_path, monkeypatch):
    cells = json.loads((REPO / "notebooks" / "train_htr_next_l4_colab.ipynb").read_text(encoding="utf-8"))["cells"]
    setup, call = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert "threading.Timer(30 * 60, runtime.unassign)" in setup and "SESSION_START = time.monotonic()" in setup
    events = []
    budget = SimpleNamespace(used=0.0, tick=lambda: events.append("saved"))

    def main(argv, *, release, on_budget):
        assert "cancelled" not in events  # the timer covers everything up to the budget
        on_budget(budget)
        assert "cancelled" in events  # and not the run itself
        on_budget(budget)
        return 0

    monkeypatch.setitem(sys.modules, "next_run", SimpleNamespace(main=main))
    monkeypatch.setattr(sys, "path", list(sys.path))
    names = {"sys": sys, "time": SimpleNamespace(monotonic=lambda: 1800.0, sleep=lambda s: None), "REPO_DIR": REPO,
             "SESSION_START": 0.0, "CU_NOW": 10, "CU_PER_HOUR": 5.0, "MAX_CU": 35, "ARMS": "1",
             "BASE": "base", "BUNDLES": "bundles", "FONTS_DIR": tmp_path, "OUT_DIR": tmp_path,
             "fallback": SimpleNamespace(cancel=lambda: events.append("cancelled")),
             "drive": SimpleNamespace(flush_and_unmount=lambda **k: None),
             "runtime": SimpleNamespace(unassign=lambda: events.append("released"))}
    exec(compile(call, "cell", "exec"), names)
    assert budget.used == pytest.approx(2.5)  # half an hour at 5 units, counted once
    assert events[-1] == "released"


def test_SC_031_11_the_hook_runs_once_the_budget_is_watching(tmp_path, monkeypatch):
    _setup(tmp_path)
    events = []
    monkeypatch.setattr(next_run._Budget, "watch", lambda self, every=20.0: events.append("watch"))
    assert next_run.main(_argv(tmp_path), release=lambda: events.append("release"), gpu=lambda: False,
                         free_gb=lambda path: 100.0, on_budget=lambda budget: events.append("hook")) == 2
    assert events == ["watch", "hook", "release"]


def test_SC_031_12_a_tiny_model_goes_through_the_whole_chain(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import htr_datasets
    import lora
    import onnxruntime as ort
    import train_htr

    def records(split, count):
        return [{"id": f"iam_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}",
                 "dataset": "iam", "is_word_crop": False,
                 "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)}
                for i in range(count)]

    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (records("train", 4), records("validation", 12), []))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)
    size = ["--d-model", "32", "--nhead", "4", "--num-layers", "3", "--dim-feedforward", "64"]
    base = ["--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1",
            "--steps-per-epoch", "2", "--batch-size", "2", *size, "--num-workers", "0", "--epochs", "1",
            "--scheduler", "cosine", "--seed", "7"]

    def train(name, *extra):
        assert train_htr.main([*base, "--output-dir", str(tmp_path / name), *map(str, extra)]) == 0
        return tmp_path / name / "best_htr_v4.pt"

    ctc = train("ctc")
    distilled = train("kd", "--teacher-checkpoint", ctc, "--teacher-nhead", "4")
    assert torch.load(distilled, weights_only=False)["distill"]["kd_coef"] == 1.0
    post = train("mwer", "--post-train", "mwer", "--init-weights", distilled, "--nbest", "4")
    state = torch.load(post, weights_only=False)

    cls, _ = train_htr._get_v4_model_classes()
    model = cls(num_classes=train_htr.NUM_CLASSES, d_model=32, nhead=4, num_layers=3, dim_feedforward=64)
    model.load_state_dict(state["ema_state_dict"])
    assert lora.add_lora(model, 2, 4.0)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 160) - 0.5
    mask = torch.zeros((1, 40), dtype=torch.bool)
    model.train()
    for _ in range(2):
        optimizer.zero_grad()
        model(x, mask).log_softmax(-1)[..., 1].mean().neg().backward()
        optimizer.step()
    merged = lora.merge_lora(model).eval()
    torch.save({**state, "model_state_dict": merged.state_dict(), "ema_state_dict": merged.state_dict()},
               tmp_path / "merged.pt")

    assert train_htr.main(["--arch", "masked_conformer_ctc", *size, "--export-only", "--export-line-mode",
                           "--resume", str(tmp_path / "merged.pt"), "--output-dir", str(tmp_path / "line")]) == 0
    assert json.loads((tmp_path / "line" / "reader.json").read_text(encoding="utf-8"))["input_mode"] == "single_line"
    session = ort.InferenceSession(str(tmp_path / "line" / "reader.onnx"), providers=["CPUExecutionProvider"])
    feed = {"input": x.numpy(), "key_padding_mask": mask.numpy()}
    out = session.run(None, {i.name: feed[i.name] for i in session.get_inputs()})[0]
    with torch.no_grad():
        want = merged(x)
    probs = torch.from_numpy(out)
    assert probs.shape == want.shape
    assert float((probs - want.softmax(-1)).abs().max()) < 1e-3  # the export emits probabilities
