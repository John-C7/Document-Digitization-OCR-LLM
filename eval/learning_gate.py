"""Does v4 learn as fast as v3? A CPU test to pass before paying for a GPU (SC-014-19).

    uv --directory backend run python ../eval/learning_gate.py --fonts-dir <folder with handwriting fonts>

Trains small versions of v3, v4, the variants of Spec 025 and a control on the same rendered words and compares validation loss. The control
is v4 with the per-pixel normalisation that collapsed on the GPU: if it does not fail, the test proves nothing. This measures
learning, not reading accuracy. Two runs of each model, two at a time; ``--models`` picks the variants.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "models"), str(ROOT / "HTRPipeline")]

import htr_datasets  # noqa: E402
import train_htr  # noqa: E402

NARROW = (16, 48, 80, 128)
VARIANTS: dict[str, dict] = {  # Spec 025: each must learn as v4 must
    "slim": {"stem": "slim"},
    "narrow": {"stem_channels": NARROW},
    "slim-narrow": {"stem": "slim", "stem_channels": NARROW},
    "mid2": {"mid_stride": 2},
    "fast": {"stem": "slim", "stem_channels": NARROW, "mid_stride": 2},
}
MODELS = ("v3", "v4", "control", *VARIANTS)
SEEDS = (1, 2)
STEPS = 400  # at 100 steps the control is level with v3
MARGIN = 0.15  # validation loss v4 may be above v3
SMALL = {"d_model": 128, "nhead": 4, "num_layers": 3, "dim_feedforward": 384, "dropout": 0.0, "drop_path": 0.0}
TRAIN_LINES, VAL_LINES = 600, 64


def verdict(loss: dict[str, dict[int, float]]) -> str:
    """pass, fail, or invalid if the control was not caught. ``loss`` is {model: {seed: validation loss}}."""
    def learns(model: str, seed: int) -> bool:
        return loss[model][seed] <= loss["v3"][seed] + MARGIN  # false for nan

    if any(learns("control", s) for s in loss["v3"]):
        return "invalid"
    others = [m for m in loss if m not in ("v3", "control")]
    return "pass" if all(learns(m, s) for m in others for s in loss["v3"]) else "fail"


def lines(fonts: list[Path | None], count: int) -> list[tuple]:
    """(image, label, text) of one or two rendered words, always the same."""
    r = random.Random(7)
    out = []
    while len(out) < count:
        text = " ".join(r.choice(htr_datasets._COMMON_WORDS) for _ in range(r.randint(1, 2)))
        if r.random() < 0.3:
            text = text.capitalize() + r.choice(".,?!")
        image = htr_datasets._render_text_line(text, r.choice(fonts), r, 64)
        image = image[:, : image.shape[1] // 4 * 4].astype("float32") / 255 - 0.5
        label = train_htr.encode_text(text)
        if htr_datasets.is_ctc_feasible(label, image.shape[1] // 4):
            out.append((image, label, text))
    return out


def build(name: str, size: dict):
    if name == "v3":
        return train_htr._get_v3_model_classes()[0](num_classes=train_htr.NUM_CLASSES, **size)
    import torch.nn as nn

    model = train_htr._get_v4_model_classes()[0](
        num_classes=train_htr.NUM_CLASSES, self_condition=False, **size, **VARIANTS.get(name, {})
    )
    if name == "control":
        class PerPixelNorm(nn.Module):
            def __init__(self, channels: int, shortcut: bool) -> None:
                super().__init__()
                self.norm = nn.Identity() if shortcut else nn.LayerNorm(channels)  # 4.0 had none on the shortcut

            def forward(self, x, valid):
                return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) * valid

        for parent in list(model.stem.modules()):
            for child, module in list(parent.named_children()):
                if type(module).__name__ == "MaskedGroupNorm2d":
                    setattr(parent, child, PerPixelNorm(module.weight.shape[1], child == "norm_skip"))
                elif isinstance(module, nn.Conv2d) and module.bias is None:
                    module.bias = nn.Parameter(module.weight.new_zeros(module.out_channels))
    return model


def train(name: str, seed: int, steps: int, train_lines: list, val_lines: list, size: dict, batch: int = 12) -> list[dict]:
    import torch
    import torch.nn as nn

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = build(name, size).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-2)
    scheduler = train_htr._build_cosine_scheduler(optimizer, total_steps=steps, warmup_steps=int(steps * 0.08))
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    order = random.Random(seed)
    val = [train_htr._collate_ctc_v3(val_lines[i:i + 16]) for i in range(0, len(val_lines), 16)]
    log, start = [], time.time()
    for step in range(1, steps + 1):
        images, targets, widths, lengths, _, mask = train_htr._collate_ctc_v3([order.choice(train_lines) for _ in range(batch)])
        out, aux = model(images, key_padding_mask=mask, return_aux=True)
        aux = aux if isinstance(aux, list) else [aux]
        loss = criterion(out.log_softmax(-1), targets, widths, lengths)
        loss = loss + 0.2 * sum(criterion(a.log_softmax(-1), targets, widths, lengths) for a in aux)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 100 == 0 or step == steps:
            val_loss, cer, _ = train_htr._evaluate(model, val, criterion, torch.device("cpu"), use_amp=False, amp_dtype=torch.float32)
            model.train()
            log.append({"step": step, "val_loss": round(val_loss, 4), "val_cer": round(cer, 4), "seconds": round(time.time() - start)})
            print(name, seed, log[-1], flush=True)
    return log


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fonts-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                    help="v3, v4 and control are always trained")
    ap.add_argument("--jobs", type=int, default=2, help="runs at the same time, two CPU threads each")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "cache" / "learning_gate")
    ap.add_argument("--one", nargs=2, metavar=("MODEL", "SEED"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.steps < STEPS:
        ap.error(f"--steps must be at least {STEPS}: a shorter run cannot tell a collapsed model from a good one")
    return args


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.one:
        name, seed = args.one[0], int(args.one[1])
        fonts = htr_datasets._discover_fonts(args.fonts_dir)
        if not fonts:
            raise SystemExit(f"no fonts in {args.fonts_dir}")
        data = lines(fonts, TRAIN_LINES + VAL_LINES)
        log = train(name, seed, args.steps, data[:TRAIN_LINES], data[TRAIN_LINES:], SMALL)
        (args.out / f"{name}-s{seed}.json").write_text(json.dumps(log), encoding="utf-8")
        return 0

    def run(job: tuple[str, int]) -> None:
        (args.out / f"{job[0]}-s{job[1]}.json").unlink(missing_ok=True)  # never judge an old result
        subprocess.run([sys.executable, __file__, "--fonts-dir", str(args.fonts_dir), "--steps", str(args.steps),
                        "--out", str(args.out), "--one", job[0], str(job[1])], check=True)

    models = [m for m in MODELS if m in ("v3", "v4", "control", *args.models)]
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        list(pool.map(run, [(m, s) for s in SEEDS for m in models]))
    last = {m: {s: json.loads((args.out / f"{m}-s{s}.json").read_text(encoding="utf-8"))[-1] for s in SEEDS} for m in models}
    result = verdict({m: {s: row["val_loss"] for s, row in by_seed.items()} for m, by_seed in last.items()})
    losses = {m: {s: row["val_loss"] for s, row in by_seed.items()} for m, by_seed in last.items()}
    each = {m: verdict({k: losses[k] for k in ("v3", "control", m)}) for m in models if m not in ("v3", "control")}
    print(json.dumps({"verdict": result, "each": each, "last": last}, indent=1))
    if result == "invalid":
        print("The control was not caught, so this says nothing about v4.")
    return 0 if result == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
