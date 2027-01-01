"""Train a LoRA adapter for one writer on a v4 line model (spec 027).

    uv --directory backend run python ../models/adapt_writer.py --base <v4.pt> --writer-data <folder> \
        --replay <folder> --steps <n> --out <folder>

Data folders hold ``lines.jsonl`` (spec 024). Personal data and adapters stay outside git work trees.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "models"), str(ROOT / "eval")]

import freeze_real_set as frs  # noqa: E402
import lora  # noqa: E402
import torch  # noqa: E402
import train_htr  # noqa: E402
from htr_datasets import min_ctc_steps  # noqa: E402
from htr_v4 import ShareBatchSampler  # noqa: E402

SHARES = {"writer": 0.8, "replay": 0.2}
AUX_WEIGHT = 0.2
DEFAULT_PERSONAL_TEST = ROOT / "eval" / "data" / "real" / "personal_test.json"


def require_private(path: Path, what: str) -> None:
    """Refuse a path inside a git work tree, except this repository's gitignored eval/data/ (SC-027-08).

    Links and junctions are followed first. Under eval/data/ a nested repository is still refused.
    """
    full, root = Path(path).resolve(), ROOT.resolve()
    own_data = full.is_relative_to(root / "eval" / "data")
    for folder in (full, *full.parents):
        if own_data and folder == root:
            return
        if (folder / ".git").exists():
            raise ValueError(f"refused: {what} {full} is inside the git work tree {folder}; personal data and "
                             f"adapters go outside any repository, or under eval/data/ of this one")


def check_outputs(out: Path, export_too: bool) -> None:
    """Every folder and file the run writes must be private: any of them can be a link elsewhere."""
    files = [out, out / "adapter.pt", out / "report.json"]
    if export_too:
        files += [out / "export", out / "export" / "reader.onnx", out / "export" / "reader.json"]
    for path in files:
        require_private(path, f"the output {path.name}")


def refuse_overlap(held: list[dict], training: list[dict], why: str) -> None:
    """Refuse a training line sharing an image, near image or page with a ``held`` line."""
    exact = {x["sha256"] for x in held}
    near = frs._near_bits(x["near"] for x in held)
    pages = {(x["writer"], x["page"]) for x in held}
    for line in training:
        if (line["sha256"] in exact or (line["writer"], line["page"]) in pages
                or frs._is_near(frs._near_bits([line["near"]])[0], near)):
            raise ValueError(f"{line['id']}: {why}")


def refuse_personal_test(lines: list[dict], manifest: Path) -> int:
    """No training line may share an image, near image or page with the ``personal_test`` set (SC-027-05).

    Returns the number of lines of the set.
    """
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("name") != "personal_test" or not data.get("lines"):
        raise ValueError(f"{manifest} is not a personal_test manifest with lines")
    refuse_overlap(data["lines"], lines, "this line or its page is in personal_test and cannot be trained on")
    return len(data["lines"])


def check_personal_test(lines: list[dict], given: Path | None, waived: bool) -> dict:
    """Run the ``personal_test`` check, on the default manifest too if there is one, and say what was done."""
    chosen = given or DEFAULT_PERSONAL_TEST
    existing = {p.resolve(): p for p in (chosen, DEFAULT_PERSONAL_TEST) if p.is_file()}
    if waived:
        if existing:
            raise ValueError(f"{next(iter(existing.values()))} exists, so --no-personal-test is refused")
        return {"checked": False, "reason": "--no-personal-test"}
    if not chosen.is_file():
        raise ValueError(f"no personal_test manifest at {chosen}; freeze that set first, "
                         "or pass --no-personal-test if there is none")
    counts = {key: refuse_personal_test(lines, path) for key, path in existing.items()}
    return {"checked": True, "lines": counts[chosen.resolve()]}


def split_by_page(lines: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """``(train, validation)`` with whole pages held out."""
    pages = sorted({(x["writer"], x["page"]) for x in lines})
    if len(pages) < 2:
        raise ValueError("lines from at least two pages are needed, to hold whole pages out")
    count = min(len(pages) - 1, max(1, round(fraction * len(pages))))
    order = torch.randperm(len(pages), generator=torch.Generator().manual_seed(seed)).tolist()
    held = {pages[i] for i in order[:count]}
    return ([x for x in lines if (x["writer"], x["page"]) not in held],
            [x for x in lines if (x["writer"], x["page"]) in held])


def batch_sampler(names: Sequence[str], widths: Sequence[float], *, batch_size: int, steps: int,
                  seed: int) -> ShareBatchSampler:
    return ShareBatchSampler(names, widths, SHARES, batch_size, steps, seed)


def load_base(path: Path, nhead: int) -> tuple[Any, dict]:
    """The v4 model of a trainer checkpoint, its shape read from the weights (the EMA ones when present)."""
    try:  # never unpickle arbitrary objects: a checkpoint may come from anyone
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(f"{path} cannot be loaded safely: it holds more than tensors and plain values") from exc
    if checkpoint.get("arch") != train_htr.V4_MODEL_ARCHITECTURE:
        raise ValueError(f"only {train_htr.V4_MODEL_ARCHITECTURE} checkpoints can be adapted, "
                         f"not {checkpoint.get('arch')!r}")
    state = checkpoint.get("ema_state_dict") or checkpoint["model_state_dict"]
    model_cls, _ = train_htr._get_v4_model_classes()
    model = model_cls(
        num_classes=state["head.weight"].shape[0],
        d_model=state["head.weight"].shape[1],
        nhead=nhead,
        num_layers=len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
        dim_feedforward=state["blocks.0.ffn1.1.weight"].shape[0],
        conv_kernel_size=state["blocks.0.conv.dw.weight"].shape[-1],
        self_condition="condition.weight" in state,
        stem="convnext" if any(k.startswith("stem.down") for k in state) else "resnet",
    )
    model.load_state_dict(state)
    return model.eval(), checkpoint


def to_records(lines: list[dict], folder: Path, dataset: str, height: int) -> tuple[list[dict], int]:
    """Trainer records of the lines CTC can learn, and how many it cannot (too long for their width)."""
    records, skipped = [], 0
    for line in lines:
        odd = sorted({c for c in line["text"] if c not in train_htr.CHAR_TO_IDX})
        if odd:
            raise ValueError(f"{line['id']}: characters the model cannot write: {[f'U+{ord(c):04X}' for c in odd]}")
        record = {"path": str(folder.resolve() / line["image"]), "text": line["text"].strip(), "dataset": dataset}
        record["estimated_width"] = train_htr._estimate_record_width(record, "multi", height)
        needed = min_ctc_steps(train_htr.encode_text(record["text"]))
        if record["text"] and needed <= record["estimated_width"] // 4:
            records.append(record)
        else:
            skipped += 1
    return records, skipped


def _loader(records: list[dict], *, height: int, train: bool, seed: int, **kwargs: Any) -> Any:
    dataset = train_htr._make_torch_dataset(records, source="multi", train=train, augment=train,
                                            augment_v3=train, target_height=height, seed=seed)
    return torch.utils.data.DataLoader(
        dataset, collate_fn=lambda batch: train_htr._collate_ctc_v3(batch, height), **kwargs)


def score(model: Any, records: list[dict], *, height: int, batch_size: int, device: Any) -> tuple[float, float]:
    """Greedy ``(CER, WER)`` on the records."""
    loader = _loader(records, height=height, train=False, seed=0, batch_size=batch_size)
    _, cer, wer = train_htr._evaluate(model, loader, torch.nn.CTCLoss(blank=0, zero_infinity=True), device,
                                      use_amp=False, amp_dtype=torch.float32)
    return cer, wer


def train(model: Any, records: list[dict], args: argparse.Namespace, height: int, device: Any) -> None:
    """``args.steps`` AdamW steps on the LoRA weights. The model stays in evaluation mode: no dropout."""
    if args.steps < 1:
        return
    writer_lines = sum(r["dataset"] == "writer" for r in records)
    per_epoch = min(args.steps, max(1, math.ceil(writer_lines / (SHARES["writer"] * args.batch_size))))
    sampler = batch_sampler([r["dataset"] for r in records], [r["estimated_width"] for r in records],
                            batch_size=args.batch_size, steps=per_epoch, seed=args.seed)
    loader = _loader(records, height=height, train=True, seed=args.seed, batch_sampler=sampler)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    model.eval()
    done = epoch = 0
    while done < args.steps:
        sampler.set_epoch(epoch)
        loader.dataset.epoch = epoch
        for batch in loader:
            optimizer.zero_grad()
            loss = train_htr._ctc_batch_loss(model, batch, criterion, device, aux_weight=AUX_WEIGHT,
                                             return_aux=True, use_amp=False, amp_dtype=torch.float32)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
            optimizer.step()
            done += 1
            if done == args.steps:
                break
        epoch += 1


def export(model: Any, out: Path, checkpoint: dict, cer: float, wer: float) -> None:
    train_htr.export_onnx_and_meta(
        lora.merge_lora(model), out, cer=cer, wer=wer, dataset_name="writer",
        target_height=int(checkpoint.get("target_height", 64)), architecture=train_htr.V4_MODEL_ARCHITECTURE,
        version=str(checkpoint.get("version", "4.1")), temperature=checkpoint.get("temperature"),
        granularity="line")
    meta_path = out / "reader.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["metrics_split"] = "writer_validation"  # the trainer's default names another split
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> dict:
    """Adapt, and write ``report.json`` (and the adapter if it helps) into ``args.out``."""
    for path, what in ((args.writer_data, "the writer data"), (args.replay, "the replay data"),
                       (args.out, "the output folder")):
        require_private(path, what)
    check_outputs(args.out, args.export)
    adapter = args.out / "adapter.pt"
    if adapter.exists():
        raise ValueError(f"{args.out} already holds an adapter; use a new folder")

    writer_lines, replay_lines = frs.read_source(args.writer_data), frs.read_source(args.replay)
    writers = {x["writer"] for x in writer_lines}
    if len(writers) != 1:
        raise ValueError(f"the writer data must be of exactly one writer, found {len(writers)}")
    personal_test = check_personal_test(writer_lines + replay_lines, args.personal_test, args.no_personal_test)
    refuse_overlap(writer_lines, replay_lines, "this replay line shares an image or page with the writer data")
    splits = {}
    for name, lines in (("writer", writer_lines), ("replay", replay_lines)):
        splits[name] = split_by_page(lines, args.val_fraction, args.seed)
        fit, val = splits[name]
        refuse_overlap(val, fit, f"this {name} training line is a copy of a held out line")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, checkpoint = load_base(args.base, args.nhead)
    model.to(device)
    height = int(checkpoint.get("target_height", 64))

    training: list[dict] = []
    held: dict[str, list[dict]] = {}
    report: dict[str, Any] = {"base_sha256": lora.file_sha256(args.base), "steps": args.steps,
                              "rank": args.rank, "alpha": args.alpha, "personal_test": personal_test}
    for name, folder in (("writer", args.writer_data), ("replay", args.replay)):
        fit, val = splits[name]
        fit_records, skipped_fit = to_records(fit, folder, name, height)
        held[name], skipped_val = to_records(val, folder, name, height)
        if not fit_records or not held[name]:
            raise ValueError(f"no usable {name} lines to train on or to validate with")
        training += fit_records
        report[name] = {"train_lines": len(fit_records), "val_lines": len(held[name]),
                        "skipped_too_long": skipped_fit + skipped_val}

    def measure(when: str) -> None:
        for name, records in held.items():
            cer, wer = score(model, records, height=height, batch_size=args.batch_size, device=device)
            report[name].update({f"cer_{when}": cer, f"wer_{when}": wer})

    measure("before")  # LoRA starts at zero, so this is the base model
    lora.add_lora(model, args.rank, args.alpha)
    model.to(device)
    train(model, training, args, height, device)
    measure("after")

    gained = report["writer"]["cer_after"] < report["writer"]["cer_before"]
    report["kept"] = "adapter" if gained else "general"
    args.out.mkdir(parents=True, exist_ok=True)
    check_outputs(args.out, args.export)  # again: training takes a while
    if gained:
        lora.save_adapter(model, adapter, report["base_sha256"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if gained and args.export:
        export(model, args.out / "export", checkpoint, report["writer"]["cer_after"], report["writer"]["wer_after"])
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a LoRA adapter for one writer (spec 027).")
    p.add_argument("--base", type=Path, required=True, help="v4 trainer checkpoint")
    p.add_argument("--writer-data", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True, help="general lines, 20%% of each batch")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--personal-test", type=Path, help=f"manifest; default {DEFAULT_PERSONAL_TEST}")
    p.add_argument("--no-personal-test", action="store_true", help="there is no personal_test set (refused if one exists)")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-fraction", type=float, default=0.2, help="share of pages held out")
    p.add_argument("--nhead", type=int, default=8, help="attention heads of the base model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--export", action="store_true", help="also write a merged reader.onnx under <out>/export")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        report = run(parse_args(argv))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
