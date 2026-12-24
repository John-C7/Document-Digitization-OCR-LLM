"""Optional Track B A100 fine-tuning script for TrOCR (VisionEncoderDecoderModel).

Fine-tunes a pretrained HuggingFace TrOCR handwritten model on normalized multi-dataset
line records loaded lazily from `htr_datasets.py`, with:
- Optional `bf16` autocast mixed precision on CUDA
- Label-smoothed cross-entropy loss ignoring `-100` padded target tokens
- Gradient accumulation, gradient clipping (1.0), and cosine LR with linear warmup
- Optional `augment_handwriting_v3` augmentation via `htr_datasets.py`
- CER/WER evaluation using `compute_cer`/`compute_wer` from `models/train_htr.py`
- Best-checkpoint + processor export via `save_pretrained()` (directly loadable by
  `backend/docdigitize/engines/trocr.py`) and `trocr_metrics.json` report.

Pure-Python `parse_args()` and helpers are importable without `torch`, `transformers`,
`PIL`, or `datasets` installed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for TrOCR fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained TrOCR handwritten model (Track B).")
    parser.add_argument("--base-model", type=str, default="microsoft/trocr-base-handwritten")
    parser.add_argument("--datasets", type=str, default="iam,gnhk", help="Comma-separated dataset keys.")
    parser.add_argument("--output-dir", type=Path, default=Path("output_trocr_v3"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--grad-accum",
        "--grad-accumulation-steps",
        dest="grad_accum",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing on the TrOCR model to reduce VRAM usage.",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--augment-v3", action="store_true", help="Enable augment_handwriting_v3 from htr_datasets.py.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap samples per split (0 = unlimited).")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast on CUDA.")
    return parser.parse_args(argv)


def parse_dataset_list(datasets_arg: str) -> list[str]:
    """Split a comma-separated `--datasets` string into normalized lowercase keys."""
    return [part.strip().lower() for part in datasets_arg.split(",") if part.strip()]


def normalize_target_text(text: str) -> str:
    """Normalize target ground-truth strings cleanly with NFC Unicode normalization."""
    return unicodedata.normalize("NFC", str(text).strip())


def cap_records(records: Sequence[Any], max_samples: int) -> list[Any]:
    """Optionally cap a split to at most `max_samples` records."""
    items = list(records)
    if max_samples > 0 and len(items) > max_samples:
        return items[:max_samples]
    return items


def _import_htr_datasets():
    try:
        from models import htr_datasets as mod
    except ImportError:
        import htr_datasets as mod
    return mod


def _import_metrics():
    try:
        from models.train_htr import compute_cer, compute_wer
    except ImportError:
        from train_htr import compute_cer, compute_wer
    return compute_cer, compute_wer


def _load_records(dataset_names: Sequence[str], *, seed: int = 42) -> tuple[list[Any], list[Any], list[Any]]:
    ds_mod = _import_htr_datasets()
    loaders = {
        "iam": getattr(ds_mod, "load_iam_hf", None),
        "gnhk": getattr(ds_mod, "load_gnhk_hf", None),
        "bentham": getattr(ds_mod, "load_bentham_hf", None),
        "rimes": getattr(ds_mod, "load_rimes_hf", None),
    }
    train_list: list[Any] = []
    val_list: list[Any] = []
    test_list: list[Any] = []
    for name in dataset_names:
        loader = loaders.get(name)
        if loader is None:
            print(f"Warning: unknown dataset key {name!r} (expected one of {sorted(loaders)}). Skipping.")
            continue
        if name == "iam":
            tr, va, te = loader()
        else:
            tr, va, te = loader(seed=seed)
        tr_l, va_l, te_l = list(tr), list(va), list(te)
        print(f"Loaded dataset '{name}': train={len(tr_l)}, val={len(va_l)}, test={len(te_l)}")
        train_list.extend(tr_l)
        val_list.extend(va_l)
        test_list.extend(te_l)
    return train_list, val_list, test_list


def _record_to_rgb_pil(rec: dict[str, Any]):
    from PIL import Image

    raw_img = rec.get("image")
    if isinstance(raw_img, Image.Image):
        return raw_img.convert("RGB")
    if isinstance(raw_img, (str, Path)):
        with Image.open(raw_img) as im:
            return im.convert("RGB")
    if raw_img is not None:
        arr = np.asarray(raw_img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr, mode="L").convert("RGB")
        return Image.fromarray(arr).convert("RGB")

    path = rec.get("path")
    if path is not None:
        with Image.open(path) as im:
            return im.convert("RGB")
    raise ValueError(f"Record is missing both 'image' and 'path': {list(rec.keys())}")


def _make_dataset(
    records: Sequence[dict[str, Any]],
    processor: Any,
    *,
    max_target_length: int,
    train: bool,
    augment_v3: bool,
):
    from PIL import Image
    from torch.utils.data import Dataset

    aug_fn: Any = None
    if train and augment_v3:
        try:
            ds_mod = _import_htr_datasets()
            aug_fn = getattr(ds_mod, "augment_handwriting_v3", None)
        except Exception as exc:
            print(f"Warning: augment_handwriting_v3 unavailable ({exc}); skipping augmentation.")

    pad_token_id = processor.tokenizer.pad_token_id

    class TrOCRLineDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = records[idx]
            pil_img = _record_to_rgb_pil(rec)
            if train and aug_fn is not None:
                arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
                arr = aug_fn(arr)
                pil_img = Image.fromarray(arr, mode="L").convert("RGB")

            text = normalize_target_text(rec.get("text", ""))
            pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values.squeeze(0)
            tokenized = processor.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=max_target_length,
                return_tensors="pt",
            ).input_ids.squeeze(0)
            labels = tokenized.clone()
            if pad_token_id is not None:
                labels[labels == pad_token_id] = -100
            return {
                "pixel_values": pixel_values,
                "labels": labels,
                "text": text,
            }

    return TrOCRLineDataset()


def _collate_trocr(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    import torch

    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    texts = [item["text"] for item in batch]
    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "texts": texts,
    }


def _build_cosine_warmup_scheduler(optimizer: Any, *, total_steps: int, warmup_steps: int):
    import torch

    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-6, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _evaluate(
    model: Any,
    processor: Any,
    loader: Any,
    device: Any,
    *,
    max_target_length: int,
    use_amp: bool,
    amp_dtype: Any,
) -> tuple[float, float]:
    import torch

    compute_cer, compute_wer = _import_metrics()
    model.eval()
    preds: list[str] = []
    targets: list[str] = []
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                generated_ids = model.generate(pixel_values, max_new_tokens=max_target_length)
            decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
            preds.extend(normalize_target_text(s) for s in decoded)
            targets.extend(batch["texts"])
    return float(compute_cer(preds, targets)), float(compute_wer(preds, targets))


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    args = parse_args(argv)
    if args.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")

    dataset_names = parse_dataset_list(args.datasets)
    if not dataset_names:
        raise ValueError("--datasets must specify at least one dataset key")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    use_amp = bool(args.bf16 and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(
        f"TrOCR fine-tuning | base_model={args.base_model} | datasets={dataset_names} "
        f"| device={device} (amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'})"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_raw, val_raw, test_raw = _load_records(dataset_names, seed=args.seed)
    train_raw = cap_records(train_raw, args.max_samples)
    val_raw = cap_records(val_raw, args.max_samples)
    test_raw = cap_records(test_raw, args.max_samples)
    print(f"Splits -> train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.base_model)

    tokenizer = processor.tokenizer
    if getattr(model.config, "decoder_start_token_id", None) is None:
        model.config.decoder_start_token_id = tokenizer.cls_token_id
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "eos_token_id", None) is None:
        model.config.eos_token_id = tokenizer.sep_token_id
    if getattr(model.config, "vocab_size", None) is None:
        model.config.vocab_size = model.config.decoder.vocab_size
    model.to(device)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                model.config.use_cache = False
            print("Enabled gradient checkpointing on TrOCR model.")
        except Exception as exc:
            print(f"Warning: gradient_checkpointing_enable() skipped: {exc}")

    train_ds = _make_dataset(
        train_raw,
        processor,
        max_target_length=args.max_target_length,
        train=True,
        augment_v3=args.augment_v3,
    )
    val_ds = _make_dataset(
        val_raw,
        processor,
        max_target_length=args.max_target_length,
        train=False,
        augment_v3=False,
    )
    test_ds = _make_dataset(
        test_raw,
        processor,
        max_target_length=args.max_target_length,
        train=False,
        augment_v3=False,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=_collate_trocr,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_trocr,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_trocr,
        pin_memory=pin,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.epochs * updates_per_epoch
    scheduler = _build_cosine_warmup_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=int(round(total_steps * args.warmup_ratio)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    best_val_cer = float("inf")
    best_val_wer = float("inf")
    bad_epochs = 0
    epochs_run = 0
    history: list[dict[str, float]] = []

    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                logits = outputs.logits
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=args.label_smoothing,
                )
                scaled_loss = loss / float(args.grad_accum)

            scaler.scale(scaled_loss).backward()
            train_loss += float(loss.item())
            n_batches += 1

            is_step = (step % args.grad_accum == 0) or (step == len(train_loader))
            if is_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                    scheduler.step()

        avg_train_loss = train_loss / max(1, n_batches)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_cer, val_wer = _evaluate(
            model,
            processor,
            val_loader,
            device,
            max_target_length=args.max_target_length,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        epochs_run = epoch + 1
        elapsed = time.perf_counter() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"Epoch {epochs_run:02d}/{args.epochs} | lr={cur_lr:.2e} | train_loss={avg_train_loss:.4f} "
            f"| val_cer={val_cer:.4f} | val_wer={val_wer:.4f} | {elapsed:.1f}s"
        )
        history.append({
            "epoch": epochs_run,
            "lr": cur_lr,
            "train_loss": avg_train_loss,
            "val_cer": val_cer,
            "val_wer": val_wer,
        })

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            best_val_wer = val_wer
            bad_epochs = 0
            model.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without val_cer improvement.")
                break

    if (args.output_dir / "config.json").is_file():
        best_model = VisionEncoderDecoderModel.from_pretrained(args.output_dir).to(device)
    else:
        best_model = model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_cer, test_wer = _evaluate(
        best_model,
        processor,
        test_loader,
        device,
        max_target_length=args.max_target_length,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    print(f"Held-out TEST -> CER={test_cer:.4f} | WER={test_wer:.4f}")

    metrics = {
        "base_model": args.base_model,
        "datasets": dataset_names,
        "best_val_cer": float(best_val_cer),
        "best_val_wer": float(best_val_wer),
        "test_cer": float(test_cer),
        "test_wer": float(test_wer),
        "epochs_run": int(epochs_run),
        "history": history,
    }
    metrics_path = args.output_dir / "trocr_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved best TrOCR checkpoint, processor, and metrics to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
