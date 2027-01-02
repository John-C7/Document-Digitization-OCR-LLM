"""Frame-wise distillation from a v4 teacher to a v4 student (Spec 028)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def frame_kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, valid: torch.Tensor,
                  temperature: float = 2.0) -> torch.Tensor:
    """``T^2 * KL(teacher || student)`` at temperature T, averaged over valid frames.

    Logits are (T, B, classes) and ``valid`` is (B, T), True on frames of the line. No gradient reaches the
    teacher's logits.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"student and teacher differ in shape: {tuple(student_logits.shape)} and "
                         f"{tuple(teacher_logits.shape)} (frame distillation needs one stride and one alphabet)")
    student = (student_logits.float() / temperature).log_softmax(dim=-1)
    teacher = (teacher_logits.detach().float() / temperature).log_softmax(dim=-1)
    frames = valid.to(torch.bool).transpose(0, 1).to(student.dtype)  # (T, B)
    kl = (teacher.exp() * (teacher - student)).sum(dim=-1)
    return (kl * frames).sum() / frames.sum().clamp(min=1.0) * temperature ** 2


def load_teacher(path: Path, trainer: Any, *, nhead: int, device: Any) -> Any:
    """The frozen v4 model of a training checkpoint, built from the shapes of its weights.

    ``trainer`` is the ``train_htr`` module. The number of heads does not show in the weights, so it is given.
    """
    stride = trainer._import_htr_v4().STRIDE
    ckpt = trainer._torch_load_checkpoint(Path(path), map_location=device)
    if ckpt.get("arch") != trainer.V4_MODEL_ARCHITECTURE:
        raise ValueError(f"the teacher must be a v4 model, not {ckpt.get('arch')!r}")
    height = ckpt.get("target_height", trainer.V3_TARGET_HEIGHT)
    if height != trainer.V3_TARGET_HEIGHT:
        raise ValueError(f"the teacher reads lines of height {height}, the student of {trainer.V3_TARGET_HEIGHT}")
    if ckpt.get("stride", stride) != stride:
        raise ValueError(f"the teacher has stride {ckpt['stride']}, the student {stride}")
    if "chars" in ckpt and list(ckpt["chars"]) != list(trainer.FULL_ASCII_CHARS):
        raise ValueError("the teacher's chars are not the student's alphabet")
    state = ckpt.get("ema_state_dict", ckpt.get("model_state_dict"))
    classes, d_model = state["head.weight"].shape
    if classes != trainer.NUM_CLASSES:
        raise ValueError(f"the teacher's alphabet has {classes} classes, the student's {trainer.NUM_CLASSES}")

    variant = ckpt.get("variant", {})
    stem = "convnext" if "stem.down.0.weight" in state else "slim" if "stem.norm.running_mean" in state else "resnet"
    channels = None
    if stem != "convnext":
        channels = [state["stem.conv.weight"].shape[0],
                    *(state[f"stem.blocks.{i}.conv1.weight"].shape[0] for i in range(3))]
    cls, _ = trainer._get_v4_model_classes()
    teacher = cls(
        num_classes=classes, d_model=d_model, nhead=nhead,
        num_layers=len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
        dim_feedforward=state["blocks.0.ffn1.1.weight"].shape[0],
        conv_kernel_size=state["blocks.0.conv.dw.weight"].shape[-1],
        self_condition="condition.weight" in state, stem=stem, stem_channels=channels,
        mid_stride=variant.get("mid_stride", 1),
    )
    teacher.load_state_dict(state)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher.to(device).eval()
