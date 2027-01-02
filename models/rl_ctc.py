"""Minimum word-error-rate (MWER) fine-tuning of a CTC line model over N-best lists (spec 026).

Blank is class 0 and class ``i`` is ``chars[i - 1]``. The trainer is not here: it builds a ``PostTrainer``
from its start weights, calls ``prepare`` after ``model.train()``, uses ``loss`` as the batch loss and keeps
``state_dict`` in its checkpoint. Lines are decoded on the CPU, so a step is slower than a CTC step.
"""
from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein

log = logging.getLogger(__name__)
Labels = tuple[int, ...]
NEVER = float("-inf")
MODES = ("mwer", "scst")


def collapse(path: Sequence[int]) -> Labels:
    """A frame path as its label sequence: repeats merged, blanks removed."""
    return tuple(c for i, c in enumerate(path) if c and (i == 0 or c != path[i - 1]))


def min_frames(labels: Sequence[int]) -> int:
    """The fewest frames a CTC path needs: one per label and a blank between equal neighbours."""
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def risk(hyp: str, ref: str, wer_weight: float = 0.0) -> float:
    """CER of ``hyp`` against ``ref``, plus ``wer_weight`` times WER."""
    value = Levenshtein.distance(hyp, ref) / max(1, len(ref))
    if wer_weight:
        words = ref.split()
        value += wer_weight * Levenshtein.distance(hyp.split(), words) / max(1, len(words))
    return value


def _add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == NEVER else a + math.log1p(math.exp(b - a))


def nbest(log_probs: torch.Tensor, length: int, k: int, beam: int | None = None,
          symbols: int = 16) -> list[Labels]:
    """The ``k`` most probable label sequences of one ``(T, C)`` line, by CTC prefix beam search.

    Only blank and the ``symbols`` best classes of a frame extend a prefix.
    """
    beam = max(k, beam or max(2 * k, 16))
    frames = log_probs[: int(length)].detach().float().cpu()
    top = frames.topk(min(symbols, frames.shape[1]), dim=1).indices.tolist()
    # prefix -> (log probability of paths ending in blank, ending in the last label)
    beams: dict[Labels, tuple[float, float]] = {(): (0.0, NEVER)}
    for row, best in zip(frames.tolist(), top):
        grown: dict[Labels, list[float]] = {}
        for prefix, (blank, label) in beams.items():
            total = _add(blank, label)
            last = prefix[-1] if prefix else None
            same = grown.setdefault(prefix, [NEVER, NEVER])
            same[0] = _add(same[0], total + row[0])
            if last is not None:
                same[1] = _add(same[1], label + row[last])
            for c in best:
                if c == 0:
                    continue
                longer = grown.setdefault(prefix + (c,), [NEVER, NEVER])
                # a repeated label is a new one only after a blank
                longer[1] = _add(longer[1], (blank if c == last else total) + row[c])
        ranked = sorted(grown.items(), key=lambda kv: -_add(*kv[1]))
        beams = {p: (b, n) for p, (b, n) in ranked[:beam] if _add(b, n) > NEVER}
    return list(beams)[:k]


def _mask_padding(log_probs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """The same values, with no gradient into the frames after a line's end."""
    frames = torch.arange(log_probs.shape[0], device=log_probs.device)
    valid = frames[:, None] < lengths.to(log_probs.device)[None, :]
    return torch.where(valid[..., None], log_probs, log_probs.detach())


def sequence_log_probs(log_probs: torch.Tensor, lengths: torch.Tensor,
                       candidates: Sequence[Sequence[Labels]]) -> torch.Tensor:
    """``(B, K)`` log probabilities of each line's candidates; ``-inf`` where infeasible or absent."""
    log_probs = _mask_padding(log_probs.float() if log_probs.dtype != torch.float64 else log_probs, lengths)
    width = max((len(c) for c in candidates), default=0)
    out = log_probs.new_full((len(candidates), width), NEVER)
    where = [(b, j) for b, line in enumerate(candidates) for j, c in enumerate(line)
             if min_frames(c) <= int(lengths[b])]
    if not where:
        return out
    device = log_probs.device
    rows = torch.tensor([b for b, _ in where], device=device)
    chosen = [candidates[b][j] for b, j in where]
    padded = torch.zeros(len(chosen), max([1, *map(len, chosen)]), dtype=torch.long)  # padded form: all may be empty
    for n, labels in enumerate(chosen):
        padded[n, : len(labels)] = torch.tensor(labels, dtype=torch.long)
    loss = F.ctc_loss(log_probs[:, rows], padded.to(device), lengths.to(device)[rows],
                      torch.tensor([len(c) for c in chosen], device=device), blank=0, reduction="none")
    out[rows, torch.tensor([j for _, j in where], device=device)] = -loss
    return out


def mwer_loss(log_probs: torch.Tensor, lengths: torch.Tensor, candidates: Sequence[Sequence[Labels]],
              risks: Sequence[Sequence[float]]) -> torch.Tensor:
    """Batch mean of ``sum(p * (risk - mean risk))``, ``p`` a softmax over a line's unique candidates."""
    unique, values = [], []
    for line, line_risks in zip(candidates, risks, strict=True):
        seen: dict[Labels, float] = {}
        for c, r in zip(line, line_risks, strict=True):
            if min_frames(c) <= int(lengths[len(unique)]):
                seen.setdefault(tuple(c), float(r))
        if len(seen) < 2 or max(seen.values()) - min(seen.values()) < 1e-12:
            seen = {}  # nothing to prefer: no gradient
        unique.append(list(seen))
        values.append(list(seen.values()))
    total = log_probs.sum() * 0.0
    scores = sequence_log_probs(log_probs, lengths, unique)
    for b, line_risks in enumerate(values):
        if not line_risks:
            continue
        p = scores[b, : len(line_risks)].softmax(dim=0)
        r = p.new_tensor(line_risks)
        total = total + (p * (r - r.mean())).sum()
    return total / max(1, len(values))


def scst_loss(log_probs: torch.Tensor, lengths: torch.Tensor, risk_fn: Callable[[int, Labels], float], *,
              samples: int = 8, generator: torch.Generator | None = None) -> tuple[torch.Tensor, int]:
    """REINFORCE over paths sampled at temperature 1, with the greedy reading as baseline (SC-026-11).

    ``risk_fn(line, labels)`` scores one reading. Returns the loss and the number of lines whose readings
    (sampled and greedy) differ in risk.
    """
    strings, weights, differing = [], [], 0
    for b in range(log_probs.shape[1]):
        probs = log_probs[: int(lengths[b]), b].detach().float().cpu().exp()
        paths = torch.multinomial(probs, samples, replacement=True, generator=generator).T.tolist()
        counts: dict[Labels, int] = {}
        for path in paths:
            key = collapse(path)
            counts[key] = counts.get(key, 0) + 1
        baseline = risk_fn(b, collapse(probs.argmax(dim=1).tolist()))
        scored = {s: risk_fn(b, s) for s in counts}
        differing += any(abs(v - baseline) > 1e-12 for v in scored.values())
        strings.append(list(counts))
        weights.append([counts[s] / samples * (scored[s] - baseline) for s in counts])
    scores = sequence_log_probs(log_probs, lengths, strings)
    total = log_probs.sum() * 0.0
    for b, w in enumerate(weights):
        total = total + (scores[b, : len(w)] * scores.new_tensor(w)).sum()
    return total / max(1, len(weights)), differing


def _decode(labels: Labels, chars: Sequence[str]) -> str:
    return "".join(chars[c - 1] for c in labels)


def post_train_loss(logits: torch.Tensor, start_logits: torch.Tensor, lengths: torch.Tensor,
                    refs: Sequence[str], chars: Sequence[str], *, mode: str = "mwer", ctc_coef: float = 0.2,
                    kl_coef: float = 0.05, nbest_k: int = 8, beam: int | None = None, wer_weight: float = 0.0,
                    samples: int = 8, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
    """``(T, B, C)`` logits of the model and of the frozen start model to one loss and its parts (SC-026-08)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    log_probs = logits.float().log_softmax(dim=-1) if logits.dtype != torch.float64 else logits.log_softmax(-1)
    lengths = lengths.to(log_probs.device)
    index = {c: i + 1 for i, c in enumerate(chars)}
    unknown = sorted({c for ref in refs for c in ref if c not in index})
    if unknown:
        raise ValueError(f"reference characters outside the model's set: {unknown!r}")

    if mode == "mwer":
        candidates = [nbest(log_probs[:, b], int(lengths[b]), nbest_k, beam) for b in range(len(refs))]
        risks = [[risk(_decode(c, chars), ref, wer_weight) for c in line] for line, ref in zip(candidates, refs)]
        differing = sum(bool(r) and max(r) - min(r) > 1e-12 for r in risks)
        main = mwer_loss(log_probs, lengths, candidates, risks)
    else:
        main, differing = scst_loss(log_probs, lengths,
                                    lambda b, s: risk(_decode(s, chars), refs[b], wer_weight),
                                    samples=samples, generator=generator)

    targets = torch.tensor([index[c] for ref in refs for c in ref], dtype=torch.long, device=log_probs.device)
    target_lengths = torch.tensor([len(r) for r in refs], device=log_probs.device)
    ctc = F.ctc_loss(log_probs, targets, lengths, target_lengths, blank=0, zero_infinity=True)
    start = start_logits.detach().to(log_probs.dtype).log_softmax(dim=-1)
    frames = torch.arange(log_probs.shape[0], device=log_probs.device)
    valid = frames[:, None] < lengths[None, :]
    kl = ((start.exp() * (start - log_probs)).sum(dim=-1) * valid).sum() / valid.sum()
    stats = {"lines": len(refs), "differing": int(differing), "mwer": float(main.detach()),
             "ctc": float(ctc.detach()), "kl": float(kl.detach())}
    return main + ctc_coef * ctc + kl_coef * kl, stats


def disable_randomness(model: torch.nn.Module) -> None:
    """Training mode, but with dropout, stochastic depth and SpecAugment off (SC-026-09).

    The attention module is put in evaluation mode too: it passes its dropout rate to PyTorch itself.
    """
    model.train()
    for module in model.modules():
        name = type(module).__name__
        if name.startswith("Dropout") or name in ("DropPath", "SpecAugment1D", "RoPEMultiheadSelfAttention"):
            module.eval()


class PostTrainer:
    """The frozen start model, the settings and the counts of one fine-tuning run."""

    def __init__(self, model: torch.nn.Module, chars: Sequence[str], *, mode: str = "mwer",
                 ctc_coef: float = 0.2, kl_coef: float = 0.05, nbest_k: int = 8, beam: int | None = None,
                 wer_weight: float = 0.0, samples: int = 8, seed: int = 0) -> None:
        """``model`` must hold the start weights."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.chars = list(chars)
        self.config = {"mode": mode, "ctc_coef": ctc_coef, "kl_coef": kl_coef, "nbest_k": nbest_k,
                       "beam": beam, "wer_weight": wer_weight, "samples": samples}
        self.start = copy.deepcopy(getattr(model, "_orig_mod", model)).eval().requires_grad_(False)
        self.generator = torch.Generator().manual_seed(seed)
        self.step = self.lines = self.differing = 0

    def prepare(self, model: torch.nn.Module) -> None:
        disable_randomness(model)

    def loss(self, model: Callable[..., Any], images: torch.Tensor, input_lengths: torch.Tensor,
             key_padding_mask: torch.Tensor | None, texts: Sequence[str]) -> tuple[torch.Tensor, dict]:
        kwargs = {} if key_padding_mask is None else {"key_padding_mask": key_padding_mask}
        logits = model(images, **kwargs)
        with torch.no_grad():
            start = self.start(images, **kwargs)
        loss, stats = post_train_loss(logits, start, input_lengths, list(texts), self.chars,
                                      generator=self.generator, **self.config)
        self.step += 1
        self.lines += stats["lines"]
        self.differing += stats["differing"]
        log.info("%s step %d: %d of %d lines have readings with different risks", self.config["mode"],
                 self.step, stats["differing"], stats["lines"])
        return loss, stats

    @property
    def differing_share(self) -> float:
        return self.differing / self.lines if self.lines else 0.0

    def should_stop(self, min_share: float, after_lines: int) -> bool:
        return self.lines >= after_lines and self.differing_share < min_share

    def state_dict(self) -> dict:
        return {"start": {k: v.detach().clone() for k, v in self.start.state_dict().items()},
                "config": dict(self.config), "chars": list(self.chars), "step": self.step, "lines": self.lines,
                "differing": self.differing, "rng": self.generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config or state["chars"] != self.chars:
            raise ValueError(f"the saved run has other settings: {state['config']} here {self.config}")
        self.start.load_state_dict(state["start"])
        self.generator.set_state(state["rng"].cpu())
        self.step, self.lines, self.differing = state["step"], state["lines"], state["differing"]
