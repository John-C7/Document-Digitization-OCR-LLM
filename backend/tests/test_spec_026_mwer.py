"""Spec 026: MWER fine-tuning. Tiny CTC problems checked against full enumeration; no downloads."""
from __future__ import annotations

import itertools
import logging
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models")]

import rl_ctc  # noqa: E402

CHARS = ["a", "b"]  # classes 1 and 2; 0 is blank
T, C = 4, 3
REF = "ab"


def _collapse(path):
    return tuple(c for i, c in enumerate(path) if c and (i == 0 or c != path[i - 1]))


def _string_probs(log_probs):
    """{labels: probability} of one (T, C) line, by enumerating every frame path."""
    out: dict = {}
    for path in itertools.product(range(log_probs.shape[1]), repeat=log_probs.shape[0]):
        p = torch.stack([log_probs[t, c] for t, c in enumerate(path)]).sum().exp()
        key = _collapse(path)
        out[key] = out.get(key, 0) + p
    return out


def _text(labels):
    return "".join(CHARS[i - 1] for i in labels)


def _logits(seed=0, t=T, b=1):
    torch.manual_seed(seed)
    return torch.randn(t, b, C, dtype=torch.float64, requires_grad=True)


def _expected_risk(logits, ref=REF):
    probs = _string_probs(logits.log_softmax(-1)[:, 0])
    return sum(p * rl_ctc.risk(_text(s), ref) for s, p in probs.items())


def test_SC_026_01_nbest_matches_enumeration_and_stays_feasible():
    for seed in range(5):
        log_probs = _logits(seed).log_softmax(-1).detach()[:, 0]
        exact = sorted(_string_probs(log_probs).items(), key=lambda kv: -float(kv[1]))
        got = rl_ctc.nbest(log_probs, T, k=6, beam=200)
        assert got == [s for s, _ in exact[:6]]
    log_probs = _logits(1, t=8).log_softmax(-1).detach()[:, 0]
    short = rl_ctc.nbest(log_probs, 2, k=20, beam=50)
    assert len(short) == len(set(short)) and all(rl_ctc.min_frames(s) <= 2 for s in short)
    assert len(rl_ctc.nbest(log_probs, 8, k=3, beam=4)) == 3


def test_SC_026_02_sequence_log_probs_are_exact():
    log_probs = _logits(2).log_softmax(-1)
    probs = _string_probs(log_probs[:, 0])
    candidates = [list(probs)]
    got = rl_ctc.sequence_log_probs(log_probs, torch.tensor([T]), candidates)
    assert got.shape == (1, len(probs))
    for i, s in enumerate(probs):
        assert math.isclose(float(got[0, i].detach()), math.log(float(probs[s])), abs_tol=1e-9), s


def test_SC_026_02_gradient_matches_full_enumeration():
    for seed in range(3):
        logits = _logits(seed)
        strings = list(_string_probs(logits.log_softmax(-1)[:, 0]))
        risks = [[rl_ctc.risk(_text(s), REF) for s in strings]]
        loss = rl_ctc.mwer_loss(logits.log_softmax(-1), torch.tensor([T]), [strings], risks)
        (got,) = torch.autograd.grad(loss, logits)
        (want,) = torch.autograd.grad(_expected_risk(logits), logits)
        assert torch.allclose(got, want, atol=1e-9)
        assert want.abs().max() > 1e-3


def test_SC_026_02_lines_of_a_batch_are_averaged():
    logits = _logits(0, t=6, b=2)
    lengths = torch.tensor([4, 6])
    candidates = [[(1,), (2,), (1, 2)]] * 2
    risks = [[0.5, 1.0, 0.0]] * 2
    both = rl_ctc.mwer_loss(logits.log_softmax(-1), lengths, candidates, risks)
    alone = [rl_ctc.mwer_loss(logits[: int(lengths[i]), i:i + 1].log_softmax(-1), lengths[i:i + 1],
                              candidates[i:i + 1], risks[i:i + 1]) for i in range(2)]
    assert torch.allclose(both, sum(alone) / 2)
    (grad,) = torch.autograd.grad(both, logits)
    assert not grad[4:, 0].abs().max() > 1e-12


def test_SC_026_03_duplicates_and_infeasible_candidates_are_removed():
    logits = _logits(0)
    log_probs, lengths = logits.log_softmax(-1), torch.tensor([T])
    plain = rl_ctc.mwer_loss(log_probs, lengths, [[(1,), (2,)]], [[0.5, 1.0]])
    noisy = rl_ctc.mwer_loss(log_probs, lengths, [[(1,), (2,), (1,), (1, 1, 1), (2, 1, 2, 1, 2)]],
                             [[0.5, 1.0, 0.5, 9.0, 9.0]])
    assert torch.allclose(plain, noisy)
    (grad,) = torch.autograd.grad(noisy, logits)
    assert torch.isfinite(grad).all()
    scores = rl_ctc.sequence_log_probs(log_probs, lengths, [[(1, 1, 1), (1,)]])
    assert scores[0, 0] == float("-inf") and torch.isfinite(scores[0, 1])
    # the empty reading is a candidate like any other
    empty = rl_ctc.sequence_log_probs(log_probs, lengths, [[()]])
    assert math.isclose(float(empty[0, 0]), float(log_probs[:, 0, 0].sum()), abs_tol=1e-9)


def test_SC_026_04_equal_risks_give_zero_gradient():
    logits = _logits(0, b=2)
    candidates = [[(1,), (2,), (1, 2)], [(1,)]]
    loss = rl_ctc.mwer_loss(logits.log_softmax(-1), torch.tensor([T, T]), candidates, [[0.1, 0.1, 0.1], [0.7]])
    (grad,) = torch.autograd.grad(loss, logits)
    assert float(loss) == 0.0 and not grad.any()


def test_SC_026_05_expected_risk_falls_on_a_toy_problem():
    logits = _logits(3)
    candidates = [list(_string_probs(logits.log_softmax(-1)[:, 0]))]
    risks = [[rl_ctc.risk(_text(s), REF) for s in candidates[0]]]
    before = float(_expected_risk(logits))
    opt = torch.optim.SGD([logits], lr=0.5)
    for _ in range(40):
        opt.zero_grad()
        rl_ctc.mwer_loss(logits.log_softmax(-1), torch.tensor([T]), candidates, risks).backward()
        opt.step()
    assert float(_expected_risk(logits)) < 0.5 * before


def test_SC_026_06_risk_is_the_character_error_rate():
    assert rl_ctc.risk("abcd", "abcd") == 0.0
    assert rl_ctc.risk("abXd", "abcd") == rl_ctc.risk("abCd", "abcd") == rl_ctc.risk("ab.d", "abcd") == 0.25
    assert rl_ctc.risk("the cat", "the bat") == pytest.approx(1 / 7)
    assert rl_ctc.risk("the cat", "the bat", wer_weight=0.5) == pytest.approx(1 / 7 + 0.5 * 0.5)
    assert rl_ctc.risk("ab", "") == 2.0


def test_SC_026_07_share_of_differing_lines_is_logged_and_can_stop(caplog):
    torch.manual_seed(0)
    model = torch.nn.Linear(C, C)
    trainer = rl_ctc.PostTrainer(model, CHARS, nbest_k=4)
    x = torch.randn(T, 2, C)
    with caplog.at_level(logging.INFO, logger=rl_ctc.log.name):
        _, stats = trainer.loss(_Frames(model), x, torch.tensor([T, T]), None, [REF, "b"])
    assert stats["lines"] == 2 and stats["differing"] == 2 and "2 of 2" in caplog.text
    assert trainer.differing_share == 1.0
    assert not trainer.should_stop(min_share=0.5, after_lines=2)
    trainer.lines += 8
    assert trainer.should_stop(min_share=0.5, after_lines=10)
    assert not trainer.should_stop(min_share=0.5, after_lines=11)


class _Frames(torch.nn.Module):
    """A per-frame linear 'line model' on (T, B, C) inputs."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x)


def test_SC_026_08_loss_has_ctc_and_kl_terms_and_ignores_padding():
    torch.manual_seed(0)
    logits = torch.randn(6, 2, C, dtype=torch.float64, requires_grad=True)
    start = torch.randn(6, 2, C, dtype=torch.float64)
    lengths, refs = torch.tensor([4, 6]), [REF, "ba"]
    parts = {}
    for name, ctc, kl in (("mwer", 0.0, 0.0), ("ctc", 1.0, 0.0), ("kl", 0.0, 1.0), ("all", 0.2, 0.05)):
        parts[name], _ = rl_ctc.post_train_loss(logits, start, lengths, refs, CHARS, ctc_coef=ctc, kl_coef=kl)
    want_ctc = torch.nn.functional.ctc_loss(logits.log_softmax(-1), torch.tensor([1, 2, 2, 1]), lengths,
                                            torch.tensor([2, 2]))
    assert torch.allclose(parts["ctc"] - parts["mwer"], want_ctc)
    p, q = start.log_softmax(-1), logits.log_softmax(-1)
    frame = (p.exp() * (p - q)).sum(-1)
    assert torch.allclose(parts["kl"] - parts["mwer"], (frame[:4, 0].sum() + frame[:, 1].sum()) / 10)
    assert torch.allclose(parts["all"], parts["mwer"] + 0.2 * (parts["ctc"] - parts["mwer"])
                          + 0.05 * (parts["kl"] - parts["mwer"]))
    junk = logits.detach().clone()
    junk[4:, 0] = 50.0
    again, _ = rl_ctc.post_train_loss(junk, start, lengths, refs, CHARS, ctc_coef=0.2, kl_coef=0.05)
    assert torch.allclose(again, parts["all"])


def _v4():
    import train_htr

    torch.manual_seed(0)
    cls, _ = train_htr._get_v4_model_classes()
    return cls(num_classes=train_htr.NUM_CLASSES, d_model=32, nhead=4, num_layers=3, dim_feedforward=64,
               dropout=0.5, drop_path=0.5), train_htr.FULL_ASCII_CHARS


def test_SC_026_09_dropout_droppath_and_specaugment_are_off():
    model, chars = _v4()
    trainer = rl_ctc.PostTrainer(model, chars)
    model.train()
    trainer.prepare(model)
    assert model.training
    for m in model.modules():
        if type(m).__name__ in ("Dropout", "Dropout2d", "DropPath", "SpecAugment1D", "RoPEMultiheadSelfAttention"):
            assert not m.training, type(m).__name__
    x, mask = torch.rand(2, 1, 64, 96) - 0.5, torch.zeros(2, 24, dtype=torch.bool)
    first = model(x, key_padding_mask=mask)
    assert torch.equal(first, model(x, key_padding_mask=mask))
    assert torch.allclose(first, trainer.start(x, key_padding_mask=mask))
    loss, stats = trainer.loss(model, x, torch.tensor([24, 24]), mask, ["ab", "c d"])
    loss.backward()
    assert torch.isfinite(loss) and stats["kl"] == pytest.approx(0.0, abs=1e-6)
    assert not any(p.requires_grad for p in trainer.start.parameters())


def _toy_run(mode, steps, save_at=None):
    torch.manual_seed(1)
    batches = [torch.randn(T, 2, C) for _ in range(steps)]
    model = _Frames(torch.nn.Linear(C, C))
    kwargs = {"mode": mode, "nbest_k": 4, "samples": 4, "seed": 5}
    trainer = rl_ctc.PostTrainer(model, CHARS, **kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    for i, x in enumerate(batches):
        if i == save_at:
            saved = (model.state_dict(), opt.state_dict(), trainer.state_dict())
            import copy

            saved = copy.deepcopy(saved)
            torch.manual_seed(999)  # a new process
            model = _Frames(torch.nn.Linear(C, C))
            trainer = rl_ctc.PostTrainer(model, CHARS, **kwargs)
            opt = torch.optim.AdamW(model.parameters(), lr=0.05)
            model.load_state_dict(saved[0])
            opt.load_state_dict(saved[1])
            trainer.load_state_dict(saved[2])
        opt.zero_grad()
        loss, _ = trainer.loss(model, x, torch.tensor([T, T]), None, [REF, "b"])
        loss.backward()
        opt.step()
    return model.layer.weight.detach(), trainer


@pytest.mark.parametrize("mode", ["mwer", "scst"])
def test_SC_026_10_resumed_run_continues_the_same_run(mode):
    whole, a = _toy_run(mode, 6)
    resumed, b = _toy_run(mode, 6, save_at=3)
    assert torch.equal(whole, resumed)
    assert (a.step, a.lines, a.differing) == (b.step, b.lines, b.differing)
    assert torch.equal(a.start.layer.weight, b.start.layer.weight)
    other = rl_ctc.PostTrainer(_Frames(torch.nn.Linear(C, C)), CHARS, mode=mode, kl_coef=0.5)
    with pytest.raises(ValueError, match="settings"):
        other.load_state_dict(a.state_dict())


def test_SC_026_11_scst_gradient_approaches_the_expected_risk_gradient():
    logits = _logits(4)
    (want,) = torch.autograd.grad(_expected_risk(logits), logits)
    generator = torch.Generator().manual_seed(0)
    loss, differing = rl_ctc.scst_loss(logits.log_softmax(-1), torch.tensor([T]),
                                       lambda i, labels: rl_ctc.risk(_text(labels), REF),
                                       samples=40_000, generator=generator)
    (got,) = torch.autograd.grad(loss, logits)
    assert differing == 1
    assert torch.allclose(got, want, atol=0.02) and want.abs().max() > 0.05
