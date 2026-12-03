"""Gate tests for head_ce.py on the CPU path (kas_stream, fp32), review R02 gates as pytest tests.

Team 6 review: the earlier file had no test function and no assert (pytest collected nothing, exit 5; as a script it
exited 0 on GATES_FAIL). Each gate is now a test. Changes in what is checked:
  - ignore_index: the 2 Dec contract (head_ce.py docstring): -100 targets are skipped, all ignored gives loss 0 and zero
    gradients. The old gate expected -100 to raise and passed only because the call had no open head step.
  - the chunk sweep (7, 32, 100, 512) is gone: fused_kas_ce ignores `chunk`, so it ran the same code four times.
  - one mask per step is checked through the loss (equal to the head's own forward with the step mask), not by `is`.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_head_ce.py   (or: PYTHONPATH=. python tests/gates/test_head_ce.py)
"""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.model.embedding_head import KASCodec, KASHead  # noqa: E402
from v5.model.head_ce import fused_kas_ce  # noqa: E402

V, W, N, CAP = 257, 48, 100, 15.0


def _head(dropout=0.05):
    rng = np.random.default_rng(0)
    L = rng.integers(1, 33, size=V)
    rows = np.zeros((V, 32), dtype=np.uint8)
    for i, n in enumerate(L):
        rows[i, :n] = rng.integers(0, 256, size=n)
    torch.manual_seed(0)
    head = KASHead(torch.from_numpy(rows), torch.from_numpy(L), W, KASCodec.onehot8192(), tok_dropout=dropout).train()
    with torch.no_grad():
        head.unigram.normal_(0, 0.5)
        head.beta.uniform_(0.5, 1.5)
        head.tok_u.normal_(0, 0.1)
    return head


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(1)
    return torch.randn(N, W, generator=g) * 3, torch.randint(0, V, (N,), generator=g)


def _grads(head, h):
    return {**{n: p.grad.clone() for n, p in head.named_parameters()}, "h": h.grad.clone()}


def _run(head, h0, fn):
    for p in head.parameters():
        p.grad = None
    h = h0.clone().requires_grad_(True)
    loss = fn(h)
    loss.backward()
    return loss.detach(), _grads(head, h)


def _rel(a, b):
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


def _ref(head, y, cap):
    def f(h):
        z = head(h)
        return F.cross_entropy(cap * torch.tanh(z / cap) if cap else z, y, ignore_index=-100)
    return f


@pytest.mark.parametrize("cap", [CAP, 0.0])
def test_matches_head_forward_in_an_open_step(data, cap):
    """Loss and every gradient equal the plain head + CE under the same step mask (softcap 15 and no softcap)."""
    h0, y = data
    head = _head()
    with head.step(torch.Generator().manual_seed(2)):
        l_ref, g_ref = _run(head, h0, _ref(head, y, cap))
        l, g = _run(head, h0, lambda h: fused_kas_ce(head, h, y, cap))
    assert abs(float(l - l_ref)) < 1e-5
    for k in g_ref:
        assert _rel(g[k], g_ref[k]) < 1e-4, k


def test_training_without_an_open_step_raises(data):
    h0, y = data
    head = _head()
    with pytest.raises(RuntimeError, match="open head step"):
        fused_kas_ce(head, h0, y, CAP)


def test_one_mask_for_every_call_of_a_step(data):
    """4 accumulation steps x (NTP + 2 MTP calls) inside one step: every loss equals the first (one mask), and a new step
    draws a new mask."""
    h0, y = data
    head = _head()
    with head.step(torch.Generator().manual_seed(3)):
        losses = [float(fused_kas_ce(head, h0, y, CAP).detach()) for _ in range(12)]
    assert len(set(losses)) == 1
    with head.step(torch.Generator().manual_seed(4)):
        other = float(fused_kas_ce(head, h0, y, CAP).detach())
    assert other != losses[0]


def test_bf16_parameters_keep_bf16_grads_close_to_fp32(data):
    h0, y = data
    src = _head(dropout=0.0)
    hb = _head(dropout=0.0)
    hb.load_state_dict(src.state_dict())
    hb.to(torch.bfloat16)
    _, g32 = _run(src, h0, lambda h: fused_kas_ce(src, h, y, CAP))
    _, gb = _run(hb, h0, lambda h: fused_kas_ce(hb, h, y, CAP))
    assert hb.tok_c.grad.dtype == torch.bfloat16
    assert max(_rel(gb[k].float(), g32[k]) for k in g32 if k != "h") < 5e-2


def test_no_grad_gives_the_eval_loss(data):
    h0, y = data
    head = _head().eval()
    with torch.no_grad():
        lo = fused_kas_ce(head, h0, y, CAP)
        ref = F.cross_entropy(CAP * torch.tanh(head(h0) / CAP), y)
    assert abs(float(lo - ref)) < 1e-5


def test_ignore_index_skipped(data):
    """2 Dec contract: -100 rows are skipped; the mean is over the valid rows."""
    h0, y = data
    y = y.clone()
    y[::3] = -100
    head = _head()
    with head.step(torch.Generator().manual_seed(5)):
        l_ref, g_ref = _run(head, h0, _ref(head, y, CAP))
        l, g = _run(head, h0, lambda h: fused_kas_ce(head, h, y, CAP))
    assert abs(float(l - l_ref)) < 1e-5
    assert _rel(g["h"], g_ref["h"]) < 1e-4
    assert float(g["h"][::3].abs().max()) == 0.0


def test_all_targets_ignored_gives_zero_loss_and_zero_grads(data):
    h0, _ = data
    head = _head()
    with head.step(torch.Generator().manual_seed(6)):
        l, g = _run(head, h0, lambda h: fused_kas_ce(head, h, torch.full((N,), -100), CAP))
    assert float(l) == 0.0
    assert all(float(t.abs().max()) == 0.0 for t in g.values())


@pytest.mark.parametrize("bad", [V, -5])
def test_target_outside_vocab_raises(data, bad):
    h0, y = data
    y = y.clone()
    y[7] = bad
    head = _head().eval()
    with pytest.raises(ValueError):
        fused_kas_ce(head, h0, y, CAP)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
