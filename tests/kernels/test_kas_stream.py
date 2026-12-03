"""kas_head/stream.py (the CPU / no-Triton head): the step-mask rule, the fp64 path, and lab #1216.

Team 6 review. Run: PYTHONPATH=. python -m pytest -q tests/kernels/test_kas_stream.py"""
import pytest
import torch

from tests.helpers import kas_ref64, make_head, max_grad_rel, run_loss
from v5.kernels.kas_head import stream


def _cfg(dtype=torch.float32, cap=15.0):
    return stream.Config(softcap=cap, compute_dtype=dtype, compiled=False)


def test_keep_none_in_training_raises():
    """One dropout mask per optimizer step (27 Nov fused-CE bug, _dropout.py): v10 raises when no step mask is passed;
    stream drew a new mask on every call instead (two calls, two losses)."""
    head = make_head(257, 48).train()
    h, y = torch.randn(64, 48), torch.randint(0, 257, (64,))
    with pytest.raises(RuntimeError, match="step mask"):
        stream.kas_head_ce(head, h, y, _cfg())


def test_keep_passed_is_used_and_eval_needs_none():
    head = make_head(257, 48).train()
    h, y = torch.randn(64, 48), torch.randint(0, 257, (64,))
    keep = torch.rand(257) >= 0.05
    a = stream.kas_head_ce(head, h, y, _cfg(), keep=keep)
    b = stream.kas_head_ce(head, h, y, _cfg(), keep=keep)
    assert float(a) == float(b)
    head.eval()
    stream.kas_head_ce(head, h, y, _cfg())          # eval: no mask, no raise


@pytest.mark.parametrize("cap", [15.0, None])
def test_fp64_path_matches_fp64_reference(cap):
    """Lab #1216 (TSAI's follow-up to #1167): the per-token scale w / count is formed in the accumulation dtype; with an
    integer count it rounded to fp32 (about 3e-8 relative on the fp64 path). 3 valid tokens make 1/3 inexact in fp32."""
    head = make_head(300, 32, seed=1).double().eval()
    h0 = torch.randn(3, 32, dtype=torch.float64)
    y = torch.randint(0, 300, (3,))
    l_ref, g_ref = kas_ref64(head, h0, y, cap)
    l, g = run_loss(head, h0, lambda h: stream.kas_head_ce(head, h, y, _cfg(torch.float64, cap)))
    assert abs(float(l - l_ref)) < 1e-13 * abs(float(l_ref))
    assert max_grad_rel(g, g_ref) < 1e-12


def test_w_out_width_must_match_the_codec():
    """Lab #1216: W_out must be [d, C * 32] for the head's codec; a mismatch is a clear ValueError, not a view error."""
    head = make_head(64, 16).eval()
    head.W_out = torch.nn.Parameter(torch.randn(16, 64 * 32) * 0.02)       # V2 codec width, onehot8192 codec (C 256)
    with pytest.raises(ValueError, match="channels"):
        stream.kas_head_ce(head, torch.randn(4, 16), torch.randint(0, 64, (4,)), _cfg())


@pytest.mark.parametrize("N", [0, 1])
def test_empty_and_single_token(N):
    head = make_head(300, 32, seed=2).double().eval()
    h0 = torch.randn(N, 32, dtype=torch.float64)
    y = torch.randint(0, 300, (N,))
    l, g = run_loss(head, h0, lambda h: stream.kas_head_ce(head, h, y, _cfg(torch.float64)))
    if N == 0:
        assert float(l) == 0.0 and all(float(t.abs().max()) == 0.0 for t in g.values() if t.numel())
    else:
        l_ref, g_ref = kas_ref64(head, h0, y, 15.0)
        assert abs(float(l - l_ref)) < 1e-12 and max_grad_rel(g, g_ref) < 1e-10
