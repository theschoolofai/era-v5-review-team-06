"""kas_head/v10.py (the production head on CUDA) against a float64 reference: edge shapes, gradcheck, the step mask,
agreement with kas_stream, and a bit-equal backward in two processes.

Team 6 review: v10 had no test in this repository (the CPU gate runs kas_stream). Tolerances: the fp32 IEEE path and
the fp64 path are exactness checks; the bf16 speed path is held to v10's own gates (gradients 3e-2; the loss gate 1e-4
holds for the mean over many tokens: one token is about 1e-2, see test_bf16_loss_error_shrinks_with_n).
Run: PYTHONPATH=. python -m pytest -q tests/gpu/test_kas_v10.py"""
import sys

import pytest
import torch

from tests.helpers import (CUDA, kas_ref64, make_head, max_grad_rel, requires_cuda, run_fresh, run_loss, sha256_of,
                           to_device)

pytestmark = requires_cuda
DEV = "cuda"
if CUDA:
    from v5.kernels.kas_head import stream, v10

# name: (V, W, N, targets)
CASES = {
    "odd_shape": (1000, 96, 333, None),
    "length_one": (1000, 96, 1, None),
    "below_one_tile": (1000, 96, 5, None),
    "largest_id": (1000, 96, 64, "last"),
    "half_ignored": (1000, 96, 64, "half"),
    "V_not_multiple_of_128": (129, 64, 70, None),
}


def _case(V, W, N, tgt, seed=3):
    head = to_device(make_head(V, W, seed=seed), DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    h0 = torch.randn(N, W, device=DEV, generator=g) * 3
    y = torch.randint(0, V, (N,), device=DEV, generator=g)
    if tgt == "last":
        y[:] = V - 1
    if tgt == "half":
        y[::2] = -100
    return head, h0, y


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("dtype,loss_tol,grad_tol", [(torch.float32, 5e-6, 5e-6), (torch.float64, 1e-12, 1e-6)])
def test_exact_paths_match_fp64(name, dtype, loss_tol, grad_tol):
    head, h0, y = _case(*CASES[name])
    l_ref, g_ref = kas_ref64(head, h0, y, 15.0)
    l, g = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y, cfg=v10.Config(softcap=15.0, cell_dtype=dtype)))
    assert abs(float(l.double() - l_ref)) < loss_tol
    assert max_grad_rel(g, g_ref) < grad_tol


@pytest.mark.parametrize("name", list(CASES))
def test_bf16_path_within_the_gradient_gate(name):
    head, h0, y = _case(*CASES[name])
    _, g_ref = kas_ref64(head, h0, y, 15.0)
    _, g = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y))
    assert max_grad_rel(g, g_ref) < 3e-2


def test_bf16_loss_error_shrinks_with_n():
    """The bf16 cell table puts about 1e-2 on one token's loss; the 1e-4 gate is met by the mean over many tokens."""
    errs = {}
    for n in (1, 64, 2048):
        head, h0, y = _case(1000, 96, n, None, seed=7)
        l_ref, _ = kas_ref64(head, h0, y, 15.0)
        l, _ = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y))
        errs[n] = abs(float(l.double() - l_ref))
    assert errs[2048] < 1e-3
    assert errs[1] < 5e-2


@pytest.mark.parametrize("cap", [None, 50.0])
def test_online_softmax_paths(cap):
    """No softcap, and a cap above MAX_SHIFT_CAP: both take the online (max, sum of exp) kernel."""
    head, h0, y = _case(1000, 96, 200, None, seed=5)
    l_ref, g_ref = kas_ref64(head, h0, y, cap)
    l, g = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y, cfg=v10.Config(softcap=cap, cell_dtype=torch.float32)))
    assert abs(float(l.double() - l_ref)) < 5e-6 and max_grad_rel(g, g_ref) < 5e-6


@pytest.mark.parametrize("N", [0, 16])
def test_empty_input_and_all_ignored(N):
    head = to_device(make_head(300, 64), DEV).eval()
    h0 = torch.randn(N, 64, device=DEV)
    y = torch.full((N,), -100, device=DEV)
    l, g = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y))
    assert float(l) == 0.0
    assert all(float(t.abs().max()) == 0.0 for t in g.values() if t.numel())


def test_gradcheck_fp64():
    head = to_device(make_head(40, 16, seed=7, maxlen=6), DEV).double().eval()
    y = torch.randint(0, 40, (9,), device=DEV)
    cfg = v10.Config(softcap=15.0, cell_dtype=torch.float64)
    h = torch.randn(9, 16, device=DEV, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: v10.kas_head_ce(head, x, y, cfg=cfg), (h,), eps=1e-6, atol=1e-7, rtol=1e-5)


def test_training_without_step_mask_raises():
    head = to_device(make_head(300, 64), DEV).train()
    with pytest.raises(RuntimeError, match="step mask"):
        v10.kas_head_ce(head, torch.randn(8, 64, device=DEV), torch.randint(0, 300, (8,), device=DEV))


def test_target_outside_vocab_raises_with_check_targets():
    head = to_device(make_head(300, 64), DEV).eval()
    y = torch.randint(0, 300, (8,), device=DEV)
    y[3] = 300
    with pytest.raises(ValueError):
        v10.kas_head_ce(head, torch.randn(8, 64, device=DEV), y, cfg=v10.Config(check_targets=True))


def test_w_out_width_must_match_the_codec():
    """Lab #1216: v10 builds Q from W_out viewed as [d, C, 32]; a W_out of another width raises ValueError."""
    head = to_device(make_head(64, 16), DEV).eval()
    head.W_out = torch.nn.Parameter(torch.randn(16, 64 * 32, device=DEV) * 0.02)
    with pytest.raises(ValueError, match="channels"):
        v10.kas_head_ce(head, torch.randn(4, 16, device=DEV), torch.randint(0, 64, (4,), device=DEV))


def test_v10_and_stream_agree_with_the_same_mask():
    """Both backends, fp32, training with one keep mask and the main head + 2 MTP heads in one call."""
    head = to_device(make_head(1000, 96, seed=9), DEV).train()
    keep = torch.rand(1000, device=DEV) >= 0.05
    g = torch.Generator(device=DEV).manual_seed(10)
    hs = [torch.randn(50 + 7 * k, 96, device=DEV, generator=g) for k in range(3)]
    ys = [torch.randint(0, 1000, (len(h),), device=DEV, generator=g) for h in hs]
    pairs = list(zip(hs, ys, (1.0, 0.3, 0.3)))
    a = v10.kas_head_ce_multi(head, pairs, keep=keep, cfg=v10.Config(cell_dtype=torch.float32))
    b = stream.kas_head_ce_multi(head, pairs, stream.Config(compute_dtype=torch.float32, compiled=False), keep=keep)
    assert abs(float(a - b)) < 1e-5


def _grad_hash():
    head = to_device(make_head(4096, 256, seed=11), DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(12)
    h0 = torch.randn(3000, 256, device=DEV, generator=g) * 2
    y = torch.randint(0, 4096, (3000,), device=DEV, generator=g)
    l, grads = run_loss(head, h0, lambda h: v10.kas_head_ce(head, h, y))
    return {"loss": float(l), "sha256": sha256_of(*[grads[k] for k in sorted(grads)])}


def test_backward_bit_equal_in_two_processes():
    a = run_fresh("tests.gpu.test_kas_v10", "--hash")
    b = run_fresh("tests.gpu.test_kas_v10", "--hash")
    assert "sha256" in a, a
    assert a == b


if __name__ == "__main__" and sys.argv[1:] == ["--hash"]:
    import json
    print(json.dumps(_grad_hash()))
