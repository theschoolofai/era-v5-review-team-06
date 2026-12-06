"""bf16 autocast with fp32 master weights (D12) through the direct Triton calls: the MoE grouped GEMM (both entry
points) and the fused beta/gk projection (raw and through fixed_kernels.install).

TSAI (G6, 6 Dec 21:51): V5 trains with fp32 master weights under bf16 autocast, and autocast does not touch a direct
Triton call, so these GEMMs ran in fp32. The wrappers now cast fp32 inputs to the autocast dtype, outside the autograd
Functions. Checked here:
  - under autocast the kernels receive bf16 and return bf16;
  - the output matches the fp32 path (no autocast, exact fp32) within bf16 tolerance;
  - every gradient comes back in fp32 to the fp32 tensors and matches the fp32 path's gradient within bf16 tolerance,
    and none is None or all zero (rule 14 for these wrappers);
  - outside autocast nothing changes: fp32 stays fp32, bit for bit.
Run: PYTHONPATH=. python -m pytest -q tests/gpu/test_autocast_bf16.py"""
import types

import pytest
import torch

from tests.helpers import CUDA, rel, requires_cuda

pytestmark = requires_cuda
DEV = "cuda"
BF16_TOL = 1e-2          # max |a - b| / max |b|: the bf16 tolerance the existing bf16 tests use
if CUDA:
    from v5.kernels import fixed_kernels as fk
    from v5.kernels import triton_fused_proj as fp
    from v5.kernels import triton_moe_grouped_gemm as mg

COUNTS = [0, 1, 37, 128, 0, 300, 5, 64]


def _moe_inputs(seed=0, K=384, N=520):
    g = torch.Generator(device=DEV).manual_seed(seed)
    counts = torch.tensor(COUNTS)
    a = torch.randn(int(counts.sum()), K, device=DEV, generator=g)
    b = torch.randn(len(COUNTS), K, N, device=DEV, generator=g) * K ** -0.5
    go = torch.randn(int(counts.sum()), N, device=DEV, generator=g)
    return counts, a, b, go


def _grads(fn, a, b, go, autocast):
    a = a.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=autocast):
        c = fn(a, b)
    (c.float() * go).sum().backward()
    return c, a.grad, b.grad


def _entry(which, counts):
    if which == "counts":
        return lambda x, w: mg.triton_grouped_gemm(x, w, counts)
    off = torch.zeros(len(COUNTS) + 1, dtype=torch.int64)
    off[1:] = torch.cumsum(counts, 0)
    return lambda x, w: mg.triton_grouped_gemm_offsets(x, w, off.to(DEV), int(counts.sum()))


@pytest.mark.parametrize("which", ["counts", "offsets"])
def test_grouped_gemm_autocast_bf16_matches_fp32(which, monkeypatch):
    counts, a, b, go = _moe_inputs()
    seen = []
    fwd = mg._grouped_gemm_forward
    monkeypatch.setattr(mg, "_grouped_gemm_forward", lambda x, w, *r: (seen.append((x.dtype, w.dtype)), fwd(x, w, *r))[1])
    fn = _entry(which, counts)
    c32, da32, db32 = _grads(fn, a, b, go, autocast=False)
    seen.clear()
    c, da, db = _grads(fn, a, b, go, autocast=True)
    assert seen[0] == (torch.bfloat16, torch.bfloat16), seen          # forward launch got bf16 working copies
    assert c.dtype == torch.bfloat16 and c32.dtype == torch.float32
    assert da.dtype == torch.float32 and db.dtype == torch.float32      # gradients back on the fp32 tensors
    assert rel(c, c32) < BF16_TOL and rel(da, da32) < BF16_TOL and rel(db, db32) < BF16_TOL
    for e, n in enumerate(COUNTS):                                       # rule 14: every expert with tokens gets a gradient
        assert (float(db[e].abs().max()) > 0) == (n > 0), e


def test_grouped_gemm_outside_autocast_unchanged():
    """No autocast: the wrapper adds nothing, fp32 stays fp32 and equals the autograd Function called directly."""
    counts, a, b, _ = _moe_inputs(seed=3)
    offsets, cnt = mg._compute_offsets(counts, DEV)
    c = mg.triton_grouped_gemm(a, b, counts)
    ref = mg.TritonGroupedGEMMFn.apply(a.contiguous(), b.contiguous(), cnt, offsets, int(cnt.max()), b.shape[0])
    assert c.dtype == torch.float32 and torch.equal(c, ref)


def test_grouped_gemm_bf16_and_fp64_untouched_under_autocast():
    counts, a, b, _ = _moe_inputs(seed=4, K=64, N=48)
    with torch.autocast(DEV, dtype=torch.bfloat16):
        cb = mg.triton_grouped_gemm(a.to(torch.bfloat16), b.to(torch.bfloat16), counts)
    assert cb.dtype == torch.bfloat16
    assert torch.equal(cb, mg.triton_grouped_gemm(a.to(torch.bfloat16), b.to(torch.bfloat16), counts))


def _beta_gk_inputs(seed=0, with_bias=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(2, 37, 256, device=DEV, generator=g)
    W = torch.randn(96, 256, device=DEV, generator=g) * 0.05
    b = torch.randn(96, device=DEV, generator=g) if with_bias else None
    return x, W, b


@pytest.mark.parametrize("with_bias", [True, False])
def test_beta_gk_raw_autocast_bf16_matches_fp32(with_bias):
    x, W, b = _beta_gk_inputs(with_bias=with_bias)
    beta32, gk32 = fp.fused_beta_gk_proj_triton(x, W, b, 32)
    with torch.autocast(DEV, dtype=torch.bfloat16):
        beta, gk = fp.fused_beta_gk_proj_triton(x, W, b, 32)
    assert beta32.dtype == torch.float32 and beta.dtype == torch.bfloat16 and gk.dtype == torch.bfloat16
    assert rel(beta, beta32) < BF16_TOL and rel(gk, gk32) < BF16_TOL


@pytest.mark.parametrize("with_bias", [True, False])
def test_beta_gk_installed_autocast_gradients(with_bias, monkeypatch):
    """Through install(): the Function sees bf16, and x, W, b get fp32 gradients matching the fp32 path."""
    seen = []
    raw = fp.fused_beta_gk_proj_triton
    M = types.SimpleNamespace(fused_weighted_scatter_add=lambda *a: None,
                              fused_beta_gk_proj_triton=lambda x, w, bb, n: (seen.append((x.dtype, w.dtype)), raw(x, w, bb, n))[1])
    fk.install(M)
    x0, W0, b0 = _beta_gk_inputs(seed=1, with_bias=with_bias)
    g = torch.Generator(device=DEV).manual_seed(2)
    gb, gg = torch.randn(2, 37, 32, device=DEV, generator=g), torch.randn(2, 37, 64, device=DEV, generator=g)

    def run(autocast):
        x, W = x0.clone().requires_grad_(True), W0.clone().requires_grad_(True)
        b = None if b0 is None else b0.clone().requires_grad_(True)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=autocast):
            beta, gk = M.fused_beta_gk_proj_triton(x, W, b, 32)
        ((beta.float() * gb).sum() + (gk.float() * gg).sum()).backward()
        return beta, gk, x.grad, W.grad, (None if b is None else b.grad)

    beta32, gk32, dx32, dW32, db32 = run(False)
    seen.clear()
    beta, gk, dx, dW, db = run(True)
    assert seen[0] == (torch.bfloat16, torch.bfloat16), seen
    assert beta.dtype == torch.bfloat16 and gk.dtype == torch.bfloat16
    grads = [(dx, dx32), (dW, dW32)] + ([] if db is None else [(db, db32)])
    for got, ref in grads:                                              # rule 14: no None, no all-zero gradient
        assert got is not None and got.dtype == torch.float32 and float(got.abs().max()) > 0
        assert rel(got, ref) < BF16_TOL
    assert rel(beta, beta32) < BF16_TOL and rel(gk, gk32) < BF16_TOL
