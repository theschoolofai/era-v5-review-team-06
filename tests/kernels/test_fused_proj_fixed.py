"""triton_fused_proj.py and fixed_kernels.py: gradchecks of the autograd wrappers, the fused beta/gk projection with
and without a bias, and its bf16 backward.

Team 6 review: neither file had a test in this repository.
CPU: the FusedScatterFn gradcheck needs only torch; the two fused_multi_proj tests run on the CPU but need Triton
installed, because triton_fused_proj.py imports it. The beta/gk projection tests need CUDA.
Run: PYTHONPATH=. python -m pytest -q tests/kernels/test_fused_proj_fixed.py"""
import pytest
import torch

from tests.helpers import CUDA, rel, requires_cuda

from v5.kernels import fixed_kernels as fk  # plain torch: test_scatter_gradcheck_fp64 runs without Triton


def _fp():
    """triton_fused_proj imports triton at module level, so even its plain-torch wrapper (fused_multi_proj) needs
    Triton installed: skip only the tests that use it."""
    pytest.importorskip("triton")
    from v5.kernels import triton_fused_proj
    return triton_fused_proj

DEV = "cuda"


def test_multi_proj_gradcheck_fp64():
    """Sigmoid on splits 0 and 2, bias, a [3, 5, 8] input (CPU: the wrapper is plain torch; the import needs Triton)."""
    fp = _fp()
    x = torch.randn(3, 5, 8, dtype=torch.float64, requires_grad=True)
    W = torch.randn(12, 8, dtype=torch.float64, requires_grad=True)
    b = torch.randn(12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x_, w_, b_: fp.fused_multi_proj(x_, w_, (4, 5, 3), b_, (True, False, True)),
                                    (x, W, b))


def test_multi_proj_unused_output():
    fp = _fp()
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    W = torch.randn(12, 8, dtype=torch.float64, requires_grad=True)
    a, _, _ = fp.fused_multi_proj(x, W, (4, 5, 3), None, (True, False, True))
    a.sum().backward()
    assert bool(torch.isfinite(W.grad).all()) and float(W.grad[4:].abs().max()) == 0.0


def test_scatter_gradcheck_fp64():
    def orig(sorted_out, weights, ti, N):
        out = torch.zeros(N, sorted_out.shape[1], dtype=sorted_out.dtype, device=sorted_out.device)
        return out.index_add_(0, ti, sorted_out * weights[:, None].to(sorted_out.dtype))

    so = torch.randn(10, 6, dtype=torch.float64, requires_grad=True)
    w = torch.rand(10, dtype=torch.float64, requires_grad=True)
    ti = torch.randint(0, 4, (10,))
    assert torch.autograd.gradcheck(lambda s_, w_: fk.FusedScatterFn.apply(s_, w_, ti, 4, orig, False), (so, w))


def _beta_gk_ref(x, W, b, n):
    bb = None if b is None else b[:n]
    bg = None if b is None else b[n:]
    return torch.sigmoid(torch.nn.functional.linear(x, W[:n], bb)), torch.nn.functional.linear(x, W[n:], bg)


@requires_cuda
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 1e-2), (torch.float32, 1e-5)])
def test_beta_gk_projection(with_bias, dtype, tol):
    fp = _fp()
    """fp32 inputs must be fp32 products (tl.dot defaults to TF32); a bias is optional, as FusedBetaGkFn assumes."""
    g = torch.Generator(device=DEV).manual_seed(0)
    x = torch.randn(2, 37, 256, device=DEV, generator=g).to(dtype)
    W = (torch.randn(96, 256, device=DEV, generator=g) * 0.05).to(dtype)
    b = torch.randn(96, device=DEV, generator=g).to(dtype) if with_bias else None
    beta, gk = fp.fused_beta_gk_proj_triton(x, W, b, 32)
    rb, rg = _beta_gk_ref(x.double(), W.double(), None if b is None else b.double(), 32)
    assert rel(beta, rb) < tol and rel(gk, rg) < tol


@requires_cuda
def test_beta_gk_backward_bf16():
    fp = _fp()
    g = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(2, 17, 128, device=DEV, generator=g).to(torch.bfloat16).requires_grad_(True)
    W = (torch.randn(64, 128, device=DEV, generator=g) * 0.05).to(torch.bfloat16).requires_grad_(True)
    b = torch.randn(64, device=DEV, generator=g).to(torch.bfloat16).requires_grad_(True)
    beta, gk = fk.FusedBetaGkFn.apply(x, W, b, 16, fp.fused_beta_gk_proj_triton)
    gb, gg = torch.randn_like(beta), torch.randn_like(gk)
    ((beta.float() * gb.float()).sum() + (gk.float() * gg.float()).sum()).backward()
    x2, W2, b2 = [t.detach().double().requires_grad_(True) for t in (x, W, b)]
    rb, rg = _beta_gk_ref(x2, W2, b2, 16)
    ((rb * gb.double()).sum() + (rg * gg.double()).sum()).backward()
    assert rel(x.grad, x2.grad) < 1e-2 and rel(W.grad, W2.grad) < 1e-2 and rel(b.grad, b2.grad) < 1e-2
