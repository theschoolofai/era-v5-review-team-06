"""triton_sparse_attn_v2.py against a float64 gather reference: shapes, masks, a negative index, SPLIT_K, and a
bit-equal backward in two processes.

Team 6 review: the kernel had no test in this repository. One rule for invalid entries everywhere: a selected index is
used only when mask > 0.5 and 0 <= index < T_kv (the inverse index for dK/dV already drops index < 0; the forward and
dQ kernels did not). Run: PYTHONPATH=. python -m pytest -q tests/gpu/test_sparse_attn.py"""
import sys

import pytest
import torch

from tests.helpers import CUDA, rel, requires_cuda, run_fresh, sha256_of

pytestmark = requires_cuda
DEV = "cuda"
if CUDA:
    from v5.kernels import triton_sparse_attn_v2 as sa


def reference(q, k, v, idx, mask, scale):
    """float64: out[b, t, h] = softmax over the valid selected keys; a row with none gives 0."""
    q, k, v = q.double(), k.double(), v.double()
    B, T, H, D = q.shape
    Tkv = k.shape[1]
    valid = (mask > 0.5) & (idx >= 0) & (idx < Tkv)
    ic = idx.clamp(0, Tkv - 1)
    bi = torch.arange(B, device=q.device)[:, None, None, None]
    hi = torch.arange(H, device=q.device)[None, :, None, None]
    ks = k.permute(0, 2, 1, 3)[bi, hi, ic]
    vs = v.permute(0, 2, 1, 3)[bi, hi, ic]
    s = torch.einsum("bhtd,bhtkd->bhtk", q.permute(0, 2, 1, 3), ks) * scale
    p = torch.softmax(s.masked_fill(~valid, float("-inf")), -1).nan_to_num(0.0)
    return torch.einsum("bhtk,bhtkd->bhtd", p, vs).permute(0, 2, 1, 3)


def make(B=2, T=200, H=3, D=64, ksel=48, Tkv=None, dtype=torch.bfloat16, seed=0, causal=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    Tkv = T if Tkv is None else Tkv
    q = torch.randn(B, T, H, D, device=DEV, generator=g).to(dtype)
    k = torch.randn(B, Tkv, H, D, device=DEV, generator=g).to(dtype)
    v = torch.randn(B, Tkv, H, D, device=DEV, generator=g).to(dtype)
    if causal:              # ksel distinct keys at or before each query; fewer valid ones while t < ksel
        r = torch.rand(B, H, T, Tkv, device=DEV, generator=g)
        r = r.masked_fill(torch.arange(Tkv, device=DEV)[None, None, None] > torch.arange(T, device=DEV)[None, None, :, None], 2.0)
        idx = r.argsort(-1)[..., :ksel]
        mask = (torch.gather(r, -1, idx) <= 1.0).float()
    else:
        idx = torch.randint(0, max(Tkv, 1), (B, H, T, ksel), device=DEV, generator=g)
        mask = torch.ones(B, H, T, ksel, device=DEV) if Tkv else torch.zeros(B, H, T, ksel, device=DEV)
    go = torch.randn(B, T, H, D, device=DEV, generator=g).to(dtype)
    return q, k, v, idx, mask, go


def fwd_bwd(fn, q, k, v, idx, mask, go):
    q, k, v = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    o = fn(q, k, v, idx, mask, q.shape[-1] ** -0.5)
    o.backward(go)
    return o.detach(), q.grad, k.grad, v.grad


def _check(case, tol):
    got = fwd_bwd(sa.triton_sparse_attention_v2, *case)
    q, k, v, idx, mask, go = case
    ref = fwd_bwd(reference, q.double(), k.double(), v.double(), idx, mask, go.double())
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, ref):
        if b.numel() and float(b.abs().max()) > 0:
            assert rel(a, b) < tol, name
        else:
            assert float(a.abs().max()) < 1e-5 if a.numel() else True, name


SHAPES = {"causal": {}, "odd_D_and_k": {"D": 72, "ksel": 37}, "length_one": {"T": 1, "ksel": 1},
          "Tkv_not_T": {"T": 64, "Tkv": 300, "causal": False}}


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_matches_fp64_reference(name, dtype, tol):
    _check(make(dtype=dtype, **SHAPES[name]), tol)


def test_negative_index_is_not_selected():
    """index -1 with mask 1: the forward and dQ read the K/V row before position 0; dK/dV skip it."""
    q, k, v, idx, mask, go = make(B=1, T=64, H=1, D=32, ksel=8, causal=False, dtype=torch.float32, seed=1)
    idx[0, 0, 10, 3] = -1
    mask[0, 0, 10, 3] = 1.0
    _check((q, k, v, idx, mask, go), 1e-5)


def test_index_past_kv_is_not_selected():
    q, k, v, idx, mask, go = make(B=1, T=64, H=1, D=32, ksel=8, causal=False, dtype=torch.float32, seed=2)
    idx[0, 0, 5, 0] = 64
    _check((q, k, v, idx, mask, go), 1e-5)


def test_fully_masked_row_gives_zero_output_and_grads():
    q, k, v, idx, mask, go = make(B=1, T=32, H=2, D=32, ksel=8, causal=False, dtype=torch.float32, seed=3)
    mask[0, :, 5] = 0.0
    o, dq, dk, dv = fwd_bwd(sa.triton_sparse_attention_v2, q, k, v, idx, mask, go)
    assert float(o[0, 5].abs().max()) == 0.0 and float(dq[0, 5].abs().max()) == 0.0
    assert bool(torch.isfinite(dk).all() and torch.isfinite(dv).all())
    _check((q, k, v, idx, mask, go), 1e-5)


def test_duplicate_index_counts_twice():
    q, k, v, idx, mask, go = make(B=1, T=32, H=1, D=32, ksel=8, causal=False, dtype=torch.float32, seed=4)
    idx[0, 0, :, 1] = idx[0, 0, :, 0]
    _check((q, k, v, idx, mask, go), 1e-5)


@pytest.mark.parametrize("split_k", [1, 4, 16])
def test_split_k_settings_agree(split_k):
    case = make(B=1, T=256, H=2, D=64, ksel=32, dtype=torch.float32, seed=5)
    old = sa.SPLIT_K_SETTING[0]
    sa.SPLIT_K_SETTING[0] = split_k
    try:
        _check(case, 1e-5)
    finally:
        sa.SPLIT_K_SETTING[0] = old


def _grad_hash():
    torch.manual_seed(0)
    got = fwd_bwd(sa.triton_sparse_attention_v2, *make(B=2, T=1024, H=4, D=128, ksel=64, seed=6))
    return {"sha256": sha256_of(*got)}


def test_bit_equal_in_two_processes():
    a = run_fresh("tests.gpu.test_sparse_attn", "--hash")
    b = run_fresh("tests.gpu.test_sparse_attn", "--hash")
    assert "sha256" in a, a
    assert a == b


if __name__ == "__main__" and sys.argv[1:] == ["--hash"]:
    import json
    print(json.dumps(_grad_hash()))
