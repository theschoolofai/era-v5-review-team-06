"""triton_moe_grouped_gemm.py against a float64 per-expert reference: empty experts and inputs, fp32 precision, the
offsets variant with its documented bound, expert offsets past 2^31 elements, and bit-equal output and gradients in
two processes.

Team 6 review: the kernel had no test in this repository. The 2^31 cases run in a fresh process (an illegal memory
access poisons the CUDA context for every later test) and skip when the GPU has too little free memory.
Run: PYTHONPATH=. python -m pytest -q tests/gpu/test_moe_grouped_gemm.py"""
import sys

import pytest
import torch

from tests.helpers import CUDA, free_gib, rel, requires_cuda, run_fresh, sha256_of

pytestmark = requires_cuda
DEV = "cuda"
if CUDA:
    from v5.kernels import triton_moe_grouped_gemm as mg


def _ref(a, b, counts):
    """float64 output, da, db for an upstream gradient go (autograd through per-expert matmuls)."""
    return mg.pytorch_grouped_gemm_simple(a, b, counts)


def _run(fn, a, b, counts, go):
    a = a.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    c = fn(a, b)
    c.backward(go)
    return c.detach(), a.grad, b.grad


@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 1e-2), (torch.float32, 1e-5)])
def test_matches_fp64_with_empty_experts(dtype, tol):
    """fp32 inputs must be fp32 products (tl.dot defaults to TF32 on fp32: about 8e-4 relative)."""
    g = torch.Generator(device=DEV).manual_seed(0)
    E, K, N = 8, 384, 520
    counts = torch.tensor([0, 1, 37, 128, 0, 300, 5, 64])
    a = torch.randn(int(counts.sum()), K, device=DEV, generator=g).to(dtype)
    b = (torch.randn(E, K, N, device=DEV, generator=g) * K ** -0.5).to(dtype)
    go = torch.randn(int(counts.sum()), N, device=DEV, generator=g).to(dtype)
    c, da, db = _run(lambda x, w: mg.triton_grouped_gemm(x, w, counts), a, b, counts, go)
    c64, da64, db64 = _run(lambda x, w: _ref(x, w, counts), a.double(), b.double(), counts, go.double())
    assert rel(c, c64) < tol and rel(da, da64) < tol and rel(db, db64) < tol
    assert float(db[0].abs().max()) == 0.0 and float(db[4].abs().max()) == 0.0


def test_no_tokens():
    E, K, N = 4, 64, 32
    a = torch.zeros(0, K, device=DEV, requires_grad=True)
    b = torch.randn(E, K, N, device=DEV, requires_grad=True)
    c = mg.triton_grouped_gemm(a, b, torch.zeros(E, dtype=torch.int64))
    c.sum().backward()
    assert c.shape == (0, N) and float(b.grad.abs().max()) == 0.0


def test_offsets_variant_equals_counts_variant():
    g = torch.Generator(device=DEV).manual_seed(1)
    counts = torch.tensor([3, 0, 70, 9])
    a = torch.randn(82, 128, device=DEV, generator=g, dtype=torch.bfloat16)
    b = torch.randn(4, 128, 96, device=DEV, generator=g, dtype=torch.bfloat16)
    offs, _ = mg._compute_offsets(counts, DEV)
    assert torch.equal(mg.triton_grouped_gemm(a, b, counts), mg.triton_grouped_gemm_offsets(a, b, offs, 82))


def test_offsets_variant_with_the_token_count_as_bound():
    """The documented use: bound >= max per-expert count (the token count), here with one expert holding almost all
    tokens. A smaller bound is a caller error the kernel cannot see without a host sync (docstring)."""
    g = torch.Generator(device=DEV).manual_seed(2)
    counts = torch.tensor([300, 2, 0, 1])
    a = torch.randn(303, 64, device=DEV, generator=g)
    b = torch.randn(4, 64, 48, device=DEV, generator=g)
    offs, _ = mg._compute_offsets(counts, DEV)
    c = mg.triton_grouped_gemm_offsets(a, b, offs, 303)
    assert rel(c, _ref(a.double(), b.double(), counts)) < 1e-5


def _overflow(which: str) -> dict:
    """E 33 x K 8192 x N 8192 = 2.21e9 elements (> 2^31 - 1); tokens only in the last expert."""
    E, K, N, M = 33, 8192, 8192, 16
    g = torch.Generator(device=DEV).manual_seed(3)
    a = torch.randn(M, K, device=DEV, generator=g, dtype=torch.bfloat16)
    counts = torch.zeros(E, dtype=torch.int64)
    counts[-1] = M
    offs, _ = mg._compute_offsets(counts, DEV)
    if which == "fwd":
        b = torch.zeros(E, K, N, device=DEV, dtype=torch.bfloat16)
        b[-1].normal_(0, K ** -0.5, generator=g)
        c = mg.triton_grouped_gemm(a, b, counts)
        ref = a.double() @ b[-1].double()
    else:
        go = torch.randn(M, N, device=DEV, generator=g, dtype=torch.bfloat16)
        db = mg._grouped_gemm_dweight(a, go, offs, E, K, N, M, torch.bfloat16)
        c, ref = db[-1], a.double().t() @ go.double()
    torch.cuda.synchronize()
    return {"rel": rel(c, ref)}


@pytest.mark.skipif(not CUDA or free_gib() < 6.0, reason="needs about 5 GB of free GPU memory")
@pytest.mark.parametrize("which", ["fwd", "dweight"])
def test_expert_offsets_past_2_31_elements(which):
    out = run_fresh("tests.gpu.test_moe_grouped_gemm", "--overflow", which)
    assert "rel" in out, out
    assert out["rel"] < 1e-2


def _grad_hash() -> dict:
    """bf16 forward and backward with uneven counts and an empty expert: sha256 of the output, da and db."""
    g = torch.Generator(device=DEV).manual_seed(4)
    counts = torch.tensor([700, 0, 13, 311, 1, 999, 64, 0])
    a = torch.randn(int(counts.sum()), 1024, device=DEV, generator=g, dtype=torch.bfloat16)
    b = torch.randn(8, 1024, 704, device=DEV, generator=g, dtype=torch.bfloat16) * 0.03
    go = torch.randn(a.shape[0], 704, device=DEV, generator=g, dtype=torch.bfloat16)
    got = _run(lambda x, w: mg.triton_grouped_gemm(x, w, counts), a, b, counts, go)
    torch.cuda.synchronize()
    return {"sha256": sha256_of(*got)}


def test_bit_equal_in_two_processes():
    """Rule 15: the same inputs give bit-equal output and gradients in two fresh processes."""
    a = run_fresh("tests.gpu.test_moe_grouped_gemm", "--hash")
    b = run_fresh("tests.gpu.test_moe_grouped_gemm", "--hash")
    assert "sha256" in a, a
    assert a == b


if __name__ == "__main__" and sys.argv[1:2] == ["--overflow"]:
    import json
    print(json.dumps(_overflow(sys.argv[2])))
if __name__ == "__main__" and sys.argv[1:] == ["--hash"]:
    import json
    print(json.dumps(_grad_hash()))
