"""triton_cross_entropy.py (FusedLinearCrossEntropyLoss) against a float64 linear + softcap + CE reference.

Team 6 review: the kernel had no test in this repository. Cases: V a multiple of the 8192 block and not, softcap on and
off, targets outside the vocabulary, eval under no_grad, a second backward, all targets ignored, no rows, bf16 over many
chunks (uneven last chunk, ignored targets), the bf16 weight-gradient accumulation across chunks, and bit-equal
results in two processes.
Run: PYTHONPATH=. python -m pytest -q tests/gpu/test_cross_entropy.py"""
import sys

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import CUDA, rel, requires_cuda, run_fresh, sha256_of

pytestmark = requires_cuda
DEV = "cuda"
if CUDA:
    from v5.kernels.triton_cross_entropy import FusedLinearCrossEntropyLoss


@pytest.fixture(autouse=True)
def _release_cached_memory():
    """The float64 references here reserve over 1 GiB (logits [4097, 50257]). Hand it back after each test, so the
    two-process tests in other files, which start a fresh CUDA process, find the memory free."""
    yield
    torch.cuda.empty_cache()


def _ref(h, W, y, cap):
    z = h.double() @ W.double().t()
    if cap:
        z = cap * torch.tanh(z / cap)
    return F.cross_entropy(z, y, ignore_index=-100)


def _both(h, W, y, cap):
    """(loss, dh, dW) of the kernel and of the fp64 reference."""
    out = []
    for fn, dt in ((lambda a, b: FusedLinearCrossEntropyLoss(softcap=cap)(a, b, y), None),
                   (lambda a, b: _ref(a, b, y, cap), torch.float64)):
        a = (h.to(dt) if dt else h).detach().clone().requires_grad_(True)
        b = (W.to(dt) if dt else W).detach().clone().requires_grad_(True)
        loss = fn(a, b)
        loss.backward()
        out.append((loss.detach(), a.grad, b.grad))
    return out


@pytest.mark.parametrize("V", [8192, 50257])
@pytest.mark.parametrize("cap", [0.0, 15.0])
def test_fp32_matches_fp64(V, cap):
    g = torch.Generator(device=DEV).manual_seed(0)
    h = torch.randn(256, 64, device=DEV, generator=g)
    W = torch.randn(V, 64, device=DEV, generator=g) * 0.1
    y = torch.randint(0, V, (256,), device=DEV, generator=g)
    (l, dh, dW), (l64, dh64, dW64) = _both(h, W, y, cap)
    assert abs(float(l.double() - l64)) < 1e-5
    assert rel(dh, dh64) < 1e-5 and rel(dW, dW64) < 1e-5


@pytest.mark.parametrize("V", [50257, 65537])
def test_softcap_padding_adds_no_mass(V):
    """V not a multiple of the block: padded columns load -inf, and the softcap turned them into -cap (each adds
    exp(-cap - m) to the sum). Logits near -14 make the padding visible; at normal logits the bias is about 1e-7."""
    N, H = 64, 64
    h = torch.ones(N, H, device=DEV)
    W = torch.full((V, H), -14.0 / H, device=DEV)
    W[: V // 2] += torch.randn(V // 2, H, device=DEV) * 1e-3
    y = torch.randint(0, V, (N,), device=DEV)
    loss = FusedLinearCrossEntropyLoss(softcap=15.0)(h, W, y)
    assert abs(float(loss.double() - _ref(h, W, y, 15.0))) < 1e-5


@pytest.mark.parametrize("bad", [1000, -3])
def test_target_outside_vocab_raises(bad):
    V = 1000
    h, W = torch.randn(4, 32, device=DEV), torch.randn(V, 32, device=DEV)
    y = torch.tensor([0, 1, bad, 2], device=DEV)
    with pytest.raises(ValueError):
        FusedLinearCrossEntropyLoss()(h, W, y)


def test_no_grad_eval_builds_no_weight_gradient():
    """A parameter keeps requires_grad=True under torch.no_grad(): the forward must not build grad_weight then."""
    V, H, N = 65536, 1024, 2048
    W = torch.nn.Parameter(torch.randn(V, H, device=DEV, dtype=torch.bfloat16) * 0.03)
    h = torch.randn(N, H, device=DEV, dtype=torch.bfloat16)
    y = torch.randint(0, V, (N,), device=DEV)
    fn = FusedLinearCrossEntropyLoss(softcap=15.0)
    peaks = []
    for w in (W, W.detach()):
        with torch.no_grad():
            fn(h, w, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            lw = fn(h, w, y)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - base)
        assert not lw.requires_grad
    assert peaks[0] - peaks[1] < 0.1 * W.numel() * W.element_size()


def test_second_backward_gives_the_same_gradient():
    """backward scaled the saved gradients in place, so a retained graph could not be backpropagated twice."""
    V, H, N = 1000, 32, 16
    W = torch.randn(V, H, device=DEV, requires_grad=True)
    h = torch.randn(N, H, device=DEV, requires_grad=True)
    y = torch.randint(0, V, (N,), device=DEV)
    loss = FusedLinearCrossEntropyLoss()(h, W, y) * 2.0
    loss.backward(retain_graph=True)
    g1 = h.grad.clone()
    h.grad = None
    loss.backward()
    assert torch.equal(h.grad, g1)


def test_all_ignored_and_no_rows():
    V, H = 1000, 32
    W = torch.randn(V, H, device=DEV, requires_grad=True)
    for N in (8, 0):
        h = torch.randn(N, H, device=DEV, requires_grad=True)
        loss = FusedLinearCrossEntropyLoss()(h, W, torch.full((N,), -100, device=DEV))
        loss.backward()
        assert float(loss) == 0.0
        assert float(W.grad.abs().max()) == 0.0
        W.grad = None


def _bf16_case(N, V, H, seed=0):
    """bf16 hidden states and head, 25% ignored targets, and rows 256..511 all ignored (one whole chunk at 256 rows)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    h = torch.randn(N, H, device=DEV, generator=g).bfloat16()
    W = (torch.randn(V, H, device=DEV, generator=g) * 0.05).bfloat16()
    y = torch.randint(0, V, (N,), device=DEV, generator=g)
    y[torch.rand(N, device=DEV, generator=g) < 0.25] = -100
    y[256:512] = -100
    return h, W, y


def _bf16_vs_fp64(h, W, y, cap, rows_per_chunk):
    """(loss rel error, dh rel error, dW rel error, dh of the kernel) with max_chunk_gb set so the kernel runs
    rows_per_chunk rows per chunk (a power of 2: _fused_linear_ce_forward rounds the chunk down to one)."""
    gb = rows_per_chunk * W.shape[0] * h.element_size() / 2**30
    a, b = h.clone().requires_grad_(True), W.clone().requires_grad_(True)
    loss = FusedLinearCrossEntropyLoss(softcap=cap, max_chunk_gb=gb)(a, b, y)
    loss.backward()
    a64, b64 = h.double().requires_grad_(True), W.double().requires_grad_(True)
    l64 = _ref(a64, b64, y, cap)
    l64.backward()
    return (abs(float(loss.detach().double() - l64)) / abs(float(l64)), rel(a.grad, a64.grad), rel(b.grad, b64.grad),
            a.grad)


@pytest.mark.parametrize("V, cap", [(8192, 0.0), (50257, 15.0)])
def test_bf16_multi_chunk_matches_fp64(V, cap):
    """bf16 over 17 chunks of 256 rows (N 4097: the last chunk has 1 row; rows 256..511 are a fully ignored chunk)
    against the float64 reference: loss, hidden-state and weight gradients. Measured on one local GPU (3 seeds,
    2 to 257 chunks): loss 3.4e-6 relative, dh up to 3.9e-2, dW up to 1.4e-2. The bounds leave about 1.3x to 2x."""
    h, W, y = _bf16_case(4097, V, 256)
    l_err, dh_err, dw_err, dh = _bf16_vs_fp64(h, W, y, cap, 256)
    assert l_err < 2e-5
    assert dh_err < 5e-2
    assert dw_err < 3e-2
    assert float(dh[y == -100].abs().max()) == 0.0  # ignored rows, including the fully ignored chunk


@pytest.mark.xfail(strict=True, reason="grad_weight is accumulated in bf16 across chunks (dtype audit, section 4). "
                   "Measured dW error vs float64 at V 8192, N 4096 (3 seeds): 5.4e-3 in 1 chunk, 1.3e-2 in 64 "
                   "chunks; an fp32 accumulator gives 4.2e-3 to 4.4e-3 at any chunk count (7.2e-3 after the final "
                   "bf16 cast). Proposal for TSAI; remove this mark when the kernel accumulates in fp32.")
def test_bf16_weight_gradient_error_does_not_grow_with_chunk_count():
    """N 4096, a power of two, so 8192 rows per chunk is really one chunk. The kernel caps the chunk at N and rounds
    it down to a power of two, so N 4097 would run as [4096, 1] (@TharunSivamani, PR #1)."""
    h, W, y = _bf16_case(4096, 8192, 256)
    one = _bf16_vs_fp64(h, W, y, 0.0, 8192)[2]   # one chunk of 4096
    many = _bf16_vs_fp64(h, W, y, 0.0, 64)[2]    # 64 chunks of 64
    assert many <= 1.25 * one


def _grad_hash() -> dict:
    """bf16 with softcap 15 over 17 chunks of 256 rows: sha256 of the loss, dh and dW."""
    h, W, y = _bf16_case(4097, 50257, 256)
    a, b = h.clone().requires_grad_(True), W.clone().requires_grad_(True)
    loss = FusedLinearCrossEntropyLoss(softcap=15.0, max_chunk_gb=256 * 50257 * 2 / 2**30)(a, b, y)
    loss.backward()
    torch.cuda.synchronize()
    return {"sha256": sha256_of(loss.detach(), a.grad, b.grad)}


def test_bit_equal_in_two_processes():
    """Rule 15: the same inputs give a bit-equal loss and gradients in two fresh processes."""
    a = run_fresh("tests.gpu.test_cross_entropy", "--hash")
    b = run_fresh("tests.gpu.test_cross_entropy", "--hash")
    assert "sha256" in a, a
    assert a == b


if __name__ == "__main__" and sys.argv[1:] == ["--hash"]:
    import json
    print(json.dumps(_grad_hash()))
