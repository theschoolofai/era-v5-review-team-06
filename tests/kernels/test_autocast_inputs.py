"""v5/kernels/_autocast.py: the autocast rule for direct Triton calls, on the CPU (CPU autocast, plain torch).

Under autocast an fp32 tensor becomes a working copy in the autocast dtype, and its gradient comes back in fp32
through the cast. Everything else passes through as the same object: bf16 / fp16 inputs, fp64 (gradcheck paths),
integer tensors, None, and every call outside autocast.
Run: PYTHONPATH=. python -m pytest -q tests/kernels/test_autocast_inputs.py"""
import torch

from v5.kernels._autocast import autocast_inputs


def test_no_autocast_returns_the_same_objects():
    x, w = torch.randn(3, 4), torch.randn(4, 5)
    a, b = autocast_inputs(x, w)
    assert a is x and b is w


def test_fp32_becomes_the_autocast_dtype():
    x, w = torch.randn(3, 4), torch.randn(4, 5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a, b = autocast_inputs(x, w)
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert torch.equal(a, x.to(torch.bfloat16)) and torch.equal(b, w.to(torch.bfloat16))


def test_other_dtypes_and_none_pass_through():
    h, d, i = torch.randn(2, 2).half(), torch.randn(2, 2, dtype=torch.float64), torch.arange(4)
    bf = torch.randn(2, 2).to(torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = autocast_inputs(h, d, i, bf, None)
    assert out[0] is h and out[1] is d and out[2] is i and out[3] is bf and out[4] is None


def test_gradient_reaches_the_fp32_master_in_fp32():
    """The cast is a plain .to(): the fp32 master weight gets an fp32 gradient, as nn.Linear's weight does."""
    w = torch.randn(4, 5, requires_grad=True)
    x = torch.randn(3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        xb, wb = autocast_inputs(x, w)
        y = xb @ wb
    y.float().sum().backward()
    assert w.grad is not None and w.grad.dtype == torch.float32
    expected = (x.to(torch.bfloat16).float().t() @ torch.ones(3, 5)).to(torch.bfloat16).float()
    assert torch.allclose(w.grad, expected, rtol=1e-2, atol=1e-2)


def test_autocast_for_another_device_type_does_not_cast():
    """Autocast on CUDA does not touch a CPU tensor: the rule uses the tensor's own device type, as torch does."""
    x = torch.randn(2, 3)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        (a,) = autocast_inputs(x)
    assert a is x
