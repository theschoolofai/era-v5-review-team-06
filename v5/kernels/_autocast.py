"""Autocast rule for direct Triton calls (TSAI, G6 6 Dec 21:51; D12: fp32 master weights, bf16 autocast compute).

torch.autocast rewrites PyTorch ops such as linear and matmul, not a direct Triton launch. The V4 callers of the MoE
grouped GEMM and the fused beta/gk projection cast the activations to the weights' dtype, so with fp32 master weights
those GEMMs ran in fp32 while every nn.Linear around them ran in bf16. autocast_inputs applies the matmul rule by hand:
when autocast is on for a tensor's device type, an fp32 tensor becomes a working copy in the autocast dtype.

The cast is a plain Tensor.to(), outside the autograd Functions, so autograd sends each gradient back through it and
the fp32 master weight receives an fp32 gradient, as it does for nn.Linear under autocast. fp64 (gradcheck paths),
bf16 / fp16 inputs, integer tensors, None, and every call outside autocast pass through unchanged.
No Triton import here, so the rule is testable on CPU.
"""
import torch


def autocast_inputs(*tensors):
    """Return the tensors, with each fp32 tensor cast to the autocast dtype of its device type when autocast is on."""
    out = []
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
            dev = t.device.type
            if torch.is_autocast_enabled(dev):
                t = t.to(torch.get_autocast_dtype(dev))
        out.append(t)
    return tuple(out)
