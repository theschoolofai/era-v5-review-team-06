"""Rule 14 check: after one forward and backward of the KAS head loss, list every trainable parameter whose gradient
is None or all zero, on the fast path (v10, CUDA) and the fallback (kas_stream). Both lists should be empty.

Run from the repository root:  PYTHONPATH=. python review/grad_coverage.py"""
import torch

from tests.helpers import make_head, to_device
from v5.kernels.kas_head import stream

dev = "cuda" if torch.cuda.is_available() else "cpu"
head = to_device(make_head(1000, 96, seed=9), dev).train()
keep = torch.rand(1000, device=dev) >= 0.05
h = torch.randn(300, 96, device=dev)
y = torch.randint(0, 1000, (300,), device=dev)
paths = [("stream (fallback)", lambda: stream.kas_head_ce(head, h, y, stream.Config(compiled=False), keep=keep))]
if dev == "cuda":
    from v5.kernels.kas_head import v10
    paths.insert(0, ("v10 (fast path)", lambda: v10.kas_head_ce(head, h, y, keep=keep)))
for name, loss in paths:
    for p in head.parameters():
        p.grad = None
    loss().backward()
    bad = [n for n, p in head.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max()) == 0)]
    print(f"{name}: params {[n for n, _ in head.named_parameters()]}, None or zero grads: {bad}")
