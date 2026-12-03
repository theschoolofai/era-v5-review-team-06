"""Shared pieces for the Team 6 review tests: a seeded KAS head, an fp64 reference for it, a CUDA skip marker and a
fresh-process runner (for the two-process determinism checks and for cases that can fault the CUDA context).

Run from the repository root: PYTHONPATH=. python -m pytest -q tests/"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import triton  # noqa: F401
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

CUDA = torch.cuda.is_available() and HAS_TRITON
requires_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU and Triton")


def free_gib() -> float:
    return torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0.0


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| / max |b| in float64."""
    return float((a.double() - b.double()).abs().max() / (b.double().abs().max() + 1e-30))


# ------------------------------------------------------------------ KAS head

def make_head(V: int, W: int, *, seed: int = 0, dropout: float = 0.05, maxlen: int = 32):
    """A KASHead over V random byte rows (lengths 1..maxlen), with non-trivial unigram, beta and tok_u."""
    from v5.model.embedding_head import KASCodec, KASHead
    rng = np.random.default_rng(seed)
    L = rng.integers(1, maxlen + 1, size=V)
    rows = np.zeros((V, 32), dtype=np.uint8)
    for i, n in enumerate(L):
        rows[i, :n] = rng.integers(0, 256, size=n)
    torch.manual_seed(seed)
    head = KASHead(torch.from_numpy(rows), torch.from_numpy(L), W, KASCodec.onehot8192(), tok_dropout=dropout)
    with torch.no_grad():
        head.unigram.normal_(0, 0.5)
        head.beta.uniform_(0.5, 1.5)
        head.tok_u.normal_(0, 0.1)
    return head


def to_device(head, device):
    """A standalone KASHead does not own its codec (KAS does), so .to() leaves codec.G behind: move both."""
    head.to(device)
    head.codec.to(device)
    return head


def kas_logits64(head, h):
    """KASHead.forward in float64 (the head itself always computes in fp32), eval mode: no row dropout."""
    C = head.codec.C
    ps = (h.double() @ head.W_out.double()).reshape(-1, C, 32)
    bs = torch.einsum("ncp,bc->npb", ps, head.codec.G.double())
    sc = torch.nn.functional.embedding_bag(head.indices, bs.flatten(1).t().contiguous(), head.offsets, mode="sum",
                                           per_sample_weights=head.scales.double(), include_last_offset=True).t()
    return (sc * head.beta.double()[head.lengths] + head.unigram.double()
            + (h.double() @ head.tok_c.double().t()) @ head.tok_u.double().t())


def kas_ref64(head, h0, y, cap):
    """(loss, {param: grad, 'h': grad}) of the fp64 reference: mean softcapped CE, ignore_index -100."""
    for p in head.parameters():
        p.grad = None
    h = h0.detach().double().requires_grad_(True)
    z = kas_logits64(head, h)
    zc = cap * torch.tanh(z / cap) if cap else z
    loss = torch.nn.functional.cross_entropy(zc, y, ignore_index=-100)
    loss.backward()
    return loss.detach(), {**{n: p.grad.detach().clone() for n, p in head.named_parameters()}, "h": h.grad.detach().clone()}


def run_loss(head, h0, fn):
    """(loss, grads) of fn(h) for a fresh leaf h."""
    for p in head.parameters():
        p.grad = None
    h = h0.detach().clone().requires_grad_(True)
    loss = fn(h)
    loss.backward()
    return loss.detach(), {**{n: p.grad.detach().clone() for n, p in head.named_parameters()}, "h": h.grad.detach().clone()}


def max_grad_rel(g, g_ref) -> float:
    return max(rel(g[k], g_ref[k]) for k in g_ref)


# ------------------------------------------------------------------ fresh processes

def run_fresh(module: str, *args: str, timeout: int = 900) -> dict:
    """Run `python -m <module> <args>` in a new process from the repo root; it prints one JSON line last."""
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=timeout)
    lines = [l for l in r.stdout.strip().splitlines() if l.startswith("{")]
    if r.returncode != 0 or not lines:
        return {"returncode": r.returncode, "error": (r.stderr or r.stdout)[-600:]}
    return json.loads(lines[-1])


def sha256_of(*tensors) -> str:
    import hashlib
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
