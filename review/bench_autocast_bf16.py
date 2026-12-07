"""Speed of the autocast change: fp32 master weights under bf16 autocast (D12), forward + backward.

"before" imports the kernel files as they are at BASE (the review head this change is stacked on): the wrappers pass
the fp32 tensors through, so the kernels run in fp32. "after" imports the working tree: the wrappers cast to bf16.
Each timing is the mean of N_ITERS CUDA-event-timed calls after N_WARMUP calls; peak_GiB is the peak allocated memory
above what was allocated before the timed calls. Every shape is a required CLI value, no default (the
recorded run used the shapes of the GPU check on review PR #1: 8 experts, K 4,096, N 1,536, 16,384 tokens); --tokens
must be a multiple of --experts, so every row has an expert. The JSON records no device name.

Run from the repository root:  PYTHONPATH=. python review/bench_autocast_bf16.py --out review/bench_autocast_bf16.json \
    --experts 8 --k 4096 --n 1536 --tokens 16384 --n-sigmoid 32
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types

import torch

BASE = "7896fa7"
N_WARMUP, N_ITERS = 3, 10
DEV = "cuda"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def base_module(path: str, name: str):
    """The file at BASE as a module (at BASE the kernel files import only torch and triton)."""
    src = subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    tmp = os.path.join(tempfile.mkdtemp(), name + ".py")
    with open(tmp, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timeit(fn):
    for _ in range(N_WARMUP):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(N_ITERS):
        fn()
    e.record()
    torch.cuda.synchronize()
    return {"ms": round(s.elapsed_time(e) / N_ITERS, 3),
            "peak_GiB": round((torch.cuda.max_memory_allocated() - base) / 2**30, 3)}


def moe(a_, E, K, N, tokens):
    from v5.kernels import triton_moe_grouped_gemm as after
    before = base_module("v5/kernels/triton_moe_grouped_gemm.py", "moe_base")
    counts = torch.full((E,), tokens // E, dtype=torch.int64)
    a = torch.randn(tokens, K, device=DEV, requires_grad=True)                     # fp32 activations
    b = (torch.randn(E, K, N, device=DEV) * K ** -0.5).requires_grad_(True)         # fp32 master weights
    out = {}
    for tag, mod in (("before", before), ("after", after)):
        def step():
            with torch.autocast(DEV, dtype=torch.bfloat16):
                c = mod.triton_grouped_gemm(a, b, counts)
            c.float().sum().backward()
        out[tag] = timeit(step)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out[tag]["out_dtype"] = str(mod.triton_grouped_gemm(a, b, counts).dtype)
    return out


def beta_gk(a_, D, N_out, n_sigmoid, tokens):
    from v5.kernels import fixed_kernels as fk_after
    from v5.kernels import triton_fused_proj as fp_after
    fp_before = base_module("v5/kernels/triton_fused_proj.py", "proj_base")
    fk_before = base_module("v5/kernels/fixed_kernels.py", "fixed_base")
    x = torch.randn(1, tokens, D, device=DEV, requires_grad=True)
    W = (torch.randn(N_out, D, device=DEV) * D ** -0.5).requires_grad_(True)
    b = torch.zeros(N_out, device=DEV, requires_grad=True)
    out = {}
    for tag, fp, fk in (("before", fp_before, fk_before), ("after", fp_after, fk_after)):
        M = fk.install(types.SimpleNamespace(fused_weighted_scatter_add=None, fused_beta_gk_proj_triton=fp.fused_beta_gk_proj_triton))

        def step():
            with torch.autocast(DEV, dtype=torch.bfloat16):
                beta, gk = M.fused_beta_gk_proj_triton(x, W, b, n_sigmoid)
            (beta.float().sum() + gk.float().sum()).backward()
        out[tag] = timeit(step)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out[tag]["out_dtype"] = str(M.fused_beta_gk_proj_triton(x, W, b, n_sigmoid)[0].dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", type=int, required=True); ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--n-sigmoid", type=int, required=True)
    a = ap.parse_args()
    if a.experts <= 0 or a.tokens <= 0 or a.tokens % a.experts:   # equal counts: no trailing rows without an expert
        ap.error(f"--tokens {a.tokens} must be a positive multiple of --experts {a.experts}")
    torch.manual_seed(0)
    res = {"base": BASE, "torch": torch.__version__, "gpu_total_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
           "shapes": {"experts": a.experts, "K": a.k, "N": a.n, "tokens": a.tokens, "beta_gk_D": a.k, "beta_gk_N_out": a.n,
                      "n_sigmoid": a.n_sigmoid},
           "setting": "fp32 master weights and fp32 activations under torch.autocast(cuda, bfloat16); forward + backward",
           "moe_grouped_gemm": moe(a, a.experts, a.k, a.n, a.tokens),
           "beta_gk_installed": beta_gk(a, a.k, a.n, a.n_sigmoid, a.tokens)}
    for k in ("moe_grouped_gemm", "beta_gk_installed"):
        r = res[k]
        r["speedup"] = round(r["before"]["ms"] / r["after"]["ms"], 2)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
