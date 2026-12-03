"""Team 6 review: speed and memory of the reviewed kernels on one local GPU, before and after the review's fixes.

"before" imports each kernel file as it is at the review base commit (git show BASE:<file>), "after" imports the
working tree. Each timing is the mean of N_ITERS CUDA-event-timed calls after N_WARMUP calls; "peak_GiB" is the peak
allocated memory above what was allocated before the timed calls. Shapes are local test shapes, not the production
configuration. The JSON records the GPU's total memory only, no device name.

Run from the repository root:  PYTHONPATH=. python review/profile_kernels.py  [--out review/profile_local_gpu.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import torch
import triton

BASE = "2355f72"
N_WARMUP, N_ITERS = 3, 10
DEV = "cuda"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def base_module(path: str, name: str):
    """The file at BASE as a module (the kernel files import only torch and triton)."""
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


def spills(*kernels):
    out = {}
    for kern in kernels:
        fn = kern
        while not hasattr(fn, "device_caches") and hasattr(fn, "fn"):   # an Autotuner wraps the JITFunction
            fn = fn.fn
        for cache in getattr(fn, "device_caches", {}).values():
            for c in cache[0].values():
                out[fn.__name__] = {"n_regs": c.n_regs, "n_spills": c.n_spills}
    return out


# ------------------------------------------------------------------ sparse attention

def sparse_attention():
    from v5.kernels import triton_sparse_attn_v2 as sa
    B, T, H, D, ksel = 1, 4096, 16, 128, 64
    g = torch.Generator(device=DEV).manual_seed(5)
    q, k, v, go = [torch.randn(B, T, H, D, device=DEV, generator=g, dtype=torch.bfloat16) for _ in range(4)]
    r = torch.rand(B, H, T, T, device=DEV, generator=g)
    r = r.masked_fill(torch.arange(T, device=DEV)[None, None, None] > torch.arange(T, device=DEV)[None, None, :, None], 2.0)
    idx = r.argsort(-1)[..., :ksel]
    mask = (torch.gather(r, -1, idx) <= 1.0).float()
    del r
    sc = D ** -0.5
    qq, kk, vv = [t.detach().requires_grad_(True) for t in (q, k, v)]
    res = {"shape": {"B": B, "T": T, "H": H, "D": D, "k_sel": ksel, "dtype": "bf16"}}
    res["fwd"] = timeit(lambda: sa.triton_sparse_attention_v2(q, k, v, idx, mask, sc))
    old = sa.SPLIT_K_SETTING[0]
    for sk in (16, 4, 1):
        sa.SPLIT_K_SETTING[0] = sk
        res[f"fwd_bwd_split_k_{sk}"] = timeit(lambda: sa.triton_sparse_attention_v2(qq, kk, vv, idx, mask, sc).backward(go))
    sa.SPLIT_K_SETTING[0] = old
    res["split_k_default"] = old
    qs, ks, vs = [t.detach().transpose(1, 2).contiguous().requires_grad_(True) for t in (q, k, v)]
    gs = go.transpose(1, 2).contiguous()
    res["sdpa_dense_causal_fwd_bwd"] = timeit(
        lambda: torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=True).backward(gs))
    res["note"] = "SDPA is a reference point only: dense causal reads T/2 keys per query on average, sparse reads k_sel."
    res["register_spills"] = spills(sa._sparse_attn_fwd_kernel, sa._sparse_attn_bwd_dq_kernel,
                                    sa._sparse_attn_bwd_dkdv_keymajor_splitk_kernel)
    return res


# ------------------------------------------------------------------ MoE grouped GEMM

def moe():
    from v5.kernels import triton_moe_grouped_gemm as after
    before = base_module("v5/kernels/triton_moe_grouped_gemm.py", "moe_base")
    E, K, N, M = 8, 1024, 2816, 16384
    g = torch.Generator(device=DEV).manual_seed(0)
    counts = torch.full((E,), M // E, dtype=torch.int64)
    res = {"shape": {"E": E, "K": K, "N": N, "tokens_routed": M}}
    for dt in (torch.bfloat16, torch.float32):
        a = torch.randn(M, K, device=DEV, generator=g).to(dt).requires_grad_(True)
        b = (torch.randn(E, K, N, device=DEV, generator=g) * K ** -0.5).to(dt).requires_grad_(True)
        go = torch.randn(M, N, device=DEV, generator=g).to(dt)
        name = str(dt).split(".")[-1]
        for tag, mod in (("before", before), ("after", after)):
            res[f"{name}_fwd_bwd_{tag}"] = timeit(lambda: mod.triton_grouped_gemm(a, b, counts).backward(go))
        del a, b, go
    res["note"] = "bf16 is unchanged by the fix; fp32 'after' uses exact fp32 products (ieee) instead of TF32."
    return res


# ------------------------------------------------------------------ fused linear CE

def cross_entropy():
    from v5.kernels import triton_cross_entropy as after
    before = base_module("v5/kernels/triton_cross_entropy.py", "ce_base")
    N, H, V = 8192, 1024, 65536
    g = torch.Generator(device=DEV).manual_seed(0)
    W = torch.nn.Parameter((torch.randn(V, H, device=DEV, generator=g) * 0.03).to(torch.bfloat16))
    h = torch.randn(N, H, device=DEV, generator=g).to(torch.bfloat16).requires_grad_(True)
    y = torch.randint(0, V, (N,), device=DEV, generator=g)
    res = {"shape": {"N": N, "H": H, "V": V, "dtype": "bf16", "softcap": 15.0}}
    for tag, mod in (("before", before), ("after", after)):
        fn = mod.FusedLinearCrossEntropyLoss(softcap=15.0)

        def train():
            W.grad = None
            h.grad = None
            fn(h, W, y).backward()

        def evaluate():
            with torch.no_grad():
                fn(h, W, y)

        res[f"train_fwd_bwd_{tag}"] = timeit(train)
        res[f"eval_no_grad_{tag}"] = timeit(evaluate)
    W.grad = h.grad = None
    del h, y
    N2 = 32768                                  # the chunk sweep at 4x the rows: the default budget still takes one chunk
    h2 = torch.randn(N2, H, device=DEV, generator=g).to(torch.bfloat16).requires_grad_(True)
    y2 = torch.randint(0, V, (N2,), device=DEV, generator=g)
    for gb in (8.0, 1.0, 0.25):
        fn = after.FusedLinearCrossEntropyLoss(softcap=15.0, max_chunk_gb=gb)

        def train():
            W.grad = None
            h2.grad = None
            fn(h2, W, y2).backward()

        res[f"train_fwd_bwd_N{N2}_max_chunk_gb_{gb}"] = timeit(train)
    res["note"] = ("max_chunk_gb 8.0 is the default: a chunk holds up to 8 GiB of bf16 logits, so at N 32768, V 65536 "
                   "(4 GiB of logits) all rows go in one chunk. Smaller budgets chunk the rows.")
    return res


# ------------------------------------------------------------------ fused beta/gk projection

def beta_gk():
    from v5.kernels import triton_fused_proj as after
    before = base_module("v5/kernels/triton_fused_proj.py", "proj_base")
    B, T, D, n_beta, n_gk = 4, 2048, 1024, 16, 1024
    g = torch.Generator(device=DEV).manual_seed(0)
    res = {"shape": {"B": B, "T": T, "D_in": D, "n_beta": n_beta, "n_gk": n_gk}}
    for dt in (torch.bfloat16, torch.float32):
        x = torch.randn(B, T, D, device=DEV, generator=g).to(dt)
        W = (torch.randn(n_beta + n_gk, D, device=DEV, generator=g) * 0.03).to(dt)
        b = torch.randn(n_beta + n_gk, device=DEV, generator=g).to(dt)
        name = str(dt).split(".")[-1]
        for tag, mod in (("before", before), ("after", after)):
            res[f"{name}_fwd_{tag}"] = timeit(lambda: mod.fused_beta_gk_proj_triton(x, W, b, n_beta))
        res[f"{name}_fwd_after_no_bias"] = timeit(lambda: after.fused_beta_gk_proj_triton(x, W, None, n_beta))
    res["note"] = "the base code cannot run without a bias (AttributeError), so no_bias has an 'after' number only."
    return res


# ------------------------------------------------------------------ KAS head

def kas_head():
    from tests.helpers import make_head, to_device
    from v5.kernels.kas_head import v10
    V, W, N = 32768, 768, 8192
    head = to_device(make_head(V, W, seed=0), DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(1)
    h = (torch.randn(N, W, device=DEV, generator=g) * 2).requires_grad_(True)
    y = torch.randint(0, V, (N,), device=DEV, generator=g)
    res = {"shape": {"V": V, "d": W, "N": N}}
    for name, cfg in (("bf16_cells", v10.Config()), ("fp32_cells", v10.Config(cell_dtype=torch.float32))):
        def step():
            for p in head.parameters():
                p.grad = None
            h.grad = None
            v10.kas_head_ce(head, h, y, cfg=cfg).backward()

        res[f"v10_fwd_bwd_{name}"] = timeit(step)
    res["note"] = "the #1216 port and the keep rule do not touch the v10 kernels; one 'after' number per path."
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="review/profile_local_gpu.json")
    ap.add_argument("--only", default="", help="comma list of: sparse_attention,moe,cross_entropy,beta_gk,kas_head")
    args = ap.parse_args()
    parts = {"sparse_attention": sparse_attention, "moe": moe, "cross_entropy": cross_entropy, "beta_gk": beta_gk,
             "kas_head": kas_head}
    if args.only:
        parts = {k: parts[k] for k in args.only.split(",")}
    head_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"env": {"gpu": f"one local GPU, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
                   "torch": torch.__version__, "triton": triton.__version__, "base": BASE, "head": head_commit,
                   "warmup": N_WARMUP, "iters": N_ITERS},
           "command": "PYTHONPATH=. python review/profile_kernels.py"}
    for name, fn in parts.items():
        out[name] = fn()
        torch.cuda.empty_cache()
        print(name, "done", file=sys.stderr)
    with open(os.path.join(ROOT, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
