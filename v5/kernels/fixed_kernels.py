# COPY (v5prod): $V5_BENCH/mhcwork/fixed/fixed_kernels.py, KE2 X18/X19 fixes (autograd Functions around the no-grad V4 Triton kernels). Unchanged below.
"""X21: autograd wrappers for two V4 Triton kernels that ship without a backward (raw launches, no autograd.Function).
Nothing in the V4 repo or the lab repo is edited: install(M) swaps two module-level names of the model module at run time.
  fused_weighted_scatter_add(sorted_out[M,D], weights[M], token_indices[M], N) -> [N,D]:  out[n] = sum_{m: ti[m]=n} w[m] * sorted_out[m]
      backward: d sorted_out[m] = w[m] * g[ti[m]]            (gather)
                d w[m]          = sum_d sorted_out[m,d] * g[ti[m],d]
  fused_beta_gk_proj_triton(x[B,T,D], W[Nout,D], b[Nout], n_sigmoid) -> (beta[B,T,n_sigmoid] = sigmoid(...), gk[B,T,Nout-n_sigmoid])
      backward: dpre = cat(g_beta * beta*(1-beta), g_gk);  dx = dpre @ W;  dW = dpre^T @ x;  db = dpre.sum(0)"""
import torch

from ._autocast import autocast_inputs

class FusedScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sorted_out, weights, token_indices, N, orig, use_atomic):
        with torch.no_grad():
            out = orig(sorted_out, weights, token_indices, N, use_atomic) if use_atomic else orig(sorted_out, weights, token_indices, N)
        ctx.save_for_backward(sorted_out, weights, token_indices)
        return out
    @staticmethod
    def backward(ctx, g):
        sorted_out, weights, ti = ctx.saved_tensors
        gg = g.index_select(0, ti)                                       # [M, D] gather of the output gradient
        d_sorted = gg * weights.unsqueeze(-1).to(gg.dtype)
        d_w = (sorted_out.to(gg.dtype) * gg).sum(-1).to(weights.dtype)
        return d_sorted.to(sorted_out.dtype), d_w, None, None, None, None

class FusedBetaGkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b, n_sigmoid, orig):
        with torch.no_grad():
            beta, gk = orig(x, W, b, n_sigmoid)
        ctx.save_for_backward(x, W, beta)
        ctx.n_sigmoid = n_sigmoid; ctx.has_bias = b is not None; ctx.bias_head = None if b is None else b[:n_sigmoid].detach()
        return beta, gk
    @staticmethod
    def backward(ctx, g_beta, g_gk):
        x, W, beta = ctx.saved_tensors; n = ctx.n_sigmoid
        if x.dtype == torch.float32:       # the forward kernel runs its GEMM at TF32-like precision (rel err ~1e-3); recompute the exact beta so the fp32 gradient is exact
            pre = torch.nn.functional.linear(x, W[:n], None)
            beta = torch.sigmoid(pre + (ctx.bias_head if ctx.bias_head is not None else 0))
        B, T, D = x.shape; N = B * T
        gb = torch.zeros_like(beta) if g_beta is None else g_beta
        gk_ = torch.zeros(B, T, W.shape[0] - n, device=x.device, dtype=beta.dtype) if g_gk is None else g_gk
        dpre = torch.cat([gb.float() * beta.float() * (1 - beta.float()), gk_.float()], dim=-1).reshape(N, -1)      # [N, Nout]
        xf = x.reshape(N, D)
        dx = (dpre.to(W.dtype) @ W).reshape(B, T, D).to(x.dtype)
        dW = (dpre.to(xf.dtype).t() @ xf).to(W.dtype)
        db = dpre.sum(0).to(W.dtype) if ctx.has_bias else None
        return dx, dW, db, None, None

def install(M):
    """patch the model module M (e.g. recurrence_model_120b_moe); originals stay reachable as M._orig_*"""
    M._orig_fused_weighted_scatter_add = getattr(M, "_orig_fused_weighted_scatter_add", M.fused_weighted_scatter_add)
    M._orig_fused_beta_gk_proj_triton = getattr(M, "_orig_fused_beta_gk_proj_triton", M.fused_beta_gk_proj_triton)
    o1, o2 = M._orig_fused_weighted_scatter_add, M._orig_fused_beta_gk_proj_triton
    M.fused_weighted_scatter_add = lambda sorted_out, weights, token_indices, N, use_atomic=False: FusedScatterFn.apply(sorted_out, weights, token_indices, N, o1, use_atomic)
    def beta_gk(x, weight, bias, n_sigmoid):
        x, weight, bias = autocast_inputs(x, weight, bias)   # cast outside the Function: fp32 master weights get fp32 gradients
        return FusedBetaGkFn.apply(x, weight, bias, n_sigmoid, o2)
    M.fused_beta_gk_proj_triton = beta_gk
    return M
