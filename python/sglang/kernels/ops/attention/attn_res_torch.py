"""Torch fallback for the Inkling-2 block attention-residual op (SM8x).

Reference semantics of kernels/ops/attention/inkling2_attn_res.py (a CuTe TMA kernel that
needs SM90+). For sources x_0..x_{N-1} (the partial addend, when present, is added to the
last source), queries q_0..q_{Q-1}:

    rinv_n    = rsqrt(mean_w(x_n^2) + eps)
    logit_nq  = (x_n . q_q) * rinv_n
    p_nq      = softmax_n(logit_nq)
    out_q     = sum_n p_nq * (rinv_n if normalize_values else 1) * x_n      (float32)
"""

import torch


def attn_res_torch(
    blocks, partial_addend, queries, *, normalize_values=False, eps=1e-6
):
    sources = torch.stack([b.float() for b in blocks])  # (N, T, W)
    if partial_addend is not None:
        sources[-1] = sources[-1] + partial_addend.float()
    rinv = torch.rsqrt(sources.square().mean(-1) + eps)  # (N, T)
    dots = torch.einsum("ntw,qw->nqt", sources, queries)  # (N, Q, T)
    probs = torch.softmax(dots * rinv[:, None, :], dim=0)
    if normalize_values:
        probs = probs * rinv[:, None, :]
    # Contiguous (Q, T, W) so each query row is a contiguous slice at a constant stride,
    # exactly like the CuTe kernel output (the loop-message kernels rely on that).
    return tuple(torch.einsum("nqt,ntw->qtw", probs, sources).contiguous().unbind(0))
