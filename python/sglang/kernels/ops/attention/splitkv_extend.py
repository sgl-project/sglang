"""CUDA ordinary extend for one short suffix over indexed BF16 KV."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.verify_splitkv import (
    VerifySplitKV,
    block_config,
    choose_n_splits,
)


@torch.compiler.disable
def try_splitkv_extend(q, k, v, o, kb, vb, qo, kv, indices, scale):
    """Caller guarantees ordinary causal attention and unscaled K/V."""
    m, heads, dim = q.shape
    if (
        not 1 <= m <= 64
        or dim != 128
        or indices is None
        or indices.ndim != 1
        or indices.numel() < 4096
        or not indices.is_contiguous()
        or qo.shape != (2,)
        or kv.shape != (2,)
        or k.ndim != 3
        or k.shape[0] != m
        or k.shape[1] == 0
        or heads % k.shape[1]
        or k.shape[2] != dim
        or k.shape != v.shape
        or kb.shape[1:] != k.shape[1:]
        or vb.shape != kb.shape
        or q.shape != o.shape
        or any(
            t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in (q, k, v, o, kb, vb)
        )
    ):
        return False
    # Per-call scratch keeps arbitrary suffix lengths out of the verify graph cache.
    block_n, warps = block_config(dim)
    impl = VerifySplitKV if m <= 8 else _LongerAppend
    op = impl(
        1,
        heads,
        k.shape[1],
        dim,
        dim,
        m,
        device=q.device,
        n_splits=choose_n_splits(indices.numel()),
        block_n=block_n,
        num_warps=warps,
    )
    op(q, k, v, kb, vb, qo, kv, indices, scale, o_out=o)
    return True


@triton.jit
def _append_merge(
    Partial,
    Lse,
    Q,
    K,
    V,
    O,
    scale,
    qs,
    qh,
    ks,
    kh,
    vs,
    vh,
    os,
    oh,
    GROUP: tl.constexpr,
    SPLITS: tl.constexpr,
    PAD: tl.constexpr,
):
    # One query per program. Row i sees the full cached prefix and suffix 0..i.
    i, h = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    j = tl.arange(0, PAD)
    # VerifySplitKV scratch is contiguous [1, head, split, padded row, dim].
    # Lse omits the last dimension. Only rows in this single sequence run.
    src = (h * SPLITS + tl.arange(0, SPLITS)) * PAD + i
    lse = tl.load(Lse + src)
    valid = lse > -float("inf")
    partial = tl.load(
        Partial + src[:, None] * 128 + d[None, :], mask=valid[:, None], other=0.0
    )
    q = tl.load(Q + i * qs + h * qh + d).to(tl.float32)
    g = h // GROUP
    k = tl.load(
        K + j[:, None] * ks + g * kh + d[None, :], mask=j[:, None] <= i, other=0.0
    ).to(tl.float32)
    v = tl.load(
        V + j[:, None] * vs + g * vh + d[None, :], mask=j[:, None] <= i, other=0.0
    ).to(tl.float32)
    scores = tl.where(j <= i, tl.sum(k * q[None, :], 1) * scale, -float("inf"))
    # Each normalized prefix partial has log mass lse. Each suffix key is a singleton.
    peak = tl.maximum(tl.max(lse, 0), tl.max(scores, 0))
    a, b = tl.exp(lse - peak), tl.exp(scores - peak)
    num = tl.sum(partial * a[:, None], 0) + tl.sum(v * b[:, None], 0)
    out = num / (tl.sum(a, 0) + tl.sum(b, 0))
    tl.store(O + i * os + h * oh + d, out)


class _LongerAppend(VerifySplitKV):
    def _run_combine_kernel(self, bs, q, k, v, o, qo_indptr, sm_scale, sinks):
        _append_merge[(self.l_ext, self.h_q)](
            self.att_out,
            self.att_lse,
            q,
            k,
            v,
            o,
            sm_scale,
            *q.stride()[:2],
            *k.stride()[:2],
            *v.stride()[:2],
            *o.stride()[:2],
            GROUP=self.group,
            SPLITS=self.n_splits,
            PAD=self.l_pad,
            num_warps=4,
            num_stages=1,
        )
