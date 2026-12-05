"""Local relative-position attention for the Gemma 4 audio encoder."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["T", "Q0", "Q1", "K0", "K1", "V0", "V1", "M0", "M1"])
def _local_attention(
    Q,
    K,
    V,
    Pos,
    Scale,
    Padding,
    Causal,
    Softcap,
    Out,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    Q0,
    Q1,
    K0,
    K1,
    V0,
    V1,
    M0,
    M1,
    CHUNK: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    Q_SCALE: tl.constexpr,
    K_SCALE: tl.constexpr,
    INVALID: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    qi = tl.arange(0, BM)
    ki = tl.arange(0, BN)
    di = tl.arange(0, D)
    qt = block * CHUNK + qi
    kt = block * CHUNK - LEFT + ki
    context = CHUNK + LEFT + RIGHT
    span = LEFT + RIGHT + 1

    q = tl.load(
        Q + batch * Q0 + qt[:, None] * Q1 + head * D + di[None, :],
        (qi[:, None] < CHUNK) & (qt[:, None] < T),
        other=0,
    ).to(tl.float32)
    scale = tl.load(Scale + di).to(tl.float32)
    q = (q * Q_SCALE) * scale[None, :]
    k = (
        tl.load(
            K + batch * K0 + kt[None, :] * K1 + head * D + di[:, None],
            (ki[None, :] < context) & (kt[None, :] >= 0) & (kt[None, :] < T),
            other=0,
        ).to(tl.float32)
        * K_SCALE
    )
    pos = tl.load(
        Pos + ki[None, :] * H * D + head * D + di[:, None], ki[None, :] < span, other=0
    )
    content = tl.dot(q, k, input_precision="tf32x3")
    relative = tl.dot(q, pos, input_precision="tf32x3")
    # In the reference's padded relative shift, valid column k of query q
    # reads column k-q. Other columns are discarded by the causal mask.
    rel_index = tl.minimum(tl.maximum(ki[None, :] - qi[:, None], 0), BN - 1)
    logits = content + tl.gather(relative, rel_index, axis=1)
    cap = tl.load(Softcap)
    logits = libdevice.tanh(logits / cap) * cap
    padding = tl.load(
        Padding + batch * M0 + kt * M1, (ki < context) & (kt >= 0) & (kt < T), other=1
    )
    causal = tl.load(
        Causal + qi[:, None] * context + ki[None, :],
        (qi[:, None] < CHUNK) & (ki[None, :] < context),
        other=0,
    )
    logits = tl.where(causal & ~padding[None, :], logits, INVALID)
    logits = tl.where(ki[None, :] < context, logits, -float("inf"))
    p = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    p = p / tl.sum(p, axis=1)[:, None]
    v = tl.load(
        V + batch * V0 + kt[:, None] * V1 + head * D + di[None, :],
        (ki[:, None] < context) & (kt[:, None] >= 0) & (kt[:, None] < T),
        other=0,
    ).to(tl.float32)
    result = tl.dot(p, v, input_precision="tf32x3")
    tl.store(
        Out + ((batch * T + qt[:, None]) * H + head) * D + di[None, :],
        result,
        (qi[:, None] < CHUNK) & (qt[:, None] < T),
    )


def gemma4_audio_local_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position_embeddings: torch.Tensor,
    per_dim_scale: torch.Tensor,
    padding_mask: torch.Tensor,
    causal_mask: torch.Tensor,
    softcap: torch.Tensor,
    *,
    chunk_size: int,
    left_context: int,
    right_context: int,
    q_scale: float,
    k_scale: float,
    invalid_logits: float,
) -> torch.Tensor:
    """Return FP32 context, preserving the reference's finite masked logits.

    Inputs are Q/K/V projection outputs [batch, time, heads*dim].
    The positional projection and query scale are the same FP32 tensors used
    by the eager path. No attention-sized context, logit or probability tensors
    are materialized.
    """
    batch, time, _ = q.shape
    _, heads, dim = position_embeddings.shape
    out = torch.empty((batch, time, heads, dim), device=q.device, dtype=torch.float32)
    if not batch or not time:
        return out
    context = chunk_size + left_context + right_context
    _local_attention[(triton.cdiv(time, chunk_size), heads, batch)](
        q,
        k,
        v,
        position_embeddings,
        per_dim_scale,
        padding_mask,
        causal_mask,
        softcap,
        out,
        time,
        heads,
        dim,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        padding_mask.stride(0),
        padding_mask.stride(1),
        chunk_size,
        left_context,
        right_context,
        q_scale,
        k_scale,
        invalid_logits,
        max(16, triton.next_power_of_2(chunk_size)),
        max(32, triton.next_power_of_2(context)),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
