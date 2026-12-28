# SPDX-License-Identifier: Apache-2.0
"""LingBot Base SM90 attention and routing with the release's FP32 reductions."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.jit.utils import device_guard


@triton.jit
def _scaled_softmax(X, Mask, N: tl.constexpr, Q: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    mask_row = row // (H * Q) * Q + row % Q
    # A fully masked prefix row is uniform in the reference, not NaN.
    values = ()
    peak = tl.full((32,), -float("inf"), tl.float32)
    for j in tl.static_range(tl.cdiv(N, 32)):
        col = j * 32 + lane
        valid = tl.load(Mask + mask_row * N + col, col < N, False)
        x = tl.load(X + row * N + col, col < N, 0.0)
        x = tl.where(valid, x * 0.08838834764831845, -2.3819763e38)
        x = tl.where(col < N, x, -float("inf"))
        peak = tl.maximum(peak, x)
        values += (x,)
    maximum = tl.max(peak, 0)
    # ATen PersistentSoftmax.cuh sums within a lane first, then XOR 16..1.
    total = tl.full((32,), 0.0, tl.float32)
    probs = ()
    for j in tl.static_range(tl.cdiv(N, 32)):
        p = libdevice.exp(values[j] - maximum)
        total += p
        probs += (p,)
    for i in tl.static_range(5):
        total += tl.gather(total, lane ^ (16 >> i), 0)
    for j in tl.static_range(tl.cdiv(N, 32)):
        col = j * 32 + lane
        tl.store(X + row * N + col, tl.div_rn(probs[j], total), col < N)


def _attend(q, k, v, mask):
    batch, queries, keys = mask.shape
    scores = torch.bmm(q, k.transpose(1, 2))
    heads = q.shape[0] * q.shape[1] // (batch * queries)
    if 32 <= keys <= 512:
        _scaled_softmax[(batch * heads * queries,)](
            scores, mask.contiguous(), keys, queries, heads, num_warps=1
        )
    else:
        x = scores.view(batch, heads, queries, keys) * (128**-0.5)
        scores = (
            x.masked_fill(~mask[:, None], -2.3819763e38).softmax(-1).view_as(scores)
        )
    return torch.bmm(scores, v)


def _require_sm90(x: torch.Tensor) -> None:
    if (
        not x.is_cuda
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        raise ValueError("LingBot Hopper kernels require SM90")


def lingbot_vla_sm90_prefix_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """FP32 [B, S, 32/8, 128] GQA with a boolean [B, S, S] mask."""
    _require_sm90(q)
    b, n, h, d = q.shape
    if (
        (h, d) != (32, 128)
        or k.shape != (b, n, 8, d)
        or v.shape != k.shape
        or mask.shape != (b, n, n)
        or mask.dtype != torch.bool
        or n == 0
        or b == 0
        or mask.device != q.device
        or any(x.device != q.device or x.dtype != torch.float32 for x in (q, k, v))
    ):
        raise ValueError("Expected LingBot Base FP32 prefix heads and a square mask")
    with device_guard(q):
        q = q.transpose(1, 2).reshape(b * 8, 4 * n, d)
        k = k.transpose(1, 2).reshape(b * 8, n, d)
        v = v.transpose(1, 2).reshape(b * 8, n, d)
        y = _attend(q, k, v, mask)
        out = torch.empty((b, n, h * d), device=q.device, dtype=torch.bfloat16)
        _merge_heads[(b * 8 * n,)](y, out, n, num_warps=4)
        return out


@triton.jit
def _append_rotary(X, C, S, Q, K, V, N: tl.constexpr, T: tl.constexpr):
    h = tl.program_id(0)
    r = tl.program_id(1)
    i = tl.arange(0, 64)
    b = r // N
    m = r % N
    off = (r * 48 + h) * 128 + i
    lo = tl.load(X + off).to(tl.float32)
    hi = tl.load(X + off + 64).to(tl.float32)
    if h >= 40:
        dst = ((b * 8 + h - 40) * T + m + T - N) * 128 + i
        tl.store(V + dst, lo)
        tl.store(V + dst + 64, hi)
    else:
        co = r * 128 + i
        left = lo * tl.load(C + co) - hi * tl.load(S + co)
        right = hi * tl.load(C + co + 64) + lo * tl.load(S + co + 64)
        if h < 32:
            dst = ((b * 32 + h) * N + m) * 128 + i
            tl.store(Q + dst, left)
            tl.store(Q + dst + 64, right)
        else:
            dst = ((b * 8 + h - 32) * T + m + T - N) * 128 + i
            tl.store(K + dst, left)
            tl.store(K + dst + 64, right)


@triton.jit
def _merge_heads(Y, Out, N: tl.constexpr):
    tid = tl.program_id(0) * 4 + tl.arange(0, 4)
    dst = (tid // (N * 32) * N + tid % N) * 32 + (tid // N) % 32
    col = tl.arange(0, 128)
    z = tl.load(Y + tid[:, None] * 128 + col[None, :])
    tl.store(Out + dst[:, None] * 128 + col[None, :], z)


def lingbot_vla_sm90_action_attention(
    qkv: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Overwrite the final N slots of FP32 [B*8, T, 128] K/V on every step."""
    _require_sm90(qkv)
    b, n, width = qkv.shape
    t = k.shape[1]
    if (
        width != 6144
        or n == 0
        or b == 0
        or qkv.dtype != torch.bfloat16
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or n > t
        or k.shape != (b * 8, t, 128)
        or k.shape != v.shape
        or k.dtype != torch.float32
        or v.dtype != k.dtype
        or cos.shape != (b, n, 128)
        or sin.shape != cos.shape
        or mask.shape != (b, n, t)
        or mask.dtype != torch.bool
        or not all(
            x.is_contiguous() and x.device == qkv.device
            for x in (qkv, k, v, mask, cos, sin)
        )
    ):
        raise ValueError("Invalid LingBot Base packed attention layout")
    with device_guard(qkv):
        q = k.new_empty(b * 8, 4 * n, 128)
        _append_rotary[(48, b * n)](
            qkv, cos, sin, q, k, v, n, t, num_warps=1, enable_fp_fusion=False
        )
        y = _attend(q, k, v, mask)
        out = qkv.new_empty(b, n, 4096)
        _merge_heads[(b * 8 * n,)](y, out, n, num_warps=4)
        return out


@triton.jit
def _select_four(Logits, Bias, Ids, Weights, scale):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    logits = tl.load(Logits + row * 32 + lane)
    p = tl.div_rn(tl.full((32,), 1.0, tl.float32), 1.0 + libdevice.exp(-logits))
    key = p + tl.load(Bias + lane).to(tl.float32)
    # ATen CUDA topk gathers strictly larger values first, then ties in input order.
    sorted_keys = tl.sort(key, descending=True)
    cutoff = tl.max(tl.where(lane == 3, sorted_keys, -float("inf")), 0)
    above = (key > cutoff).to(tl.int32)
    same = (key == cutoff).to(tl.int32)
    rank = tl.where(
        above != 0, tl.cumsum(above, 0), tl.sum(above, 0) + tl.cumsum(same, 0)
    )
    ids = tl.full((32,), 0, tl.int32)
    for j in tl.static_range(4):
        ix = tl.sum(tl.where((rank == j + 1) & (key >= cutoff), lane, 0), 0)
        ids = tl.where(lane == j, ix, ids)
    # The final four entries are sorted by a padded warp network, including ties.
    value = tl.where(lane < 4, tl.gather(key, ids, 0), -float("inf"))
    for stage in tl.static_range(1, 6):
        for step in tl.static_range(stage):
            stride = 1 << (stage - step - 1)
            peer = tl.gather(value, lane ^ stride, 0)
            other = tl.gather(ids, lane ^ stride, 0)
            cmp = tl.where((lane & stride) != 0, peer > value, value > peer)
            swap = cmp != ((lane & (1 << stage)) == 0)
            value = tl.where(swap, peer, value)
            ids = tl.where(swap, other, ids)
    score = tl.gather(p, ids, 0)
    pair = score + tl.gather(score, lane ^ 1, 0)
    total = pair + tl.gather(pair, lane ^ 2, 0)
    tl.store(Ids + row * 4 + lane, ids, lane < 4)
    tl.store(
        Weights + row * 4 + lane, tl.div_rn(score, total + 1.0e-20) * scale, lane < 4
    )


def lingbot_vla_sm90_router(
    logits: torch.Tensor, bias: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select four experts from contiguous [tokens,32] FP32 gate logits."""
    _require_sm90(logits)
    if (
        logits.ndim != 2
        or logits.shape[1] != 32
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or bias.shape != (32,)
        or bias.dtype not in (torch.float32, torch.bfloat16)
        or bias.device != logits.device
        or not bias.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 logits and 32 correction biases")
    ids = logits.new_empty((len(logits), 4), dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.bfloat16)
    if len(logits):
        with device_guard(logits):
            _select_four[(len(logits),)](
                logits, bias, ids, weights, float(scale), num_warps=1
            )
    return ids, weights
