"""Qwen3.8-Flash-Next prefill routing on gfx1250: top-k gating softmax and the
shared-expert append in one launch, where the decode routing front does not apply.

Replaces, bit for bit, the two kernels the served path runs after the router GEMM:

* aiter ``topkGatingSoftmax`` (renormalize): top-10 of the 512 BF16 logits, a NaN logit
  loading as -inf, the lowest id winning ties; weight ``expf(l - max)`` (OCML's exp)
  times ``1 / sum`` (the 10 numerators summed in selection order); a row with no finite
  logit gets ids 0..9 at weight 0. That kernel flushes FP32 denormals (a denormal logit
  compares as 0, a denormal exp or weight is 0), which this one reproduces explicitly.
* ``fused_append_shared_experts_with_weights(fuse_gate=True)``: slot 11 = expert 512
  with weight ``sigmoid(x . w_shared) * scale``. The dot product is that kernel's own
  reduction: the same 8-wide BF16 loads over a 4096-wide row on 8 warps, so the same
  in-thread tree, lane butterfly and cross-warp sum.

One program per 8 rows (2 or 4 in smaller batches, for more programs) on 8 warps: the
dot products in turn over all 8 warps, then one warp per row for the top-k (warp-local
reductions only; with fewer rows the other warps repeat them).

Outputs ``topk_weights`` FP32 ``[M, 11]`` and ``topk_ids`` int32 ``[M, 11]``.
"""

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.language.extra.hip import libdevice

N_ROUTED = 512
TOPK = 10
HIDDEN = 2560
ROWS = 8
NUM_WARPS = 8
FLT_MIN: gl.constexpr = gl.constexpr(1.1754943508222875e-38)


def _merge_exchange(n: int) -> tuple:
    """The comparators of Batcher's merge exchange over n (a power of two) values."""
    pairs, p = [], n // 2
    while p:
        q, r, d = n // 2, 0, p
        while True:
            pairs += [(i, i + d) for i in range(n - d) if i & p == r]
            if q == p:
                break
            d, q, r = q - p, q // 2, p
        p //= 2
    return tuple(pairs)


@gluon.jit
def _logit_key(word, at: gl.constexpr, id_code):
    hb = ((word >> (16 * at)) & 0xFFFF).to(gl.int32)
    hb = gl.where((hb & 0x7FFF) > 0x7F80, 0xFF80, hb)
    hb = gl.where((hb & 0x7F80) == 0, 0, hb)
    o = gl.where(hb >= 0x8000, 0xFFFF - hb, hb | 0x8000)
    return (o - 0x8000) * 65536 + id_code


@gluon.jit
def _order(keys, i: gl.constexpr, j: gl.constexpr):
    """keys with the larger of keys[i] and keys[j] at i, the other at j."""
    high, low = gl.maximum(keys[i], keys[j]), gl.minimum(keys[i], keys[j])
    return keys[:i] + (high,) + keys[i + 1 : j] + (low,) + keys[j + 1 :]


@gluon.jit
def _topk_append_kernel(
    logit_ptr,
    x_ptr,
    wg_ptr,
    ids_ptr,
    wts_ptr,
    M,
    stride_lm,
    stride_xm,
    shared_scale,
    N_ROUTED: gl.constexpr,
    TOPK: gl.constexpr,
    HIDDEN: gl.constexpr,
    BLOCK_H: gl.constexpr,
    ROWS: gl.constexpr,
    LOADS: gl.constexpr,
    H_LAYOUT: gl.constexpr,
    LANE_LAYOUT: gl.constexpr,
    SORT_PAIRS: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    r0 = pid * ROWS
    rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LANE_LAYOUT))
    lanes = gl.arange(0, 32, layout=gl.SliceLayout(0, LANE_LAYOUT))
    r = r0 + rows
    rmask = r < M
    # Rows past the last one repeat it and are not stored: a masked load costs a branch.
    r_in = gl.minimum(r, M - 1).to(gl.int64)
    # Lane l takes the 16 logits from column 16 l on, as four words of four BF16 values.
    word_ptr = gl.cast(logit_ptr, gl.pointer_type(gl.int64))
    first = r_in[:, None] * (stride_lm // 4) + lanes[None, :] * 4
    words = [gl.load(word_ptr + first + q) for q in (0, 1, 2, 3)]

    # The shared-gate logit of each row, with the append kernel's layout and reduction. A
    # reduction ends in a barrier, so the rows are loaded LOADS at a time ahead of theirs.
    offs_h = gl.arange(0, BLOCK_H, layout=H_LAYOUT)
    mask_h = offs_h < HIDDEN
    w = gl.load(wg_ptr + offs_h, mask=mask_h, other=0.0)
    shared = gl.zeros([ROWS], gl.float32, layout=gl.SliceLayout(1, LANE_LAYOUT))
    for first_row in gl.static_range(0, ROWS, LOADS):
        hidden = ()
        for i in gl.static_range(LOADS):
            ri = gl.minimum(r0 + first_row + i, M - 1).to(gl.int64)
            h = gl.load(x_ptr + ri * stride_xm + offs_h, mask=mask_h, other=0.0)
            hidden = hidden + (h,)
        for i in gl.static_range(LOADS):
            logit = gl.sum(hidden[i].to(gl.float32) * w.to(gl.float32), axis=0)
            shared = gl.where(rows == first_row + i, logit, shared)

    # One int32 key per logit: the order-preserving 16-bit code of its BF16 value in the
    # high half, 65535 - id in the low half, so one max reduction yields the largest
    # logit and, among equal ones, the lowest id. A NaN keys as -inf; -0.0 and the
    # denormals key as +0.0 (equal in aiter's flushing float compare).
    code = 65535 - lanes[None, :] * 16
    keys = ()
    for n in gl.static_range(16):
        keys = keys + (_logit_key(words[n // 4], n % 4, code - n),)
    # A lane's keys in order: each pass then only compares the lanes' first ones, and the
    # lane that held the largest moves its list up.
    for n in gl.static_range(len(SORT_PAIRS)):
        keys = _order(keys, SORT_PAIRS[n][0], SORT_PAIRS[n][1])
    out_ids = gl.full([ROWS, 32], N_ROUTED, gl.int32, layout=LANE_LAYOUT)
    out_w = gl.zeros([ROWS, 32], gl.float32, layout=LANE_LAYOUT)
    denom = gl.zeros([ROWS], gl.float32, layout=gl.SliceLayout(1, LANE_LAYOUT))
    lmax = gl.zeros([ROWS], gl.float32, layout=gl.SliceLayout(1, LANE_LAYOUT))
    for k in gl.static_range(TOPK):
        kmax = gl.max(keys[0], axis=1)
        idx = 65535 - (kmax & 0xFFFF)
        ob = (kmax >> 16) + 0x8000
        vb = gl.where(ob >= 0x8000, ob & 0x7FFF, 0xFFFF - ob)
        val = (vb << 16).to(gl.float32, bitcast=True)
        if k == 0:
            lmax = val
        e = libdevice.exp(val - lmax)
        e = gl.where(e < FLT_MIN, 0.0, e)
        # A row with no finite logit routes at weight 0.
        e = gl.where(lmax == float("-inf"), 0.0, e)
        denom += e
        out_ids = gl.where(lanes[None, :] == k, idx[:, None], out_ids)
        out_w = gl.where(lanes[None, :] == k, e[:, None], out_w)
        taken = keys[0] == kmax[:, None]
        rest = ()
        for n in gl.static_range(TOPK - 1 - k):
            rest = rest + (gl.where(taken, keys[n + 1], keys[n]),)
        keys = rest
    inv = 1.0 / denom
    scaled = out_w * inv[:, None]
    scaled = gl.where(scaled < FLT_MIN, 0.0, scaled)
    out_w = gl.where((denom != 0.0)[:, None], scaled, out_w)
    sig = 1.0 / (1.0 + gl.exp(-shared)) * shared_scale
    out_w = gl.where(lanes[None, :] == TOPK, sig[:, None], out_w)
    omask = rmask[:, None] & (lanes[None, :] <= TOPK)
    optr = r.to(gl.int64)[:, None] * (TOPK + 1) + lanes[None, :]
    gl.store(ids_ptr + optr, out_ids, mask=omask)
    gl.store(wts_ptr + optr, out_w, mask=omask)


def supported(router_logits, x, shared_weight) -> bool:
    return (
        router_logits.dim() == 2
        and router_logits.shape[1] == N_ROUTED
        and router_logits.dtype == torch.bfloat16
        and router_logits.stride(1) == 1
        and router_logits.stride(0) % 4 == 0
        and x.dim() == 2
        and x.shape[0] == router_logits.shape[0]
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and shared_weight is not None
        and shared_weight.numel() == HIDDEN
        and shared_weight.dtype == torch.bfloat16
        and shared_weight.is_contiguous()
    )


def _rows_per_program(m: int) -> int:
    return 2 if m <= 1536 else 4 if m <= 5120 else ROWS


def qwen38_topk_append(router_logits, x, shared_weight, shared_scale, rows=None):
    """Return (topk_weights FP32 [M, 11], topk_ids int32 [M, 11]); see the module doc."""
    m = x.shape[0]
    rows = rows or _rows_per_program(m)
    ids = torch.empty((m, TOPK + 1), dtype=torch.int32, device=x.device)
    wts = torch.empty((m, TOPK + 1), dtype=torch.float32, device=x.device)
    if m == 0:
        return wts, ids
    _topk_append_kernel[(triton.cdiv(m, rows),)](
        router_logits,
        x,
        shared_weight,
        ids,
        wts,
        m,
        router_logits.stride(0),
        x.stride(0),
        float(shared_scale),
        N_ROUTED=N_ROUTED,
        TOPK=TOPK,
        HIDDEN=HIDDEN,
        BLOCK_H=triton.next_power_of_2(HIDDEN),
        ROWS=rows,
        LOADS=min(rows, 4),
        H_LAYOUT=gl.BlockedLayout([8], [32], [NUM_WARPS], [0]),
        LANE_LAYOUT=gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0]),
        SORT_PAIRS=_merge_exchange(16),
        num_warps=NUM_WARPS,
    )
    return wts, ids


def topk_append_for_block(block, hidden_states, router_logits):
    """The fused top-k + shared append of a Qwen2MoeSparseMoeBlock as a
    StandardTopKOutput, or None where the served TopK + append must run (the same static
    conditions as the decode routing front, plus select_experts hooks, padded-row masking,
    Waterfill, piecewise graphs and unsupported layouts)."""
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        TopKOutputFormat,
        is_expert_remapping_enabled,
        select_experts_hooks_enabled,
    )
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    topk = block.topk
    cfg = topk.topk_config
    sw = getattr(block.shared_expert_gate, "weight", None)
    ok = getattr(block, "_qwen38_topk_append_ok", None)
    if ok is None:
        ok = block._qwen38_topk_append_ok = (
            block.num_fused_shared_experts == 1
            and block.num_experts == N_ROUTED
            and get_parallel().moe_ep_size == 1
            and not is_expert_remapping_enabled()
            and cfg.top_k == TOPK
            and cfg.num_shared_topk_slots == 0
            and cfg.renormalize
            and cfg.scoring_func == "softmax"
            and cfg.correction_bias is None
            and not cfg.use_grouped_topk
            and cfg.custom_routing_function is None
            and cfg.routed_scaling_factor in (None, 1.0)
            and cfg.output_format == TopKOutputFormat.STANDARD
            and not topk.enable_waterfill
        )
    if (
        not ok
        or not supported(router_logits, hidden_states, sw)
        or is_in_tc_piecewise_cuda_graph()
        or select_experts_hooks_enabled(cfg)
    ):
        return None
    if has_forward_context():
        get_bound = get_forward_context().moe_num_token_non_padded
        if get_bound is not None and get_bound() is not None:
            return None
    wts, ids = qwen38_topk_append(
        router_logits, hidden_states, sw.reshape(-1), block._shared_expert_scale()
    )
    return StandardTopKOutput(
        topk_weights=wts, topk_ids=ids, router_logits=router_logits
    )
