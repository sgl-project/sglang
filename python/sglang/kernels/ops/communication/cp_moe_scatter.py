"""DeepSeek-V4.1 CP8 prefill weighted MoE sum into symmetric reduce-scatter slots."""

from collections.abc import Sequence

import torch
import triton
from torch._subclasses.fake_tensor import FakeTensor
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.srt.environ import envs

_WORLD = 8
_HIDDEN = 5120
_ROWS_PER_CTA = 4
_COLS_PER_CTA = 1024
_FAST_ROWS_PER_CTA = 2
_FAST_WARPS_H = 4


@gluon.jit(do_not_specialize=["rows", "rank"])
def moe_fused_mul_sum_scatter_cp8_kernel(
    inputs,
    weights,
    ids,
    peer_bases,
    shared_ptrs,
    rows,
    rank,
    TOP_K: gl.constexpr,
    SCALE: gl.constexpr,
    HIDDEN: gl.constexpr,
    WORLD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    WARPS_H: gl.constexpr = 1,
):
    # Each warp-group of WARPS_H warps owns a row. With WARPS_H=4 and
    # BLOCK_H=1024, each lane holds a single 16B vector (8 BF16s) per row,
    # cutting register pressure while preserving bitwise FP32 accumulation.
    DATA: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [BLOCK_M, WARPS_H], [1, 0])
    META: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [BLOCK_M, WARPS_H], [1, 0])
    gl.static_assert(HIDDEN % BLOCK_H == 0)
    pid = gl.program_id(0)
    peer = (rank + 1 + pid % WORLD) % WORLD
    tile = pid // WORLD
    first_row = (tile // (HIDDEN // BLOCK_H)) * BLOCK_M
    first_col = (tile % (HIDDEN // BLOCK_H)) * BLOCK_H

    # The top-k lanes of each warp fetch the row's IDs and weights once.
    # Gather broadcasts each route within that warp over its hidden vectors.
    mr = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, META))
    src_mr = peer.to(gl.int64) * rows + mr
    route = gl.arange(0, 32, layout=gl.SliceLayout(0, META))
    route_off = (src_mr * TOP_K)[:, None] + route[None, :]
    in_range = (mr < rows)[:, None] & (route < TOP_K)[None, :]
    valid = gl.load(ids + route_off, mask=in_range, other=-1) >= 0
    w = gl.load(weights + route_off, mask=in_range, other=0.0)
    if SCALE != 1.0:
        w = w * SCALE
    w = gl.where(valid, w, 0.0)

    r = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, DATA))
    c = first_col + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(0, DATA))
    src_r = peer.to(gl.int64) * rows + r
    input_off = (src_r * (TOP_K * HIDDEN))[:, None] + c[None, :]
    acc = gl.full((BLOCK_M, BLOCK_H), 0.0, gl.float32, layout=DATA)
    for n in gl.static_range(TOP_K):
        lane = gl.full((BLOCK_M, 1), n, gl.int32, layout=META)
        weight = gl.convert_layout(gl.gather(w, lane, 1), DATA)
        keep = gl.convert_layout(gl.gather(valid, lane, 1), DATA)
        a = gl.load(inputs + input_off + n * HIDDEN, mask=keep, other=0.0)
        # Match _mul_sum_rows_store, including its FP32 accumulation of +0
        # for dropped routes and the BF16 rounding before the shared add.
        acc += a.to(gl.float32) * weight

    # Shards from different shared GEMMs need not share an allocation.
    sh = shared_ptrs[0]
    for p in gl.static_range(1, WORLD):
        sh = gl.where(peer == p, shared_ptrs[p], sh)
    sh = gl.multiple_of(sh, 16)
    row_off = (r.to(gl.int64) * HIDDEN)[:, None] + c[None, :]
    shared = gl.load(sh + row_off, mask=(r < rows)[:, None], other=0.0)
    out = acc.to(gl.bfloat16).to(gl.float32) + shared.to(gl.float32)
    # The table holds symmetric allocation bases. All CP8 slots and every
    # row start on a 16-byte boundary. CpPrefillSymm publishes after launch.
    dst = gl.multiple_of(
        gl.load(peer_bases + peer).to(gl.pointer_type(gl.bfloat16)), 16
    )
    slot_off = rank.to(gl.int64) * rows * HIDDEN
    gl.store(dst + slot_off + row_off, out.to(gl.bfloat16), mask=(r < rows)[:, None])


def try_moe_fused_mul_sum_scatter_cp8(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rows: int,
    rank: int,
    peer_bases: torch.Tensor | None,
    shared: Sequence[torch.Tensor] | None,
    routed_scaling_factor: float | None = None,
) -> bool:
    """Launch for SM90 CP8, BF16 H=5120 and top-k 3/6. False requests the generic path.

    ``peer_bases[p]`` is the 16-byte-aligned base address of peer p's complete
    reduce buffer, with space for all eight contiguous [rows, 5120] BF16
    slots. Its owner keeps these mappings alive through the collective.
    ``shared[p]`` holds the shared expert output for peer p's rows.
    """
    if (
        peer_bases is None
        or shared is None
        or len(shared) != _WORLD
        or not 0 <= rank < _WORLD
        or rows <= 0
        or inputs.ndim != 3
        or not inputs.is_cuda
        or isinstance(inputs, FakeTensor)
        or inputs.dtype != torch.bfloat16
        or not inputs.is_contiguous()
        or inputs.data_ptr() % 16
        or torch.cuda.get_device_capability(inputs.device) != (9, 0)
    ):
        return False
    tokens, top_k, hidden = inputs.shape
    if (
        tokens != _WORLD * rows
        or hidden != _HIDDEN
        or top_k not in (3, 6)
        or topk_weights.shape != (tokens, top_k)
        or topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
        or topk_weights.device != inputs.device
        or topk_ids.shape != (tokens, top_k)
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
        or topk_ids.device != inputs.device
        or peer_bases.shape != (_WORLD,)
        or peer_bases.dtype != torch.int64
        or not peer_bases.is_contiguous()
        or peer_bases.device != inputs.device
    ):
        return False
    if any(
        sh.shape != (rows, hidden)
        or sh.dtype != torch.bfloat16
        or not sh.is_contiguous()
        or sh.device != inputs.device
        or sh.data_ptr() % 16
        for sh in shared
    ):
        return False

    if envs.SGLANG_OPT_DSV41_CP_SCATTER_FAST.get():
        rows_per_cta = _FAST_ROWS_PER_CTA
        warps_h = _FAST_WARPS_H
    else:
        rows_per_cta = _ROWS_PER_CTA
        warps_h = 1
    blocks = _WORLD * triton.cdiv(rows, rows_per_cta) * (_HIDDEN // _COLS_PER_CTA)
    moe_fused_mul_sum_scatter_cp8_kernel[(blocks,)](
        inputs,
        topk_weights,
        topk_ids,
        peer_bases,
        tuple(shared),
        rows,
        rank,
        TOP_K=top_k,
        SCALE=1.0 if routed_scaling_factor is None else routed_scaling_factor,
        HIDDEN=_HIDDEN,
        WORLD=_WORLD,
        BLOCK_M=rows_per_cta,
        BLOCK_H=_COLS_PER_CTA,
        WARPS_H=warps_h,
        num_warps=rows_per_cta * warps_h,
    )
    return True
