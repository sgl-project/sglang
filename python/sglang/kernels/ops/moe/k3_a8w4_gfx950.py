"""Kimi-K3 routed experts on gfx950: MXFP8 activations x MXFP4 weights (A8W4), the precision of
AITER's ``AITER_SITUV2_A8W4`` path, on AITER's preshuffled weights.

Pipeline: AITER moe_sorting -> AITER per-1x32 MXFP8 quant (natural scales, no scale sort) ->
gateup (SiTUv2 + MXFP8 requant fused) -> down (bf16 per sorted row) -> fp32 top-k reduce.
Kernels: ``python/sglang/kernels/jit/csrc/moe/k3_a8w4_gfx950.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Blocks of one expert per down work item, so a hot expert's blocks spread over workgroups.
_DOWN_SEG_BLOCKS = 8
# Hot-expert segment size for adaptive A4W4 compact-y down (cold experts <= 4 blocks stay whole).
_DOWN_A4W4_HOT_SEG_BLOCKS = 2
# The down's y column chunk: 8 waves x 64 columns a workgroup (DownWsCfg::BN in the .cuh).
_Y_CHUNK_COLS = 512


@cache_once
def _module() -> Module:
    return load_jit(
        "k3_a8w4_moe_gfx950",
        cuda_files=["moe/k3_a8w4_gfx950.cuh"],
        cuda_wrappers=[
            ("gateup", "K3A8W4MoE::gateup"),
            ("down", "K3A8W4MoE::down"),
            ("gateup_a4w4", "K3A8W4MoE::gateup_a4w4"),
            ("down_a4w4", "K3A8W4MoE::down_a4w4"),
            ("down_reduce_a4w4_i8", "K3A8W4MoE::down_reduce_a4w4_i8"),
            ("down_reduce_a4w4_i8_rs", "K3A8W4MoE::down_reduce_a4w4_i8_rs"),
            ("reduce", "K3A8W4MoE::reduce"),
            ("sort", "K3A8W4MoE::sort"),
            ("fused_decode_a8w4", "K3A8W4MoE::fused_decode_a8w4"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def pick_block_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    # MI350X block_m sweeps (uniform routing): 32 is best near 1K tokens (~18 rows an expert),
    # 64 from 2K (~37) up; 16 only at decode sizes, where neither beats AITER.
    rows_per_expert = num_tokens * top_k / num_experts
    if rows_per_expert <= 4:
        return 16
    if rows_per_expert <= 32:
        return 32
    return 64


def _sort_routes(
    topk_ids, topk_weights=None, *, num_experts: int, hidden: int = 3584, block_m: int
):
    """(sorted_ids, expert_ids, num_valid) in AITER's moe_sorting format, padded per block_m."""
    if num_experts <= 1024:
        # AITER's buffer sizes: every expert padded to whole blocks
        num_routes, top_k = topk_ids.numel(), topk_ids.shape[1]
        rows = -(-(num_routes + num_experts * block_m - top_k) // block_m) * block_m
        dev = topk_ids.device
        sorted_ids = torch.empty(rows, dtype=torch.int32, device=dev)
        expert_ids = torch.empty(rows // block_m, dtype=torch.int32, device=dev)
        num_valid = torch.empty(2, dtype=torch.int32, device=dev)
        count = torch.zeros(num_experts, dtype=torch.int32, device=dev)
        _module().sort(topk_ids, sorted_ids, expert_ids, num_valid, count, block_m)
        return sorted_ids, expert_ids, num_valid
    from aiter.fused_moe import moe_sorting

    weights = (
        topk_weights
        if topk_weights is not None
        else torch.ones(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
    )
    sorted_ids, _, expert_ids, num_valid, _ = moe_sorting(
        topk_ids,
        weights,
        num_experts,
        hidden,
        torch.bfloat16,
        block_size=block_m,
        accumulate=False,
    )
    return sorted_ids, expert_ids, num_valid


def quant_mxfp8(x: torch.Tensor):
    """[T, K] bf16 -> ([T, K] e4m3, [T, K/32] e8m0) as uint8, AITER's A8W4 activation quant."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    q, s = per_1x32_mx_quant_hip(x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0)
    return q.view(torch.uint8), s.view(torch.uint8)


def quant_mxfp4(x: torch.Tensor):
    """[T, K] bf16 -> ([T, K/2] fp4x2, [T, K/32] e8m0) as uint8, AITER's A4W4 activation quant."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    q, s = per_1x32_mx_quant_hip(
        x, quant_dtype=dtypes.fp4x2, scale_type=dtypes.fp8_e8m0
    )
    return q.view(torch.uint8), s.view(torch.uint8)


def _gateup(
    a,
    a_scale,
    w13,
    w13_scale,
    sorted_ids,
    expert_ids,
    num_valid,
    *,
    block_m: int,
    beta: float,
    linear_beta: float,
):
    """-> (inter [rows, I] e4m3, inter_scale [rows, I/32] e8m0), rows in sorted order."""
    inter_dim = w13.shape[1] // 2
    rows = expert_ids.shape[0] * block_m
    inter = torch.empty(rows, inter_dim, dtype=torch.uint8, device=a.device)
    inter_scale = torch.empty(rows, inter_dim // 32, dtype=torch.uint8, device=a.device)
    _module().gateup(
        a,
        a_scale,
        w13.view(torch.uint8),
        w13_scale.view(torch.uint8),
        sorted_ids,
        expert_ids,
        num_valid,
        inter,
        inter_scale,
        block_m,
        float(beta),
        float(linear_beta),
    )
    return inter, inter_scale


def _down(
    inter,
    inter_scale,
    w2,
    w2_scale,
    sorted_ids,
    expert_ids,
    num_valid,
    topk_weights,
    *,
    block_m: int,
    seg_blocks: int,
):
    """-> (y, pos): y bf16 rows (unweighted) at their sorted row, laid out as
    [N / _Y_CHUNK_COLS][rows][_Y_CHUNK_COLS]; pos [T * top_k] int32 the sorted row of (token, slot)."""
    num_tokens, top_k = topk_weights.shape
    n, dev = w2.shape[1], inter.device
    y = torch.empty(sorted_ids.shape[0], n, dtype=torch.bfloat16, device=dev)
    pos = torch.empty(num_tokens * top_k, dtype=torch.int32, device=dev)
    # down_items_kernel's work list: a header and at most max_blocks / seg_blocks + E items, int4 each
    max_items = -(-expert_ids.shape[0] // seg_blocks) + w2.shape[0]
    work = torch.empty(4 * (1 + max_items), dtype=torch.int32, device=dev)
    _module().down(
        inter,
        inter_scale,
        w2.view(torch.uint8),
        w2_scale.view(torch.uint8),
        sorted_ids,
        expert_ids,
        num_valid,
        y,
        pos,
        topk_weights,
        work,
        block_m,
        seg_blocks,
    )
    return y, pos


def k3_a8w4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    beta: float,
    linear_beta: float,
    out: Optional[torch.Tensor] = None,
    a_mx: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Routed experts of one K3 MoE layer.

    hidden_states [T, K] bf16; topk_ids [T, topk] int32; topk_weights [T, topk] fp32;
    a_mx: hidden_states already through quant_mxfp8 (hidden_states then only gives the shape);
    w13 [E, 2I, K/2] / w13_scale [E * 2I, K/32] in AITER's gate/up-interleaved preshuffle
    (``shuffle_weight_a16w4(w, 16, True)`` / ``shuffle_scale_a16w4(s, E, True)``);
    w2 [E, N, I/2] / w2_scale [E * N, pad8(I/32)] likewise with ``gate_up=False``.
    out [T, N] bf16 may be a row-strided view.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    if out is None:
        out = torch.empty(
            num_tokens, w2.shape[1], dtype=torch.bfloat16, device=hidden_states.device
        )
    if num_tokens == 0:
        return out
    block_m = pick_block_m(num_tokens, topk_ids.shape[1], num_experts)
    sorted_ids, expert_ids, num_valid = _sort_routes(
        topk_ids, num_experts=num_experts, block_m=block_m
    )
    a, a_scale = quant_mxfp8(hidden_states) if a_mx is None else a_mx
    inter, inter_scale = _gateup(
        a,
        a_scale,
        w13,
        w13_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        block_m=block_m,
        beta=beta,
        linear_beta=linear_beta,
    )
    y, pos = _down(
        inter,
        inter_scale,
        w2,
        w2_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        topk_weights,
        block_m=block_m,
        seg_blocks=_DOWN_SEG_BLOCKS,
    )
    _module().reduce(y, topk_weights, pos, out, _Y_CHUNK_COLS)
    return out


def pick_block_m_a4w4(
    num_tokens: int, top_k: int, num_experts: int, hidden: int
) -> int:
    rows_per_expert = num_tokens * top_k / num_experts
    if rows_per_expert <= 4:
        return 16
    if rows_per_expert <= 32:
        return 32
    # BM=128 halves weight HBM reads at >=3 blocks (>=220 rows/expert, e.g.
    # 16k/24k/32k chunks). At 4K (~73 rows/expert) real skewed routing leaves
    # cold experts heavily padded under BM=128, so BM=64 wins by -4.4..-6.2 ms
    # across 91L on MI355X (runs 2004812 & 2004847).
    max_rows_128 = -(-(num_tokens * top_k + num_experts * 128 - top_k) // 128) * 128
    if rows_per_expert >= 220 and max_rows_128 * _Y_CHUNK_COLS < (1 << 32):
        return 128
    return 64


def _get_a4w4_y_i8_bufs(
    device: torch.device, rows: int, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.prefill_scratch_hip import get_prefill_scratch_bytes

    y_bytes = rows * n
    ys_bytes = rows * (n // 64) * 2
    # Align scale slice to 16 B (rows * n is already a multiple of 512 B).
    buf = get_prefill_scratch_bytes(device, y_bytes + ys_bytes)
    y_i8 = buf[:y_bytes].view(rows, n)
    y_sc = buf[y_bytes : y_bytes + ys_bytes].view(torch.bfloat16).view(rows, n // 64)
    return y_i8, y_sc


def k3_a4w4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    beta: float,
    linear_beta: float,
    out: Optional[torch.Tensor] = None,
    a_mx: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    block_m_override: Optional[int] = None,
    rs_chunk_rows: int = 0,
    rs_world_size: int = 1,
) -> torch.Tensor:
    """Routed experts of one K3 MoE layer in A4W4 (MXFP4 activations x MXFP4 weights)
    on AITER's A8W4 GU-interleaved preshuffled weights.

    When ``rs_chunk_rows > 0`` (and ``rs_world_size > 1``), scatters token outputs
    directly into rank-major chunked layout ``[c, rank, local_row, N]`` (with
    ``out`` shaped ``[rs_world_size * ceil(T / rs_world_size), N]`` and padding
    rows zero-filled) so callers can run per-chunk ``reduce_scatter_tensor`` calls
    (e.g. <= 64 MiB DDA IPC) with zero copy.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    rows_per_rank = -(-num_tokens // rs_world_size) if rs_chunk_rows > 0 else 0
    out_rows = rs_world_size * rows_per_rank if rs_chunk_rows > 0 else num_tokens
    if out is None:
        out = torch.empty(
            out_rows,
            w2.shape[1],
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
    if num_tokens == 0:
        return out
    block_m = (
        block_m_override
        if block_m_override is not None
        else pick_block_m_a4w4(num_tokens, topk_ids.shape[1], num_experts, w2.shape[1])
    )
    sorted_ids, expert_ids, num_valid = _sort_routes(
        topk_ids, topk_weights, num_experts=num_experts, hidden=hidden, block_m=block_m
    )
    a, a_scale = quant_mxfp4(hidden_states) if a_mx is None else a_mx
    inter_dim = w13.shape[1] // 2
    rows = expert_ids.shape[0] * block_m
    inter = torch.empty(rows, inter_dim // 2, dtype=torch.uint8, device=a.device)
    inter_scale = torch.empty(rows, inter_dim // 32, dtype=torch.uint8, device=a.device)
    _module().gateup_a4w4(
        a,
        a_scale,
        w13.view(torch.uint8),
        w13_scale.view(torch.uint8),
        sorted_ids,
        expert_ids,
        num_valid,
        inter,
        inter_scale,
        block_m,
        float(beta),
        float(linear_beta),
    )
    dev = inter.device
    # On MI355X (runs 2004887 & 2005218), seg_blocks=3 wins at 4K (bm=64, -2.3 ms),
    # 16K (bm=128, -1.9..-3.2 ms), and 24K with real K3.1 skew (bm=128, -1.61 ms).
    seg_blocks = 3 if num_tokens <= 24576 else _DOWN_A4W4_HOT_SEG_BLOCKS
    max_items = -(-expert_ids.shape[0] // seg_blocks) + w2.shape[0]
    work = torch.empty(4 * (1 + max_items), dtype=torch.int32, device=dev)
    y_i8, y_sc = _get_a4w4_y_i8_bufs(dev, sorted_ids.shape[0], w2.shape[1])
    pos = torch.empty(num_tokens * topk_weights.shape[1], dtype=torch.int32, device=dev)
    if rs_chunk_rows > 0:
        _module().down_reduce_a4w4_i8_rs(
            inter,
            inter_scale,
            w2.view(torch.uint8),
            w2_scale.view(torch.uint8),
            sorted_ids,
            expert_ids,
            num_valid,
            y_i8,
            y_sc,
            pos,
            topk_weights,
            work,
            out,
            block_m,
            seg_blocks,
            rs_world_size,
            rows_per_rank,
            rs_chunk_rows,
        )
    else:
        _module().down_reduce_a4w4_i8(
            inter,
            inter_scale,
            w2.view(torch.uint8),
            w2_scale.view(torch.uint8),
            sorted_ids,
            expert_ids,
            num_valid,
            y_i8,
            y_sc,
            pos,
            topk_weights,
            work,
            out,
            block_m,
            seg_blocks,
        )
    return out


_FUSED_DEC_SCRATCH: dict[
    torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_FUSED_DEC_MAX_TOKENS = 768


def _get_fused_decode_scratch(
    device: torch.device, num_tokens: int, hidden: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    entry = _FUSED_DEC_SCRATCH.get(device)
    cap = max(_FUSED_DEC_MAX_TOKENS, num_tokens)
    if entry is None or entry[0].shape[0] < cap or entry[0].shape[1] != hidden:
        a_fp8 = torch.empty((cap, hidden), dtype=torch.uint8, device=device)
        a_sc = torch.empty((cap, hidden // 32), dtype=torch.uint8, device=device)
        empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
        entry = (a_fp8, a_sc, empty_f32)
        _FUSED_DEC_SCRATCH[device] = entry
    return entry[0][:num_tokens], entry[1][:num_tokens], entry[2]


def k3_fused_decode_a8w4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    beta: float,
    linear_beta: float,
    out: Optional[torch.Tensor] = None,
    presorted_aux16: Optional[dict] = None,
    rem_max: int = 96,
) -> torch.Tensor:
    """Fused 1-stage gfx950 A8W4 decode MoE (H=3584, I=384, BM=16, topk=16).

    Accepts optional ``presorted_aux16`` dict (from ``sgl-amd-mono`` via
    ``aiter.presorted_moe``) to skip sorting and output zeroing entirely.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    if out is None:
        out = torch.empty(
            num_tokens,
            w2.shape[1],
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
    if num_tokens == 0:
        return out
    a_fp8, a_sc, empty_f32 = _get_fused_decode_scratch(
        hidden_states.device, num_tokens, hidden
    )
    if presorted_aux16 is not None:
        sorted_ids = presorted_aux16["sorted_token_ids"]
        sorted_wts = presorted_aux16["sorted_weights"]
        expert_ids = presorted_aux16["sorted_expert_ids"]
        num_valid = presorted_aux16["num_valid_ids"]
        out_already_zeroed = bool(
            presorted_aux16.get("moe_buf_zeroed", False)
            and presorted_aux16.get("moe_buf_ptr") == out.data_ptr()
        )
    else:
        sorted_ids, expert_ids, num_valid = _sort_routes(
            topk_ids.to(torch.int32) if topk_ids.dtype != torch.int32 else topk_ids,
            topk_weights,
            num_experts=num_experts,
            hidden=hidden,
            block_m=16,
        )
        sorted_wts = empty_f32
        out_already_zeroed = False
    w_f32 = (
        topk_weights
        if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
        else topk_weights.to(torch.float32).contiguous()
    )
    _module().fused_decode_a8w4(
        hidden_states,
        a_fp8,
        a_sc,
        w13.view(torch.uint8),
        w13_scale.view(torch.uint8),
        w2.view(torch.uint8),
        w2_scale.view(torch.uint8),
        sorted_ids,
        sorted_wts,
        w_f32,
        expert_ids,
        num_valid,
        out,
        float(beta),
        float(linear_beta),
        int(rem_max),
        bool(out_already_zeroed),
    )
    return out
