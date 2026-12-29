"""Blackwell (SM100/SM103) FP8 Q + int16-pair + Split-K + PDL QSA sparse decode.

Reads K/V directly from SGLang's NHD FP8 KV pool as ``int16`` pairs of E4M3
codes (eliminating the HBM gather/copy scratch used by the TRTLLM-gen path),
unpacks pairs via ``cvt.rn.f16x2.e4m3x2`` into even/odd FP16 halves, and chains
slot translation -> Split-K attention -> Split-K merge with PDL overlap.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip, is_npu, is_sm100_supported

_DECODE_NUM_WARPS = 4
_SM100_103_CAPABILITIES = ((10, 0), (10, 3))
# Below 96 rows, fused_kv_prepare's scratch fits in Blackwell's 126 MB L2 and
# beats the multi-kernel Triton split-K path; at >= 96 rows (c >= 24 with MTP-4),
# avoiding the HBM KV copy scratch wins by ~1.6x (+1.36 ms/step at c=64).
_MIN_FP8_DECODE_ROWS = 96

# (max_base_programs, block_n, target_splits, num_stages)
# Tuned for B300 (148 SMs): small batches split K heavily to fill SMs;
# bp=512 (bs=64 x MTP-4 x 2 KV heads) uses 2 splits to avoid wave-tail cliffs.
_DECODE_CONFIG_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (8, 32, 64, 3),
    (16, 64, 16, 5),
    (32, 64, 8, 5),
    (64, 64, 4, 5),
    (160, 64, 2, 5),
    (320, 64, 1, 5),
    (640, 64, 2, 5),
)
_DECODE_DEFAULT_CONFIG = (64, 1, 5)


def _supports_triton_pdl() -> bool:
    """Return whether the current GPU and Triton runtime support CUDA PDL."""
    cuda_extra = getattr(getattr(tl, "extra", None), "cuda", None)
    if cuda_extra is None or not (
        hasattr(cuda_extra, "gdc_wait") and hasattr(cuda_extra, "gdc_launch_dependents")
    ):
        return False
    return bool(current_arch().supports_pdl)


def _normalize_device(device: torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def is_qsa_fp8_decode_supported(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
) -> bool:
    """Return whether Blackwell FP8 int16-pair sparse decode can handle this batch."""
    if (
        is_npu()
        or is_hip()
        or not is_sm100_supported()
        or is_batch_invariant_mode_enabled()
    ):
        return False
    if not (q.is_cuda and k_buffer.is_cuda and v_buffer.is_cuda):
        return False
    if not (q.device == k_buffer.device == v_buffer.device):
        return False
    if torch.cuda.get_device_capability(q.device) not in _SM100_103_CAPABILITIES:
        return False
    if q.ndim != 3 or k_buffer.ndim != 3 or v_buffer.ndim != 3:
        return False
    if q.shape[0] < _MIN_FP8_DECODE_ROWS:
        return False
    if q.dtype != torch.bfloat16:
        return False
    if k_buffer.dtype != torch.float8_e4m3fn or v_buffer.dtype != torch.float8_e4m3fn:
        return False
    if v_buffer.shape != k_buffer.shape or q.shape[2] != k_buffer.shape[2]:
        return False
    if k_buffer.shape[1] <= 0 or q.shape[1] <= 0 or q.shape[1] % k_buffer.shape[1] != 0:
        return False
    head_dim = k_buffer.shape[2]
    if head_dim < 32 or head_dim % 16 != 0 or (head_dim & (head_dim - 1)) != 0:
        return False
    # int16 pair view requires contiguous head_dim and 16-byte aligned rows.
    if (
        k_buffer.stride(2) != 1
        or v_buffer.stride(2) != 1
        or k_buffer.stride(1) % 16 != 0
        or v_buffer.stride(1) % 16 != 0
        or k_buffer.stride(0) % 16 != 0
        or v_buffer.stride(0) % 16 != 0
        or (k_buffer.data_ptr() & 15) != 0
        or (v_buffer.data_ptr() & 15) != 0
    ):
        return False
    return True


def _select_decode_config(
    base_programs: int, selection_width: int
) -> tuple[int, int, int, int, int, bool]:
    """Select ``(block_n, num_tiles, num_splits, num_warps, num_stages, use_pdl)``."""
    block_n, target_splits, num_stages = _DECODE_DEFAULT_CONFIG
    for max_bp, bn, splits, stages in _DECODE_CONFIG_TABLE:
        if base_programs <= max_bp:
            block_n, target_splits, num_stages = bn, splits, stages
            break
    num_tiles = triton.cdiv(selection_width, block_n)
    num_splits = min(target_splits, num_tiles)
    # Enable PDL for both 2-kernel (slots -> decode, num_splits == 1) and
    # 3-kernel (slots -> decode -> merge, num_splits > 1) chains.
    use_pdl = _supports_triton_pdl()
    return (
        block_n,
        num_tiles,
        num_splits,
        _DECODE_NUM_WARPS,
        num_stages,
        use_pdl,
    )


def _max_partials_for_rows(
    max_rows: int, num_kv_heads: int, selection_width: int
) -> int:
    """Upper bound on ``rows * num_splits`` over ``1..max_rows`` for CG scratch."""
    best = 1
    for r in range(1, max(1, max_rows) + 1):
        _, _, splits, _, _, _ = _select_decode_config(r * num_kv_heads, selection_width)
        best = max(best, r * splits)
    return best


class QSAFP8DecodeWorkspace:
    """CUDA-graph-safe static workspace for Blackwell FP8 sparse decode."""

    def __init__(
        self,
        max_rows: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_slot_cols: int,
        device: torch.device,
    ) -> None:
        self.max_rows = max(1, max_rows)
        self.max_slot_cols = max_slot_cols
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        max_partials = _max_partials_for_rows(
            self.max_rows, num_kv_heads, max_slot_cols
        )
        self.slots = torch.empty(
            (self.max_rows, max_slot_cols), dtype=torch.int32, device=device
        )
        self.valid_counts = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=device
        )
        self.partial_output = torch.empty(
            (max_partials, num_q_heads, head_dim), dtype=torch.float32, device=device
        )
        self.partial_lse = torch.empty(
            (max_partials, num_q_heads), dtype=torch.float32, device=device
        )

    def fits(
        self,
        num_rows: int,
        slot_cols: int,
        num_splits: int,
        *,
        num_q_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> bool:
        if num_q_heads is not None and num_q_heads != self.num_q_heads:
            return False
        if head_dim is not None and head_dim != self.head_dim:
            return False
        if device is not None and _normalize_device(device) != self.slots.device:
            return False
        return (
            num_rows <= self.max_rows
            and slot_cols <= self.max_slot_cols
            and num_rows * num_splits <= self.partial_lse.shape[0]
        )


@triton.jit
def _e4m3_pairs_to_fp16(pairs, HIGH: tl.constexpr):
    """Unpack even (HIGH=False) or odd (HIGH=True) FP8-E4M3 bytes to fp16."""
    if HIGH:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            .reg .b16 lo, hi;
            prmt.b32 t, $1, 0, 0x3120;
            mov.b32 {lo, hi}, t;
            cvt.rn.f16x2.e4m3x2 $0, hi;
            }
            """,
            constraints="=r,r",
            args=[pairs],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )
    else:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            .reg .b16 lo, hi;
            prmt.b32 t, $1, 0, 0x3120;
            mov.b32 {lo, hi}, t;
            cvt.rn.f16x2.e4m3x2 $0, lo;
            }
            """,
            constraints="=r,r",
            args=[pairs],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )


@triton.jit(do_not_specialize=["total_slots", "max_seq_len"])
def _qsa_blocks_to_physical_slots_kernel(
    block_indices_ptr,
    query_positions_ptr,
    seq_lens_ptr,
    req_to_token_ptr,
    req_indices_ptr,
    slots_out_ptr,
    valid_counts_out_ptr,
    stride_blk_row,
    stride_r2t_row,
    stride_slots_row,
    total_slots,
    max_seq_len,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_TOPK_PAD: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    SLOT_COLS: tl.constexpr,
    CHUNK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    """Expand compact block indices + causal tail directly to physical KV slots."""
    row = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    req = tl.load(req_indices_ptr + row).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + row)
    query_pos = tl.load(query_positions_ptr + row)

    # Count valid compressed blocks in [0, BLOCK_TOPK).
    if BLOCK_TOPK > 0:
        blk_offs = tl.arange(0, BLOCK_TOPK_PAD)
        blk_vals = tl.load(
            block_indices_ptr + row * stride_blk_row + blk_offs,
            mask=blk_offs < BLOCK_TOPK,
            other=-1,
        )
        valid_block_count = tl.sum((blk_vals >= 0).to(tl.int32), axis=0)
        valid_token_count = tl.minimum(valid_block_count * COMPRESS_RATIO, TOKEN_TOPK)
    else:
        valid_token_count = 0

    visible_tokens = tl.maximum(query_pos + 1, 0)
    tail_start = (visible_tokens // COMPRESS_RATIO) * COMPRESS_RATIO
    raw_tail_count = tl.minimum(visible_tokens - tail_start, COMPRESS_RATIO - 1)
    # Clamp tail tokens to seq_len.
    tail_count = tl.maximum(0, tl.minimum(raw_tail_count, seq_len - tail_start))
    total_valid = tl.minimum(valid_token_count + tail_count, SLOT_COLS)

    tl.store(valid_counts_out_ptr + row, total_valid)

    r2t_row_ptr = req_to_token_ptr + req * stride_r2t_row
    out_row_ptr = slots_out_ptr + row * stride_slots_row
    offs = tl.arange(0, CHUNK)
    for start in tl.static_range(0, SLOT_COLS, CHUNK):
        cols = start + offs
        in_bounds = cols < SLOT_COLS
        is_expanded = cols < valid_token_count
        if BLOCK_TOPK > 0:
            blk_idx = tl.minimum(cols // COMPRESS_RATIO, BLOCK_TOPK - 1)
            blk = tl.load(
                block_indices_ptr + row * stride_blk_row + blk_idx,
                mask=is_expanded,
                other=-1,
            )
        else:
            blk = tl.full((CHUNK,), -1, dtype=tl.int32)
        blk_off = cols % COMPRESS_RATIO
        expanded_tok = blk * COMPRESS_RATIO + blk_off
        tail_off = cols - valid_token_count
        is_tail = (tail_off >= 0) & (tail_off < tail_count)
        logical_tok = tl.where(is_expanded, expanded_tok, tail_start + tail_off)
        valid_tok = (
            in_bounds
            & (is_expanded | is_tail)
            & (logical_tok >= 0)
            & (logical_tok < seq_len)
            & (logical_tok < max_seq_len)
        )
        safe_tok = tl.where(valid_tok, logical_tok, 0)
        phys_slot = tl.load(r2t_row_ptr + safe_tok, mask=valid_tok, other=-1)
        valid_slot = valid_tok & (phys_slot >= 0) & (phys_slot < total_slots)
        tl.store(
            out_row_ptr + cols,
            tl.where(valid_slot, phys_slot, -1),
            mask=in_bounds,
        )

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["total_slots", "max_seq_len"])
def _qsa_tokens_to_physical_slots_kernel(
    token_indices_ptr,
    seq_lens_ptr,
    req_to_token_ptr,
    req_indices_ptr,
    slots_out_ptr,
    valid_counts_out_ptr,
    stride_tok_row,
    stride_r2t_row,
    stride_slots_row,
    total_slots,
    max_seq_len,
    TOPK: tl.constexpr,
    SLOT_COLS: tl.constexpr,
    CHUNK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    """Translate expanded logical token indices [M, TOPK] to physical KV slots."""
    row = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    req = tl.load(req_indices_ptr + row).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + row)
    r2t_row_ptr = req_to_token_ptr + req * stride_r2t_row
    tok_row_ptr = token_indices_ptr + row * stride_tok_row
    out_row_ptr = slots_out_ptr + row * stride_slots_row

    offs = tl.arange(0, CHUNK)
    max_valid_plus_one = tl.zeros((), dtype=tl.int32)
    for start in tl.static_range(0, SLOT_COLS, CHUNK):
        cols = start + offs
        in_bounds = cols < SLOT_COLS
        in_topk = cols < TOPK
        logical_tok = tl.load(tok_row_ptr + cols, mask=in_topk, other=-1)
        valid_tok = (
            in_topk
            & (logical_tok >= 0)
            & (logical_tok < seq_len)
            & (logical_tok < max_seq_len)
        )
        safe_tok = tl.where(valid_tok, logical_tok, 0)
        phys_slot = tl.load(r2t_row_ptr + safe_tok, mask=valid_tok, other=-1)
        valid_slot = valid_tok & (phys_slot >= 0) & (phys_slot < total_slots)
        tl.store(
            out_row_ptr + cols,
            tl.where(valid_slot, phys_slot, -1),
            mask=in_bounds,
        )
        chunk_max = tl.max(tl.where(valid_slot, cols + 1, 0), axis=0)
        max_valid_plus_one = tl.maximum(max_valid_plus_one, chunk_max)

    tl.store(valid_counts_out_ptr + row, max_valid_plus_one)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_sparse_fp8_decode_kernel(
    q_pairs_ptr,
    k_pairs_ptr,
    v_pairs_ptr,
    slots_ptr,
    valid_counts_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    stride_q_row,
    stride_q_head,
    stride_k_slot,
    stride_k_head,
    stride_v_slot,
    stride_v_head,
    stride_slots_row,
    stride_output_row,
    stride_output_head,
    num_rows,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    """Blackwell FP8 int16-pair single-pass / Split-K sparse decode kernel."""
    HALF: tl.constexpr = HEAD_DIM // 2
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    pair_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE

    q_pair_ptrs = (
        q_pairs_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + pair_offsets[None, :]
    )
    # Issue Q load BEFORE gdc_wait so Q fetch overlaps the tail of the slot pass.
    q_pairs = tl.load(q_pair_ptrs, mask=head_mask, other=0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    valid_count = tl.load(valid_counts_ptr + row)

    query_even = _e4m3_pairs_to_fp16(q_pairs, False)
    query_odd = _e4m3_pairs_to_fp16(q_pairs, True)
    score_scale = softmax_scale * 1.4426950408889634

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(valid_count, BLOCK_N))
    k_head_ptr = k_pairs_ptr + kv_head * stride_k_head
    v_head_ptr = v_pairs_ptr + kv_head * stride_v_head
    slots_row_ptr = slots_ptr + row * stride_slots_row

    for tile in tl.range(split_id, tile_end, NUM_SPLITS, num_stages=NUM_STAGES):
        slot = tl.load(slots_row_ptr + tile * BLOCK_N + column_offsets)
        valid = slot >= 0
        safe_slot = tl.maximum(slot, 0).to(tl.int64)
        k_tok_off = tl.multiple_of(safe_slot * stride_k_slot, 8)
        v_tok_off = tl.multiple_of(safe_slot * stride_v_slot, 8)
        key_pairs = tl.trans(
            tl.load(
                k_head_ptr + k_tok_off[:, None] + pair_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
        )
        value_pairs = tl.load(
            v_head_ptr + v_tok_off[:, None] + pair_offsets[None, :],
            mask=valid[:, None],
            other=0,
        )
        scores = tl.dot(query_even, _e4m3_pairs_to_fp16(key_pairs, False)) + tl.dot(
            query_odd, _e4m3_pairs_to_fp16(key_pairs, True)
        )
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        probabilities_fp16 = probabilities.to(tl.float16)
        acc_even = tl.dot(
            probabilities_fp16,
            _e4m3_pairs_to_fp16(value_pairs, False),
            acc=acc_even * alpha[:, None],
        )
        acc_odd = tl.dot(
            probabilities_fp16,
            _e4m3_pairs_to_fp16(value_pairs, True),
            acc=acc_odd * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output_even = tl.where(has_values[:, None], acc_even * inv_normalizer[:, None], 0.0)
    output_odd = tl.where(has_values[:, None], acc_odd * inv_normalizer[:, None], 0.0)

    if NUM_SPLITS == 1:
        normalized_output = tl.reshape(
            tl.join(
                output_even.to(output_ptr.dtype.element_ty),
                output_odd.to(output_ptr.dtype.element_ty),
            ),
            (BLOCK_M, HEAD_DIM),
        )
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=head_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_rows + row
        out_fp32 = tl.reshape(tl.join(output_even, output_odd), (BLOCK_M, HEAD_DIM))
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            out_fp32,
            mask=head_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    """LogSumExp reduction across Split-K partials."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged.to(output_ptr.dtype.element_ty),
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_sparse_fp8_decode_sm100(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_pool_indices: torch.Tensor,
    indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    scale: float,
    *,
    is_block_indices: bool = False,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    query_positions: Optional[torch.Tensor] = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    workspace: Optional[QSAFP8DecodeWorkspace] = None,
) -> torch.Tensor:
    """Run Blackwell FP8 int16-pair Split-K + PDL QSA sparse decode from KV pool."""
    num_rows, num_q_heads, head_dim = q.shape
    selection_width = (
        token_topk + compress_ratio - 1 if is_block_indices else int(indices.shape[1])
    )
    if num_rows == 0 or selection_width <= 0:
        return torch.zeros(q.shape, dtype=q.dtype, device=q.device)

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)

    num_kv_heads = k_buffer.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))

    block_n, num_tiles, num_splits, num_warps, num_stages, use_pdl = (
        _select_decode_config(num_rows * num_kv_heads, selection_width)
    )
    slot_cols = num_tiles * block_n
    device = q.device

    if workspace is not None and workspace.fits(
        num_rows,
        slot_cols,
        num_splits,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        device=device,
    ):
        slots_buf = workspace.slots[:num_rows, :slot_cols]
        valid_counts = workspace.valid_counts[:num_rows]
        partial_output = (
            workspace.partial_output[: num_rows * num_splits]
            if num_splits > 1
            else None
        )
        partial_lse = (
            workspace.partial_lse[: num_rows * num_splits] if num_splits > 1 else None
        )
    else:
        slots_buf = torch.empty((num_rows, slot_cols), dtype=torch.int32, device=device)
        valid_counts = torch.empty((num_rows,), dtype=torch.int32, device=device)
        partial_output = (
            torch.empty(
                (num_splits, num_rows, num_q_heads, head_dim),
                dtype=torch.float32,
                device=device,
            )
            if num_splits > 1
            else None
        )
        partial_lse = (
            torch.empty(
                (num_splits, num_rows, num_q_heads),
                dtype=torch.float32,
                device=device,
            )
            if num_splits > 1
            else None
        )

    r2t = req_to_token
    if r2t.device != device or r2t.stride(1) != 1:
        r2t = r2t.to(device=device).contiguous()
    total_slots = int(k_buffer.shape[0])
    max_seq_len = int(r2t.shape[1])
    req_idx = row_req_pool_indices
    if (
        req_idx.device != device
        or req_idx.dtype not in (torch.int32, torch.int64)
        or not req_idx.is_contiguous()
    ):
        req_idx = req_idx.to(device=device, dtype=torch.int32).contiguous()
    seq_lens = sequence_lengths.to(device=device, dtype=torch.int32).contiguous()
    indices_i32 = indices.to(device=device, dtype=torch.int32).contiguous()

    # Quantize Q before the slot pass so the slots -> decode -> merge PDL chain
    # stays contiguous and decode can prefetch Q before gdc_wait().
    q_fp8 = q.to(torch.float8_e4m3fn).contiguous()
    q_pairs = q_fp8.view(torch.int16)
    k_pairs = k_buffer.view(torch.int16)
    v_pairs = v_buffer.view(torch.int16)

    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    chunk = 1024 if slot_cols >= 1024 else triton.next_power_of_2(max(slot_cols, 64))
    if is_block_indices:
        if query_positions is None:
            raise ValueError("query_positions is required when is_block_indices=True")
        pos_i32 = query_positions.to(device=device, dtype=torch.int32).contiguous()
        block_topk = int(indices_i32.shape[1])
        _qsa_blocks_to_physical_slots_kernel[(num_rows,)](
            indices_i32,
            pos_i32,
            seq_lens,
            r2t,
            req_idx,
            slots_buf,
            valid_counts,
            indices_i32.stride(0),
            r2t.stride(0),
            slots_buf.stride(0),
            total_slots,
            max_seq_len,
            BLOCK_TOPK=block_topk,
            BLOCK_TOPK_PAD=triton.next_power_of_2(max(block_topk, 1)),
            COMPRESS_RATIO=compress_ratio,
            TOKEN_TOPK=token_topk,
            SLOT_COLS=slot_cols,
            CHUNK=chunk,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl_kwargs,
        )
    else:
        _qsa_tokens_to_physical_slots_kernel[(num_rows,)](
            indices_i32,
            seq_lens,
            r2t,
            req_idx,
            slots_buf,
            valid_counts,
            indices_i32.stride(0),
            r2t.stride(0),
            slots_buf.stride(0),
            total_slots,
            max_seq_len,
            TOPK=int(indices_i32.shape[1]),
            SLOT_COLS=slot_cols,
            CHUNK=chunk,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl_kwargs,
        )

    _qsa_sparse_fp8_decode_kernel[(num_rows, num_kv_heads, num_splits)](
        q_pairs,
        k_pairs,
        v_pairs,
        slots_buf,
        valid_counts,
        partial_output,
        partial_lse,
        out,
        float(scale) * float(k_scale),
        float(v_scale),
        q_pairs.stride(0),
        q_pairs.stride(1),
        k_pairs.stride(0),
        k_pairs.stride(1),
        v_pairs.stride(0),
        v_pairs.stride(1),
        slots_buf.stride(0),
        out.stride(0),
        out.stride(1),
        num_rows,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_q_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NUM_STAGES=num_stages,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
        **pdl_kwargs,
    )

    if num_splits > 1:
        _qsa_merge_splitk_kernel[(num_rows, num_q_heads)](
            partial_output,
            partial_lse,
            out,
            out.stride(0),
            out.stride(1),
            num_rows,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            USE_PDL=use_pdl,
            num_warps=2,
            num_stages=1,
            **pdl_kwargs,
        )

    return out


__all__ = [
    "QSAFP8DecodeWorkspace",
    "is_qsa_fp8_decode_supported",
    "qsa_sparse_fp8_decode_sm100",
]
