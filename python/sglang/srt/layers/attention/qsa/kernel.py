"""CUDA kernels and tensor transforms for simple QSA."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip, is_npu

_is_npu = is_npu()

_FLASHINFER_GVR2_CCS = frozenset({(10, 0), (10, 3), (10, 7)})
_FLASHINFER_GVR2_SUPPORTED_K = frozenset({512})
_UNINITIALIZED = object()
_flashinfer_gvr2_topk_fn = _UNINITIALIZED
_flashinfer_gvr2_check_fn = None
_device_capability_cache: dict[int, tuple[int, int]] = {}


def _get_cuda_device_capability(device: torch.device) -> Optional[tuple[int, int]]:
    if device.type == "cuda":
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        cached = _device_capability_cache.get(dev_idx)
        if cached is not None:
            return cached
        try:
            cc = torch.cuda.get_device_capability(dev_idx)
        except Exception:
            return None
        _device_capability_cache[dev_idx] = cc
        return cc
    try:
        return torch.cuda.get_device_capability(device)
    except Exception:
        return None


def _get_flashinfer_gvr2_topk():
    """Lazily import FlashInfer's self-sampling GVR V2 varlen top-K entrypoint."""
    global _flashinfer_gvr2_topk_fn, _flashinfer_gvr2_check_fn
    if _flashinfer_gvr2_topk_fn is _UNINITIALIZED:
        try:
            from flashinfer.topk_varlen import topk_varlen as _fi_topk_varlen

            _flashinfer_gvr2_topk_fn = getattr(_fi_topk_varlen, "top_k_varlen", None)
            _flashinfer_gvr2_check_fn = getattr(
                _fi_topk_varlen, "_gvr2_top_k_varlen_check", None
            )
        except Exception:
            _flashinfer_gvr2_topk_fn = None
            _flashinfer_gvr2_check_fn = None
    return _flashinfer_gvr2_topk_fn, _flashinfer_gvr2_check_fn


def can_use_flashinfer_gvr2_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
) -> bool:
    """Return whether FlashInfer ``top_k_varlen(..., backend='gvr_2')`` can run.

    ``gvr_2`` requires datacenter Blackwell/Rubin (SM100/103/107), CuTe DSL,
    zero-based row offsets, fp32 2-D contiguous-inner logits with 16-byte
    alignment and 4-element row stride alignment, and K == 512.
    Batch-invariant mode stays on ``top_k_ragged_transform(deterministic=True)``.
    """
    if (
        _is_npu
        or is_hip()
        or not logits.is_cuda
        or is_batch_invariant_mode_enabled()
        or logits.dtype != torch.float32
        or topk not in _FLASHINFER_GVR2_SUPPORTED_K
        or logits.ndim != 2
        or logits.shape[0] <= 0
        or logits.shape[1] <= 0
        or logits.stride(1) != 1
        or lengths.ndim != 1
        or lengths.shape[0] != logits.shape[0]
        or lengths.dtype != torch.int32
        or lengths.device != logits.device
        or not lengths.is_contiguous()
    ):
        return False
    if logits.shape[0] > 1 and logits.stride(0) < logits.shape[1]:
        return False
    npad = logits.stride(0) if logits.shape[0] > 1 else logits.shape[1]
    if npad % 4 != 0 or (logits.data_ptr() & 15) != 0:
        return False

    cc = _get_cuda_device_capability(logits.device)
    if cc not in _FLASHINFER_GVR2_CCS:
        return False

    topk_fn, check_fn = _get_flashinfer_gvr2_topk()
    if topk_fn is None or check_fn is None:
        return False
    try:
        return bool(
            check_fn(
                logits,
                lengths,
                topk,
                compress_ratio=1,
                backend="gvr_2",
            )
        )
    except Exception:
        return False


def average_pool_qsa_keys(key_groups: torch.Tensor) -> torch.Tensor:
    """FP32-average complete key groups shaped ``[groups, ratio, kv_heads, dim]``."""

    if key_groups.ndim != 4:
        raise ValueError(
            "QSA key groups must be [groups, ratio, kv_heads, head_dim], "
            f"got {key_groups.shape}"
        )
    return key_groups.float().mean(dim=1).to(key_groups.dtype)


def qsa_fast_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Select compressed blocks with platform kernels or a Torch reference.

    Return int32 indices of shape [rows, topk], relative to each row's start.
    Valid indices precede any -1 padding.
    """

    lengths = (row_ends - row_starts).to(device=logits.device, dtype=torch.int32)
    starts = row_starts.to(device=logits.device, dtype=torch.int32)
    if _is_npu:
        from sgl_kernel_npu.operators.indexer import qsa_topk as fast_topk

        # Upstream supplies contiguous bounds and finite scores within each
        # valid interval. Unsupported metadata/errors must not silently fall back.
        return fast_topk(logits, lengths, topk, starts)

    if logits.is_cuda:
        if is_batch_invariant_mode_enabled() and not is_hip():
            from flashinfer import TopKTieBreak, top_k_ragged_transform

            return top_k_ragged_transform(
                logits,
                torch.zeros_like(starts),
                lengths,
                topk,
                deterministic=True,
                tie_break=TopKTieBreak.SMALL,
                dsa_graph_safe=True,
                row_starts=starts,
            )
        if topk == 512:
            # Prefer the JIT kernel: it ships with the sglang python package,
            # so top-k 512 works regardless of the installed sgl_kernel version.
            from sglang.kernels.ops.attention.fast_topk import fast_topk

            return fast_topk(logits, lengths, topk=512, row_starts=starts)

        from sgl_kernel import top_k as top_k_module

        supported_topk = getattr(top_k_module, "_FAST_TOPK_SUPPORTED_K", (2048,))
        if topk in supported_topk:
            return top_k_module.fast_topk_v2(
                logits, lengths, topk=topk, row_starts=starts
            )
        raise ValueError(
            f"QSA top-k {topk} is unsupported by sgl_kernel; "
            f"supported values are {supported_topk}"
        )

    # CPU/reference path mirrors the CUDA operator's fixed-width, relative output.
    output = torch.full(
        (logits.shape[0], topk),
        -1,
        dtype=torch.int32,
        device=logits.device,
    )
    for row in range(logits.shape[0]):
        start = int(starts[row])
        length = int(lengths[row])
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(
                logits[row, start : start + length], width
            ).indices.to(torch.int32)
    return output


def qsa_fast_topk_zero_start(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Zero-based row top-K for QSA decode and relative prefill.

    On datacenter Blackwell/Rubin (SM100/103/107) in regular mode, dispatches
    to FlashInfer's self-sampling ``top_k_varlen(..., backend='gvr_2')`` kernel
    (with ``compress_ratio=1`` because ``lengths`` are already in compressed
    block units). Like SGLang's JIT ``fast_topk``, ``gvr_2`` skips score reads
    for short rows (``length <= topk``) and emits ``0..length-1`` plus ``-1``
    padding, preserving the ``min_scored_len`` contract in ``qsa_mqa_decode``.
    """
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        return torch.full(
            (logits.shape[0], topk),
            -1,
            dtype=torch.int32,
            device=logits.device,
        )
    lengths_i32 = lengths.to(device=logits.device, dtype=torch.int32).contiguous()
    if not _is_npu and logits.is_cuda:
        if is_batch_invariant_mode_enabled() and not is_hip():
            from flashinfer import TopKTieBreak, top_k_ragged_transform

            zeros = torch.zeros_like(lengths_i32)
            return top_k_ragged_transform(
                logits,
                zeros,
                lengths_i32,
                topk,
                deterministic=True,
                tie_break=TopKTieBreak.SMALL,
                dsa_graph_safe=True,
                row_starts=zeros,
            )
        if can_use_flashinfer_gvr2_topk(logits, lengths_i32, topk):
            topk_fn, _ = _get_flashinfer_gvr2_topk()
            return topk_fn(
                logits,
                lengths_i32,
                topk,
                compress_ratio=1,
                backend="gvr_2",
            )[0]
        if topk == 512:
            from sglang.kernels.ops.attention.fast_topk import fast_topk

            return fast_topk(logits, lengths_i32, topk=512, row_starts=None)

    row_starts = torch.zeros_like(lengths_i32)
    return qsa_fast_topk(logits, row_starts, lengths_i32, topk=topk)


def torch_expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Expand compressed block indices into fixed-width logical token indices."""

    block_topk = (token_topk + compress_ratio - 1) // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    if block_indices.ndim != 2 or block_indices.shape[1] != block_topk:
        raise ValueError(
            f"expected block indices [M, {block_topk}], got "
            f"{tuple(block_indices.shape)}"
        )
    rows = block_indices.shape[0]
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError("query positions and sequence lengths must match top-k rows")

    device = block_indices.device
    blocks = block_indices.long()
    offsets = torch.arange(compress_ratio, device=device, dtype=torch.long)
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]

    query_positions = query_positions.to(device=device, dtype=torch.long)
    sequence_lengths = sequence_lengths.to(device=device, dtype=torch.long)
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=device, dtype=torch.long)
    visible_tokens = query_positions + 1
    tail_start = (
        torch.div(visible_tokens, compress_ratio, rounding_mode="floor")
        * compress_ratio
    )
    tail_count = visible_tokens - tail_start
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count.unsqueeze(1)) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat([expanded, tail], dim=1)
    # Keep all valid entries contiguous. This is required by the FA2 packing path.
    order = torch.arange(final_topk, device=device).unsqueeze(0).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + final_topk)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


@triton.jit
def _expand_qsa_block_indices_kernel(
    block_indices,
    query_positions,
    sequence_lengths,
    output,
    block_stride: tl.constexpr,
    output_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    FINAL_TOPK: tl.constexpr,
    OUTPUT_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, OUTPUT_BLOCK_SIZE)
    sequence_length = tl.load(sequence_lengths + row)

    source_block_cols = cols // COMPRESS_RATIO
    offsets = cols % COMPRESS_RATIO
    blocks = tl.load(
        block_indices + row * block_stride + source_block_cols,
        mask=(cols < TOKEN_TOPK) & (source_block_cols < BLOCK_TOPK),
        other=-1,
    )
    expanded = blocks * COMPRESS_RATIO + offsets
    expanded_valid = (
        (cols < TOKEN_TOPK)
        & (blocks >= 0)
        & (expanded >= 0)
        & (expanded < sequence_length)
    )

    valid_block_count = tl.sum(
        (
            (cols < BLOCK_TOPK)
            & (
                tl.load(
                    block_indices + row * block_stride + cols,
                    mask=cols < BLOCK_TOPK,
                    other=-1,
                )
                >= 0
            )
        ).to(tl.int32),
        axis=0,
    )
    valid_token_count = tl.minimum(valid_block_count * COMPRESS_RATIO, TOKEN_TOPK)

    query_position = tl.load(query_positions + row)
    visible_tokens = query_position + 1
    tail_start = (visible_tokens // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_offset = cols - valid_token_count
    tail_count = visible_tokens - tail_start
    tail = tail_start + tail_offset
    tail_valid = (
        (tail_offset >= 0)
        & (tail_offset < COMPRESS_RATIO - 1)
        & (tail_offset < tail_count)
        & (tail < sequence_length)
    )

    result = tl.where(
        expanded_valid & (cols < valid_token_count),
        expanded,
        tl.where(tail_valid, tail, -1),
    )
    tl.store(
        output + row * output_stride + cols,
        result,
        mask=cols < FINAL_TOPK,
    )


def triton_expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUDA fast path for fast_topk_v2 output (valid blocks precede -1 padding)."""
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    if out is not None:
        if (
            out.shape != (rows, final_topk)
            or out.dtype != torch.int32
            or out.device != block_indices.device
            or out.stride(1) != 1
            or (rows > 1 and out.stride(0) < final_topk)
        ):
            raise ValueError(
                f"invalid expand_qsa_block_indices out buffer: "
                f"shape={tuple(out.shape)} dtype={out.dtype} stride={out.stride()}"
            )
        output = out
    else:
        output = torch.empty(
            (rows, final_topk), dtype=torch.int32, device=block_indices.device
        )
    if rows == 0:
        return output
    _expand_qsa_block_indices_kernel[(rows,)](
        block_indices,
        query_positions,
        sequence_lengths,
        output,
        block_indices.stride(0),
        output.stride(0),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        FINAL_TOPK=final_topk,
        OUTPUT_BLOCK_SIZE=triton.next_power_of_2(final_topk),
        num_warps=8,
    )
    return output


@triton.jit(do_not_specialize=["table_stride", "total_blocks"])
def _gather_qsa_compressed_keys_kernel(
    compressed,
    output,
    token_slot_table,
    cu_blocks,
    table_stride,
    total_blocks,
    RATIO: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    sequence = tl.program_id(1)
    start = tl.load(cu_blocks + sequence)
    count = tl.load(cu_blocks + sequence + 1) - start
    blocks = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    # The device offsets must agree with the host sizes; never write past them.
    valid = (blocks < count) & (start + blocks < total_blocks)
    # A block's compressed slot is its first token's slot // ratio: the
    # allocator is page-aligned, so the group is contiguous in one page.
    first = tl.load(
        token_slot_table + sequence.to(tl.int64) * table_stride + blocks * RATIO,
        mask=valid,
        other=0,
    ).to(tl.int64)
    cols = tl.arange(0, ROW)
    keys = tl.load(
        compressed + (first // RATIO)[:, None] * ROW + cols[None, :],
        mask=valid[:, None],
    )
    rows = (start + blocks).to(tl.int64)
    tl.store(output + rows[:, None] * ROW + cols[None, :], keys, mask=valid[:, None])


def gather_qsa_compressed_keys(
    compressed: torch.Tensor,
    token_slot_table: torch.Tensor,
    cu_blocks: torch.Tensor,
    total_blocks: int,
    max_blocks: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Every sequence's complete compressed keys, packed in sequence order, in
    one launch: rows ``cu_blocks[i]:cu_blocks[i + 1]`` are sequence ``i``'s
    blocks. ``total_blocks``/``max_blocks`` are host ints."""
    heads, dim = compressed.shape[1:]
    output = compressed.new_empty((total_blocks, heads, dim))
    if total_blocks == 0:
        return output
    # Copy raw bytes: one kernel for every cache dtype (bf16 or FP8).
    row = heads * dim * compressed.element_size()
    assert compressed.is_contiguous() and row == triton.next_power_of_2(row)
    assert token_slot_table.stride(-1) == 1
    block_b = 64
    _gather_qsa_compressed_keys_kernel[
        (triton.cdiv(max_blocks, block_b), cu_blocks.shape[0] - 1)
    ](
        compressed.view(torch.uint8),
        output.view(torch.uint8),
        token_slot_table,
        cu_blocks,
        token_slot_table.stride(0),
        total_blocks,
        RATIO=compress_ratio,
        ROW=row,
        BLOCK_B=block_b,
        num_warps=4,
    )
    return output


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Expand compressed blocks with platform kernels or the Torch fallback."""

    block_topk = (token_topk + compress_ratio - 1) // compress_ratio
    if block_indices.ndim != 2 or block_indices.shape[1] != block_topk:
        raise ValueError(
            f"expected block indices [M, {block_topk}], got "
            f"{tuple(block_indices.shape)}"
        )
    rows = block_indices.shape[0]
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError("query positions and sequence lengths must match top-k rows")
    if _is_npu:
        from sgl_kernel_npu.operators.indexer import expand_qsa_blocks as expand_blocks

        # The package wrapper owns the model contract and its internal dispatch.
        # Unsupported metadata must not silently enter the generic reference.
        result = expand_blocks(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio,
            token_topk,
        )
        if out is not None:
            out.copy_(result)
            return out
        return result
    if block_indices.is_cuda:
        # The Triton kernel loads positions/lengths as scalars, so any integer
        # dtype works; skip the int64 conversion copies.
        return triton_expand_qsa_block_indices(
            block_indices.contiguous(),
            query_positions.to(device=block_indices.device).contiguous(),
            sequence_lengths.to(device=block_indices.device).contiguous(),
            compress_ratio,
            token_topk,
            out=out,
        )
    result = torch_expand_qsa_block_indices(
        block_indices,
        query_positions,
        sequence_lengths,
        compress_ratio,
        token_topk,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for sparse GQA over physical token slots."""

    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("q, k_cache and v_cache must be rank-3 tensors")
    if token_slots.ndim != 2 or token_slots.shape[0] != q.shape[0]:
        raise ValueError(
            "token slots must be [query_tokens, selected_tokens], got "
            f"{token_slots.shape}"
        )
    if q.shape[-1] != k_cache.shape[-1] or q.shape[-1] != v_cache.shape[-1]:
        raise ValueError("Q/K/V head dimensions must match")
    if q.shape[1] % k_cache.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    return qsa_sparse_attention_reference(
        q, k_cache, v_cache, token_slots, softmax_scale
    )


def qsa_sparse_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Device-agnostic sparse GQA reference."""

    scale = softmax_scale or q.shape[-1] ** -0.5
    outputs = []
    repeats = q.shape[1] // k_cache.shape[1]
    for row in range(q.shape[0]):
        valid = token_slots[row] >= 0
        slots = token_slots[row, valid].long()
        if slots.numel() == 0:
            outputs.append(torch.zeros_like(q[row]))
            continue
        keys = k_cache.index_select(0, slots).repeat_interleave(repeats, dim=1)
        values = v_cache.index_select(0, slots).repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float()) * scale
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(
            torch.einsum("hk,khd->hd", probabilities, values.float()).to(q.dtype)
        )
    return torch.stack(outputs)


__all__ = [
    "average_pool_qsa_keys",
    "can_use_flashinfer_gvr2_topk",
    "expand_qsa_block_indices",
    "gather_qsa_compressed_keys",
    "torch_expand_qsa_block_indices",
    "triton_expand_qsa_block_indices",
    "qsa_fast_topk",
    "qsa_fast_topk_zero_start",
    "qsa_sparse_attention",
    "qsa_sparse_attention_reference",
]
