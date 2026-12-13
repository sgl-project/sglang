# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Bit-preserving INT32 pack and FP32 LSE-merge kernels for NPU DCP all-to-all.

Ported from vllm-ascend's ``sfa_dcp_exchange`` / ``sfa_dcp_merge`` kernels:
packs BF16 attention partials (2 elements per INT32 word) together with raw
bitcast FP32 LSE values so one INT32 all-to-all carries both without losing LSE
precision, then merges the strided receive views directly on NPU vector cores.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from sglang.kernels.ops.attention.npu_dcp.triton_utils import (
    get_element,
    get_npu_vectorcore_num,
    is_triton_ascend_available,
    tl,
    triton,
)

# UB threshold measured on Ascend A2/A3: keep un-tiled vector packs for small
# payloads and tile larger batches within 4096-word blocks.
_FULL_PACK_VECTOR_ELEMENTS = 16384
_PACK_BLOCK_ELEMENTS = 4096


if triton is not None:

    @triton.jit
    def _pack_t1_peer(
        output_words_ptr,
        lse_ptr,
        sum_ptr,
        send_ptr,
        LOCAL_HEADS: tl.constexpr,
        HEAD_WORDS: tl.constexpr,
        FROM_STATS: tl.constexpr,
    ):
        peer = tl.program_id(0).to(tl.int64)
        OUTPUT_WORDS: tl.constexpr = LOCAL_HEADS * HEAD_WORDS
        PEER_WORDS: tl.constexpr = OUTPUT_WORDS + LOCAL_HEADS
        word = tl.arange(0, OUTPUT_WORDS)
        values = tl.load(
            output_words_ptr + peer * OUTPUT_WORDS + word,
            mask=word < OUTPUT_WORDS,
            other=0,
        )
        tl.store(send_ptr + peer * PEER_WORDS + word, values, mask=word < OUTPUT_WORDS)
        local_head = tl.arange(0, LOCAL_HEADS)
        head_mask = local_head < LOCAL_HEADS
        stats = tl.load(
            lse_ptr + peer * LOCAL_HEADS + local_head,
            mask=head_mask,
            other=0.0,
        )
        if FROM_STATS:
            totals = tl.load(
                sum_ptr + peer * LOCAL_HEADS + local_head,
                mask=head_mask,
                other=1.0,
            )
            stats += tl.log(totals)
        tl.store(
            send_ptr + peer * PEER_WORDS + OUTPUT_WORDS + local_head,
            stats.to(tl.int32, bitcast=True),
            mask=head_mask,
        )

    @triton.jit(do_not_specialize=["tokens"])
    def _pack_token_peer(
        output_words_ptr,
        lse_ptr,
        sum_ptr,
        send_ptr,
        output_stride_token_words,
        output_stride_head_words,
        lse_stride_token,
        lse_stride_head,
        sum_stride_token,
        sum_stride_head,
        tokens,
        LOCAL_HEADS: tl.constexpr,
        HEAD_WORDS: tl.constexpr,
        STATS_TILE: tl.constexpr,
        FROM_STATS: tl.constexpr,
    ):
        peer = tl.program_id(0).to(tl.int64)
        OUTPUT_WORDS: tl.constexpr = LOCAL_HEADS * HEAD_WORDS
        tokens_i64 = tl.cast(tokens, tl.int64)
        peer_words = tokens_i64 * (OUTPUT_WORDS + LOCAL_HEADS)
        word = tl.arange(0, OUTPUT_WORDS)
        local_head = word // HEAD_WORDS
        dim_word = word % HEAD_WORDS
        peer_base = peer * peer_words
        for token in range(tokens):
            token_i64 = tl.cast(token, tl.int64)
            values = tl.load(
                output_words_ptr
                + token_i64 * output_stride_token_words
                + (peer * LOCAL_HEADS + local_head) * output_stride_head_words
                + dim_word
            )
            tl.store(send_ptr + peer_base + token_i64 * OUTPUT_WORDS + word, values)
        total_stats = tokens * LOCAL_HEADS
        for start in range(0, total_stats, STATS_TILE):
            index = start + tl.arange(0, STATS_TILE)
            stats_mask = index < total_stats
            stats_token = (index // LOCAL_HEADS).to(tl.int64)
            head = (index % LOCAL_HEADS).to(tl.int64)
            stats = tl.load(
                lse_ptr
                + stats_token * lse_stride_token
                + (peer * LOCAL_HEADS + head) * lse_stride_head,
                mask=stats_mask,
                other=0.0,
            )
            if FROM_STATS:
                totals = tl.load(
                    sum_ptr
                    + stats_token * sum_stride_token
                    + (peer * LOCAL_HEADS + head) * sum_stride_head,
                    mask=stats_mask,
                    other=1.0,
                )
                stats += tl.log(totals)
            tl.store(
                send_ptr + peer_base + tokens_i64 * OUTPUT_WORDS + index,
                stats.to(tl.int32, bitcast=True),
                mask=stats_mask,
            )

    @triton.jit(do_not_specialize=["tokens"])
    def _pack_token_peer_tiled(
        output_words_ptr,
        lse_ptr,
        sum_ptr,
        send_ptr,
        output_stride_token_words,
        output_stride_head_words,
        lse_stride_token,
        lse_stride_head,
        sum_stride_token,
        sum_stride_head,
        tokens,
        LOCAL_HEADS: tl.constexpr,
        HEAD_WORDS: tl.constexpr,
        BLOCK: tl.constexpr,
        FROM_STATS: tl.constexpr,
    ):
        peer = tl.program_id(0).to(tl.int64)
        OUTPUT_WORDS: tl.constexpr = LOCAL_HEADS * HEAD_WORDS
        BLOCK_D: tl.constexpr = HEAD_WORDS if HEAD_WORDS < 256 else 256
        BLOCK_H: tl.constexpr = (
            LOCAL_HEADS if LOCAL_HEADS < BLOCK // BLOCK_D else BLOCK // BLOCK_D
        )
        tokens_i64 = tl.cast(tokens, tl.int64)
        output_size = tokens_i64 * OUTPUT_WORDS
        peer_base = peer * (output_size + tokens_i64 * LOCAL_HEADS)
        # Explicit head/feature tiles keep GM copies contiguous on Ascend.
        heads = tl.arange(0, BLOCK_H)
        dims = tl.arange(0, BLOCK_D)
        for token in range(tl.program_id(1), tokens, tl.num_programs(1)):
            token_i64 = tl.cast(token, tl.int64)
            for head_start in range(0, LOCAL_HEADS, BLOCK_H):
                head = head_start + heads
                for dim_start in range(0, HEAD_WORDS, BLOCK_D):
                    dim = dim_start + dims
                    values = tl.load(
                        output_words_ptr
                        + token_i64 * output_stride_token_words
                        + (peer * LOCAL_HEADS + head[:, None])
                        * output_stride_head_words
                        + dim[None, :]
                    )
                    tl.store(
                        send_ptr
                        + peer_base
                        + token_i64 * OUTPUT_WORDS
                        + head[:, None] * HEAD_WORDS
                        + dim[None, :],
                        values,
                    )
                stats = tl.load(
                    lse_ptr
                    + token_i64 * lse_stride_token
                    + (peer * LOCAL_HEADS + head) * lse_stride_head
                )
                if FROM_STATS:
                    totals = tl.load(
                        sum_ptr
                        + token_i64 * sum_stride_token
                        + (peer * LOCAL_HEADS + head) * sum_stride_head
                    )
                    stats += tl.log(totals)
                tl.store(
                    send_ptr + peer_base + output_size + token_i64 * LOCAL_HEADS + head,
                    stats.to(tl.int32, bitcast=True),
                )

    @triton.jit(
        do_not_specialize=[
            "lse_stride_rank",
            "lse_stride_axis1",
            "head_count",
            "total_tiles",
            "num_programs",
        ]
    )
    def _fused_merge_kernel(
        out_ptr,
        lse_ptr,
        result_ptr,
        out_stride_rank,
        out_stride_axis1,
        out_stride_axis2,
        lse_stride_rank,
        lse_stride_axis1,
        head_count,
        head_dim,
        total_tiles,
        num_programs,
        RANKS: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rank_ids = tl.arange(0, RANKS)
        dim_tiles = tl.cdiv(head_dim, BLOCK_D)
        for tile in tl.range(pid, total_tiles, num_programs):
            row = tile // dim_tiles
            dim = (tile % dim_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = dim < head_dim
            token = (row // head_count).to(tl.int64)
            head = (row % head_count).to(tl.int64)
            if NATIVE_LAYOUT:
                lse_offsets = (
                    rank_ids * lse_stride_rank + head * lse_stride_axis1 + token
                )
            else:
                lse_offsets = (
                    rank_ids * lse_stride_rank + token * lse_stride_axis1 + head
                )
            raw_lse = tl.load(lse_ptr + lse_offsets).to(tl.float32)
            finite = (
                (raw_lse == raw_lse)
                & (raw_lse > float("-inf"))
                & (raw_lse < float("inf"))
            )
            safe_lse = tl.where(finite, raw_lse, float("-inf"))
            max_lse = tl.max(safe_lse, axis=0)
            # Avoid evaluating -inf - (-inf) on all-invalid rows.
            safe_max = tl.where(max_lse > float("-inf"), max_lse, 0.0)
            shifted = tl.where(finite, safe_lse - safe_max, 0.0)
            exponent = tl.where(finite, tl.exp(shifted), 0.0)
            denominator = tl.sum(exponent, axis=0)
            safe_denominator = tl.where(denominator > 0.0, denominator, 1.0)
            weights = exponent / safe_denominator
            result = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for rank in tl.static_range(0, RANKS):
                weight = get_element(weights, (rank,))
                if NATIVE_LAYOUT:
                    out_offsets = (
                        rank * out_stride_rank
                        + head * out_stride_axis1
                        + token * out_stride_axis2
                        + dim
                    )
                else:
                    out_offsets = (
                        rank * out_stride_rank
                        + token * out_stride_axis1
                        + head * out_stride_axis2
                        + dim
                    )
                values = tl.load(out_ptr + out_offsets, mask=mask, other=0.0).to(
                    tl.float32
                )
                # Mask invalid ranks before multiply so NaN * 0 cannot leak.
                values = tl.where(get_element(finite, (rank,)), values, 0.0)
                result += values * weight
            tl.store(
                result_ptr + (token * head_count + head) * head_dim + dim,
                result.to(result_ptr.dtype.element_ty),
                mask=mask,
            )


def can_sfa_dcp_exchange(output: torch.Tensor, lse: torch.Tensor, ranks: int) -> bool:
    """Whether ``output`` and ``lse`` satisfy the bit-preserving INT32 fast path.

    Covers BF16 ``[tokens, heads, head_dim]`` with power-of-two ``ranks``,
    ``heads // ranks``, and ``head_dim // 2``, paired with FP32 ``[tokens, heads, 1]``
    LSE (or softmax_max). All predicates are rank-invariant inside a DCP group.
    """
    if output.dtype != torch.bfloat16 or output.ndim != 3 or ranks <= 1:
        return False
    tokens, heads, head_dim = output.shape
    if tokens <= 0 or head_dim <= 0 or head_dim % 2 != 0 or heads % ranks != 0:
        return False
    local_heads = heads // ranks
    head_words = head_dim // 2
    return (
        ranks & (ranks - 1) == 0
        and head_words & (head_words - 1) == 0
        and local_heads > 0
        and local_heads & (local_heads - 1) == 0
        and lse.dtype == torch.float32
        and tuple(lse.shape) == (tokens, heads, 1)
    )


def _validate_softmax_sum(
    softmax_sum: Optional[torch.Tensor], lse: torch.Tensor
) -> None:
    if softmax_sum is not None and (
        softmax_sum.shape != lse.shape
        or softmax_sum.dtype != torch.float32
        or softmax_sum.device != lse.device
    ):
        raise ValueError(
            "softmax_sum must match the FP32 softmax_max shape and device: "
            f"got {tuple(softmax_sum.shape)}/{softmax_sum.dtype} vs "
            f"{tuple(lse.shape)}/{lse.dtype}."
        )


def pack_sfa_dcp_exchange(
    output: torch.Tensor,
    lse: torch.Tensor,
    ranks: int,
    *,
    softmax_sum: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, int]:
    """Pack BF16 ``[T, H, D]`` partials and FP32 ``[T, H, 1]`` LSE into INT32.

    When ``softmax_sum`` is provided, ``lse`` is interpreted as ``softmax_max``
    and ``softmax_max + log(softmax_sum)`` is fused into the pack kernel.
    Returns ``(send [ranks, peer_words] int32, token_dim)``.
    """
    if not is_triton_ascend_available():
        raise RuntimeError(
            "pack_sfa_dcp_exchange requires Triton-Ascend with get_element support."
        )
    if not can_sfa_dcp_exchange(output, lse, ranks):
        raise ValueError(
            f"Unsupported inputs for pack_sfa_dcp_exchange: output={tuple(output.shape)} "
            f"{output.dtype}, lse={tuple(lse.shape)} {lse.dtype}, ranks={ranks}."
        )
    _validate_softmax_sum(softmax_sum, lse)

    tokens, heads, head_dim = output.shape
    local_heads = heads // ranks
    head_words = head_dim // 2
    output_words = local_heads * head_words
    sum_input = lse if softmax_sum is None else softmax_sum
    from_stats = softmax_sum is not None

    if tokens == 1:
        output = output.contiguous()
        if output.storage_offset() % 2:
            output = output.clone()
        lse = lse.contiguous()
        sum_input = sum_input.contiguous() if from_stats else lse
        # Flatten before viewing BF16 as INT32 to clear singleton-dim odd strides.
        words = output.view(-1).view(torch.int32)
        peer_words = output_words + local_heads
        send = torch.empty((ranks, peer_words), dtype=torch.int32, device=output.device)
        if max(output_words, local_heads) <= _FULL_PACK_VECTOR_ELEMENTS:
            _pack_t1_peer[(ranks,)](
                words,
                lse,
                sum_input,
                send,
                LOCAL_HEADS=local_heads,
                HEAD_WORDS=head_words,
                FROM_STATS=from_stats,
            )
        else:
            _pack_token_peer_tiled[(ranks, 1)](
                words,
                lse,
                sum_input,
                send,
                ranks * local_heads * head_words,
                head_words,
                lse.stride(0),
                lse.stride(1),
                sum_input.stride(0),
                sum_input.stride(1),
                1,
                LOCAL_HEADS=local_heads,
                HEAD_WORDS=head_words,
                BLOCK=_PACK_BLOCK_ELEMENTS,
                FROM_STATS=from_stats,
            )
        return send, 2

    if output.stride(-1) != 1 or any(stride % 2 for stride in output.stride()[:2]):
        output = output.contiguous()
    if output.storage_offset() % 2:
        output = output.clone()
    words = output.view(torch.int32)
    peer_words = tokens * (output_words + local_heads)
    send = torch.empty((ranks, peer_words), dtype=torch.int32, device=output.device)

    full_vectors = max(output_words, tokens * local_heads) <= _FULL_PACK_VECTOR_ELEMENTS
    if full_vectors:
        stats_tile = min(
            triton.next_power_of_2(tokens * local_heads), _PACK_BLOCK_ELEMENTS
        )
        _pack_token_peer[(ranks,)](
            words,
            lse,
            sum_input,
            send,
            words.stride(0),
            words.stride(1),
            lse.stride(0),
            lse.stride(1),
            sum_input.stride(0),
            sum_input.stride(1),
            tokens,
            LOCAL_HEADS=local_heads,
            HEAD_WORDS=head_words,
            STATS_TILE=stats_tile,
            FROM_STATS=from_stats,
        )
    else:
        vector_cores = get_npu_vectorcore_num()
        grid = (ranks, max(1, min(tokens, vector_cores // ranks)))
        _pack_token_peer_tiled[grid](
            words,
            lse,
            sum_input,
            send,
            words.stride(0),
            words.stride(1),
            lse.stride(0),
            lse.stride(1),
            sum_input.stride(0),
            sum_input.stride(1),
            tokens,
            LOCAL_HEADS=local_heads,
            HEAD_WORDS=head_words,
            BLOCK=_PACK_BLOCK_ELEMENTS,
            FROM_STATS=from_stats,
        )
    return send, 1


def merge_sfa_dcp_exchange(
    recv: torch.Tensor,
    *,
    tokens: int,
    local_heads: int,
    head_dim: int,
    token_dim: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Merge the INT32 ``[ranks, peer_words]`` buffer returned by all-to-all.

    Reconstructs zero-copy BF16 partial and FP32 LSE views via ``as_strided``,
    accumulates in FP32, and writes ``[tokens, local_heads, head_dim]`` in
    ``out_dtype``.
    """
    if not is_triton_ascend_available():
        raise RuntimeError(
            "merge_sfa_dcp_exchange requires Triton-Ascend with get_element support."
        )
    if recv.ndim != 2 or recv.dtype != torch.int32 or not recv.is_contiguous():
        raise ValueError(
            "merge_sfa_dcp_exchange expects a contiguous 2D int32 tensor, "
            f"got shape={tuple(recv.shape)}, dtype={recv.dtype}."
        )
    if token_dim not in (1, 2):
        raise ValueError(f"token_dim must be 1 or 2, got {token_dim}.")

    ranks, peer_words = recv.shape
    head_words = head_dim // 2
    output_words = local_heads * head_words
    expected_peer_words = tokens * (output_words + local_heads)
    if peer_words != expected_peer_words:
        raise ValueError(
            f"Expected peer_words={expected_peer_words}, got {peer_words}."
        )

    base_offset = recv.storage_offset()
    if token_dim == 2:
        parts = recv.view(torch.bfloat16).as_strided(
            (ranks, local_heads, 1, head_dim),
            (peer_words * 2, head_dim, head_dim, 1),
            storage_offset=base_offset * 2,
        )
        stats = recv.view(torch.float32).as_strided(
            (ranks, local_heads, 1),
            (peer_words, 1, 1),
            storage_offset=base_offset + output_words,
        )
    else:
        parts = recv.view(torch.bfloat16).as_strided(
            (ranks, tokens, local_heads, head_dim),
            (peer_words * 2, local_heads * head_dim, head_dim, 1),
            storage_offset=base_offset * 2,
        )
        stats = recv.view(torch.float32).as_strided(
            (ranks, tokens, local_heads),
            (peer_words, local_heads, 1),
            storage_offset=base_offset + tokens * output_words,
        )

    result = torch.empty(
        (tokens, local_heads, head_dim), dtype=out_dtype, device=recv.device
    )
    vector_cores = get_npu_vectorcore_num()
    block_d = min(triton.next_power_of_2(head_dim), 512)
    tiles = tokens * local_heads * math.ceil(head_dim / block_d)
    programs = min(tiles, vector_cores)
    _fused_merge_kernel[(programs,)](
        parts,
        stats,
        result,
        parts.stride(0),
        parts.stride(1),
        parts.stride(2),
        stats.stride(0),
        stats.stride(1),
        local_heads,
        head_dim,
        total_tiles=tiles,
        num_programs=programs,
        RANKS=ranks,
        NATIVE_LAYOUT=token_dim == 2,
        BLOCK_D=block_d,
    )
    return result
