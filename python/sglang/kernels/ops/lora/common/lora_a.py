"""LoRA-A shrink over aligned groups or raw pairs.

Dense slots use ``lora_ranks`` to bound live width at rank * STACK;
MoE slots use the full N.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.lora.common.route_view import RouteView
from sglang.kernels.ops.lora.common.routing import (
    grouped_tile_coords,
    route_bucket_ids,
)


@triton.jit
def _load_source_tile(source_tiles_ptr, pid_n, rank, BLOCK_SIZE_N: tl.constexpr):
    tile_ptr = source_tiles_ptr + pid_n.to(tl.int64) * 4
    src_id = tl.load(tile_ptr).to(tl.int64)
    slice_start = tl.load(tile_ptr + 1)
    slice_count = tl.load(tile_ptr + 2)
    n_local_begin = tl.load(tile_ptr + 3) * BLOCK_SIZE_N
    n_src_live = rank * slice_count
    n_local = n_local_begin.to(tl.int64) + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    return (
        src_id,
        n_local_begin >= n_src_live,
        rank.to(tl.int64) * slice_start + n_local,
        n_local < n_src_live,
    )


@triton.jit(do_not_specialize=["num_input_rows", "num_pairs", "num_m_blocks"])
def _grouped_lora_a_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    partial_ptr,
    counter_ptr,
    pair_to_row_ptr,
    sorted_pair_ids_ptr,
    block_bucket_ids_ptr,
    num_pairs_post_padded_ptr,
    lora_ranks_ptr,
    source_tiles_ptr,
    num_input_rows,
    num_pairs,
    stride_is,
    stride_im,
    stride_ik,
    stride_we,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_oplane,
    stride_pp,
    stride_pm,
    stride_pn,
    num_m_blocks,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PAIR_INPUT: tl.constexpr,
    STACK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SPLIT_MODE: tl.constexpr,
    GROUPS_PER_SLOT: tl.constexpr,
    WEIGHT_DIV: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    WINDOWED: tl.constexpr = False,
    OUT_ROW_MAP: tl.constexpr = False,
    OUT_PLANES: tl.constexpr = False,
    NUM_N_TILES: tl.constexpr = 0,
):
    # Windowed tiles stay inside one stack's rank block; multi-source shrink
    # partitions N tiles by source so each dot reads one source slice.
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    if WINDOWED:
        N_BLOCK: tl.constexpr = N // STACK
        TILES_PER_BLOCK: tl.constexpr = (N_BLOCK + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
        num_pid_n = STACK * TILES_PER_BLOCK
    elif source_tiles_ptr is not None:
        num_pid_n = NUM_N_TILES
    else:
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m, pid_n = grouped_tile_coords(pid, num_pid_n, num_m_blocks, GROUP_SIZE_M)
    if pid_m * BLOCK_SIZE_M >= tl.load(num_pairs_post_padded_ptr):
        return
    bucket_id = tl.load(block_bucket_ids_ptr + pid_m)
    if bucket_id == -1:
        return
    if source_tiles_ptr is not None:
        rank = tl.load(lora_ranks_ptr + bucket_id // GROUPS_PER_SLOT).to(tl.int32)
        src_id, skip, n_offsets, n_mask = _load_source_tile(
            source_tiles_ptr, pid_n, rank, BLOCK_SIZE_N
        )
        if skip:
            return
        k_base = 0
        src_ptr = input_ptr + src_id * stride_is
    else:
        if WINDOWED:
            block = pid_n // TILES_PER_BLOCK
            n_begin = block * N_BLOCK + (pid_n % TILES_PER_BLOCK) * BLOCK_SIZE_N
            n_end = (block + 1) * N_BLOCK
            k_base = (block * K).to(tl.int64)
        else:
            n_begin = pid_n * BLOCK_SIZE_N
            n_end = N
            k_base = 0
        if lora_ranks_ptr is not None and not WINDOWED:
            n_live = (
                tl.load(lora_ranks_ptr + bucket_id // GROUPS_PER_SLOT).to(tl.int32)
                * STACK
            )
            if n_begin >= n_live:
                return
        else:
            n_live = n_end
        n_offsets = n_begin.to(tl.int64) + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        n_mask = n_offsets < n_live
        src_ptr = input_ptr

    pair_slots = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    pair_ids = tl.load(sorted_pair_ids_ptr + pair_slots).to(tl.int64)
    pair_mask = pair_ids < num_pairs
    if pair_to_row_ptr is not None:
        input_rows = tl.load(
            pair_to_row_ptr + pair_ids,
            mask=pair_mask,
            other=-1,
        ).to(tl.int64)
    elif PAIR_INPUT:
        input_rows = pair_ids
    else:
        input_rows = pair_ids // WIDTH
    input_mask = pair_mask & (input_rows >= 0) & (input_rows < num_input_rows)
    plane = (bucket_id // WEIGHT_DIV).to(tl.int64)

    K_PER_SPLIT: tl.constexpr = (K + SPLIT_K - 1) // SPLIT_K
    if SPLIT_K == 1:
        k_start = 0
        k_end = K
    else:
        k_start = pid_k * K_PER_SPLIT
        k_end = tl.minimum(k_start + K_PER_SPLIT, K)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_begin in range(k_start, k_end, BLOCK_SIZE_K):
        k_offsets = k_begin + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
        k_mask = k_offsets < k_end
        lhs = tl.load(
            src_ptr
            + input_rows[:, None] * stride_im
            + (k_base + k_offsets)[None, :] * stride_ik,
            mask=input_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        rhs = tl.load(
            weight_ptr
            + plane * stride_we
            + n_offsets[None, :] * stride_wn
            + k_offsets[:, None] * stride_wk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        accumulator += tl.dot(lhs, rhs, out_dtype=tl.float32)

    pair_store_mask = pair_mask[:, None] & n_mask[None, :]
    if OUT_ROW_MAP:
        out_rows = input_rows
        store_mask = input_mask[:, None] & n_mask[None, :]
    else:
        out_rows = pair_ids
        store_mask = pair_store_mask
    out_base = output_ptr
    if OUT_PLANES:
        out_base += (bucket_id // GROUPS_PER_SLOT).to(tl.int64) * stride_oplane
    output_ptrs = (
        out_base + out_rows[:, None] * stride_om + n_offsets[None, :] * stride_on
    )
    if SPLIT_K == 1:
        tl.store(
            output_ptrs,
            accumulator.to(output_ptr.dtype.element_ty),
            mask=store_mask,
        )
    else:
        plane_ptrs = (
            partial_ptr + pair_ids[:, None] * stride_pm + n_offsets[None, :] * stride_pn
        )
        tl.store(
            plane_ptrs + pid_k.to(tl.int64) * stride_pp,
            accumulator,
            mask=pair_store_mask,
        )
        if SPLIT_MODE == "serial":
            # The barrier orders this program's plane stores before its release;
            # the last arrival's acquire makes every plane visible.
            tl.debug_barrier()
            tile = pid_m * num_pid_n + pid_n
            arrived = tl.atomic_add(counter_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if arrived == SPLIT_K - 1:
                total = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    total += tl.load(
                        plane_ptrs + s * stride_pp, mask=pair_store_mask, other=0.0
                    )
                tl.store(
                    output_ptrs,
                    total.to(output_ptr.dtype.element_ty),
                    mask=store_mask,
                )
                tl.atomic_xchg(counter_ptr + tile, 0, sem="release", scope="gpu")


_SOURCE_TILES: dict[tuple, torch.Tensor] = {}


def _source_runs(slice_sources: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """Group consecutive slices sharing a source into (src_id, start, count)."""
    runs: list[tuple[int, int, int]] = []
    for idx, src in enumerate(slice_sources):
        if runs and runs[-1][0] == src:
            s, start, count = runs[-1]
            runs[-1] = (s, start, count + 1)
        else:
            runs.append((src, idx, 1))
    return runs


def _resolve_a_tiles(
    input: torch.Tensor,
    weight_n: int,
    stack: int,
    windowed: bool,
    lora_ranks: torch.Tensor | None,
    slice_sources: tuple[int, ...] | None,
    block_size_n: int,
) -> tuple[int, int, torch.Tensor | None]:
    if slice_sources is None:
        if input.ndim != 2:
            raise ValueError("3-D multi-source input requires slice_sources")
        block_size_n, num_n_blocks = shrink_column_tiles(
            block_size_n, weight_n, stack, windowed
        )
        return block_size_n, num_n_blocks, None
    if (
        input.ndim != 3
        or lora_ranks is None
        or windowed
        or len(slice_sources) != stack
        or weight_n % stack != 0
        or any(
            type(s) is not int or not (0 <= s < input.shape[0]) for s in slice_sources
        )
    ):
        raise ValueError("invalid multi-source shrink configuration")
    device = input.device
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    rank_max = weight_n // stack
    key = (slice_sources, rank_max, block_size_n, device)
    table = _SOURCE_TILES.get(key)
    if table is not None:
        return block_size_n, table.shape[0], table
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"source tile table {key} was first needed inside a CUDA graph "
                    "capture; run the site eagerly once before capturing"
                )
    rows = [
        (src, start, count, tile)
        for src, start, count in _source_runs(slice_sources)
        for tile in range(triton.cdiv(count * rank_max, block_size_n))
    ]
    table = torch.tensor(rows, dtype=torch.int32, device=device)
    _SOURCE_TILES[key] = table
    return block_size_n, table.shape[0], table


def grouped_lora_a(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    routing: RouteView,
    *,
    config: Mapping[str, int],
    pair_input: bool = False,
    pair_to_row: torch.Tensor | None = None,
    lora_ranks: torch.Tensor | None = None,
    stack: int = 1,
    partial: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
    weight_div: int = 1,
    windowed: bool = False,
    place_rows: bool = False,
    slice_sources: tuple[int, ...] | None = None,
) -> None:
    """Write the LoRA bridge in pair order or via pair_to_row with place_rows.

    A 3-D output adds a slot axis. Weights use bucket // weight_div.
    lora_ranks limits rank * stack. A 3-D ``input`` [sources, rows, K] with
    ``slice_sources`` routes slice s from ``input[slice_sources[s]]``.
    Windowed mode reads K columns per stack and ignores lora_ranks.
    Serial split-K requires zeroed counters. Planes mode leaves reduction to B.
    """
    num_pairs = routing.num_rows
    if num_pairs == 0:
        return
    if place_rows and (pair_to_row is None or output.shape[-2] < input.shape[-2]):
        raise ValueError(
            "place_rows requires pair_to_row and an output row for each input row"
        )
    planes = output.dim() == 3
    block_size_n, num_n_blocks, source_tiles = _resolve_a_tiles(
        input,
        weight.shape[1],
        stack,
        windowed,
        lora_ranks,
        slice_sources,
        int(config["BLOCK_SIZE_N"]),
    )
    split_k = int(config.get("SPLIT_K", 1))
    split_mode = config.get("SPLIT_MODE", "serial")
    num_m_blocks = triton.cdiv(routing.sorted_pair_ids.numel(), routing.block_size)
    if split_k > 1:
        if partial is None or (split_mode == "serial" and counters is None):
            raise ValueError("a split-K shrink needs partial planes (and counters)")
        if split_mode == "serial" and counters.numel() < num_m_blocks * num_n_blocks:
            raise ValueError("split-K tile counters are smaller than the tile grid")
        stride_pp, stride_pm, stride_pn = partial.stride()
    else:
        partial = counters = None
        stride_pp = stride_pm = stride_pn = 0
    _grouped_lora_a_kernel[(num_m_blocks * num_n_blocks, split_k)](
        input,
        weight,
        output,
        partial,
        counters,
        pair_to_row,
        routing.sorted_pair_ids,
        routing.block_bucket_ids,
        routing.num_pairs_post_padded,
        lora_ranks,
        source_tiles,
        input.shape[-2],
        num_pairs,
        input.stride(0) if source_tiles is not None else 0,
        input.stride(-2),
        input.stride(-1),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        output.stride(-2),
        output.stride(-1),
        output.stride(0) if planes else 0,
        stride_pp,
        stride_pm,
        stride_pn,
        num_m_blocks=num_m_blocks,
        WIDTH=routing.width,
        N=weight.shape[1],
        K=weight.shape[2],
        PAIR_INPUT=pair_input,
        STACK=stack,
        SPLIT_K=split_k,
        SPLIT_MODE=split_mode,
        GROUPS_PER_SLOT=routing.groups_per_slot,
        WEIGHT_DIV=weight_div,
        BLOCK_SIZE_M=routing.block_size,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=int(config["BLOCK_SIZE_K"]),
        GROUP_SIZE_M=int(config["GROUP_SIZE_M"]),
        WINDOWED=windowed,
        OUT_ROW_MAP=place_rows,
        OUT_PLANES=planes,
        NUM_N_TILES=num_n_blocks if source_tiles is not None else 0,
        num_warps=int(config["num_warps"]),
        num_stages=int(config["num_stages"]),
    )


def shrink_column_tiles(
    block_size_n: int,
    n: int,
    stack: int,
    windowed: bool,
    slice_sources: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    """Return (tile width, tile count), keeping windowed or multi-source blocks separate."""
    if slice_sources is not None:
        rank_max = n // stack
        return block_size_n, sum(
            triton.cdiv(count * rank_max, block_size_n)
            for _, _, count in _source_runs(slice_sources)
        )
    if not windowed:
        return block_size_n, triton.cdiv(n, block_size_n)
    n_block = n // stack
    block_size_n = max(16, min(block_size_n, triton.next_power_of_2(n_block)))
    return block_size_n, stack * triton.cdiv(n_block, block_size_n)


@triton.jit
def _per_row_lora_a_kernel(
    input_ptr,
    weight_ptr,
    group_ids_ptr,
    token_slots_ptr,
    lora_ranks_ptr,
    source_tiles_ptr,
    output_ptr,
    stride_is,
    stride_im,
    stride_ik,
    stride_wg,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS_PER_SLOT: tl.constexpr,
    MAX_LORAS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    PAIR_INPUT: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    STACK: tl.constexpr = 1,
    WINDOWED: tl.constexpr = False,
):
    # One program per (row, column tile). WINDOWED and multi-source match grouped.
    pair_id = tl.program_id(0)
    pid_n = tl.program_id(1)
    bucket_id = route_bucket_ids(
        group_ids_ptr,
        token_slots_ptr,
        pair_id,
        pair_id >= 0,
        GROUPS_PER_SLOT=GROUPS_PER_SLOT,
        MAX_LORAS=MAX_LORAS,
        WIDTH=WIDTH,
        HAS_GROUPS=HAS_GROUPS,
    )
    if bucket_id == -1:
        # B skips or zeroes these rows without reading the bridge.
        return
    bucket_id = bucket_id.to(tl.int64)
    pair64 = pair_id.to(tl.int64)
    input_row = pair64 if PAIR_INPUT else pair64 // WIDTH

    if source_tiles_ptr is not None:
        rank = tl.load(lora_ranks_ptr + bucket_id // GROUPS_PER_SLOT).to(tl.int32)
        src_id, skip, n_offsets, n_mask = _load_source_tile(
            source_tiles_ptr, pid_n, rank, BLOCK_SIZE_N
        )
        if skip:
            return
        k_base = 0
        src_ptr = input_ptr + src_id * stride_is
    else:
        if WINDOWED:
            N_BLOCK: tl.constexpr = N // STACK
            TILES_PER_BLOCK: tl.constexpr = (N_BLOCK + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
            block = pid_n // TILES_PER_BLOCK
            n_begin = block * N_BLOCK + (pid_n % TILES_PER_BLOCK) * BLOCK_SIZE_N
            n_end = (block + 1) * N_BLOCK
            k_base = (block * K).to(tl.int64)
        else:
            n_begin = pid_n * BLOCK_SIZE_N
            n_end = N
            k_base = 0
        if lora_ranks_ptr is not None and not WINDOWED:
            n_live = (
                tl.load(lora_ranks_ptr + bucket_id // GROUPS_PER_SLOT).to(tl.int32)
                * STACK
            )
            if n_begin >= n_live:
                return
        else:
            n_live = n_end
        n_offsets = n_begin.to(tl.int64) + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        n_mask = n_offsets < n_live
        src_ptr = input_ptr

    accumulator = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    for k_begin in range(0, K, BLOCK_SIZE_K):
        k_offsets = k_begin + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
        k_mask = k_offsets < K
        lhs = tl.load(
            src_ptr + input_row * stride_im + (k_base + k_offsets) * stride_ik,
            mask=k_mask,
            other=0.0,
        )
        rhs = tl.load(
            weight_ptr
            + bucket_id * stride_wg
            + n_offsets[:, None] * stride_wn
            + k_offsets[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        accumulator += tl.sum(rhs.to(tl.float32) * lhs[None, :].to(tl.float32), axis=1)

    tl.store(
        output_ptr + pair64 * stride_om + n_offsets * stride_on,
        accumulator.to(output_ptr.dtype.element_ty),
        mask=n_mask,
    )


def per_row_lora_a(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    routing: RouteView,
    *,
    config: Mapping[str, int],
    pair_input: bool = False,
    lora_ranks: torch.Tensor | None = None,
    stack: int = 1,
    windowed: bool = False,
    slice_sources: tuple[int, ...] | None = None,
) -> None:
    num_pairs = routing.num_rows
    if num_pairs == 0:
        return

    block_size_n, num_n_blocks, source_tiles = _resolve_a_tiles(
        input,
        weight.shape[1],
        stack,
        windowed,
        lora_ranks,
        slice_sources,
        int(config["BLOCK_SIZE_N"]),
    )
    _per_row_lora_a_kernel[(num_pairs, num_n_blocks)](
        input,
        weight,
        routing.kernel_groups,
        routing.token_slots,
        lora_ranks,
        source_tiles,
        output,
        input.stride(0) if source_tiles is not None else 0,
        input.stride(-2),
        input.stride(-1),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        output.stride(0),
        output.stride(1),
        N=weight.shape[1],
        K=weight.shape[2],
        GROUPS_PER_SLOT=routing.groups_per_slot,
        MAX_LORAS=routing.max_loras,
        WIDTH=routing.width,
        HAS_GROUPS=routing.group_ids is not None,
        PAIR_INPUT=pair_input,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=int(config["BLOCK_SIZE_K"]),
        STACK=stack,
        WINDOWED=windowed,
        num_warps=int(config["num_warps"]),
        num_stages=int(config["num_stages"]),
    )
