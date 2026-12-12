# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared SM120 (GeForce/Workstation Blackwell) tile, register, and SMEM helpers.

This module intentionally avoids importing ``cutlass`` at module import time so
CPU-only tests and plan validators can import the exact SMEM budget and stage
selection formulas used by the SM120 CuTeDSL grouped GEMM kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

SM120_SMEM_CAPACITY_BYTES = 101376  # 99 KB opt-in dynamic SMEM on sm_120
SM120_DRIVER_RESERVE_BYTES = 1024  # 1 KB safety margin for CUDA/CuTeDSL metadata
SM120_SAFE_SMEM_LIMIT_BYTES = SM120_SMEM_CAPACITY_BYTES - SM120_DRIVER_RESERVE_BYTES
SM120_TWO_CTA_SMEM_LIMIT_BYTES = 49152  # <= 48 KB per CTA allows 2 CTAs/SM
SM120_HEADER_ALIGN_BYTES = 1024
SM120_BUFFER_ALIGN_BYTES = 1024
SM120_SF_ALIGN_BYTES = 128

SM120_NUM_MMA_WARPS = 8
SM120_NUM_LOAD_WARPS = 1
SM120_THREADS_PER_WARP = 32
SM120_THREADS_PER_CTA = (
    SM120_NUM_MMA_WARPS + SM120_NUM_LOAD_WARPS
) * SM120_THREADS_PER_WARP


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class Sm120LaunchBudget:
    """Exact shared-memory and register plan for one SM120 kernel instance."""

    tile_mnk: tuple[int, int, int]
    atom_layout_mnk: tuple[int, int, int]
    ab_stage: int
    epi_tile: tuple[int, int]
    epi_stage: int
    use_tma_store: bool
    occupancy: int
    load_regs: int
    mma_regs: int
    header_bytes: int
    a_bytes_total: int
    b_bytes_total: int
    sfa_bytes_total: int
    sfb_bytes_total: int
    c_bytes_total: int
    total_smem_bytes: int
    smem_limit_bytes: int


def sm120_atom_layout_for_tile(tile_m: int, tile_n: int) -> tuple[int, int, int]:
    """Select an 8-warp SM120 MMA atom layout for ``(tile_m, tile_n)``."""
    if tile_m != 128:
        raise ValueError(f"SM120 grouped GEMM requires tile_m == 128, got {tile_m}")
    if tile_n == 8:
        return (8, 1, 1)
    if tile_n in (64, 128):
        return (4, 2, 1)
    raise ValueError(
        f"SM120 grouped GEMM supports tile_n in (8, 64, 128), got {tile_n}"
    )


def sm120_register_budgets(occupancy: int) -> tuple[int, int]:
    """Return ``(load_regs, mma_regs)`` fitting SM120's 65,536-register file.

    Even accounting for warpgroup-granular (128-thread) register allocation on
    the partial DMA warpgroup:
    - occupancy == 1: 256 * 232 + 128 * 40 = 64,512 <= 65,536
    - occupancy == 2: 2 * (256 * 104 + 128 * 32) = 61,440 <= 65,536
    """
    if occupancy >= 2:
        return (32, 104)
    return (40, 232)


def sm120_smem_limit_for_occupancy(occupancy: int) -> int:
    if occupancy >= 2:
        return SM120_TWO_CTA_SMEM_LIMIT_BYTES
    return SM120_SAFE_SMEM_LIMIT_BYTES


def sm120_lora_tile_k(lora_k: int, base_tile_k: int, base_elem_bits: int) -> int:
    """Largest BF16 LoRA K-tile dividing ``lora_k`` that fits inside one base stage.

    Because one BF16 element is 16 bits, ``max_bf16_k = base_tile_k * base_elem_bits // 16``
    matches the exact row byte width of one base A/B stage (32 for FP4 with K=128,
    64 for MXFP8 with K=128).
    """
    if lora_k <= 0:
        return 0
    if lora_k % 16 != 0:
        raise ValueError(f"lora_k must be a multiple of 16, got {lora_k}")
    max_bf16_k = (base_tile_k * base_elem_bits) // 16
    for candidate in (64, 32, 16):
        if candidate <= max_bf16_k and lora_k % candidate == 0:
            return candidate
    raise ValueError(
        f"cannot pick BF16 LoRA K-tile for lora_k={lora_k}, "
        f"base_tile_k={base_tile_k}, base_elem_bits={base_elem_bits}"
    )


def _layout_total_smem_bytes(
    *,
    header_bytes: int,
    a_bytes_total: int,
    b_bytes_total: int,
    sfa_bytes_total: int,
    sfb_bytes_total: int,
    c_bytes_total: int,
) -> int:
    """Compute exact struct-aligned SharedStorage size in bytes."""
    offset = align_up(header_bytes, SM120_BUFFER_ALIGN_BYTES)
    offset += a_bytes_total
    offset = align_up(offset, SM120_BUFFER_ALIGN_BYTES)
    offset += b_bytes_total
    if sfa_bytes_total > 0:
        offset = align_up(offset, SM120_SF_ALIGN_BYTES)
        offset += sfa_bytes_total
    if sfb_bytes_total > 0:
        offset = align_up(offset, SM120_SF_ALIGN_BYTES)
        offset += sfb_bytes_total
    if c_bytes_total > 0:
        offset = align_up(offset, SM120_BUFFER_ALIGN_BYTES)
        offset += c_bytes_total
    # C/CuTe structs round total size up to the maximum member alignment (1024 B).
    return align_up(offset, SM120_BUFFER_ALIGN_BYTES)


def sm120_header_bytes(stage: int, tile_n: int, extra_header_bytes: int = 0) -> int:
    """Exact aligned SharedStorage header before the 1024-byte-aligned sA array."""
    raw = stage * 16 + tile_n * 4 + extra_header_bytes
    return align_up(raw, SM120_HEADER_ALIGN_BYTES)


def compute_sm120_blockscaled_budget(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    ab_elem_bits: int,
    sf_vec_size: int,
    occupancy: int = 1,
    max_stages: int = 5,
) -> Sm120LaunchBudget:
    """Compute stage count and exact SMEM footprint for SM120 block-scaled GEMM."""
    atom_layout = sm120_atom_layout_for_tile(tile_m, tile_n)
    use_tma_store = tile_n >= 64
    epi_tile = (64, 32) if use_tma_store else (0, 0)
    epi_stage = 2 if use_tma_store else 0
    effective_occ = 2 if (tile_n == 8 and occupancy >= 2) else 1
    # Narrow N=8 tiles always target <= 48 KB so 2 CTAs/SM fit whenever requested.
    budget_limit = (
        SM120_TWO_CTA_SMEM_LIMIT_BYTES
        if tile_n == 8
        else sm120_smem_limit_for_occupancy(effective_occ)
    )
    load_regs, mma_regs = sm120_register_budgets(effective_occ)

    a_stage_bytes = (tile_m * tile_k * ab_elem_bits) // 8
    b_stage_bytes = (tile_n * tile_k * ab_elem_bits) // 8
    # Scale factors always stage whole 128-row basic blocks (512 B per 128x4 atom).
    sfa_rows = max(128, ceil_div(tile_m, 128) * 128)
    sfb_rows = max(128, ceil_div(tile_n, 128) * 128)
    sf_k_elems = tile_k // sf_vec_size
    sfa_stage_bytes = sfa_rows * sf_k_elems
    sfb_stage_bytes = sfb_rows * sf_k_elems
    c_bytes_total = (epi_tile[0] * epi_tile[1] * 2 * epi_stage) if use_tma_store else 0

    chosen_stage = 0
    chosen_total = 0
    chosen_header = 0
    for stage in range(max_stages, 0, -1):
        header_bytes = sm120_header_bytes(stage, tile_n)
        total = _layout_total_smem_bytes(
            header_bytes=header_bytes,
            a_bytes_total=a_stage_bytes * stage,
            b_bytes_total=b_stage_bytes * stage,
            sfa_bytes_total=sfa_stage_bytes * stage,
            sfb_bytes_total=sfb_stage_bytes * stage,
            c_bytes_total=c_bytes_total,
        )
        if total <= budget_limit:
            chosen_stage = stage
            chosen_total = total
            chosen_header = header_bytes
            break
    if chosen_stage < 2:
        raise ValueError(
            f"SM120 block-scaled tile {(tile_m, tile_n, tile_k)} "
            f"(bits={ab_elem_bits}, sf_vec={sf_vec_size}) cannot fit >= 2 stages "
            f"in {budget_limit} B SMEM"
        )
    return Sm120LaunchBudget(
        tile_mnk=(tile_m, tile_n, tile_k),
        atom_layout_mnk=atom_layout,
        ab_stage=chosen_stage,
        epi_tile=epi_tile,
        epi_stage=epi_stage,
        use_tma_store=use_tma_store,
        occupancy=effective_occ,
        load_regs=load_regs,
        mma_regs=mma_regs,
        header_bytes=chosen_header,
        a_bytes_total=a_stage_bytes * chosen_stage,
        b_bytes_total=b_stage_bytes * chosen_stage,
        sfa_bytes_total=sfa_stage_bytes * chosen_stage,
        sfb_bytes_total=sfb_stage_bytes * chosen_stage,
        c_bytes_total=c_bytes_total,
        total_smem_bytes=chosen_total,
        smem_limit_bytes=budget_limit,
    )


def compute_sm120_dense_ab_budget(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    ab_elem_bits: int,
    occupancy: int = 1,
    max_stages: int = 4,
    extra_header_bytes: int = 0,
) -> Sm120LaunchBudget:
    """Compute stage count and exact SMEM footprint for SM120 FP8 or BF16 GEMM."""
    atom_layout = sm120_atom_layout_for_tile(tile_m, tile_n)
    use_tma_store = tile_n >= 64
    epi_tile = (64, 32) if use_tma_store else (0, 0)
    epi_stage = 2 if use_tma_store else 0
    effective_occ = 2 if (tile_n == 8 and occupancy >= 2) else 1
    budget_limit = (
        SM120_TWO_CTA_SMEM_LIMIT_BYTES
        if tile_n == 8
        else sm120_smem_limit_for_occupancy(effective_occ)
    )
    load_regs, mma_regs = sm120_register_budgets(effective_occ)

    a_stage_bytes = (tile_m * tile_k * ab_elem_bits) // 8
    b_stage_bytes = (tile_n * tile_k * ab_elem_bits) // 8
    c_bytes_total = (epi_tile[0] * epi_tile[1] * 2 * epi_stage) if use_tma_store else 0
    chosen_stage = 0
    chosen_total = 0
    chosen_header = 0
    for stage in range(max_stages, 0, -1):
        header_bytes = sm120_header_bytes(
            stage, tile_n, extra_header_bytes=extra_header_bytes
        )
        total = _layout_total_smem_bytes(
            header_bytes=header_bytes,
            a_bytes_total=a_stage_bytes * stage,
            b_bytes_total=b_stage_bytes * stage,
            sfa_bytes_total=0,
            sfb_bytes_total=0,
            c_bytes_total=c_bytes_total,
        )
        if total <= budget_limit:
            chosen_stage = stage
            chosen_total = total
            chosen_header = header_bytes
            break
    if chosen_stage < 2:
        raise ValueError(
            f"SM120 tile {(tile_m, tile_n, tile_k)} (bits={ab_elem_bits}) "
            f"cannot fit >= 2 stages in {budget_limit} B SMEM"
        )
    return Sm120LaunchBudget(
        tile_mnk=(tile_m, tile_n, tile_k),
        atom_layout_mnk=atom_layout,
        ab_stage=chosen_stage,
        epi_tile=epi_tile,
        epi_stage=epi_stage,
        use_tma_store=use_tma_store,
        occupancy=effective_occ,
        load_regs=load_regs,
        mma_regs=mma_regs,
        header_bytes=chosen_header,
        a_bytes_total=a_stage_bytes * chosen_stage,
        b_bytes_total=b_stage_bytes * chosen_stage,
        sfa_bytes_total=0,
        sfb_bytes_total=0,
        c_bytes_total=c_bytes_total,
        total_smem_bytes=chosen_total,
        smem_limit_bytes=budget_limit,
    )
