"""JIT wrapper for single-tile MNNVL multicast CP AllGather (rank-major & fused interleave)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_WORLD_SIZES: tuple[int, ...] = (2, 4, 8)
_UINT32_MAX = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1


@cache_once
def _jit_cp_mnnvl_all_gather_module(world_size: int) -> Module:
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"cp_mnnvl_all_gather supports world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    args = make_cpp_args(world_size)
    return load_jit(
        "cp_mnnvl_all_gather",
        *args,
        cuda_files=["communication/cp_mnnvl_all_gather.cuh"],
        cuda_wrappers=[
            ("run_rank_major", f"CpMnnvlAllGather<{args}>::run_rank_major"),
            ("run_interleave", f"CpMnnvlAllGather<{args}>::run_interleave"),
        ],
    )


def _as_1d_uint8_src(tensor: torch.Tensor) -> torch.Tensor:
    # Flatten before view(uint8) so contiguous tensors with non-unit trailing
    # singleton strides (e.g. shape=(16, 2, 1), stride=(2, 1, 17)) reinterpret cleanly.
    return tensor.contiguous().view(-1).view(torch.uint8)


def _as_1d_uint8_dst(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise ValueError(
            "cp_mnnvl_all_gather requires a contiguous dst tensor, "
            f"got shape={tuple(tensor.shape)}, stride={tensor.stride()}"
        )
    return tensor.view(-1).view(torch.uint8)


def cp_mnnvl_all_gather_rank_major(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    staging_buf: torch.Tensor,
    staging_mc_ptr: int,
    sem_buf: torch.Tensor,
    sem_mc_ptr: int,
    rank: int,
    world_size: int,
    num_blocks: int,
) -> None:
    """Bit-exact single-tile MNNVL multicast AllGather into caller-owned rank-major ``dst``."""
    mod = _jit_cp_mnnvl_all_gather_module(world_size)
    mod.run_rank_major(
        _as_1d_uint8_src(src),
        _as_1d_uint8_dst(dst),
        staging_buf,
        staging_mc_ptr,
        sem_buf,
        sem_mc_ptr,
        rank,
        num_blocks,
    )


def cp_mnnvl_all_gather_interleave(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    staging_buf: torch.Tensor,
    staging_mc_ptr: int,
    sem_buf: torch.Tensor,
    sem_mc_ptr: int,
    rank: int,
    world_size: int,
    local_rows: int,
    row_bytes: int,
    num_blocks: int,
) -> None:
    """Bit-exact single-tile MNNVL multicast AllGather with fused interleaved row scatter."""
    if not can_use_cp_mnnvl_interleave_geometry(local_rows, row_bytes):
        raise ValueError(
            f"Invalid cp_mnnvl_all_gather_interleave geometry: "
            f"local_rows={local_rows}, row_bytes={row_bytes}"
        )
    src_u8 = _as_1d_uint8_src(src)
    dst_u8 = _as_1d_uint8_dst(dst)
    shard_bytes = src_u8.numel()
    if (
        shard_bytes <= 0
        or shard_bytes % local_rows != 0
        or shard_bytes // local_rows != row_bytes
    ):
        raise ValueError(
            f"cp_mnnvl_all_gather_interleave shard_bytes={shard_bytes} does not match "
            f"local_rows={local_rows} * row_bytes={row_bytes}"
        )
    mod = _jit_cp_mnnvl_all_gather_module(world_size)
    mod.run_interleave(
        src_u8,
        dst_u8,
        staging_buf,
        staging_mc_ptr,
        sem_buf,
        sem_mc_ptr,
        rank,
        local_rows,
        row_bytes,
        num_blocks,
    )


def can_use_cp_mnnvl_interleave_geometry(local_rows: int, row_bytes: int) -> bool:
    if (
        local_rows <= 0
        or local_rows > _UINT32_MAX
        or row_bytes <= 0
        or row_bytes > _UINT32_MAX
        or (row_bytes % 4) != 0
    ):
        return False
    if local_rows * row_bytes > _INT64_MAX:
        return False
    row_group = 16 // math.gcd(row_bytes, 16)
    return (local_rows % row_group) == 0
