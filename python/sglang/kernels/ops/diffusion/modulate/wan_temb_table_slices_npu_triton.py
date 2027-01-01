# SPDX-License-Identifier: Apache-2.0
"""Bit-exact persistent 2D Ascend NPU Triton kernel for Wan2.2 adaLN temb slices."""

from __future__ import annotations

import functools

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

# Plain ND ACL storage formats safe for direct Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _is_plain_npu_nd(tensor: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


@functools.lru_cache(maxsize=1)
def _has_npu_triton_backend() -> bool:
    if triton is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    return getattr(target, "backend", None) == "npu"


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    cube = getattr(props, "cube_core_num", 0)
    if cube and cube > 0:
        return int(cube) * 2
    return 40


if triton is not None:

    @triton.jit(do_not_specialize=["rows", "num_programs"])
    def _wan_temb_table_slices_npu_kernel(
        out_ptr,
        temb_ptr,
        table_ptr,
        rows,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        num_programs,
    ):
        """Persistent 2D row-tiled fused ``table + temb.float()`` into ``(6, B, S, D)``.

        Produces six naturally contiguous FP32 modulation slices in one pass with
        int64 addressing and a core-bounded persistent grid (avoiding both the
        65535 grid-limit overflow at 704p/121f and the eager ``(B, S, 6, D)``
        FP32 intermediate plus six downstream ``.contiguous()`` copies).
        """
        pid = tl.program_id(0).to(tl.int64)
        rows64 = rows.to(tl.int64)
        n_row_tiles = (rows64 + BLOCK_M - 1) // BLOCK_M
        total_tiles = n_row_tiles * 6
        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

        tile_id = pid
        while tile_id < total_tiles:
            j = tile_id // n_row_tiles
            rt = tile_id % n_row_tiles
            r = rt * BLOCK_M + offs_m
            rm = r < rows64
            in_row_base = (r * 6 + j) * D
            out_row_base = (j * rows64 + r) * D
            tbl_base = j * D

            for c0 in tl.static_range(0, D, BLOCK_D):
                cols = c0 + offs_d
                cm = cols < D
                m2 = rm[:, None] & cm[None, :]
                w = tl.load(table_ptr + tbl_base + cols, mask=cm, other=0.0).to(
                    tl.float32
                )
                t = tl.load(
                    temb_ptr + in_row_base[:, None] + cols[None, :],
                    mask=m2,
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    out_ptr + out_row_base[:, None] + cols[None, :],
                    w[None, :] + t,
                    mask=m2,
                )

            tile_id += num_programs


def can_use_wan_temb_table_slices_npu(table: torch.Tensor, temb: torch.Tensor) -> bool:
    """Return True when ``(table, temb)`` is eligible for the Ascend NPU Triton kernel."""
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if not _has_npu_triton_backend():
        return False
    if _get_current_dispatch_mode() is not None:
        return False
    if type(table) not in _PLAIN_TENSORS or type(temb) not in _PLAIN_TENSORS:
        return False
    if torch.is_grad_enabled() and (table.requires_grad or temb.requires_grad):
        return False
    if temb.device.type != "npu" or table.device != temb.device:
        return False
    if temb.dtype not in _SUPPORTED_DTYPES or table.dtype not in _SUPPORTED_DTYPES:
        return False
    if (
        temb.ndim != 4
        or temb.shape[2] != 6
        or not temb.is_contiguous()
        or temb.numel() == 0
    ):
        return False
    if table.shape != (1, 6, temb.shape[-1]) or not table.is_contiguous():
        return False
    if not (_is_plain_npu_nd(temb) and _is_plain_npu_nd(table)):
        return False
    return True


def fused_temb_table_slices_npu(
    table: torch.Tensor, temb: torch.Tensor
) -> torch.Tensor:
    """Bit-exact ``table.unsqueeze(0) + temb.float()`` as ``(6, B, S, D)`` on Ascend NPU."""
    if not can_use_wan_temb_table_slices_npu(table, temb):
        raise RuntimeError("invalid input for fused_temb_table_slices_npu")
    batch, seq_len, _, hidden = temb.shape
    rows = batch * seq_len
    out = temb.new_empty((6, batch, seq_len, hidden), dtype=torch.float32)

    # Use BLOCK_M=4 for small framewise sequences and BLOCK_M=16 for full video sequences.
    block_m = 4 if rows < 64 else 16
    block_d = min(1024, max(64, triton.next_power_of_2(hidden)))
    n_row_tiles = (rows + block_m - 1) // block_m
    num_cores = _npu_vector_core_count(temb.device.index or 0)
    grid = min(num_cores, 6 * n_row_tiles)

    with torch.npu.device(temb.device):
        _wan_temb_table_slices_npu_kernel[(grid,)](
            out,
            temb,
            table,
            rows,
            D=hidden,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_programs=grid,
        )
    return out


def try_fused_temb_table_slices_npu(
    table: torch.Tensor, temb: torch.Tensor
) -> torch.Tensor | None:
    """Run the Ascend NPU Triton kernel when supported, else return ``None``."""
    if not can_use_wan_temb_table_slices_npu(table, temb):
        return None
    return fused_temb_table_slices_npu(table, temb)
