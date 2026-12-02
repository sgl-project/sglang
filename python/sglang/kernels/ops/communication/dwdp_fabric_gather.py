from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


# Mirrors kDwdpMaxOps and kDwdpTmaStages * kDwdpTmaTileBytes in dwdp_fabric_gather.cuh.
MAX_GATHER_OPS = 128
TMA_SMEM_BYTES = 4 * 48 * 1024


class DwdpGatherMode(Enum):
    """Mirrors ``sglang::DwdpGatherMode`` in ``communication/dwdp_fabric_gather.cuh``."""

    TMA = "TMA"
    VECTOR = "VECTOR"


def can_use_dwdp_fabric_gather(
    mode: DwdpGatherMode,
    num_ops: int,
    all_16b_aligned: bool = True,
) -> bool:
    """Return whether ``dwdp_fabric_gather`` admits ``mode`` on the current device."""
    if not all_16b_aligned or num_ops <= 0 or num_ops > MAX_GATHER_OPS:
        return False
    if mode is DwdpGatherMode.TMA:
        arch = current_arch()
        return arch.is_sm_at_least(9) and arch.smem_per_block_optin >= TMA_SMEM_BYTES
    return True


@cache_once
def _jit_dwdp_fabric_gather_module(mode: DwdpGatherMode) -> Module:
    if mode is DwdpGatherMode.TMA:
        arch = current_arch()
        if not arch.is_sm_at_least(9) or arch.smem_per_block_optin < TMA_SMEM_BYTES:
            raise RuntimeError(
                "dwdp_fabric_gather TMA mode requires SM90+ with at least "
                f"{TMA_SMEM_BYTES} B opt-in shared memory per block "
                f"(got {arch.smem_per_block_optin} B)"
            )
    args = make_cpp_args(mode.name)
    return load_jit(
        "dwdp_fabric_gather",
        *args,
        cuda_files=["communication/dwdp_fabric_gather.cuh"],
        cuda_wrappers=[("dwdp_fabric_gather", f"dwdp_fabric_gather<{args}>")],
    )


def dwdp_fabric_gather(
    dst_ptrs: torch.Tensor,
    src_ptrs: torch.Tensor,
    nbytes: torch.Tensor,
    num_ctas: int = 32,
    device_id: int | None = None,
    stream: torch.cuda.Stream | None = None,
    mode: DwdpGatherMode | None = None,
) -> None:
    """Gather a batch of contiguous peer NVLink VMM slices onto ``stream`` (or current stream)."""
    if mode is None:
        mode = (
            DwdpGatherMode.TMA
            if can_use_dwdp_fabric_gather(DwdpGatherMode.TMA, dst_ptrs.numel(), True)
            else DwdpGatherMode.VECTOR
        )
    if device_id is None:
        device_id = torch.cuda.current_device()
    if stream is None:
        stream = torch.cuda.current_stream(device_id)
    module = _jit_dwdp_fabric_gather_module(mode)
    module.dwdp_fabric_gather(
        dst_ptrs, src_ptrs, nbytes, num_ctas, device_id, int(stream.cuda_stream)
    )
