from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


class DwdpGatherMode(Enum):
    """Mirrors ``sglang::DwdpGatherMode`` in ``communication/dwdp_fabric_gather.cuh``."""

    TMA = "TMA"
    VECTOR = "VECTOR"


@cache_once
def _jit_dwdp_fabric_gather_module(mode: DwdpGatherMode) -> Module:
    if mode is DwdpGatherMode.TMA and not current_arch().is_sm_at_least(9):
        raise RuntimeError(
            "dwdp_fabric_gather TMA mode requires SM90 (Hopper) or later"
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
    mode: DwdpGatherMode = DwdpGatherMode.TMA,
) -> None:
    """Gather a batch of contiguous peer NVLink VMM slices onto ``stream`` (or current stream)."""
    if device_id is None:
        device_id = torch.cuda.current_device()
    if stream is None:
        stream = torch.cuda.current_stream(device_id)
    module = _jit_dwdp_fabric_gather_module(mode)
    module.dwdp_fabric_gather(
        dst_ptrs, src_ptrs, nbytes, num_ctas, device_id, int(stream.cuda_stream)
    )
