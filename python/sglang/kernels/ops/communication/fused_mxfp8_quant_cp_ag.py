"""SM100/SM103 rank-major MXFP8 quantization and logical-route MNNVL all-gather."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.all_reduce import PullPlane


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def get_fused_mxfp8_quant_cp_ag_module(world_size: int) -> Module:
    if not is_supported_arch():
        raise RuntimeError("fused_mxfp8_quant_cp_ag requires SM100 or SM103")
    args = make_cpp_args(world_size)
    return load_jit(
        "fused_mxfp8_quant_cp_ag",
        *args,
        cuda_files=["communication/fused_mxfp8_quant_cp_ag.cuh"],
        cuda_wrappers=[("run", f"FusedMxfp8QuantCpAgKernel<{args}>::run")],
    )


def fused_mxfp8_quant_cp_ag(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    plane: PullPlane,
) -> None:
    """Quantize BF16 rows to MXFP8 and scatter Q, linear SF, weights, and IDs to all CP peers."""
    get_fused_mxfp8_quant_cp_ag_module(plane.world_size).run(x, weights, ids, plane)
