# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.common.magi2_cuda import can_use_magi2_refiner_cuda

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "magi2_swiglu7",
        cuda_files=["diffusion/magi2_swiglu7.cuh"],
        cuda_wrappers=[("run", "sglang::magi2_swiglu7")],
        extra_cuda_cflags=["--fmad=false"],
    )


def try_magi2_swiglu7(x: torch.Tensor) -> torch.Tensor | None:
    if not (
        can_use_magi2_refiner_cuda(x)
        and x.ndim == 2
        and x.shape[1] % 2 == 0
        and x.is_contiguous()
        and x.data_ptr() % 4 == 0
    ):
        return None
    output = x.new_empty((x.shape[0], x.shape[1] // 2))
    _module().run(output, x)
    return output
