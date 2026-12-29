# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("magi2_swiglu7 requires CUDA SM80+")
    return load_jit(
        "magi2_swiglu7",
        cuda_files=["diffusion/magi2_swiglu7.cuh"],
        cuda_wrappers=[("run", "sglang::magi2_swiglu7")],
        extra_cuda_cflags=["--fmad=false"],
    )


def magi2_swiglu7(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact BF16 interleaved SwiGLU-7 activation (gate/up clamped to [-7, 7])."""
    mod = _module()
    output = x.new_empty((x.shape[0], x.shape[1] // 2))
    mod.run(output, x)
    return output


__all__ = ["magi2_swiglu7"]
