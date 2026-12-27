# SPDX-License-Identifier: Apache-2.0
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    if not current_arch().is_sm(12):
        raise RuntimeError("Dense SwiGLU NVFP4 packing requires SM12x")
    return load_jit(
        "dense_silu_nvfp4",
        cuda_files=["activation/silu_and_mul_nvfp4.cuh"],
        cuda_wrappers=[("run", "dense_silu_nvfp4<128>")],
    )


def silu_and_mul_nvfp4(
    gate_up: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack dense BF16 SwiGLU as NVFP4. Scale rows past M are unspecified."""
    m, cols = gate_up.shape
    out = gate_up.new_empty((m, cols // 4), dtype=torch.uint8)
    sf = gate_up.new_empty(((m + 127) // 128 * 128, cols // 32), dtype=torch.uint8)
    _module().run(gate_up, scale, out, sf)
    return out, sf
