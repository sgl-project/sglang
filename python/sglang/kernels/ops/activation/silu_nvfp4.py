"""Dense BF16 SiLU-gated NVFP4 quantization with zero-filled padded scales."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    from flashinfer.jit.env import CCCL_INCLUDE_DIRS

    return load_jit(
        "silu_nvfp4",
        cuda_files=["elementwise/silu_nvfp4.cuh"],
        cuda_wrappers=[("run", "silu_nvfp4")],
        extra_include_paths=[str(path) for path in CCCL_INCLUDE_DIRS],
        extra_cuda_cflags=["-DENABLE_BF16", "-DENABLE_FP4"],
        extra_dependencies=["flashinfer", "flashinfer_nv_internal"],
    )


def silu_nvfp4(gate_up: torch.Tensor, scale: torch.Tensor):
    from sglang.srt.utils.device import get_cuda_version

    if not gate_up.is_cuda or gate_up.dtype != torch.bfloat16:
        raise ValueError(
            f"silu_nvfp4 expects CUDA bfloat16 input, got {gate_up.device} {gate_up.dtype}"
        )
    if gate_up.ndim != 2 or gate_up.shape[1] != 39936:
        raise ValueError(
            f"silu_nvfp4 expects shape (M, 39936), got {tuple(gate_up.shape)}"
        )
    if not gate_up.is_contiguous() or gate_up.data_ptr() % 32 != 0:
        raise ValueError("silu_nvfp4 requires contiguous 32-byte-aligned input")
    if get_cuda_version() < (12, 9):
        raise RuntimeError(
            f"silu_nvfp4 requires CUDA >= 12.9 for 32-byte vector loads, got {get_cuda_version()}"
        )
    rows = gate_up.shape[0]
    packed = gate_up.new_empty((rows, 9984), dtype=torch.uint8)
    scales = gate_up.new_empty(((rows + 127) // 128 * 128, 1248), dtype=torch.uint8)
    if rows == 0:
        return packed, scales
    _module().run(gate_up, scale.reshape(1), packed, scales)
    return packed, scales
