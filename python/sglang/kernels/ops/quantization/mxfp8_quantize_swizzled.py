from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.arch import CompileArch, resolve_compile_arch
from sglang.kernels.ops._cuda_arch_guard import cuda_device_capability, is_cuda_sm_in

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_KERNEL_NAME = "mxfp8_quantize_swizzled"
_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
_CUDA_MAX_GRID_X = (1 << 31) - 1
_CUDA_MAX_GRID_Y = 65535
_BLOCK_THREADS = 256
_V32_MIN_ROWS = 512
_MAX_K_V8 = _CUDA_MAX_GRID_Y * _BLOCK_THREADS * 8
_MAX_K_V32 = _CUDA_MAX_GRID_Y * _BLOCK_THREADS * 32


def _max_supported_k(num_tokens: int) -> int:
    return _MAX_K_V32 if num_tokens >= _V32_MIN_ROWS else _MAX_K_V8


def is_supported_arch(device: torch.device | int | None = None) -> bool:
    return is_cuda_sm_in(_SUPPORTED_CAPABILITIES, device)


def _is_compile_arch_compatible(
    compile_arch: CompileArch, capability: Tuple[int, int]
) -> bool:
    major, minor = capability
    if compile_arch.suffix == "a":
        return (compile_arch.major, compile_arch.minor) == capability
    return compile_arch.major == major and minor >= compile_arch.minor


def _resolve_compatible_compile_arch(
    device: torch.device | int | None = None,
) -> CompileArch | None:
    cap = cuda_device_capability(device)
    if cap not in _SUPPORTED_CAPABILITIES:
        return None
    if device is not None and cuda_device_capability() != cap:
        return None
    # load_jit targets resolve_compile_arch(); reject incompatible cached targets.
    compile_arch = resolve_compile_arch(None, _KERNEL_NAME)
    if not _is_compile_arch_compatible(compile_arch, cap):
        return None
    return compile_arch


def can_use_mxfp8_quantize_swizzled(
    input: torch.Tensor, is_sf_swizzled_layout: bool, alignment: int
) -> bool:
    if (
        not is_sf_swizzled_layout
        or not input.is_cuda
        or _resolve_compatible_compile_arch(input.device) is None
        or input.dtype != torch.bfloat16
        or input.ndim != 2
        or not input.is_contiguous()
        or alignment not in (32, 64, 128)
        or input.data_ptr() % 16 != 0
    ):
        return False
    m, k = input.shape
    return 0 < m <= _CUDA_MAX_GRID_X and 0 < k <= _max_supported_k(m) and k % 128 == 0


@cache_once
def _load_jit_module(target_name: str, use_pdl: bool) -> Module:
    args = make_cpp_args(use_pdl)
    return load_jit(
        _KERNEL_NAME,
        *args,
        cuda_files=["elementwise/mxfp8_quantize_swizzled.cuh"],
        cuda_wrappers=[("run", f"mxfp8_quantize_swizzled<{args}>")],
    )


def _jit_module(device: torch.device | int | None = None) -> Module:
    cap = cuda_device_capability(device)
    if cap not in _SUPPORTED_CAPABILITIES:
        raise RuntimeError("mxfp8_quantize_swizzled requires SM100 or SM103")
    if device is not None:
        current_cap = cuda_device_capability()
        if current_cap != cap:
            raise RuntimeError(
                f"mxfp8_quantize_swizzled active CUDA capability {current_cap} "
                f"does not match input device capability {cap}"
            )
    compile_arch = resolve_compile_arch(None, _KERNEL_NAME)
    if not _is_compile_arch_compatible(compile_arch, cap):
        raise RuntimeError(
            f"mxfp8_quantize_swizzled compile target {compile_arch.target_name} "
            f"is incompatible with device SM{cap[0]}{cap[1]}"
        )
    return _load_jit_module(compile_arch.target_name, is_arch_support_pdl())


def mxfp8_quantize_swizzled(
    input: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not input.is_cuda:
        raise RuntimeError(
            "mxfp8_quantize_swizzled requires a CUDA tensor on SM100 or SM103"
        )
    if input.ndim != 2:
        raise ValueError(f"Expected 2D input tensor, got ndim={input.ndim}")
    if input.dtype != torch.bfloat16 or not input.is_contiguous():
        raise ValueError(
            "mxfp8_quantize_swizzled requires a contiguous bfloat16 input tensor"
        )
    m, k = input.shape
    if m < 0 or m > _CUDA_MAX_GRID_X:
        raise ValueError(
            f"num_tokens={m} out of supported range [0, {_CUDA_MAX_GRID_X}]"
        )
    max_k = _max_supported_k(m)
    if k <= 0 or k % 128 != 0 or k > max_k:
        raise ValueError(f"k={k} must be a positive multiple of 128 and <= {max_k}")
    if m == 0:
        if _resolve_compatible_compile_arch(input.device) is None:
            raise RuntimeError(
                "mxfp8_quantize_swizzled requires SM100 or SM103 matching active "
                "CUDA device and JIT compile target"
            )
        out = torch.empty((0, k), dtype=torch.float8_e4m3fn, device=input.device)
        scales = torch.empty((0,), dtype=torch.uint8, device=input.device)
        return out, scales
    mod = _jit_module(input.device)
    padded_rows = ((m + 127) // 128) * 128
    out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=input.device)
    scales = torch.empty(
        (padded_rows * (k // 32),), dtype=torch.uint8, device=input.device
    )
    mod.run(input, out, scales)
    return out, scales
