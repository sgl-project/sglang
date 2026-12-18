from __future__ import annotations

import functools
import logging
import os
from enum import Enum
from typing import Optional

import torch
from packaging.version import Version

from sglang.srt.runtime_context import (
    get_exec,
    get_platform,
)
from sglang.srt.utils.custom_op import register_custom_op_from_extern
from sglang.srt.utils.device import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

_SMOOTH_QUANT_CUTLASS_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
_SMOOTH_QUANT_CUTEDSL_CAPABILITIES = ((12, 0), (12, 1))
_MIN_SM120_SMOOTH_QUANT_CUDA_VERSION = Version("12.9")


def _round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def _is_flashinfer_env_enabled(name: str) -> bool:
    return os.environ.get(name) == "1"


@functools.lru_cache(maxsize=None)
def _get_fp4_quantize_smooth_backend(device_index: int) -> Optional[str]:
    """Return the FlashInfer nvfp4_quantize_smooth backend for this device, or None."""
    if fp4_quantize_smooth is None or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device_index)
    if cap in _SMOOTH_QUANT_CUTLASS_CAPABILITIES:
        return "cutlass"
    if cap in _SMOOTH_QUANT_CUTEDSL_CAPABILITIES:
        try:
            from flashinfer.cute_dsl import is_cute_dsl_available
            from flashinfer.jit.cpp_ext import get_cuda_version

            if (
                is_cute_dsl_available()
                and get_cuda_version() >= _MIN_SM120_SMOOTH_QUANT_CUDA_VERSION
            ):
                return "cute-dsl"
        except Exception:
            logger.debug(
                "Disabling fp4_quantize_smooth cute-dsl backend on device %d",
                device_index,
                exc_info=True,
            )
            return None
    return None


@torch.compiler.assume_constant_result
def _resolve_fp4_quantize_smooth_backend(device_index: int) -> Optional[str]:
    """Return the eligible smooth-quant backend for this device and env, or None.

    Marked assume_constant_result so TorchDynamo does not trace into the
    lru_cache-wrapped capability probe, SM120 lazy imports, or os.environ reads
    under fullgraph=True compilation.
    """
    backend = _get_fp4_quantize_smooth_backend(device_index)
    if backend is None:
        return None
    # Only the default NVFP4 recipe is verified bit-exact against fp4_quantize.
    if (
        _is_flashinfer_env_enabled("FLASHINFER_NVFP4_4OVER6")
        or _is_flashinfer_env_enabled("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH")
        or _is_flashinfer_env_enabled("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH")
    ):
        return None
    return backend


def can_use_fp4_quantize_smooth(
    input: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    global_scale: Optional[torch.Tensor],
) -> bool:
    """Return whether FlashInfer's fused nvfp4_quantize_smooth path can run safely."""
    if fp4_quantize_smooth is None:
        return False
    if (
        not input.is_cuda
        or input.ndim != 2
        or input.dtype != torch.bfloat16
        or pre_quant_scale.dtype != torch.bfloat16
        or pre_quant_scale.device != input.device
    ):
        return False
    k = input.shape[1]
    if (
        k == 0
        or k % 16 != 0
        or pre_quant_scale.ndim != 1
        or pre_quant_scale.shape[0] != k
    ):
        return False
    if (
        global_scale is None
        or global_scale.dtype != torch.float32
        or global_scale.numel() != 1
        or global_scale.device != input.device
    ):
        return False
    return _resolve_fp4_quantize_smooth_backend(input.device.index) is not None


fp4_quantize = None
try:
    from flashinfer import fp4_quantize as _flashinfer_fp4_quantize

    _flashinfer_fp4_quantize_backend = "cute-dsl" if get_platform().is_sm100 else "cuda"

    def _flashinfer_fp4_quantize_impl(
        input: torch.Tensor,
        global_scale: Optional[torch.Tensor] = None,
        sf_vec_size: int = 16,
        sf_use_ue8m0: bool = False,
        is_sf_swizzled_layout: bool = True,
        is_sf_8x4_layout: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _flashinfer_fp4_quantize(
            input=input,
            global_scale=global_scale,
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=sf_use_ue8m0,
            is_sf_swizzled_layout=is_sf_swizzled_layout,
            is_sf_8x4_layout=is_sf_8x4_layout,
            enable_pdl=enable_pdl,
            backend=_flashinfer_fp4_quantize_backend,
        )

    def _flashinfer_fp4_quantize_fake(
        input: torch.Tensor,
        global_scale: Optional[torch.Tensor] = None,
        sf_vec_size: int = 16,
        sf_use_ue8m0: bool = False,
        is_sf_swizzled_layout: bool = True,
        is_sf_8x4_layout: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        is_column_major = input.stride(-2) == 1
        if is_column_major:
            m = input.shape[-1]
            K = input.shape[-2]
        else:
            m = input.numel() // input.shape[-1]
            K = input.shape[-1]
        if is_column_major:
            x_q = input.new_empty((*input.shape[:-2], K // 2, m), dtype=torch.uint8)
        else:
            x_q = input.new_empty((*input.shape[:-1], K // 2), dtype=torch.uint8)
        if is_sf_swizzled_layout:
            row_size = 8 if is_sf_8x4_layout else 128
            sf_rows = _round_up(m, row_size)
            sf_cols = _round_up(K // sf_vec_size, 4)
        else:
            sf_rows = m
            sf_cols = K // sf_vec_size
        if is_column_major:
            sf = input.new_empty((sf_cols, sf_rows), dtype=torch.uint8)
        else:
            sf = input.new_empty((sf_rows, sf_cols), dtype=torch.uint8)
        return x_q, sf

    fp4_quantize = register_custom_op_from_extern(
        _flashinfer_fp4_quantize_impl,
        op_name="flashinfer_fp4_quantize",
        fake_impl=_flashinfer_fp4_quantize_fake,
    )
except ImportError:
    fp4_quantize = None


def _flashinfer_fp4_quantize_smooth_fake(
    input: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    global_scale: torch.Tensor,
    enable_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = input.shape
    x_q = input.new_empty((m, k // 2), dtype=torch.uint8)
    sf_rows = _round_up(m, 128)
    sf_cols = _round_up(k // 16, 4)
    sf = input.new_empty((sf_rows, sf_cols), dtype=torch.uint8)
    return x_q, sf


fp4_quantize_smooth = None
try:
    from flashinfer import nvfp4_quantize_smooth as _flashinfer_nvfp4_quantize_smooth

    def _flashinfer_fp4_quantize_smooth_impl(
        input: torch.Tensor,
        pre_quant_scale: torch.Tensor,
        global_scale: torch.Tensor,
        enable_pdl: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Callers must gate on can_use_fp4_quantize_smooth().
        backend = _get_fp4_quantize_smooth_backend(input.device.index)
        m, k = input.shape
        x_q, sf = _flashinfer_nvfp4_quantize_smooth(
            input,
            pre_quant_scale,
            global_scale.contiguous(),
            enable_pdl=enable_pdl,
            backend=backend or "auto",
            skip_check=backend is not None,
        )
        sf_rows = _round_up(m, 128)
        sf_cols = _round_up(k // 16, 4)
        return x_q, sf.reshape(sf_rows, sf_cols)

    fp4_quantize_smooth = register_custom_op_from_extern(
        _flashinfer_fp4_quantize_smooth_impl,
        op_name="flashinfer_fp4_quantize_smooth",
        fake_impl=_flashinfer_fp4_quantize_smooth_fake,
    )
except ImportError:
    fp4_quantize_smooth = None


class Fp4GemmRunnerBackend(Enum):
    """Enum for FP4 GEMM runner backend selection."""

    AUTO = "auto"
    FLASHINFER_CUDNN = "flashinfer_cudnn"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    MARLIN = "marlin"

    def is_auto(self) -> bool:
        return self == Fp4GemmRunnerBackend.AUTO

    def is_flashinfer_cudnn(self) -> bool:
        return self == Fp4GemmRunnerBackend.FLASHINFER_CUDNN

    def is_flashinfer_cutlass(self) -> bool:
        return self == Fp4GemmRunnerBackend.FLASHINFER_CUTLASS

    def is_flashinfer_trtllm(self) -> bool:
        return self == Fp4GemmRunnerBackend.FLASHINFER_TRTLLM

    def is_flashinfer_cutedsl(self) -> bool:
        return self == Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL

    def is_marlin(self) -> bool:
        return self == Fp4GemmRunnerBackend.MARLIN

    def is_flashinfer(self) -> bool:
        return self.value.startswith("flashinfer_")

    def supports_swiglu_fusion(self) -> bool:
        """Whether weight preparation builds the fused SwiGLU layout."""
        return not (self.is_marlin() or self.is_flashinfer_trtllm())

    def get_flashinfer_backend(self) -> str:
        """Get the backend string to pass to FlashInfer's mm_fp4 API.

        This remaps SGLang's user-facing backend names to FlashInfer's API names.
        Examples:
            'flashinfer_trtllm' -> 'trtllm'
            'flashinfer_cutlass' -> 'cutlass'
            'flashinfer_cudnn' -> 'cudnn'
            'flashinfer_cutedsl' -> 'cute-dsl'
        """
        if self == Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL:
            return "cute-dsl"
        if self.value.startswith("flashinfer_"):
            return self.value.removeprefix("flashinfer_")
        else:
            return self.value


FP4_GEMM_RUNNER_BACKEND: Fp4GemmRunnerBackend | None = None


def initialize_fp4_gemm_config() -> None:
    """Initialize the FP4 GEMM backend from the published configuration."""
    global FP4_GEMM_RUNNER_BACKEND

    backend = get_exec().kernel.fp4_gemm_runner_backend
    if backend == "auto":
        if get_platform().is_sm100:
            backend = "flashinfer_cutedsl"
        elif is_cuda() and (10, 0) > get_device_capability() >= (8, 0):
            backend = "marlin"
        else:
            backend = "flashinfer_cutlass"

    FP4_GEMM_RUNNER_BACKEND = Fp4GemmRunnerBackend(backend)


def get_fp4_gemm_runner_backend() -> Fp4GemmRunnerBackend:
    """Get the current FP4 GEMM runner backend."""
    global FP4_GEMM_RUNNER_BACKEND
    if FP4_GEMM_RUNNER_BACKEND is None:
        FP4_GEMM_RUNNER_BACKEND = Fp4GemmRunnerBackend.AUTO
    return FP4_GEMM_RUNNER_BACKEND
