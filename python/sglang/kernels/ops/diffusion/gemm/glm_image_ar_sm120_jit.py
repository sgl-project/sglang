"""TVM-FFI CUDA JIT kernels for SM120 monolithic CUDA-Graphed GLM-Image AR decode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SM120 = (12, 0)
FLASH_DECODE_SPLITS = 64


def is_glm_image_ar_sm120_supported() -> bool:
    """Return True on NVIDIA Blackwell SM120 GPUs (e.g. RTX PRO 6000)."""
    arch = current_arch()
    return arch.is_sm(*_SM120)


@cache_once
def _jit_glm_image_ar_sm120_module() -> Module:
    return load_jit(
        "diffusion_glm_image_ar_sm120",
        cuda_files=["diffusion/glm_image_ar_sm120.cuh"],
        cuda_wrappers=[
            ("embed_rmsnorm", "sglang::glm_image_ar_sm120::Ops::embed_rmsnorm"),
            (
                "post_norm_add_pre_norm",
                "sglang::glm_image_ar_sm120::Ops::post_norm_add_pre_norm",
            ),
            ("qkv_gemv", "sglang::glm_image_ar_sm120::Ops::qkv_gemv"),
            (
                "gate_up_swiglu_gemv",
                "sglang::glm_image_ar_sm120::Ops::gate_up_swiglu_gemv",
            ),
            ("bf16_gemv", "sglang::glm_image_ar_sm120::Ops::bf16_gemv"),
            (
                "lm_head_gemv_fp32",
                "sglang::glm_image_ar_sm120::Ops::lm_head_gemv_fp32",
            ),
            ("mrope_kv_append", "sglang::glm_image_ar_sm120::Ops::mrope_kv_append"),
            ("gqa_flash_decode", "sglang::glm_image_ar_sm120::Ops::gqa_flash_decode"),
            (
                "record_token_and_advance",
                "sglang::glm_image_ar_sm120::Ops::record_token_and_advance",
            ),
        ],
    )


def glm_image_ar_sm120_ops() -> Module:
    """Return the compiled TVM-FFI module of SM120 GLM-Image AR decode ops."""
    return _jit_glm_image_ar_sm120_module()


def can_use_glm_image_ar_sm120() -> bool:
    return is_glm_image_ar_sm120_supported() and not torch.compiler.is_compiling()
