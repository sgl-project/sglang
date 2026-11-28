"""FlashInfer's AIR top-p renorm with its apply step split over CTAs, bit-identical to it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Union

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# CTAs per row of the partial-sum kernel (S, divides 1024) and of the write kernel (C).
# Arbitrary first choices; tune.
_SUM_CTAS = 16
_WRITE_CTAS = 16


@cache_once
def _jit_module(
    vec_size: int, deterministic: bool, native_atomic_radix: bool = False
) -> Module:
    deterministic_cpp = "true" if deterministic else "false"
    native_cpp = "true" if native_atomic_radix else "false"
    return load_jit(
        "air_top_p_renorm_multi_cta",
        vec_size,
        deterministic,
        _SUM_CTAS,
        _WRITE_CTAS,
        native_atomic_radix,
        cuda_files=["sampling/top_p_renorm_multi_cta.cuh"],
        cuda_wrappers=[
            (
                "renorm",
                f"air_top_p_renorm_multi_cta<{vec_size}, {deterministic_cpp}, "
                f"{_SUM_CTAS}, {_WRITE_CTAS}, {native_cpp}>",
            )
        ],
        extra_dependencies=["flashinfer"],
        # FlashInfer builds its sampling module with -use_fast_math (flush-to-zero,
        # approximate division); matching its bits needs the same flags.
        extra_cuda_cflags=["--use_fast_math"],
    )


@debug_kernel_api
def air_top_p_renorm_multi_cta(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    deterministic: bool = True,
    native_atomic_radix: bool = False,
) -> torch.Tensor:
    """FlashInfer ``top_p_renorm_probs(probs, top_p, is_deterministic=deterministic)``,
    bit for bit, where FlashInfer runs AIR top-p: fp32 ``[rows, vocab]`` CUDA probs with
    vocab >= 2048. FlashInfer's Init and radix kernels find the threshold; the
    renormalization runs on S + C CTAs per row instead of one 1024-thread CTA. CUDA only.
    ``native_atomic_radix`` (deterministic only): the radix passes keep their
    shared-memory mantissa sums in two uint32 words with native atomics; the integer
    histograms, so the bits, are unchanged.
    """
    assert deterministic or not native_atomic_radix
    if not isinstance(top_p, torch.Tensor):
        top_p = torch.full(
            (probs.shape[0],), top_p, dtype=torch.float32, device=probs.device
        )
    # Widest load the row length and the base address both allow; data_ptr is 4 B aligned.
    vec_size = math.gcd(4, probs.shape[-1], probs.data_ptr() // 4)
    renorm_probs = torch.empty_like(probs)
    _jit_module(vec_size, deterministic, native_atomic_radix).renorm(
        probs, renorm_probs, top_p.float()
    )
    return renorm_probs
