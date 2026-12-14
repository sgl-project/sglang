"""FlashInfer's AIR top-p renorm with its apply step split over CTAs, bit-identical to it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# CTAs per row of the partial-sum kernel (S, divides 1024) and of the write kernel (C).
# Arbitrary first choices; tune.
_SUM_CTAS = 16
_WRITE_CTAS = 16
# top_p_renorm_multi_cta.cuh kApplyThreads: FlashInfer's one-CTA apply block size.
_APPLY_THREADS = 1024
# Measured on GB300 (SM 10.3): 1.3-2.7x faster than FlashInfer's one-CTA apply step at
# every measured row count (7 to 896) from 128256 entries up; at 32000 entries the gain
# is small and 448 rows are slower.
_MIN_VOCAB = 128000
# (vec_size, deterministic) of the modules built so far.
_built: set = set()


def _vec_size(probs: torch.Tensor) -> int:
    # Widest load the row length and the base address both allow; data_ptr is 4 B aligned.
    return math.gcd(4, probs.shape[-1], probs.data_ptr() // 4)


def _stripe_bytes(vocab: int) -> int:
    """A partial-sum CTA's dynamic shared memory: its slice of every 1024-wide stripe."""
    return -(-vocab // _APPLY_THREADS) * (_APPLY_THREADS // _SUM_CTAS) * 4


def applies(probs: torch.Tensor) -> bool:
    """Whether ``air_top_p_renorm_multi_cta`` takes these [rows, vocab] probabilities
    instead of FlashInfer's one-CTA apply step: fp32 CUDA rows on SM 10.x with a
    vocabulary of at least 128000 entries whose partial-sum slice fits in shared memory."""
    if not (
        probs.is_cuda
        and probs.dtype == torch.float32
        and probs.dim() == 2
        and probs.shape[-1] >= _MIN_VOCAB
    ):
        return False
    arch = current_arch()
    return (
        arch.is_sm(10)
        and _stripe_bytes(probs.shape[-1]) <= arch.smem_per_block_optin
        # the first call builds the kernels, which must not happen in a capture
        and (
            (_vec_size(probs), True) in _built
            or not torch.cuda.is_current_stream_capturing()
        )
    )


@cache_once
def _jit_module(vec_size: int, deterministic: bool) -> Module:
    deterministic_cpp = "true" if deterministic else "false"
    return load_jit(
        "air_top_p_renorm_multi_cta",
        vec_size,
        deterministic,
        _SUM_CTAS,
        _WRITE_CTAS,
        cuda_files=["sampling/top_p_renorm_multi_cta.cuh"],
        cuda_wrappers=[
            (
                "renorm",
                f"air_top_p_renorm_multi_cta<{vec_size}, {deterministic_cpp}, "
                f"{_SUM_CTAS}, {_WRITE_CTAS}>",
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
) -> torch.Tensor:
    """FlashInfer ``top_p_renorm_probs(probs, top_p, is_deterministic=deterministic)``,
    bit for bit, where FlashInfer runs AIR top-p: fp32 ``[rows, vocab]`` CUDA probs with
    vocab >= 2048. FlashInfer's Init and radix kernels find the threshold; the
    renormalization runs on S + C CTAs per row instead of one 1024-thread CTA. CUDA only.
    """
    if not isinstance(top_p, torch.Tensor):
        top_p = torch.full(
            (probs.shape[0],), top_p, dtype=torch.float32, device=probs.device
        )
    vec_size = _vec_size(probs)
    renorm_probs = torch.empty_like(probs)
    _jit_module(vec_size, deterministic).renorm(probs, renorm_probs, top_p.float())
    _built.add((vec_size, deterministic))
    return renorm_probs
