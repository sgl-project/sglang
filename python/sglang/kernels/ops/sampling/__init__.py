"""Sampling kernels."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CapabilityRequirement,
    KernelBackend,
    PlatformInfo,
)

if TYPE_CHECKING:
    import torch

register_op(
    "sampling.softmax",
    KernelBackend.CAKE,
    spec.CUDA_SM100_OR_SM103,
    target="sglang.kernels.cake_kernels.sampling:softmax",
)


def cake_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Explicit Cake softmax entry point for Blackwell qualification."""
    return get_kernel("sampling.softmax", KernelBackend.CAKE)(logits)


# The JIT softmax's config model is fit on the SM100 family only.
_JIT_SOFTMAX_CAPABILITY = CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 10))

for _op in ("sampling.softmax", "sampling.softmax_sample"):
    register_op(
        _op,
        KernelBackend.JIT,
        module="softmax_jit",
        capabilities=frozenset({_JIT_SOFTMAX_CAPABILITY}),
    )
del _op
register_op("sampling.argmax", KernelBackend.JIT, spec.CUDA_ONLY, module="argmax_jit")
register_op(
    "sampling.verify_penalties",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.sampling.verify_penalties:apply_verify_penalties",
)
register_op(
    "sampling.accumulate_penalty_counts",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="penalty_counts",
)


@functools.cache
def _use_jit_softmax() -> bool:
    return _JIT_SOFTMAX_CAPABILITY.is_satisfied_by(PlatformInfo.detect())


@functools.cache
def _is_npu() -> bool:
    return PlatformInfo.detect().device_type == "npu"


@functools.cache
def _get_softmax_jit():
    from sglang.kernels.ops.sampling import softmax_jit

    return softmax_jit


@functools.cache
def _get_argmax_jit():
    from sglang.kernels.ops.sampling import argmax_jit

    return argmax_jit


def softmax(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor] = None,
    *,
    rows_per_request: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``softmax(logits / T)`` per row in fp32, into ``out`` (in place when ``out is logits``).

    ``temperatures`` holds one value per request, each covering ``rows_per_request``
    consecutive rows.
    """
    if logits.is_cuda and _use_jit_softmax():
        softmax_jit = _get_softmax_jit()
        if softmax_jit.can_softmax(logits, out):
            return softmax_jit.softmax(
                logits, temperatures, rows_per_request=rows_per_request, out=out
            )
    import torch

    if temperatures is not None and rows_per_request > 1:
        temperatures = temperatures.repeat_interleave(rows_per_request, dim=0)
    if temperatures is not None and logits.is_cuda and torch.version.hip is not None:
        from sglang.kernels.ops.sampling.softmax_triton import (
            temperature_softmax,
        )

        probs = temperature_softmax(logits, temperatures)
    else:
        if temperatures is not None:
            logits = logits / temperatures
        from sglang.kernels.cake_kernels.sampling import supports_softmax

        if supports_softmax(logits):
            probs = cake_softmax(logits)
        else:
            probs = torch.softmax(logits, dim=-1)
    return probs if out is None else out.copy_(probs)


def can_softmax_sample(vocab_size: int) -> bool:
    """Whether `softmax_sample` serves this vocabulary on the current device."""
    if not _use_jit_softmax():
        return False
    return _get_softmax_jit().can_softmax_sample(vocab_size)


def softmax_sample(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor],
    *,
    top_ks: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused draft proposal: ``(probs, topk_p, topk_index)``; see
    `softmax_jit.softmax_sample`. Callers check `can_softmax_sample` once beforehand."""
    return _get_softmax_jit().softmax_sample(
        logits, temperatures, top_ks=top_ks, out=out
    )


# Logits from which gfx1250 splits each row over workgroups. Its two launches take the GPU
# less time at every size, but more host time; with fewer logits the difference is small.
_GFX1250_SPLIT_ARGMAX_MIN_LOGITS = 1 << 23


@functools.cache
def _is_gfx1250() -> bool:
    from sglang.srt.utils import is_gfx1250_supported

    return is_gfx1250_supported()


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise int64 argmax of ``[rows, vocab]``; a value tie takes the lowest index.

    The CUDA JIT kernel and the gfx1250 split never pick a NaN; the NPU kernel and torch
    fallback preserve torch.argmax's NaN selection.
    """
    import torch

    if logits.is_cuda:
        if _is_npu():
            if (
                logits.dim() == 2
                and logits.dtype == torch.float32
                and logits.stride(1) == 1
                and (
                    logits.shape[0] <= 64
                    or (logits.shape[0] <= 384 and logits.shape[1] >= 65536)
                )
                and logits.shape[1] >= 4096
            ):
                from sgl_kernel_npu.operators.sample import row_argmax

                return row_argmax(logits)
            return torch.argmax(logits, dim=-1)

        argmax_jit = _get_argmax_jit()
        if argmax_jit.can_argmax(logits):
            return argmax_jit.argmax(logits, index_dtype=torch.int64)

    if (
        logits.is_cuda
        and _is_gfx1250()
        and logits.dim() == 2
        and logits.numel() >= _GFX1250_SPLIT_ARGMAX_MIN_LOGITS
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and logits.stride(1) == 1
    ):
        from sglang.kernels.ops.speculative.topk1 import draft_topk1_argmax_only

        return draft_topk1_argmax_only(logits)[1].view(-1)
    return torch.argmax(logits, dim=-1)


def nemotron_diffusion_step(
    blocks: torch.Tensor,
    logits_2d: torch.Tensor,
    mask_id: int,
    threshold: float,
) -> list[int]:
    """Greedy Nemotron block-diffusion update over CUDA logits."""
    return get_kernel("sampling.nemotron_diffusion_step", KernelBackend.TRITON)(
        blocks, logits_2d, mask_id, threshold
    )


__all__ = ["argmax", "cake_softmax", "nemotron_diffusion_step", "softmax"]


register_op("sampling.clover_penalty", KernelBackend.TRITON, spec.CUDA_ONLY)


# Migrated from srt/layers/utils/hash.py (RFC #29630, Phase 2.5).
register_op("sampling.murmur_hash32", KernelBackend.TRITON, module="murmur_hash")


register_op(
    "sampling.nemotron_diffusion_step",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="nemotron_diffusion_step_triton",
)
register_op("sampling.denoiser_statistics", KernelBackend.TRITON, spec.CUDA_ONLY)
register_op("sampling.softcap_row_argmax", KernelBackend.TRITON, spec.CUDA_OR_HIP)
register_op(
    "sampling.radix_topk", KernelBackend.FLASHINFER, spec.CUDA_ONLY, module="topk"
)
register_op(
    "sampling.snapshot_selection",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="beam_selection",
)
for _op in (
    "synthid_tournament",
    "synthid_sample",
    "synthid_project_state",
    "synthid_commit_state",
):
    register_op(
        f"sampling.{_op}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.sampling.synthid_triton:{_op}_triton",
    )
for _op in ("sampling.gather_logit_bias", "sampling.add_logit_bias"):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_OR_HIP, module="logit_bias")
del _op

register_op(
    "sampling.top_k_renorm_prob_torch",
    KernelBackend.TORCH,
    frozenset({CapabilityRequirement.MLU}),
    target="sglang.srt.hardware_backend.mlu.sampling.renorm:top_k_renorm_prob",
)
register_op(
    "sampling.top_p_renorm_prob",
    KernelBackend.TRITON,
    frozenset({CapabilityRequirement.MLU}),
    target="sglang.srt.hardware_backend.mlu.sampling.renorm:top_p_renorm_prob",
)
