"""Sampling kernels."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CUDA_OR_HIP,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
    PlatformInfo,
)

if TYPE_CHECKING:
    import torch

register_kernel(
    KernelSpec(
        op="sampling.softmax",
        backend=KernelBackend.CAKE,
        target="sglang.kernels.cake_kernels.sampling:softmax",
        capabilities=frozenset(
            {
                CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 0)),
                CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3)),
            }
        ),
    )
)


def cake_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Explicit Cake softmax entry point for Blackwell qualification."""
    return get_kernel("sampling.softmax", KernelBackend.CAKE)(logits)


# The JIT softmax's config model is fit on the SM100 family only.
_JIT_SOFTMAX_CAPABILITY = CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 10))

for _op in ("sampling.softmax", "sampling.softmax_sample"):
    _register_op(
        _op,
        KernelBackend.JIT,
        module="softmax_jit",
        capabilities=frozenset({_JIT_SOFTMAX_CAPABILITY}),
    )
del _op
_register_op(
    "sampling.argmax", KernelBackend.JIT, module="argmax_jit", capabilities=CUDA_ONLY
)
register_kernel(
    KernelSpec(
        op="sampling.verify_penalties",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.sampling.verify_penalties:apply_verify_penalties",
        capabilities=CUDA_ONLY,
    )
)
_register_op(
    "sampling.accumulate_penalty_counts",
    KernelBackend.JIT,
    module="penalty_counts",
    capabilities=CUDA_ONLY,
)


@functools.cache
def _use_jit_softmax() -> bool:
    return _JIT_SOFTMAX_CAPABILITY.is_satisfied_by(PlatformInfo.detect())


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
    import torch

    if logits.is_cuda and _use_jit_softmax():
        from sglang.kernels.ops.sampling import softmax_jit

        if softmax_jit.can_softmax(logits, out):
            return softmax_jit.softmax(
                logits, temperatures, rows_per_request=rows_per_request, out=out
            )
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
    from sglang.kernels.ops.sampling import softmax_jit

    return softmax_jit.can_softmax_sample(vocab_size)


def softmax_sample(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor],
    *,
    top_ks: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused draft proposal: ``(probs, topk_p, topk_index)``; see
    `softmax_jit.softmax_sample`. Callers check `can_softmax_sample` once beforehand."""
    from sglang.kernels.ops.sampling import softmax_jit

    return softmax_jit.softmax_sample(logits, temperatures, top_ks=top_ks, out=out)


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise int64 argmax of ``[rows, vocab]``; a value tie takes the lowest index.

    The CUDA JIT kernel never picks a NaN; the NPU kernel and torch fallback
    preserve torch.argmax's NaN selection.
    """
    import torch

    if logits.is_cuda and PlatformInfo.detect().device_type == "npu":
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

    from sglang.kernels.ops.sampling import argmax_jit

    if logits.is_cuda and argmax_jit.can_argmax(logits):
        return argmax_jit.argmax(logits, index_dtype=torch.int64)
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


# Migrated from srt/layers/utils/hash.py (RFC #29630, Phase 2.5).
_register_op("sampling.murmur_hash32", KernelBackend.TRITON, module="murmur_hash")


_register_op(
    "sampling.nemotron_diffusion_step",
    KernelBackend.TRITON,
    module="nemotron_diffusion_step_triton",
    capabilities=CUDA_ONLY,
)
_register_op(
    "sampling.denoiser_statistics", KernelBackend.TRITON, capabilities=CUDA_ONLY
)
_register_op(
    "sampling.softcap_row_argmax", KernelBackend.TRITON, capabilities=CUDA_OR_HIP
)
_register_op(
    "sampling.radix_topk",
    KernelBackend.FLASHINFER,
    module="topk",
    capabilities=CUDA_ONLY,
)
_register_op(
    "sampling.snapshot_selection",
    KernelBackend.TRITON,
    module="beam_selection",
    capabilities=CUDA_ONLY,
)
register_kernel(
    KernelSpec(
        op="sampling.synthid_tournament",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.sampling.synthid_triton:synthid_tournament_triton",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="sampling.synthid_sample",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.sampling.synthid_triton:synthid_sample_triton",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="sampling.synthid_project_state",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.sampling.synthid_triton:synthid_project_state_triton",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="sampling.synthid_commit_state",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.sampling.synthid_triton:synthid_commit_state_triton",
        capabilities=CUDA_ONLY,
    )
)
for _op in ("sampling.gather_logit_bias", "sampling.add_logit_bias"):
    _register_op(
        _op, KernelBackend.TRITON, module="logit_bias", capabilities=CUDA_OR_HIP
    )
del _op

register_kernel(
    KernelSpec(
        op="sampling.top_k_renorm_prob_torch",
        backend=KernelBackend.TORCH,
        target="sglang.srt.hardware_backend.mlu.sampling.renorm:top_k_renorm_prob",
        capabilities=frozenset({CapabilityRequirement.MLU}),
    )
)

register_kernel(
    KernelSpec(
        op="sampling.top_p_renorm_prob",
        backend=KernelBackend.TRITON,
        target="sglang.srt.hardware_backend.mlu.sampling.renorm:top_p_renorm_prob",
        capabilities=frozenset({CapabilityRequirement.MLU}),
    )
)
