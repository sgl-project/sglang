"""Which top-p / top-k renorm variant runs.

The fast flashinfer kernels pool partial sums with float atomics, so TP ranks
can disagree in the last bits on identical logits; a shared sampling coin that
lands in that gap commits different tokens on different ranks and the ranks
later wedge in a collective. The deterministic variants (flashinfer
``is_deterministic=True``: integer-histogram AIR top-p, fixed-point sum radix
top-k) close that, at no measurable end-to-end cost. Policy: deterministic
whenever more than one rank samples the same batch, on every path (plain
sampler and speculative verify alike), and under
--enable-deterministic-inference; fast where each rank samples a batch of its
own (a single rank, or attention DP with one attention TP and CP rank per DP
group), since there is nobody to agree with.

The fast kernels come from the per-platform table in
``sglang.kernels.ops.sampling.renorm``; this module keeps that table's
contract (a name is ``None`` where the platform has no kernel).
"""

from __future__ import annotations

import inspect
from typing import Callable, Optional, Union

import torch

from sglang.kernels.ops.sampling import renorm as _platform
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

try:
    import flashinfer.sampling as _flashinfer_sampling
except ImportError:  # pragma: no cover - non-CUDA builds
    _flashinfer_sampling = None


def _flashinfer_has_deterministic(name: str) -> bool:
    # top-p has had is_deterministic since 0.6.7; top-k only since
    # flashinfer-ai/flashinfer#4831 (0.7.x). sglang pins 0.7.2, but a deployment
    # on an older flashinfer must not fail at the first sampled request.
    if _flashinfer_sampling is None:
        return False
    fn = getattr(_flashinfer_sampling, name, None)
    return fn is not None and "is_deterministic" in inspect.signature(fn).parameters


_FI_TOP_P_DETERMINISTIC = _flashinfer_has_deterministic("top_p_renorm_probs")
_FI_TOP_K_DETERMINISTIC = _flashinfer_has_deterministic("top_k_renorm_probs")


def renorm_deterministic() -> bool:
    if get_exec().deterministic.enable_deterministic_inference:
        return True
    parallel = get_parallel()
    # Attention DP with one attention TP rank and no context parallel: every DP
    # rank samples only its own requests, so no two ranks share a batch.
    if (
        parallel.attn_dp_enabled
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
    ):
        return False
    # tp_size, not attn_tp_size: context-parallel ranks sample the same batch
    # too, and attn_tp_size divides them out.
    return parallel.tp_size > 1


def request_top_p_renorm(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    sampling_info: object,
    renorm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    capture_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not isinstance(sampling_info, SamplingBatchInfo):
        return renorm(probs, top_ps)
    rows = sampling_info.request_filtered_rows
    if rows is None:
        return renorm(probs, top_ps)
    mask = torch.zeros_like(sampling_info.top_ps, dtype=torch.bool)
    mask.index_fill_(0, rows, True)
    if capture_indices is not None:
        mask = mask.index_select(0, capture_indices)
    elif probs.shape[0] != mask.shape[0]:
        mask = mask.repeat_interleave(probs.shape[0] // mask.shape[0])
    return torch.where(mask.view(-1, 1), probs, renorm(probs, top_ps))


def _top_p_renorm_prob(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    deterministic: Optional[bool] = None,
) -> torch.Tensor:
    if deterministic is None:
        deterministic = renorm_deterministic()
    if deterministic and _FI_TOP_P_DETERMINISTIC and probs.is_cuda:
        return _flashinfer_sampling.top_p_renorm_probs(
            probs, top_p, is_deterministic=True
        )
    if deterministic and probs.device.type == "mlu":
        return _platform.top_p_renorm_prob(probs, top_p, deterministic=True)
    # The platform's fast kernel: flashinfer's default on CUDA, Triton on HIP,
    # sgl_kernel's single-CTA kernel on MUSA / XPU (fixed-order block
    # reductions, deterministic already).
    return _platform.top_p_renorm_prob(probs, top_p)


def _top_k_renorm_prob(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    deterministic: Optional[bool] = None,
) -> torch.Tensor:
    if deterministic is None:
        deterministic = renorm_deterministic()
    if deterministic and _FI_TOP_K_DETERMINISTIC and probs.is_cuda:
        return _flashinfer_sampling.top_k_renorm_probs(
            probs, top_k, is_deterministic=True
        )
    if deterministic and probs.device.type == "mlu":
        return _platform.top_k_renorm_prob(probs, top_k, deterministic=True)
    return _platform.top_k_renorm_prob(probs, top_k)


def has_joint_top_k_top_p_renorm() -> bool:
    """Whether the active platform provides the fused top-k/top-p renorm kernel."""
    return _platform.top_k_top_p_renorm_prob is not None


def joint_top_k_top_p_renorm_prob(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    max_keep: Optional[int] = None,
) -> torch.Tensor:
    """Apply top-p to the original distribution, then top-k, in one pass.

    The fused kernel filters only the leading max_keep columns, which is exact
    when that bound covers every row's top-k. Without a bound, or on a platform
    without the kernel, the two single-filter kernels run in sequence.
    """
    if _platform.top_k_top_p_renorm_prob is not None and max_keep:
        return _platform.top_k_top_p_renorm_prob(probs, top_ks, top_ps, int(max_keep))
    return _top_k_renorm_prob(_top_p_renorm_prob(probs, top_ps), top_ks)


def min_p_renorm_prob(probs: torch.Tensor, min_ps: torch.Tensor) -> torch.Tensor:
    """Zero each row's probabilities below ``min_ps`` times its largest one and
    renormalize, in place: the sampler's min-p, applied after top-k and top-p."""
    probs.masked_fill_(probs < probs.amax(dim=-1, keepdim=True) * min_ps[:, None], 0.0)
    return probs.div_(probs.sum(dim=-1, keepdim=True))


top_p_renorm_prob = (
    _top_p_renorm_prob if _platform.top_p_renorm_prob is not None else None
)
top_k_renorm_prob = (
    _top_k_renorm_prob if _platform.top_k_renorm_prob is not None else None
)

__all__ = [
    "has_joint_top_k_top_p_renorm",
    "joint_top_k_top_p_renorm_prob",
    "min_p_renorm_prob",
    "renorm_deterministic",
    "request_top_p_renorm",
    "top_k_renorm_prob",
    "top_p_renorm_prob",
]
