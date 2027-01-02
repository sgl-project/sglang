from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def can_apply_penalties(logits: torch.Tensor) -> bool:
    """Whether ``apply_penalties`` accepts ``logits`` directly."""
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.stride(-1) == 1
        and (logits.shape[0] <= 1 or logits.stride(0) >= logits.shape[1])
        and logits.dtype in _SUPPORTED_DTYPES
    )


@cache_once
def _jit_penalties_module(dtype: torch.dtype) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("sampling.apply_penalties requires SM80 (Ampere) or later")
    if dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: {_SUPPORTED_DTYPES}")
    args = make_cpp_args(dtype)
    return load_jit(
        "sampling_penalties",
        *args,
        cuda_files=["sampling/penalties.cuh"],
        cuda_wrappers=[("apply_penalties", f"apply_penalties<{args}>")],
    )


def apply_penalties(
    logits: torch.Tensor,
    batch_indices: torch.Tensor,
    penalty_indices: torch.Tensor,
    counts: torch.Tensor,
    lens: torch.Tensor,
    frequency: Optional[torch.Tensor],
    presence: Optional[torch.Tensor],
    repetition: Optional[torch.Tensor],
    min_new_tokens: Optional[torch.Tensor],
    stop_token_ids: Optional[torch.Tensor],
) -> None:
    """Apply sampling penalties to ``batch_indices`` rows of ``logits`` in place.

    Penalized rows (``batch_indices[i]`` using history row ``penalty_indices[i]``)
    match the torch penalty path bit for bit. Rows outside ``batch_indices``
    preserve their input bits untouched (unlike the torch path, which adds +0.0
    and can flip -0.0 or canonicalize NaN payloads). Penalty tables are None
    when no request of the step uses that penalty.
    """
    _jit_penalties_module(logits.dtype).apply_penalties(
        logits,
        batch_indices,
        penalty_indices,
        counts,
        lens,
        frequency,
        presence,
        repetition,
        min_new_tokens,
        stop_token_ids,
    )
