"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

from functools import cache

import torch
from packaging.version import InvalidVersion, Version

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None

_MIN_NPU_DEEP_SELECT_VERSION = Version("1.1.0")


def radix_topk(
    scores: torch.Tensor,
    k: int,
    sorted: bool = True,
    *,
    use_npu_deep_select: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending unless ``sorted`` is False.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Callers on NPU Arch35 can opt in to DeepSelect via
    ``use_npu_deep_select=True`` for compatible FP32 score matrices; like
    FlashInfer, DeepSelect's tie-breaking order may differ from ``torch.topk``
    while returning bit-exact values. Other inputs use ``torch.topk`` when no
    accelerated implementation applies.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=sorted, deterministic=True
        )
    if use_npu_deep_select and scores.device.type == "npu":
        return _npu_topk(scores, k, sorted=sorted)
    return torch.topk(scores, k, dim=-1, sorted=sorted)


@cache
def _get_npu_deep_select():
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return None
    try:
        import deep_select
    except (ImportError, OSError, RuntimeError):
        return None
    # NPU FP32 + sorted + int64 indices support was added in DeepSelect 1.1.0;
    # older 1.0.0 builds expose topk/get_stride_requirement but reject FP32 in C++.
    version = getattr(deep_select, "__version__", None)
    if not isinstance(version, str):
        return None
    try:
        parsed = Version(version)
    except InvalidVersion:
        return None
    if (
        parsed < _MIN_NPU_DEEP_SELECT_VERSION
        or parsed.is_prerelease
        or parsed.is_devrelease
    ):
        return None
    return deep_select


def _npu_topk(
    scores: torch.Tensor, k: int, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    # NPU DeepSelect supports int64 output (sorted or unsorted) for FP32 score matrices.
    if scores.dtype != torch.float32 or scores.ndim != 2 or scores.numel() == 0:
        return torch.topk(scores, k, dim=-1, sorted=sorted)
    vocab_size = scores.shape[-1]
    if not (0 < k <= min(4096, vocab_size) and vocab_size < 2**21):
        return torch.topk(scores, k, dim=-1, sorted=sorted)
    deep_select = _get_npu_deep_select()
    if deep_select is None:
        return torch.topk(scores, k, dim=-1, sorted=sorted)
    input_alignment, _ = deep_select.get_stride_requirement()
    elem_size = scores.element_size()
    if vocab_size * elem_size % input_alignment:
        return torch.topk(scores, k, dim=-1, sorted=sorted)
    if (
        scores.stride(1) != 1
        or scores.stride(0) * elem_size % input_alignment
        or scores.data_ptr() % input_alignment
    ):
        scores = scores.contiguous()
    values, indices = deep_select.topk(
        scores,
        k,
        sorted=sorted,
        indices_type=torch.int64,
        abort_when_nan_found=False,
    )
    # On rows containing NaN (e.g. a +inf or all -inf logit row after log_softmax,
    # where every element in the row becomes NaN), DeepSelect writes 0x3F3F3F3F
    # into output_idx instead of trapping. A single in-place clamp keeps every
    # index within [0, vocab_size - 1] with zero host sync and leaves valid rows
    # untouched.
    indices.clamp_(max=vocab_size - 1)
    return values, indices


__all__ = ["radix_topk"]
