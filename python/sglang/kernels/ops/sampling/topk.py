"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

from functools import cache

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None


def radix_topk(
    scores: torch.Tensor,
    k: int,
    sorted: bool = True,
    *,
    use_npu_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending unless ``sorted`` is False.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Callers on NPU arch35 can opt in to ``sgl_kernel_npu.operators.sample.radix_topk``
    via ``use_npu_kernel=True``; like FlashInfer, its tie-breaking order may
    differ from ``torch.topk`` while returning bit-exact values. Other inputs
    use ``torch.topk`` when no accelerated implementation applies.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=sorted, deterministic=True
        )
    if use_npu_kernel and scores.device.type == "npu":
        npu_radix_topk = _get_npu_radix_topk()
        if npu_radix_topk is not None:
            return npu_radix_topk(scores, k, sorted=sorted)
    return torch.topk(scores, k, dim=-1, sorted=sorted)


@cache
def _get_npu_radix_topk():
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return None
    try:
        from sgl_kernel_npu.operators.sample import radix_topk as npu_radix_topk
    except ImportError:
        return None
    return npu_radix_topk


__all__ = ["radix_topk"]
