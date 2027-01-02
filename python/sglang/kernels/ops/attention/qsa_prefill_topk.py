"""QSA (Qwen4-Exp) prefill block selection over packed FP8 E4M3 compressed keys: sampled
threshold, fused score + collect, exact pick."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The first four match kTopK, kCapacity, kWorkStride and kRows in qsa_prefill_topk.cuh.
_TOPK = 512
_CAPACITY = 1664
_WORK_STRIDE = 322
_ROWS_PER_CTA = 64
_CTAS_PER_SM = 2
_MIN_SPLIT_KEYS = 256
# Scratch (candidates + work) per launch; more rows run as several launches.
_SCRATCH_BYTES = 256 << 20


@cache_once
def _jit_qsa_prefill_topk_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "qsa_prefill_topk",
        *args,
        cuda_files=["attention/qsa_prefill_topk.cuh"],
        cuda_wrappers=[("select", f"QsaPrefillTopk<{args}>::run")],
    )


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _split_cap(splits: int) -> int:
    return max(128, -(-2048 // splits) + 31) // 32 * 32


def _wide_split_cap(rows: int, splits: int) -> int:
    free = max(0, _SCRATCH_BYTES - 4 * _WORK_STRIDE * rows)
    fit = min(_CAPACITY, free // (8 * rows * splits)) // 32 * 32
    return max(_split_cap(splits), fit)


def qsa_prefill_topk_splits(rows: int, keys: int, device: torch.device) -> int:
    tiles = (rows + _ROWS_PER_CTA - 1) // _ROWS_PER_CTA
    want = (_CTAS_PER_SM * _sm_count(device.index or 0) + tiles - 1) // max(tiles, 1)
    return max(1, min(want, (keys + _MIN_SPLIT_KEYS - 1) // _MIN_SPLIT_KEYS, 64))


def qsa_prefill_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    splits: int = 0,
    scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each row's 512 best keys as int32 [rows, 512] indices relative to ``row_starts``,
    unordered, ties to the lower index; rows of at most 512 keys get 0..len-1, then -1.
    SM100/SM103 only.

    ``q``: fp8 e4m3 [rows, >= 4 heads, 128], 16-byte-aligned rows; heads 0-3 are scored.
    ``k``: contiguous, 16-byte-aligned fp8 e4m3, 128 values per key.
    ``scores``: optional fp32 [rows, width]; for rows over 512 keys, column j < width
    receives the sum over heads 0-3 of relu(q . k) for key ``row_starts + j``.
    """
    out = torch.empty((q.shape[0], _TOPK), dtype=torch.int32, device=q.device)
    _select(
        q,
        k.view(torch.uint8).view(k.shape[0], -1),
        row_starts.to(device=q.device, dtype=torch.int32),
        row_ends.to(device=q.device, dtype=torch.int32),
        out,
        splits,
        scores,
    )
    return out


def _select(
    q: torch.Tensor,
    k2: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    splits: int,
    scores: torch.Tensor | None,
) -> None:
    rows = q.shape[0]
    row_splits = splits or qsa_prefill_topk_splits(rows, k2.shape[0], q.device)
    cap = _wide_split_cap(rows, row_splits)
    stride = _CAPACITY if row_splits == 1 else max(_CAPACITY, row_splits * cap)
    if rows > _ROWS_PER_CTA and rows * (8 * stride + 4 * _WORK_STRIDE) > _SCRATCH_BYTES:
        half = (rows + 2 * _ROWS_PER_CTA - 1) // (2 * _ROWS_PER_CTA) * _ROWS_PER_CTA
        for part in (slice(0, half), slice(half, rows)):
            _select(
                q[part],
                k2,
                row_starts[part],
                row_ends[part],
                out[part],
                splits,
                None if scores is None else scores[part],
            )
        return
    candidates = torch.empty((rows, stride), dtype=torch.int64, device=q.device)
    work = torch.zeros((rows, _WORK_STRIDE), dtype=torch.int32, device=q.device)
    _jit_qsa_prefill_topk_module().select(
        q.view(torch.uint8),
        k2,
        row_starts,
        row_ends,
        out,
        candidates,
        work,
        scores
        if scores is not None
        else torch.empty((rows, 0), dtype=torch.float32, device=q.device),
        row_splits,
    )
