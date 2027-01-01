# SPDX-License-Identifier: Apache-2.0
"""Workspace sizing and buffer reuse shared by MAGI-2 HIP and Triton MoE kernels."""

import torch

_MAGI2_HEAD_DIM = 512
_MAGI2_INTER_SIZE = 2048
# Keep headroom so ceiling division (cnt + BM - 1) // BM with BM=128 never
# overflows signed int32 even if every slot routes to one expert.
_MAX_M_SLOTS = (1 << 31) - 129
_HIP_GFX950_WORKSPACE_MAX_BYTES = 16 << 30
_HIP_GFX950_MXFP4_WORKSPACE_MAX_BYTES = 8 << 30
_FP8_BYTES_PER_SLOT = _MAGI2_INTER_SIZE + (_MAGI2_HEAD_DIM * 2)


def _hip_gfx950_chunk_tokens(
    n: int,
    top_k: int,
    bytes_per_slot: int,
    max_bytes: int | None = None,
) -> int:
    """Return balanced per-chunk token count within ``max_bytes`` workspace budget."""
    if n <= 0 or top_k <= 0 or bytes_per_slot <= 0:
        return max(n, 0)
    budget = _HIP_GFX950_WORKSPACE_MAX_BYTES if max_bytes is None else max_bytes
    bytes_per_tok = top_k * bytes_per_slot
    max_tokens = min(budget // bytes_per_tok, _MAX_M_SLOTS // top_k)
    if max_tokens <= 0:
        raise ValueError(
            f"Single token gfx950 MoE workspace ({bytes_per_tok} B) exceeds "
            f"chunk budget ({budget} B)"
        )
    if n <= max_tokens:
        return n
    n_chunks = (n + max_tokens - 1) // max_tokens
    return (n + n_chunks - 1) // n_chunks


def _chunk_size(mode, n, top_k):
    if mode == "fp8":
        return _hip_gfx950_chunk_tokens(n, top_k, _FP8_BYTES_PER_SLOT)
    d, inter = _MAGI2_HEAD_DIM, _MAGI2_INTER_SIZE
    # Cap per-chunk core MXFP4 scratch (y, hq, hs, order, xq/xs) to <= 8 GiB so
    # 30s 720p flat/SDMA calls never OOM on the main quantized buffers.
    xq_bytes_per_tok = d + d // 32
    bytes_per_slot = (
        d * 2 + inter + inter // 32 + 4 + (xq_bytes_per_tok + top_k - 1) // top_k
    )
    return _hip_gfx950_chunk_tokens(
        n, top_k, bytes_per_slot, max_bytes=_HIP_GFX950_MXFP4_WORKSPACE_MAX_BYTES
    )


def _hip_scratch(
    workspace: dict | None,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    max_storage_bytes: int | None = None,
) -> torch.Tensor:
    """Return a scratch tensor, reusing a caller-owned workspace dict when given.

    When ``max_storage_bytes`` is set (e.g. ``1 << 31`` to preserve ROCm Triton
    ``tt.pointer_range=32`` buffer addressing on chunked calls), an oversized
    cached backing storage is replaced rather than sliced.
    """
    if workspace is None:
        return torch.empty(shape, dtype=dtype, device=device)
    numel = 1
    for dim in shape:
        numel *= dim
    buf = workspace.get(name)
    oversized = (
        max_storage_bytes is not None
        and buf is not None
        and numel * dtype.itemsize < max_storage_bytes
        and buf.untyped_storage().nbytes() >= max_storage_bytes
    )
    if (
        buf is None
        or buf.dtype != dtype
        or buf.device != device
        or buf.numel() < numel
        or oversized
    ):
        buf = torch.empty((numel,), dtype=dtype, device=device)
        workspace[name] = buf
    return buf[:numel].view(shape)
