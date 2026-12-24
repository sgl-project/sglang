# SPDX-License-Identifier: Apache-2.0
"""Chunk boundaries and exact chunk-causal softmax attention."""

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def _sana_wm_chunk_index_from_chunk_size(
    T: int,
    chunk_size: int,
    strategy: str = "uniform",
) -> list[int]:
    """Return temporal chunk start indices."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    if T <= 0:
        raise ValueError(f"T must be > 0, got {T}.")

    strategy = "uniform" if strategy is None else str(strategy).lower()

    if strategy in ("uniform", "default"):
        indices = list(range(0, T, chunk_size))
        if len(indices) > 1 and (T - indices[-1]) < chunk_size:
            indices.pop()
        return indices

    if strategy in ("first_frame", "first_frame_alone", "first_frame_only"):
        if T <= 1:
            return [0]
        indices = [0] + list(range(1, T, chunk_size))
        if len(indices) > 2 and (T - indices[-1]) < chunk_size:
            indices.pop()
        return indices

    if strategy in ("first_plus_one", "first_chunk_plus_one"):
        if T <= chunk_size + 1:
            return [0]
        indices = [0] + list(range(chunk_size + 1, T, chunk_size))
        if len(indices) > 1 and (T - indices[-1]) < chunk_size:
            indices.pop()
        return indices

    raise ValueError(
        f"Unknown chunk_split_strategy '{strategy}'. Supported: "
        "uniform, first_frame, first_plus_one."
    )


def _sana_wm_normalize_chunk_index(
    chunk_index: Optional[List[int]],
    T: int,
    chunk_size: Optional[int] = None,
    chunk_split_strategy: str = "uniform",
) -> list[int]:
    if chunk_index is not None:
        normalized = [int(idx) for idx in chunk_index]
        if not normalized or normalized[0] != 0:
            normalized = [0] + [idx for idx in normalized if idx > 0]
        normalized = [idx for idx in normalized if idx < T]
        if not normalized:
            normalized = [0]
    else:
        if chunk_size is None:
            raise ValueError("Either chunk_index or chunk_size must be provided.")
        normalized = _sana_wm_chunk_index_from_chunk_size(
            T,
            int(chunk_size),
            strategy=chunk_split_strategy,
        )

    if normalized[-1] != T:
        normalized.append(T)
    if any(end <= start for start, end in zip(normalized[:-1], normalized[1:])):
        raise ValueError(f"chunk_index must be strictly increasing, got {normalized}.")
    return normalized


def _sana_wm_chunk_boundaries_for_attention(
    HW: Tuple[int, int, int],
    chunk_size: Optional[int],
    chunk_split_strategy: str,
    chunk_index: Optional[List[int]],
) -> Optional[list[int]]:
    T, _, _ = HW
    if chunk_index is None and (chunk_size is None or int(chunk_size) >= T):
        return None

    boundaries = _sana_wm_normalize_chunk_index(
        chunk_index,
        T,
        chunk_size=chunk_size,
        chunk_split_strategy=chunk_split_strategy,
    )
    if boundaries == [0, T]:
        return None
    return boundaries


def _sana_wm_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)

    dtype_orig = q_sdpa.dtype
    head_dim = q_sdpa.shape[-1]
    need_pad = head_dim not in (32, 64, 128, 256) and head_dim < 256
    if need_pad:
        pad_to = 128 if head_dim <= 128 else 256
        pad_size = pad_to - head_dim
        q_sdpa = F.pad(q_sdpa, (0, pad_size))
        k_sdpa = F.pad(k_sdpa, (0, pad_size))
        v_sdpa = F.pad(v_sdpa, (0, pad_size))

    # CUDA SDPA cannot use flash kernels for fp32; cast to bf16 on that path
    # and cast the output back to the caller dtype.
    if q_sdpa.device.type == "cuda" and q_sdpa.dtype == torch.float32:
        q_sdpa = q_sdpa.bfloat16()
        k_sdpa = k_sdpa.bfloat16()
        v_sdpa = v_sdpa.bfloat16()

    out = F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        dropout_p=0.0,
        is_causal=False,
        scale=softmax_scale,
    )
    if need_pad:
        out = out[..., :head_dim]
    return out.transpose(1, 2).to(dtype_orig)


def _sana_wm_padded_scale(head_dim: int) -> float:
    """Softmax scale for the head-padding SDPA path: pad the head dim to 128
    (or 256) and let SDPA use the *padded*-dim default scale. For SANA-WM's
    head_dim=112 this is 1/sqrt(128), NOT 1/sqrt(112)."""
    if head_dim in (32, 64, 128, 256) or head_dim >= 256:
        return head_dim**-0.5
    pad_to = 128 if head_dim <= 128 else 256
    return pad_to**-0.5


def _sana_wm_chunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    HW: Tuple[int, int, int],
    chunk_size: Optional[int],
    chunk_split_strategy: str,
    chunk_index: Optional[List[int]],
    softmax_scale: float,
) -> Optional[torch.Tensor]:
    """Exact chunk-causal softmax attention without materializing an NxN mask."""
    boundaries = _sana_wm_chunk_boundaries_for_attention(
        HW,
        chunk_size,
        chunk_split_strategy,
        chunk_index,
    )
    if boundaries is None:
        return None

    _, H_sp, W_sp = HW
    tokens_per_frame = H_sp * W_sp
    out_chunks = []
    for start_frame, end_frame in zip(boundaries[:-1], boundaries[1:]):
        query_start = start_frame * tokens_per_frame
        query_end = end_frame * tokens_per_frame
        kv_end = end_frame * tokens_per_frame
        out_chunks.append(
            _sana_wm_sdpa(
                q[:, query_start:query_end],
                k[:, :kv_end],
                v[:, :kv_end],
                softmax_scale=softmax_scale,
            )
        )
    return torch.cat(out_chunks, dim=1)
