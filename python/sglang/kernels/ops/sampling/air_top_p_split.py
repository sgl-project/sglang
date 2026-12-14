# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_OPT_AIR_TOP_P_SPLIT_APPLY: the deterministic AIR top-p renorm of FlashInfer
(``top_p_renorm_probs(..., is_deterministic=True)``) with its single-CTA-per-row apply
kernel split over many CTAs; bit-identical output (see csrc/air_top_p_split_apply.cu).

Built with FlashInfer's JIT (its flags, its headers, the running GPU's arch), like the
FlashInfer sampling module it reproduces. ``top_p_renorm_probs_split_apply`` returns None
where it does not serve the call; the caller then takes the library kernel.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)

_APPLY_THREADS = 1024
_NUM_BUCKETS = 2048


@functools.lru_cache(maxsize=1)
def _module():
    try:
        from flashinfer.jit import env as jit_env
        from flashinfer.jit.core import gen_jit_spec

        spec = gen_jit_spec(
            "sgl_air_top_p_split_apply",
            [Path(__file__).resolve().parent / "csrc" / "air_top_p_split_apply.cu"],
            extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
        )
        module = spec.build_and_load()
        logger.info("AIR top-p renorm: split apply kernel loaded.")
        return module
    except Exception:  # noqa: BLE001
        logger.warning(
            "AIR top-p split apply unavailable; the library kernel serves top-p.",
            exc_info=True,
        )
        return None


def _workspace_bytes(batch_size: int, vocab_size: int) -> int:
    # flashinfer.sampling.top_p_renorm_probs's sizing, deterministic histograms.
    def align256(x: int) -> int:
        return ((x + 255) // 256) * 256

    buf_len = max(align256(vocab_size // 32), 256)
    return (
        align256(384 * batch_size)
        + align256(8 * _NUM_BUCKETS * batch_size)
        + align256(4 * _NUM_BUCKETS * batch_size)
        + align256(4 * buf_len * batch_size)
        + align256(4 * buf_len * batch_size)
    )


def _write_splits(batch_size: int) -> int:
    return 64 if batch_size <= 4 else 32


def top_p_renorm_probs_split_apply(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    write_splits: Optional[int] = None,
) -> Optional[torch.Tensor]:
    if (
        not probs.is_cuda
        or probs.dtype != torch.float32
        or probs.dim() != 2
        or not probs.is_contiguous()
        or probs.shape[1] < _NUM_BUCKETS
        or probs.shape[0] == 0
    ):
        return None
    if isinstance(top_p, torch.Tensor):
        if top_p.dtype != torch.float32 or top_p.device != probs.device:
            return None
        top_p_arr, top_p_val = top_p.reshape(-1).contiguous(), 0.0
        if top_p_arr.shape[0] != probs.shape[0]:
            return None
    else:
        top_p_arr, top_p_val = None, float(top_p)
    module = _module()
    if module is None:
        return None
    batch_size, vocab_size = probs.shape
    out = torch.empty_like(probs)
    workspace = torch.empty(
        _workspace_bytes(batch_size, vocab_size), dtype=torch.uint8, device=probs.device
    )
    partials = torch.empty(
        (batch_size * _APPLY_THREADS,), dtype=torch.float32, device=probs.device
    )
    module.air_top_p_renorm_split_apply(
        probs,
        out,
        top_p_arr,
        top_p_val,
        workspace,
        partials,
        int(write_splits or _write_splits(batch_size)),
    )
    return out


__all__ = ["top_p_renorm_probs_split_apply"]
