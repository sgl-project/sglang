# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_OPT_SPEC_VERIFY_FAST_PROBS: FlashInfer's one-launch cluster top-p renorm of fp32
[rows, vocab] probs, launched from SGLang (csrc/top_p_renorm_cluster.cu) on compute
capability 10.3 and 10.7 with the VR launch plan.

Stock FlashInfer (0.7.6+) ships the kernel header but builds and dispatches it only on 10.3
and only for ``is_deterministic=False``; the Ergo images used to patch FlashInfer (patch 0003)
to serve 10.7 and deterministic callers. This module serves the same calls without the patch:
it is built by FlashInfer's JIT from the header FlashInfer ships (its include and csrc dirs,
the running GPU's arch, no ``-use_fast_math``), one module per compute capability.

Served: float32 probs [B, V] with B in 1..320 and V = 262144 (Ergo's verify rows; the patch's
allowlist), a float32 per-row ``top_p`` tensor, 16-byte aligned contiguous rows, on a CUDA
device of compute capability 10.3 or 10.7. Everything else returns None, and so does a call
whose module is not built yet inside a CUDA-graph capture, a failed build (e.g. a FlashInfer
without the header) or a rejected launch (which also disables the kernel on that device).
The caller then takes ``top_p_renorm_prob``.

Kept set and values: the nucleus is the shortest descending prefix whose 64-bit fixed-point
mass reaches top_p times the row mass, ties kept, renormalised with an IEEE division. AIR keeps
the same set except where a prefix mass lies within float32 rounding of the target; values are
within ~4e-8. Order-independent sums: bitwise reproducible across launches and ranks.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import torch

logger = logging.getLogger(__name__)

_ARCHES = {(10, 3): "sm103", (10, 7): "sm107"}
_SERVED_VOCAB = 262144
_SERVED_MAX_ROWS = 320

_device_capability: Dict[int, Tuple[int, int]] = {}
_launch_failed_devices: Set[int] = set()
_built: Set[Tuple[int, int]] = set()


@functools.lru_cache(maxsize=None)
def _module(capability: Tuple[int, int]):
    arch = _ARCHES[capability]
    try:
        from flashinfer.jit import core as jit_core
        from flashinfer.jit import env as jit_env

        spec = jit_core.gen_jit_spec(
            f"sgl_top_p_renorm_cluster_{arch}",
            [Path(__file__).resolve().parent / "csrc" / "top_p_renorm_cluster.cu"],
            extra_cuda_cflags=getattr(jit_core, f"{arch}a_nvcc_flags"),
            extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
            use_fast_math=False,
        )
        module = spec.build_and_load()
        logger.info("Cluster top-p renorm: %s module loaded.", arch)
        return module
    except Exception:  # noqa: BLE001
        logger.warning(
            "Cluster top-p renorm unavailable on %s; AIR top-p serves the call.",
            arch,
            exc_info=True,
        )
        return None


def _capability(device: torch.device) -> Tuple[int, int]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _device_capability.get(index)
    if capability is None:
        capability = tuple(torch.cuda.get_device_capability(index))
        _device_capability[index] = capability
    return capability


def top_p_renorm_probs_cluster(
    probs: torch.Tensor, top_p: torch.Tensor
) -> Optional[torch.Tensor]:
    """Renormalised probs from the cluster kernel, or None where it does not serve the
    call (see the module docstring). Never raises for an ineligible call."""
    if (
        not probs.is_cuda
        or probs.dtype != torch.float32
        or probs.dim() != 2
        or not probs.is_contiguous()
        or int(probs.shape[1]) != _SERVED_VOCAB
        or not 1 <= int(probs.shape[0]) <= _SERVED_MAX_ROWS
        or probs.data_ptr() % 16
        or not isinstance(top_p, torch.Tensor)
        or top_p.dtype != torch.float32
        or top_p.dim() != 1
        or top_p.shape[0] != probs.shape[0]
        or not top_p.is_contiguous()
        or top_p.device != probs.device
    ):
        return None
    capability = _capability(probs.device)
    if capability not in _ARCHES or probs.device.index in _launch_failed_devices:
        return None
    if capability not in _built and torch.cuda.is_current_stream_capturing():
        # Never build or load inside a capture; the AIR path is capture-safe.
        return None
    module = _module(capability)
    _built.add(capability)
    if module is None:
        return None
    out = torch.empty_like(probs)
    try:
        module.top_p_renorm_cluster(probs, top_p, out)
    except Exception as exc:  # noqa: BLE001 - a rejected launch takes the AIR path
        _launch_failed_devices.add(probs.device.index)
        logger.warning(
            "Cluster top-p renorm launch failed on %s, AIR top-p serves this device: %s",
            probs.device,
            exc,
        )
        return None
    return out


__all__ = ["top_p_renorm_probs_cluster"]
