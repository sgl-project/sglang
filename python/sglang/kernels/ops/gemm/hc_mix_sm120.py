# SPDX-License-Identifier: Apache-2.0
"""Deterministic SM120 gated hyper-connection mix (M = 1..16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HIDDEN = 2048
_RANK = 256


@cache_once
def _jit_hc_mix_sm120_module() -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("hc_mix_sm120 requires CUDA SM120")
    return load_jit(
        "hc_mix_sm120",
        cuda_files=["gemm/hc_mix_sm120.cuh"],
        cuda_wrappers=[
            ("hc_norm_mix", "sglang::hc_mix_sm120::hc_norm_mix<>"),
            ("hc_mix", "sglang::hc_mix_sm120::hc_mix<>"),
        ],
    )


def hc_norm_mix_sm120(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
    *,
    pdl: bool = True,
    prefetch: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mixed [rows, 2048], normed [rows, 8192]) as BF16 tensors."""
    module = _jit_hc_mix_sm120_module()
    rows = hyper_input.shape[0]
    normed = torch.empty_like(hyper_input)
    mixed = hyper_input.new_empty((rows, _HIDDEN))
    hidden = hyper_input.new_empty((rows, _RANK))
    module.hc_norm_mix(
        hyper_input,
        norm_weight,
        down,
        up,
        normed,
        hidden,
        mixed,
        eps,
        pdl,
        prefetch,
    )
    return mixed, normed


def hc_mix_sm120(
    hyper_input_normed: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    *,
    pdl: bool = True,
) -> torch.Tensor:
    """Mix an already normalized [rows, 8192] BF16 HC stream into [rows, 2048]."""
    module = _jit_hc_mix_sm120_module()
    rows = hyper_input_normed.shape[0]
    mixed = hyper_input_normed.new_empty((rows, _HIDDEN))
    hidden = hyper_input_normed.new_empty((rows, _RANK))
    module.hc_mix(hyper_input_normed, down, up, hidden, mixed, pdl)
    return mixed
