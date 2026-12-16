# SPDX-License-Identifier: Apache-2.0
"""HIP Kimi-K3 fused Kimi Delta Attention decode for gfx950 (MI350X / MI355X).

The extension uses the SGLang JIT cache.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_decode_kernel = None


@cache_once
def load_ext():
    global _decode_kernel
    module = load_jit(
        "kda_decode_gfx950",
        cuda_files=["attention/kda_decode_gfx950.cu"],
        cuda_wrappers=[("kda_decode_gfx950", "kda_decode_gfx950")],
    )
    _decode_kernel = module.kda_decode_gfx950
    return module


def kda_decode_gfx950(
    f_a: torch.Tensor,
    f_b_weight: torch.Tensor,
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float,
    norm_eps: float,
) -> None:
    """Writes ``out``; conv_state and state at state_indices are updated in place."""
    kernel = _decode_kernel
    if kernel is None:
        load_ext()
        kernel = _decode_kernel
    kernel(
        f_a,
        f_b_weight,
        mixed_qkv,
        conv_weight,
        conv_state,
        raw_beta,
        A_log,
        dt_bias,
        state,
        state_indices,
        output_gate,
        norm_weight,
        out,
        lower_bound,
        norm_eps,
    )


__all__ = ["kda_decode_gfx950"]
