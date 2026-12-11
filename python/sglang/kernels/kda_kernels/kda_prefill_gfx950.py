# SPDX-License-Identifier: Apache-2.0
"""HIP Kimi Delta Attention chunked prefill for gfx950 (MI350X / MI355X).

The extension uses the SGLang JIT cache.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit

_prefill_kernel = None
_conv1d_prefill_kernel = None


@cache_once
def _load():
    global _prefill_kernel, _conv1d_prefill_kernel
    module = load_jit(
        "kda_prefill_gfx950",
        cuda_files=["attention/kda_prefill_gfx950.cu"],
        cuda_wrappers=[
            ("kda_prefill_gfx950", "kda_prefill_gfx950"),
            ("kda_causal_conv1d_prefill_gfx950", "kda_causal_conv1d_prefill_gfx950"),
        ],
        extra_cuda_cflags=["-mllvm", "-amdgpu-mfma-vgpr-form"],
    )
    _prefill_kernel = module.kda_prefill_gfx950
    _conv1d_prefill_kernel = module.kda_causal_conv1d_prefill_gfx950
    return module


def kda_prefill_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
    track_state: torch.Tensor | None = None,
    track_chunk_idx: torch.Tensor | None = None,
    path_seqs: int = 0,
    onorm_gate: torch.Tensor | None = None,
    onorm_weight: torch.Tensor | None = None,
    onorm_eps: float = 1e-5,
) -> torch.Tensor:
    """Returns the output; ssm_states[cache_indices] is updated in place."""
    device = q.device
    output = torch.empty(q.shape, dtype=q.dtype, device=device)
    kernel = _prefill_kernel
    if kernel is None:
        _load()
        kernel = _prefill_kernel
    kernel(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        max_seqlen,
        empty_sentinel(device, torch.float32) if track_state is None else track_state,
        empty_sentinel(device, torch.int64)
        if track_chunk_idx is None
        else track_chunk_idx,
        scale,
        path_seqs,
        empty_sentinel(device, torch.bfloat16) if onorm_gate is None else onorm_gate,
        empty_sentinel(device, torch.float32) if onorm_weight is None else onorm_weight,
        float(onorm_eps),
        output,
    )
    return output


def kda_causal_conv1d_prefill_gfx950(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Fast gfx950 depthwise causal conv1d prefill (width=4, bf16 x/out/states, fp32 w/b, SiLU)."""
    device = x.device
    output = torch.empty(x.shape, dtype=x.dtype, device=device)
    kernel = _conv1d_prefill_kernel
    if kernel is None:
        _load()
        kernel = _conv1d_prefill_kernel
    kernel(
        x,
        weight,
        empty_sentinel(device, torch.float32) if bias is None else bias,
        conv_states,
        cache_indices,
        empty_sentinel(device, torch.uint8)
        if has_initial_state is None
        else has_initial_state.view(torch.uint8),
        cu_seqlens,
        output,
    )
    return output


def ensure_loaded() -> None:
    """Build or load the extension now, so the first call is not inside graph capture."""
    _load()


__all__ = [
    "ensure_loaded",
    "kda_causal_conv1d_prefill_gfx950",
    "kda_prefill_gfx950",
]
