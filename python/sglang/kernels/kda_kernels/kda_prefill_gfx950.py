# SPDX-License-Identifier: Apache-2.0
"""HIP Kimi Delta Attention chunked prefill for gfx950 (MI350X / MI355X).

The extension uses the SGLang JIT cache.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit

_prefill_kernel = None


@cache_once
def _load():
    global _prefill_kernel
    module = load_jit(
        "kda_prefill_gfx950",
        cuda_files=["attention/kda_prefill_gfx950.cu"],
        cuda_wrappers=[("kda_prefill_gfx950", "kda_prefill_gfx950")],
        extra_cuda_cflags=["-mllvm", "-amdgpu-mfma-vgpr-form"],
    )
    _prefill_kernel = module.kda_prefill_gfx950
    return module


@cache_once
def _num_cus(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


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
) -> torch.Tensor:
    """Returns the output; ssm_states[cache_indices] is updated in place."""
    device = q.device
    output = torch.empty_like(q)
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
        _num_cus(device),
        output,
    )
    return output


def ensure_loaded() -> None:
    """Build or load the extension now, so the first call is not inside graph capture."""
    _load()


__all__ = ["ensure_loaded", "kda_prefill_gfx950"]
