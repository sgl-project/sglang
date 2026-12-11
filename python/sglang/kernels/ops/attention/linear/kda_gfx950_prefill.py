# SPDX-License-Identifier: Apache-2.0
"""HIP Kimi Delta Attention chunked prefill for gfx950 (MI350X / MI355X).

``TritonKDAKernel.extend`` tries :func:`extend` first on ROCm. It returns None for
anything the kernel does not cover, and the caller keeps the Triton ``chunk_kda``
path. Used on gfx950 only.

The kernel is ``attention.kda_prefill_gfx950`` (``KernelBackend.KDA``), implemented
in ``sglang.kernels.kda_kernels.kda_prefill_gfx950``.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend

# Per-device caches avoiding redundant float32 param and int32 index casts across
# the 69 KDA layers of an eager prefill batch.
_PARAM_F32_CACHE: dict = {}
_IDX_I32_CACHE: dict = {}


@lru_cache(maxsize=1)
def available() -> bool:
    """gfx950 only: the kernel uses the 16x16x32 bf16 MFMA and up to 157 KiB of LDS."""
    if not torch.version.hip or not torch.cuda.is_available():
        return False
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def extend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    beta_is_raw: bool = False,
    return_intermediate_states: bool = False,
    **kwargs,
):
    """``TritonKDAKernel.extend`` on the HIP kernel, or None when it is not covered.

    The kernel applies the gate (A_log, dt_bias, lower bound -5), the beta sigmoid
    and the q / k L2 norms itself, reads and overwrites ``ssm_states`` at
    ``cache_indices`` in place, and writes the optional fp32 ``track_state``
    snapshot. It cannot return the per-chunk states ``h``.
    """
    track_state = kwargs.get("track_state")
    track_chunk_idx = kwargs.get("track_chunk_idx")
    track_ssm_h_src = kwargs.get("track_ssm_h_src")
    if not (
        available()
        # spec-decode extends stay on the reference path
        and not kwargs.get("is_spec_decode", False)
        and (track_state is None) == (track_chunk_idx is None)
        # aligned-only tracking reads the final state, so h is not needed
        and not (
            return_intermediate_states
            and track_state is None
            and (track_ssm_h_src is None or track_ssm_h_src.numel() > 0)
        )
        and lower_bound == -5.0
        and beta_is_raw
        and A_log is not None
        and dt_bias is not None
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, g, beta))
        and ssm_states.dtype in (torch.float32, torch.bfloat16)
        and ssm_states.is_contiguous()
        and q.shape == k.shape == v.shape == g.shape
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and ssm_states.shape[-2:] == (128, 128)
    ):
        return None
    # the launch layout depends on the longest sequence; T bounds it without a sync
    seq_lens = kwargs.get("extend_seq_lens_cpu")
    # A breakable prefill graph pads the batch to its bound with empty PAD_SLOT_ID
    # sequences (its chunk tables are not needed); pick the launch path for one.
    padded = kwargs.get("chunk_indices") is not None
    # Cache static float32 params (A_log, dt_bias) and per-batch int32 index
    # tensors across the 69 KDA layers to avoid 276 redundant cast/copy launches
    # per eager prefill batch.
    capturing = torch.cuda.is_current_stream_capturing()

    def _as_f32_1d(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.float32 and t.is_contiguous():
            return t.reshape(-1)
        if capturing:
            return t.reshape(-1).float().contiguous()
        key = (t.data_ptr(), t.numel(), t._version, t.device)
        cached = _PARAM_F32_CACHE.get(key)
        if cached is None:
            if len(_PARAM_F32_CACHE) > 512:
                _PARAM_F32_CACHE.clear()
            cached = t.reshape(-1).float().contiguous()
            _PARAM_F32_CACHE[key] = cached
        return cached

    def _as_i32_contig(slot: str, t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.int32 and t.is_contiguous():
            return t
        if capturing:
            return t.to(torch.int32).contiguous()
        key = (slot, t.device)
        sig = (t.data_ptr(), t.shape, t._version)
        prev = _IDX_I32_CACHE.get(key)
        if prev is not None and prev[0] == sig:
            return prev[1]
        out = t.to(torch.int32).contiguous()
        _IDX_I32_CACHE[key] = (sig, out)
        return out

    def _as_strided_4d(t: torch.Tensor) -> torch.Tensor:
        if (
            t.stride(3) == 1
            and (t.shape[2] == 1 or t.stride(2) == 128)
            and (t.shape[1] <= 1 or (t.stride(1) >= 0 and (t.stride(1) & 7) == 0))
            and (t.data_ptr() & 15) == 0
        ):
            return t
        return t.contiguous()

    def _as_strided_beta(t: torch.Tensor) -> torch.Tensor:
        if (t.shape[2] == 1 or t.stride(2) == 1) and (
            t.shape[1] <= 1 or t.stride(1) >= 0
        ):
            return t
        return t.contiguous()

    output = get_kernel("attention.kda_prefill_gfx950", KernelBackend.KDA)(
        _as_strided_4d(q),
        _as_strided_4d(k),
        _as_strided_4d(v),
        _as_strided_4d(g),
        _as_strided_beta(beta),
        _as_f32_1d(A_log),
        _as_f32_1d(dt_bias),
        ssm_states,
        _as_i32_contig("cache_indices", cache_indices),
        _as_i32_contig("query_start_loc", query_start_loc),
        max(seq_lens) if seq_lens else q.shape[1],
        q.shape[-1] ** -0.5,
        track_state=track_state,
        track_chunk_idx=(
            None
            if track_chunk_idx is None
            else track_chunk_idx.to(torch.int64).contiguous()
        ),
        path_seqs=1 if padded else 0,
    )
    return (output, None) if return_intermediate_states else output


def preload() -> None:
    """Load the kernel outside CUDA-graph capture; a no-op off gfx950."""
    if available():
        from sglang.kernels.kda_kernels.kda_prefill_gfx950 import ensure_loaded

        ensure_loaded()
