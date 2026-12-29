from __future__ import annotations

from typing import Optional

import torch

_MAX_ROWS = 32
_KPAD_ALIGN = 128


def pad_lowrank(lowrank: int) -> int:
    return (lowrank + _KPAD_ALIGN - 1) // _KPAD_ALIGN * _KPAD_ALIGN


def permute_pad_up_weight(
    w_up: torch.Tensor,
    hc_count: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Interleave and zero-pad ``[HC * H, R]`` into ``[H * HC, pad_lowrank(R)]``.

    When ``out`` is provided with matching shape, dtype, device, and contiguous
    layout, refreshes it in place so its ``data_ptr()`` stays stable for
    captured CUDA graphs.
    """
    k, lowrank = w_up.shape
    hidden_size = k // hc_count
    kpad = pad_lowrank(lowrank)
    can_reuse_out = (
        out is not None
        and out.shape == (k, kpad)
        and out.dtype == w_up.dtype
        and out.device == w_up.device
        and out.is_contiguous()
        and (not out.is_inference() or torch.is_inference_mode_enabled())
    )
    dst = (
        out
        if can_reuse_out
        else torch.empty((k, kpad), dtype=w_up.dtype, device=w_up.device)
    )
    interleaved = (
        w_up.detach()
        .view(hc_count, hidden_size, lowrank)
        .transpose(0, 1)
        .reshape(k, lowrank)
    )
    dst[:, :lowrank].copy_(interleaved)
    if lowrank < kpad:
        dst[:, lowrank:].zero_()
    return dst


_scratch_cache = {}
_tactic_cache = {}


def _get_scratch(lowrank: int, dtype: torch.dtype, device: torch.device):
    key = (device, lowrank, dtype)
    buf = _scratch_cache.get(key)
    if buf is None:
        buf = torch.zeros((_MAX_ROWS, pad_lowrank(lowrank)), dtype=dtype, device=device)
        _scratch_cache[key] = buf
    return buf


def _get_tactic(m: int, n: int, k: int):
    key = (m, n, k)
    tactic = _tactic_cache.get(key)
    if tactic is None:
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
            SplitKTactic,
            default_tactic,
            validate_tactic,
        )

        if n <= 512 and k % (128 * 16) == 0:
            tactic = SplitKTactic(mma_m=64, mma_n=8, split_k=16, ab_stages=6)
            try:
                validate_tactic(tactic, m, n, k)
            except ValueError:
                tactic = default_tactic(m, n, k)
        else:
            tactic = default_tactic(m, n, k)
        _tactic_cache[key] = tactic
    return tactic


# Not fused_hc_mix: fixed split-K order vs its device-scope atomics, so the bits differ.
def hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up_permuted_padded: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense_gate,
        run_splitk_dense_silu,
    )

    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    kpad = w_up_permuted_padded.shape[1]
    out = torch.empty(
        (rows, hidden_size),
        dtype=hyper_input_normed.dtype,
        device=hyper_input_normed.device,
    )
    if rows == 0:
        return out
    inv_hc = 1.0 / hc_count
    t_pad = _get_scratch(lowrank, hyper_input_normed.dtype, hyper_input_normed.device)
    for row_start in range(0, rows, _MAX_ROWS):
        row_end = min(row_start + _MAX_ROWS, rows)
        m = row_end - row_start
        chunk = hyper_input_normed[row_start:row_end]
        run_splitk_dense_silu(
            chunk,
            w_down.T,
            t_pad[:m, :lowrank],
            True,
            _get_tactic(m, lowrank, k),
            inv_hc,
        )
        run_splitk_dense_gate(
            t_pad[:m],
            w_up_permuted_padded.T,
            chunk,
            out[row_start:row_end],
            True,
            _get_tactic(m, k, kpad),
            inv_hc,
            hc_count,
        )
    return out
