from __future__ import annotations

import torch

_MAX_ROWS = 32
_KPAD_ALIGN = 128


def pad_lowrank(lowrank: int) -> int:
    return (lowrank + _KPAD_ALIGN - 1) // _KPAD_ALIGN * _KPAD_ALIGN


def permute_pad_up_weight(w_up: torch.Tensor, hc_count: int) -> torch.Tensor:
    k, lowrank = w_up.shape
    hidden_size = k // hc_count
    padded = torch.zeros(
        (k, pad_lowrank(lowrank)), dtype=w_up.dtype, device=w_up.device
    )
    padded[:, :lowrank] = w_up.detach()
    src = torch.arange(k, device=w_up.device)
    perm = torch.empty(k, dtype=torch.long, device=w_up.device)
    perm[(src % hidden_size) * hc_count + (src // hidden_size)] = src
    return padded[perm].contiguous()


_scratch_cache = {}
_tactic_cache = {}


def _get_scratch(rows: int, lowrank: int, dtype: torch.dtype, device: torch.device):
    key = (device, lowrank, dtype)
    buf = _scratch_cache.get(key)
    if buf is None or buf.shape[0] < rows:
        buf = torch.zeros(
            (max(rows, _MAX_ROWS), pad_lowrank(lowrank)), dtype=dtype, device=device
        )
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

        max_m = max(m, _MAX_ROWS)
        if n <= 512:
            if m <= 64 and k % (128 * 4) == 0:
                tactic = SplitKTactic(mma_m=64, mma_n=8, split_k=4, ab_stages=6)
            elif m <= 128 and k % (128 * 4) == 0:
                tactic = SplitKTactic(mma_m=64, mma_n=16, split_k=4, ab_stages=4)
            elif m <= 256 and k % (128 * 4) == 0:
                tactic = SplitKTactic(mma_m=64, mma_n=32, split_k=4, ab_stages=6)
            elif k % (128 * 2) == 0:
                tactic = SplitKTactic(mma_m=64, mma_n=32, split_k=2, ab_stages=6)
            else:
                tactic = default_tactic(min(m, _MAX_ROWS), n, k)
        elif k <= 4 * 128:
            if m <= 8:
                tactic = SplitKTactic(mma_m=64, mma_n=8, split_k=1, ab_stages=2)
            elif m <= 16:
                tactic = SplitKTactic(mma_m=64, mma_n=16, split_k=1, ab_stages=2)
            elif m <= 32:
                tactic = SplitKTactic(mma_m=64, mma_n=32, split_k=1, ab_stages=2)
            else:
                tactic = SplitKTactic(mma_m=128, mma_n=32, split_k=1, ab_stages=2)
        else:
            tactic = default_tactic(min(m, _MAX_ROWS), n, k)
        try:
            validate_tactic(tactic, m, n, k, max_m=max_m)
        except ValueError:
            tactic = default_tactic(min(m, _MAX_ROWS), n, k)
        _tactic_cache[key] = tactic
    return tactic


def hc_mix_down_silu(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense_silu,
    )

    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    out = torch.empty(
        (rows, lowrank),
        dtype=hyper_input_normed.dtype,
        device=hyper_input_normed.device,
    )
    if rows == 0:
        return out
    run_splitk_dense_silu(
        hyper_input_normed,
        w_down.T,
        out,
        True,
        _get_tactic(rows, lowrank, k),
        1.0 / hc_count,
        max_m=max(rows, _MAX_ROWS),
    )
    return out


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
    t_pad = _get_scratch(
        rows, lowrank, hyper_input_normed.dtype, hyper_input_normed.device
    )
    max_m = max(rows, _MAX_ROWS)
    run_splitk_dense_silu(
        hyper_input_normed,
        w_down.T,
        t_pad[:rows, :lowrank],
        True,
        _get_tactic(rows, lowrank, k),
        inv_hc,
        max_m=max_m,
    )
    run_splitk_dense_gate(
        t_pad[:rows],
        w_up_permuted_padded.T,
        hyper_input_normed,
        out,
        True,
        _get_tactic(rows, k, kpad),
        inv_hc,
        hc_count,
        max_m=max_m,
    )
    return out
