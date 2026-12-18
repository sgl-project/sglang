from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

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


def _get_scratch(lowrank: int, dtype: torch.dtype, device: torch.device):
    key = (device, lowrank, dtype)
    buf = _scratch_cache.get(key)
    if buf is None:
        buf = torch.zeros((_MAX_ROWS, pad_lowrank(lowrank)), dtype=dtype, device=device)
        _scratch_cache[key] = buf
    return buf


# Row-aware tactics for the HC mix pair (on with the HC macro-fusion, read
# once): from 10 rows the down GEMV halves split-K (s16 -> s8, 8 stages), and
# the gated up GEMV uses 64-wide MMA tiles with 4 stages at every row count.
# Measured behind the fused HC boundary kernel, these tactics are faster at 16
# and 32 rows; rel-L2 <= 8e-5 vs before.
_TUNED_TACTICS = os.environ.get("SGLANG_HC_MACRO", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

# SGLANG_Q38_HC_DOWN_N16_MIN_ROWS: from this row count the tuned down tactic uses 16-row token tiles (0 = off).
_DOWN_N16_MIN_ROWS = int(os.environ.get("SGLANG_Q38_HC_DOWN_N16_MIN_ROWS", "0"))


def _tuned_tactic(m: int, n: int, k: int, SplitKTactic, validate_tactic):
    if n <= 512 and k % (128 * 16) == 0:
        tactic = (
            SplitKTactic(mma_m=64, mma_n=8, split_k=16, ab_stages=6)
            if m <= 8
            else SplitKTactic(mma_m=64, mma_n=8, split_k=8, ab_stages=8)
        )
        if 0 < _DOWN_N16_MIN_ROWS <= m:
            # Same split_k 8 (same K slices and order); 16-row token tiles halve the tile count above 24 rows.
            wide = SplitKTactic(mma_m=64, mma_n=16, split_k=8, ab_stages=8)
            try:
                validate_tactic(wide, m, n, k)
                logger.info("HC down split-K: 16-row token tiles, rows=%d n=%d k=%d", m, n, k)
                return wide
            except ValueError as err:
                logger.info("Q38_TEP_WIDE_REJECTED site=hc_down_n16 rows=%d n=%d k=%d: %s", m, n, k, err)
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32
        tactic = SplitKTactic(mma_m=64, mma_n=mma_n, split_k=1, ab_stages=4)
    try:
        validate_tactic(tactic, m, n, k)
    except ValueError:
        return None
    return tactic


def _get_tactic(m: int, n: int, k: int):
    key = (m, n, k)
    tactic = _tactic_cache.get(key)
    if tactic is None:
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
            SplitKTactic,
            default_tactic,
            validate_tactic,
        )
        from sglang.srt.layers.dp_attention import is_sm103_tep

        # GB300 TEP takes the row-tuned down tactic only: there the tuned 64-wide up tactic is
        # slower than the default 128-wide one at 16-32 rows.
        if _TUNED_TACTICS and (get_parallel().tp_size == 1 or (n <= 512 and is_sm103_tep())):
            tactic = _tuned_tactic(m, n, k, SplitKTactic, validate_tactic)
            if tactic is not None:
                _tactic_cache[key] = tactic
                return tactic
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


# Above 32 rows (TP1, hc 4): the CuTe split-K silu down over all rows, then a Triton up GEMM with the
# gated mean fused (hc_mix_up_gate, PDL). Best per row range on VR200 (mb-h446-sweep5-1); in isolation
# the gain fades above 320 rows, so SGLANG_HC_MIX_SPLITK_MAX_ROWS picks the cap.
# (rows up to, down (mma_m, mma_n, split_k, ab_stages), up+gate (BLOCK_M, BLOCK_J, BLOCK_K, warps, stages))
_WIDE_TACTICS = (
    (64, (64, 16, 8, 8), (64, 32, 64, 8, 3)),
    (144, (64, 16, 4, 8), (64, 32, 64, 8, 3)),
    (288, (64, 32, 4, 8), (64, 32, 64, 8, 3)),
    (320, (64, 16, 2, 8), (64, 32, 64, 8, 3)),
    (448, (64, 32, 2, 8), (64, 32, 64, 8, 3)),
    (512, (64, 32, 2, 8), (128, 32, 64, 8, 3)),
)
# GB300 (SM103): the same split_k per row as above, so the same K slices, rank order and bits; token tiles, stages and
# Triton tiles re-picked on GB300 (mb_hc_mix_wide.py, cold weights, CUDA graph). Per call: down 10.6 -> 8.0 us at
# 113-144 rows, 16.7 -> 10.1 at 289-320, 18.5 -> 15.6 at 512; up 6.3 -> 5.6 at <= 64, 7.0 -> 6.1 at 65-96,
# 12.4-13.3 -> 9.4-11.3 at 321-448.
_WIDE_TACTICS_SM103 = (
    (48, (64, 16, 8, 8), (32, 16, 64, 4, 3)),
    (64, (64, 32, 8, 7), (32, 16, 64, 4, 3)),
    (96, (64, 16, 4, 8), (32, 32, 64, 4, 3)),
    (112, (64, 16, 4, 8), (64, 32, 64, 8, 3)),
    (144, (64, 32, 4, 8), (64, 32, 64, 8, 3)),
    (288, (64, 32, 4, 8), (64, 32, 64, 4, 3)),
    (320, (64, 32, 2, 9), (64, 32, 64, 4, 3)),
    (384, (64, 32, 2, 9), (128, 32, 64, 8, 3)),
    (448, (64, 32, 2, 9), (64, 64, 64, 8, 2)),
    (512, (128, 32, 2, 5), (128, 32, 64, 8, 3)),
)
# SGLANG_HC_MIX_WIDE_SM103_SPLIT2=1: past 224 rows split_k 4 with 32-row token tiles needs 160-180 CTAs, two waves on
# 152 SMs (down 10.7-11.1 us at 225-288 rows); split_k 2 runs in one (8.5-8.8 us). Not bitwise to split_k 4 (the K
# sum is split in 2, not 4), the split the table already uses from 289 rows.
if os.environ.get("SGLANG_HC_MIX_WIDE_SM103_SPLIT2", "0") == "1":
    _WIDE_TACTICS_SM103 = tuple(
        e
        for rows, down, up in _WIDE_TACTICS_SM103
        for e in (
            ((224, down, up), (rows, (64, 32, 2, 9), up))
            if rows == 288
            else ((rows, down, up),)
        )
    )
WIDE_MAX_ROWS = _WIDE_TACTICS[-1][0]
_wide_scratch_cache = {}
_wide_tactic_cache = {}
_wide_logged = False


def _get_wide_scratch(lowrank: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (device, lowrank, dtype)
    buf = _wide_scratch_cache.get(key)
    if buf is None:
        buf = torch.zeros((WIDE_MAX_ROWS, lowrank), dtype=dtype, device=device)
        _wide_scratch_cache[key] = buf
    return buf


def _get_wide_tactics(m: int, lowrank: int, k: int):
    key = (m, lowrank, k)
    tactics = _wide_tactic_cache.get(key)
    if tactics is None:
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
            SplitKTactic,
            validate_tactic,
        )

        table = (
            _WIDE_TACTICS_SM103
            if torch.cuda.get_device_capability() == (10, 3)
            else _WIDE_TACTICS
        )
        down, up = next((d, u) for rows, d, u in table if m <= rows)
        tactics = (SplitKTactic(*down), up)
        validate_tactic(tactics[0], m, lowrank, k, max_m=WIDE_MAX_ROWS)
        _wide_tactic_cache[key] = tactics
    return tactics


def hc_mix_wide(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up_permuted_padded: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """The HC mix for 32 < rows <= WIDE_MAX_ROWS, hc_count 4: bf16(silu(x @ w_down.T / 4)) from the cluster
    split-K down (hc_mix's arithmetic), then the fused up GEMM and gated mean."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense_silu,
    )
    from sglang.kernels.ops.gemm.hc_mix_up_gate import hc_up_gate

    global _wide_logged
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    if hc_count != 4 or not _MAX_ROWS < rows <= WIDE_MAX_ROWS:
        raise ValueError(
            f"hc_mix_wide serves hc 4 and {_MAX_ROWS} < rows <= {WIDE_MAX_ROWS}, got hc {hc_count} rows {rows}"
        )
    t = _get_wide_scratch(lowrank, hyper_input_normed.dtype, hyper_input_normed.device)[:rows]
    down, up = _get_wide_tactics(rows, lowrank, k)
    if not _wide_logged:
        _wide_logged = True
        logger.info(
            "HC mix wide on: rows %d..%d (CuTe split-K silu down + Triton up/gate, PDL); first rows=%d down %s up %s",
            _MAX_ROWS + 1,
            WIDE_MAX_ROWS,
            rows,
            down,
            up,
        )
    run_splitk_dense_silu(
        hyper_input_normed, w_down.T, t, True, down, 1.0 / hc_count, max_m=WIDE_MAX_ROWS
    )
    return hc_up_gate(
        t, w_up_permuted_padded, hyper_input_normed, hidden_size, lowrank, config=up, pdl=True
    )


# SGLANG_Q38_HC_INJECT_NORM: the block-inject gate dots ride the first GEMM (N 320 -> 324, no silu on the
# last 4 columns), and the write-back + next norm is TRT-LLM's single-pass Triton row kernel.
_INJECT_PAD = 336  # scratch row stride (elements): 32-byte multiple for the CuTe tensor alignment
_wide_weights_cache = {}


def hc_wide_weights(w_down: torch.Tensor, w_inject: torch.Tensor):
    key = (w_down.data_ptr(), w_inject.data_ptr())
    got = _wide_weights_cache.get(key)
    if got is None:
        n = w_down.shape[0] + w_inject.shape[0]
        mask = torch.zeros(n, dtype=w_down.dtype, device=w_down.device)
        mask[: w_down.shape[0]] = 1
        got = (torch.cat([w_down.detach(), w_inject.detach()], 0).contiguous(), mask)
        _wide_weights_cache[key] = got
    return got


def hc_mix_wide_gate(
    x: torch.Tensor,
    w_cat: torch.Tensor,
    mask: torch.Tensor,
    w_up_permuted_padded: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    release: bool = False,
    contiguous_gate: bool = False,
):
    """hc_mix_wide whose down GEMM also emits the 4 block-inject gate logits (x @ w_inject.T / 4, bf16) in the
    columns after the low-rank ones. Returns (mixed [rows, hidden], gate_logits [rows, 4]); the logits are a view
    of shared scratch unless contiguous_gate."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense_silu_mask,
    )
    from sglang.kernels.ops.gemm.hc_mix_up_gate import hc_up_gate

    rows, k = x.shape
    n = w_cat.shape[0]
    lowrank = n - hc_count
    key = (x.device, "inject")
    buf = _wide_scratch_cache.get(key)
    if buf is None:
        buf = torch.zeros((WIDE_MAX_ROWS, _INJECT_PAD), dtype=x.dtype, device=x.device)
        _wide_scratch_cache[key] = buf
    t = buf[:rows]
    down, up = _get_wide_tactics(rows, n, k)
    run_splitk_dense_silu_mask(
        x, w_cat.T, mask, t[:, :n], True, down, 1.0 / hc_count, max_m=WIDE_MAX_ROWS
    )
    gate = t[:, lowrank:n]
    if contiguous_gate:  # copied before the up GEMM, which keeps its early release of the next GEMM
        gate = gate.contiguous()
    mixed = hc_up_gate(
        t, w_up_permuted_padded, x, hidden_size, lowrank, config=up, pdl=True, release=release
    )
    return mixed, gate


@triton.jit
def _hc_inject_norm_kernel(
    hc_ptr, block_ptr, gate_ptr, weight_ptr, hc_out_ptr, normed_ptr,
    stride_hc, stride_block, stride_gate, stride_out, stride_normed, eps,
    hid_ptr, sgw_ptr, shared_ptr,
    HC_COUNT: tl.constexpr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
    PDL_TRIGGER: tl.constexpr = False, HAS_SHARED: tl.constexpr = False, PDL_WAIT: tl.constexpr = False,
    PREFETCH_W: tl.constexpr = False,
):
    # Adapted from TensorRT-LLM qwen4_exp_hc_inject_norm._hc_inject_norm_kernel (Apache-2.0): one program per
    # (row, stream); g = 2 * sigmoid(gate logit); hc_out = bf16(x + b * g); normed = Gemma RMSNorm of hc_out.
    # PDL_TRIGGER releases the next PDL launch (the TC first GEMM streams its weight meanwhile);
    # HAS_SHARED forms b = bf16(routed + sigmoid(hid . sgw) * shared), fused_gate_sigmoid_mul_add's arithmetic.
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    if PREFETCH_W:  # the norm weight is a parameter, not a predecessor's output: read it before the wait
        cols_w = tl.arange(0, BLOCK)
        wn = tl.load(weight_ptr + (tl.program_id(0) % HC_COUNT) * HIDDEN + cols_w, mask=cols_w < HIDDEN, other=0.0)
    if PDL_WAIT:  # launched with PDL; no predecessor output is read before the predecessor completes
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    row = pid // HC_COUNT
    stream = (pid % HC_COUNT).to(tl.int32)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    b = tl.load(block_ptr + row * stride_block + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        h = tl.load(hid_ptr + row * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(sgw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(shared_ptr + row * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
        b = (tl.sigmoid(tl.sum(h * w, axis=0)) * s + b).to(block_ptr.dtype.element_ty).to(tl.float32)
    offs = stream * HIDDEN + cols
    x = tl.load(hc_ptr + row * stride_hc + offs, mask=mask, other=0.0).to(tl.float32)
    g = 2.0 * tl.sigmoid(tl.load(gate_ptr + row * stride_gate + stream).to(tl.float32))
    xr = (x + b * g).to(hc_out_ptr.dtype.element_ty)
    tl.store(hc_out_ptr + row * stride_out + offs, xr, mask=mask)
    x = xr.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
    if not PREFETCH_W:
        wn = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    tl.store(normed_ptr + row * stride_normed + offs,
             (x * rstd * (1.0 + wn.to(tl.float32))).to(normed_ptr.dtype.element_ty), mask=mask)


_INJECT_PDL_TRIGGER = os.environ.get("SGLANG_Q38_INJECT_PDL_TRIGGER", "0") == "1"
_HC_PDL_CHAIN = os.environ.get("SGLANG_Q38_HC_PDL_CHAIN", "0") == "1"
_INJ2 = os.environ.get("SGLANG_Q38_HC_INJ2", "0") == "1"  # HC1: norm weight before the wait (bitwise)


def hc_inject_norm(hc, block, gate_logits, weight, eps, hc_count=4, num_warps=4, shared=None, pdl_trigger=None,
                   pdl_wait=None):
    """``shared`` = (hid [rows, H], shared-gate weight [H], shared [rows, H]) folds the MoE shared-expert combine.
    ``pdl_wait`` overrides SGLANG_Q38_HC_PDL_CHAIN; True also reads the norm weight before the PDL wait."""
    rows, width = hc.shape
    hidden = width // hc_count
    hc_out = torch.empty_like(hc)
    normed = torch.empty_like(hc)
    hid, sgw, sh = shared if shared is not None else (hc, hc, hc)
    _hc_inject_norm_kernel[(rows * hc_count,)](
        hc, block, gate_logits, weight, hc_out, normed,
        hc.stride(0), block.stride(0), gate_logits.stride(0), hc_out.stride(0), normed.stride(0), eps,
        hid, sgw, sh,
        HC_COUNT=hc_count, HIDDEN=hidden, BLOCK=triton.next_power_of_2(hidden),
        PDL_TRIGGER=_INJECT_PDL_TRIGGER if pdl_trigger is None else pdl_trigger, HAS_SHARED=shared is not None,
        num_warps=num_warps, **({"PDL_WAIT": True, "launch_pdl": True} if (_HC_PDL_CHAIN if pdl_wait is None else pdl_wait)
                                 else {}), **({"PREFETCH_W": True} if (pdl_wait or _INJ2) else {}))
    return hc_out, normed


# SGLANG_Q38_HC_TC_FIRST: TRT-LLM rc5's tcgen05 first GEMM (128-row M tile over the tokens, 48 weight
# columns, 16-way cluster K split reduced through DSMEM, weight stages before griddepcontrol.wait, dependents released
# at start) replaces the swap-AB split-K down (32-token tiles re-read the weight 4x at 120 rows).
_TC_MAX_ROWS = 256
_tc_tiles = None


_UP_GATE_MEAN_TRT = os.environ.get("SGLANG_Q38_HC_UP_GATE_MEAN", "trt") == "trt"


def hc_mix_tc_gate(x, w_cat, w_up_permuted_padded, hc_count, hidden_size, w_up=None, release=False):
    """hc_mix_wide_gate's contract via the TC first GEMM: (mixed [rows, hidden], gate logits [rows, hc]).
    With ``w_up`` (the [C*H, R] up weight, unpermuted) and SGLANG_Q38_HC_UP_GATE_MEAN=trt (default) the second half is
    TRT-LLM's tcgen05 up GEMM + gated mean (logits not rounded to bf16 before the sigmoid); else our Triton one."""
    from sglang.srt.layers.q38_dp.hc_tc_first import tc_first
    from sglang.kernels.ops.gemm.hc_mix_up_gate import hc_up_gate

    global _tc_tiles
    if _tc_tiles is None:
        t = os.environ.get("SGLANG_Q38_HC_TC_TILE", "")  # "bn,ks" override, e.g. 48,16
        _tc_tiles = tuple(int(v) for v in t.split(",")) if t else ()
    rows = x.shape[0]
    lowrank = w_cat.shape[0] - hc_count
    from sglang.srt.layers.q38_dp import hc_tm64 as tm64

    # TRT-LLM's 64-row M tile at 5..64 rows (SGLANG_Q38_HC_TM64), bitwise the 128-row kernels.
    t64x2 = tm64.takes_x2(rows) and not _tc_tiles
    t64 = (tm64.takes(rows) or t64x2) and not _tc_tiles
    # HCF (SGLANG_Q38_HC_MIDW) at 129..256 rows: push-reduce TC first + `wide` up/mean, bitwise the default.
    midw = not t64 and not _tc_tiles and tm64.takes_midw(rows)
    if t64:
        low, gate = tm64.tc_first(x, w_cat, lowrank, hc_count, inject_logit=True, x2=t64x2)
    elif midw:
        low, gate = tm64.midw_tc_first(x, w_cat, lowrank, hc_count, inject_logit=True)
    else:
        low, gate = tc_first(x, w_cat, lowrank, hc_count, inject_logit=True, tile=_tc_tiles or None)
    if w_up is not None and _UP_GATE_MEAN_TRT:
        from sglang.srt.layers.q38_dp.hc_up_gate_mean import _BLOCK_H, up_gate_mean

        if t64:
            return tm64.up_gate_mean(low, w_up, x, hc_count, _BLOCK_H, release_early=release), gate
        if midw:
            return tm64.midw_up_gate_mean(low, w_up, x, hc_count, release_early=release), gate
        return up_gate_mean(low, w_up, x, hc_count, release_early=release), gate
    _, up = _get_wide_tactics(min(rows, WIDE_MAX_ROWS), w_cat.shape[0], x.shape[1])
    mixed = hc_up_gate(low, w_up_permuted_padded, x, hidden_size, lowrank, config=up, pdl=True, release=release)
    return mixed, gate
