"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    down_partials_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ORDERED_DOWN: tl.constexpr,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    if not ORDERED_DOWN:
        zero_span = ROWS * LOWRANK
        offs_z = tl.arange(0, 256)
        for z0 in range(pid * 256, zero_span, num_ctas * 256):
            idx = z0 + offs_z
            tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
        _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        if ORDERED_DOWN:
            # Each split writes its own FP32 tile. Only live rows have scratch.
            indices = (kc * num_rows + offs_m[:, None]) * LOWRANK + n[None, :]
            tl.store(
                down_partials_ptr + indices, acc, mask_m[:, None] & mask_n[None, :]
            )
        else:
            tl.atomic_add(
                t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
                acc,
                mask=mask_n[None, :],
                sem="relaxed",
                scope="gpu",
            )
    if ORDERED_DOWN:
        # Make every lane's partial store visible before the CTA arrives.
        tl.debug_barrier()
        _grid_barrier(counters_ptr + 0, num_ctas)
        tl.debug_barrier()
        for nb in range(pid, n_blocks, num_ctas):
            n = nb * BLOCK_N + offs_n
            mask_n = n < LOWRANK
            live = mask_m[:, None] & mask_n[None, :]
            acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
            for kc in range(k_chunks):
                indices = (kc * num_rows + offs_m[:, None]) * LOWRANK + n[None, :]
                acc += tl.load(down_partials_ptr + indices, live, other=0.0)
            # The fused up projection also reads the zero-filled padded rows.
            tl.store(
                t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
                acc,
                mask=mask_n[None, :],
            )
        tl.debug_barrier()
    _grid_barrier(counters_ptr + 1, num_ctas)
    if ORDERED_DOWN:
        tl.debug_barrier()

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    if not ORDERED_DOWN:
        ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
        if ticket == num_ctas - 1:
            tl.store(counters_ptr + 0, 0)
            tl.store(counters_ptr + 1, 0)
            tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    # The persistent kernel accumulates the down projection with
    # device-scope atomics, so summation order varies across replays.
    if _deterministic_inference():
        return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    *,
    ordered_down: bool = False,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    block_k = 256
    if ordered_down:
        down_partials = torch.empty(
            (triton.cdiv(k, block_k), rows, lowrank),
            dtype=torch.float32,
            device=device,
        )
        # A captured zero-fill runs before each replay. Independent invocations
        # do not share barrier state or partials.
        counters = torch.zeros(2, dtype=torch.int32, device=device)
    else:
        down_partials = t_raw  # Unused by the atomic specialization.
        counters = _get_counters(device)
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        down_partials,
        out,
        counters,
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ORDERED_DOWN=ordered_down,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=block_k,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out
