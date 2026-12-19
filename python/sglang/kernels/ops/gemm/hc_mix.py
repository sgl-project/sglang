"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.

With deterministic inference (``DET``) the kernel takes every row count. Each K-chunk
tile stores its partial instead of adding it atomically, and one more phase sums the
partials in K order, so a row has the same bits in any batch. A row's bits don't depend
on the row tile either, so larger batches use larger row tiles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16
# Bounds the DET partials buffer (K / 256 x rows x lowrank fp32) for prefill rows.
_DET_MAX_LAUNCH_ROWS = 512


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
    part_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    DET: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    m_tiles = tl.cdiv(num_rows, ROWS)
    span = m_tiles * ROWS * LOWRANK

    offs_z = tl.arange(0, 256)
    if not DET:
        for z0 in range(pid * 256, span, num_ctas * 256):
            idx = z0 + offs_z
            tl.store(t_raw_ptr + idx, 0.0, mask=idx < span)
        _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, m_tiles * n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks % k_chunks
        m = tile // (n_blocks * k_chunks) * ROWS + offs_m
        mask_m = m < num_rows
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        dst = m[:, None] * LOWRANK + n[None, :]
        if DET:
            tl.store(part_ptr + kc * span + dst, acc, mask=mask_n[None, :])
        else:
            tl.atomic_add(
                t_raw_ptr + dst, acc, mask=mask_n[None, :], sem="relaxed", scope="gpu"
            )
    _grid_barrier(counters_ptr + 1, num_ctas)

    if DET:
        # Sum the K-chunk partials in K order; counter 0 is free without phase 0.
        for z0 in range(pid * 256, span, num_ctas * 256):
            idx = z0 + offs_z
            t = tl.zeros((256,), dtype=tl.float32)
            for kc in range(k_chunks):
                t += tl.load(part_ptr + kc * span + idx, mask=idx < span, other=0.0)
            tl.store(t_raw_ptr + idx, t, mask=idx < span)
        _grid_barrier(counters_ptr + 0, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for tile in range(pid, m_tiles * j_blocks, num_ctas):
        jb = tile % j_blocks
        m = tile // j_blocks * ROWS + offs_m
        mask_m = m < num_rows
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
                t_raw_ptr + m[:, None] * LOWRANK + r[None, :],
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
            + m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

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
    # Deterministic inference takes DET at every row count, so a row never
    # changes kernels (and bits) with the batch size.
    det = _deterministic_inference()
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and (det or hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS)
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
    deterministic: bool | None = None,
) -> torch.Tensor:
    """``deterministic=None`` follows ``--enable-deterministic-inference``."""
    if deterministic is None:
        deterministic = _deterministic_inference()
    rows, k = hyper_input_normed.shape
    if deterministic and rows > _DET_MAX_LAUNCH_ROWS:
        chunks = hyper_input_normed.split(_DET_MAX_LAUNCH_ROWS)
        return torch.cat([fused_hc_mix(c, w_down, w_up, hc, hs, True) for c in chunks])
    lowrank = w_down.shape[0]
    rows_tile = 16
    if deterministic:
        rows_tile = min(64, max(16, triton.next_power_of_2(rows)))
    rows_pad = triton.cdiv(rows, rows_tile) * rows_tile
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    part = t_raw
    if deterministic:
        part = t_raw.new_empty((triton.cdiv(k, 256), rows_pad, lowrank))
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        part,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_tile,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        DET=deterministic,
        num_warps=8,
        # One stage keeps 64-row DET tiles within sm_86 shared memory.
        num_stages=1 if deterministic else 3,
    )
    return out
