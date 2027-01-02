"""Fused HC low-rank mix for decode-size batches.

Qwen4 BF16 on SM90 uses a fixed split-K reduction for up to 32 rows.
Other decode shapes use the persistent kernel with one CTA per SM.
The last CTA resets its counters for the next CUDA graph replay.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16


_SM90_MIX_MAX_ROWS = 32


def _sm90_mix_supported(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> bool:
    return (
        x.dtype == torch.bfloat16
        and x.shape[0] <= _SM90_MIX_MAX_ROWS
        and x.shape[1] == 8192
        and down.shape == (256, 8192)
        and up.shape == (8192, 256)
        and current_arch().is_sm(9, 0)
    )


@triton.jit
def _sm90_mix_down(x, down, parts, rows, M: tl.constexpr, N: tl.constexpr):
    # Each K slice owns its output. No FP32 atomic accumulation or grid barrier.
    chunk = tl.program_id(0)
    block = tl.program_id(1)
    m = tl.arange(0, M)
    n = tl.arange(0, N) + block * N
    k = tl.arange(0, 256) + chunk * 256
    a = tl.load(x + m[:, None] * 8192 + k[None, :], mask=m[:, None] < rows, other=0.0)
    b = tl.load(down + n[:, None] * 8192 + k[None, :])
    acc = tl.dot(a, tl.trans(b))
    tl.store(parts + (chunk * M + m[:, None]) * 256 + n[None, :], acc)


@triton.jit
def _sm90_mix_activate(parts, hidden, M: tl.constexpr):
    # Keep the order of the 32 partials independent of row count and scheduling.
    c = tl.program_id(0) * 64 + tl.arange(0, 64)
    s = tl.arange(0, 32)
    raw = tl.load(parts + s[:, None] * (M * 256) + c[None, :])
    v = tl.sum(raw, axis=0) * 0.25
    tl.store(hidden + c, v * tl.sigmoid(v))


@triton.jit
def _sm90_mix_up(hidden, up, x, out, rows, M: tl.constexpr):
    j = tl.program_id(0) * 32 + tl.arange(0, 32)
    g = tl.arange(0, 4)
    m = tl.arange(0, M)
    n = tl.reshape(g[:, None] * 2048 + j[None, :], (128,))
    acc = tl.zeros((M, 128), tl.float32)
    for start in tl.static_range(0, 256, 128):
        r = start + tl.arange(0, 128)
        a = tl.load(hidden + m[:, None] * 256 + r[None, :])
        b = tl.load(up + n[:, None] * 256 + r[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    gate = tl.sigmoid(tl.reshape(acc, (M, 4, 32)))
    values = tl.load(
        x + m[:, None, None] * 8192 + g[None, :, None] * 2048 + j[None, None, :],
        mask=m[:, None, None] < rows,
        other=0.0,
    ).to(tl.float32)
    mixed = tl.sum(gate * values, axis=1) * 0.25
    tl.store(out + m[:, None] * 2048 + j[None, :], mixed, mask=m[:, None] < rows)


def _sm90_mix(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    m = 16 if rows <= 16 else 32
    n = 32 if m == 16 else 64
    parts = torch.empty((32, m, 256), device=x.device, dtype=torch.float32)
    hidden = x.new_empty((m, 256))
    out = x.new_empty((rows, 2048))
    _sm90_mix_down[(32, 256 // n)](x, down, parts, rows, m, n, num_warps=m // 8)
    _sm90_mix_activate[(m * 4,)](parts, hidden, m, num_warps=8)
    _sm90_mix_up[(64,)](hidden, up, x, out, rows, m, num_warps=8)
    # Launch replay must rebind both scratch buffers on every call.
    return out, parts, hidden


_sm90_mix_other_stream = replay_launches(_sm90_mix)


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
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    FIXED: tl.constexpr,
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

    if not FIXED:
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
        if FIXED:
            # One owner per (K chunk, row, column). Each K chunk has
            # 256 elements and the Qwen4 8192-wide input has 32 chunks.
            tl.store(
                t_raw_ptr + (kc * ROWS + offs_m[:, None]) * LOWRANK + n[None, :],
                acc,
                mask=mask_n[None, :],
            )
        else:
            tl.atomic_add(
                t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
                acc,
                mask=mask_n[None, :],
                sem="relaxed",
                scope="gpu",
            )
    if FIXED:
        _grid_barrier(counters_ptr + 0, num_ctas)
        # Disjoint output slices. Reduce the 32 FP32 partials in a fixed
        # tree, reusing slice zero only after reading all its partials.
        for tile in range(pid, tl.cdiv(ROWS * LOWRANK, 64), num_ctas):
            col = tile * 64 + tl.arange(0, 64)
            parts = tl.load(
                t_raw_ptr + tl.arange(0, 32)[:, None] * (ROWS * LOWRANK) + col[None, :],
                mask=col[None, :] < ROWS * LOWRANK,
                other=0.0,
            )
            total = tl.sum(parts, axis=0)
            tl.store(t_raw_ptr + col, total, mask=col < ROWS * LOWRANK)
    _grid_barrier(counters_ptr + 1, num_ctas)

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

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}
_sm90_eager_owner = {}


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
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    hc: int | None = None,
    hs: int | None = None,
) -> bool:
    # Preserve the existing deterministic-mode fallback for all shapes.
    if _deterministic_inference():
        return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and (
            hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
            or (
                hc == 4
                and hs == 2048
                and _sm90_mix_supported(hyper_input_normed, w_down, w_up)
            )
        )
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    if (
        rows > 0
        and hc == 4
        and hs == 2048
        and _sm90_mix_supported(hyper_input_normed, w_down, w_up)
    ):
        # Captured work and non-owner streams use per-call scratch. Only
        # one stream may run the persistent kernel with these grid barriers.
        if torch.cuda.is_current_stream_capturing():
            return _sm90_mix(hyper_input_normed, w_down, w_up)[0]
        device = hyper_input_normed.device
        owner = _sm90_eager_owner.get(device)
        if owner is None:
            from sglang.srt.model_executor.runner_utils.pool import (
                get_or_create_global_graph_capture_stream,
            )

            stream = torch.cuda.current_stream(device)
            # Graph warmup runs eagerly. Leave ownership for the serving stream.
            if stream == get_or_create_global_graph_capture_stream():
                return _sm90_mix_other_stream(hyper_input_normed, w_down, w_up)[0]
            # Keep a private counter buffer on a single stream for the lifetime
            # of the specialization, even if two host threads initialize it.
            owner = _sm90_eager_owner.setdefault(
                device,
                (
                    stream,
                    torch.zeros(3, dtype=torch.int32, device=device),
                    driver.active.get_current_stream,
                ),
            )
        owner_stream, counters, current_stream = owner
        if current_stream(device.index) != owner_stream.cuda_stream:
            return _sm90_mix_other_stream(hyper_input_normed, w_down, w_up)[0]
        return _sm90_eager(hyper_input_normed, w_down, w_up, counters)[0]
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        FIXED=False,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out


@replay_launches
def _sm90_eager(x, down, up, counters):
    # Return scratch as well: the launcher records every tensor argument.
    rows = x.shape[0]
    pad = 16 if rows <= 16 else 32
    partial = x.new_empty((32, pad, 256), dtype=torch.float32)
    out = x.new_empty((rows, 2048))
    ctas = current_arch().num_sms
    _hc_mix_persistent_kernel[(ctas,)](
        x,
        down,
        up,
        partial,
        out,
        counters,
        8192,
        256,
        2048,
        rows,
        ctas,
        0.25,
        FIXED=True,
        ROWS=pad,
        HC=4,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out, partial
