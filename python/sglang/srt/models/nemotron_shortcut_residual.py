# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Nemotron Shortcut wide-residual block boundary in one kernel.

The model carries S FP32 residual streams X[T, S, H]. A block reads
RMSNorm(sum_k f_k X_k) and writes X_k <- gamma_k X_k + w_k U, with coefficients
that depend on parameters only. One launch covers a whole boundary, one program
per token row:

* up to two chained stream writes (U1, then U2), from X or, for the first block,
  from an embedding broadcast to every stream;
* an optional store of the new streams;
* up to two reads of the result, each through its RMSNorm. The second read can
  instead emit three FP8 tensors at static per-tensor scales, the inputs of
  three FP8 linears.

A read is rounded to BF16 before its norm and the norm output before any FP8
quantization, as when the read, the norm and the linear's input quantization
run as separate kernels.
"""

from __future__ import annotations

from typing import Optional, Union

import msgspec
import torch
import triton
import triton.language as tl

# Bound of float8_e4m3fn, the static input quantization's clamp.
_FP8_MAX: tl.constexpr = tl.constexpr(448.0)
# The kernels hold each stream of a row in its own registers (x0, x1, x2).
FUSED_NUM_STREAMS = 3


class WideResidualRead(msgspec.Struct, frozen=True):
    """One read of the streams, sum_k factors[k] X_k, and the RMSNorm on it."""

    factors: torch.Tensor  # [num_streams] fp32
    norm_weight: torch.Tensor  # [hidden]
    eps: float
    out_dtype: torch.dtype
    # Non-empty: emit the norm output quantized at each linear's static FP8 input
    # scale instead of one BF16 tensor; the linears take the FP8 tensors as is.
    fp8_linears: tuple = ()


class WideResidualWrite(msgspec.Struct, frozen=True):
    """X_k <- retention[k] X_k + gain[k] update."""

    update: torch.Tensor  # [T, hidden]
    retention: torch.Tensor  # [num_streams] fp32
    gain: torch.Tensor  # [num_streams] fp32


ReadOutput = Union[torch.Tensor, tuple[torch.Tensor, ...]]


@triton.jit
def _load_row(x_ptr, row, x_stride, hidden, offs, mask, BROADCAST_X: tl.constexpr):
    # Every stream is loaded before any store, which could alias them.
    if BROADCAST_X:
        x0 = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0)
        x0 = x0.to(tl.float32)
        x1 = x0
        x2 = x0
    else:
        p = x_ptr + row * x_stride + offs
        x0 = tl.load(p, mask=mask, other=0.0)
        x1 = tl.load(p + hidden, mask=mask, other=0.0)
        x2 = tl.load(p + 2 * hidden, mask=mask, other=0.0)
    return x0, x1, x2


@triton.jit
def _write(x0, x1, x2, u_ptr, u_stride, ret_ptr, gain_ptr, row, offs, mask):
    u = tl.load(u_ptr + row * u_stride + offs, mask=mask, other=0.0).to(tl.float32)
    x0 = x0 * tl.load(ret_ptr) + u * tl.load(gain_ptr)
    x1 = x1 * tl.load(ret_ptr + 1) + u * tl.load(gain_ptr + 1)
    x2 = x2 * tl.load(ret_ptr + 2) + u * tl.load(gain_ptr + 2)
    return x0, x1, x2


@triton.jit
def _mix(x0, x1, x2, f_ptr):
    # Rounded to BF16: the unfused read hands its norm a BF16 tensor.
    s = tl.load(f_ptr) * x0
    s += tl.load(f_ptr + 1) * x1
    s += tl.load(f_ptr + 2) * x2
    return s.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _boundary_streams(
    x_ptr,
    x_stride,
    u1_ptr,
    u1_stride,
    ret1_ptr,
    gain1_ptr,
    u2_ptr,
    u2_stride,
    ret2_ptr,
    gain2_ptr,
    streams_out_ptr,
    row,
    hidden,
    offs,
    mask,
    BROADCAST_X: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE: tl.constexpr,
):
    x0, x1, x2 = _load_row(x_ptr, row, x_stride, hidden, offs, mask, BROADCAST_X)
    if HAS_U1:
        x0, x1, x2 = _write(
            x0, x1, x2, u1_ptr, u1_stride, ret1_ptr, gain1_ptr, row, offs, mask
        )
    if HAS_U2:
        x0, x1, x2 = _write(
            x0, x1, x2, u2_ptr, u2_stride, ret2_ptr, gain2_ptr, row, offs, mask
        )
    if STORE:
        p = streams_out_ptr + row * (3 * hidden) + offs
        tl.store(p, x0, mask=mask)
        tl.store(p + hidden, x1, mask=mask)
        tl.store(p + 2 * hidden, x2, mask=mask)
    return x0, x1, x2


@triton.jit
def _store_norm(
    s,
    rstd,
    w_ptr,
    out_ptr,
    out1_ptr,
    out2_ptr,
    sc0_ptr,
    sc1_ptr,
    sc2_ptr,
    row,
    hidden,
    offs,
    mask,
    FP8: tl.constexpr,
):
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = s * rstd * w
    if FP8:
        # The linears quantize their BF16 input.
        y = y.to(tl.bfloat16).to(tl.float32)
        _store_fp8(out_ptr + row * hidden, y, sc0_ptr, offs, mask)
        _store_fp8(out1_ptr + row * hidden, y, sc1_ptr, offs, mask)
        _store_fp8(out2_ptr + row * hidden, y, sc2_ptr, offs, mask)
    else:
        tl.store(
            out_ptr + row * hidden + offs, y.to(out_ptr.dtype.element_ty), mask=mask
        )


@triton.jit
def _store_fp8(ptr, y, scale_ptr, offs, mask):
    inv = 1.0 / tl.load(scale_ptr).to(tl.float32)
    q = tl.clamp(y * inv, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
    tl.store(ptr + offs, q.to(tl.uint8, bitcast=True), mask=mask)


# Argument order shared by both kernels and _launch.
@triton.jit
def _boundary_row_kernel(
    x_ptr,
    x_stride,
    u1_ptr,
    u1_stride,
    ret1_ptr,
    gain1_ptr,
    u2_ptr,
    u2_stride,
    ret2_ptr,
    gain2_ptr,
    streams_out_ptr,
    fa_ptr,
    wa_ptr,
    oa_ptr,
    fb_ptr,
    wb_ptr,
    ob_ptr,
    ob1_ptr,
    ob2_ptr,
    sb0_ptr,
    sb1_ptr,
    sb2_ptr,
    sb_tmp_ptr,
    hidden,
    eps_a,
    eps_b,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BROADCAST_X: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE: tl.constexpr,
    NUM_READS: tl.constexpr,
    B_FP8: tl.constexpr,
):
    """A whole row in registers: one round trip of loads (small T)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x0, x1, x2 = _boundary_streams(
        x_ptr,
        x_stride,
        u1_ptr,
        u1_stride,
        ret1_ptr,
        gain1_ptr,
        u2_ptr,
        u2_stride,
        ret2_ptr,
        gain2_ptr,
        streams_out_ptr,
        row,
        hidden,
        offs,
        mask,
        BROADCAST_X,
        HAS_U1,
        HAS_U2,
        STORE,
    )
    if NUM_READS >= 1:
        sa = _mix(x0, x1, x2, fa_ptr)
        rstd_a = tl.rsqrt(tl.sum(sa * sa, axis=0) / hidden + eps_a)
        _store_norm(
            sa,
            rstd_a,
            wa_ptr,
            oa_ptr,
            oa_ptr,
            oa_ptr,
            fa_ptr,
            fa_ptr,
            fa_ptr,
            row,
            hidden,
            offs,
            mask,
            False,
        )
    if NUM_READS >= 2:
        sb = _mix(x0, x1, x2, fb_ptr)
        rstd_b = tl.rsqrt(tl.sum(sb * sb, axis=0) / hidden + eps_b)
        _store_norm(
            sb,
            rstd_b,
            wb_ptr,
            ob_ptr,
            ob1_ptr,
            ob2_ptr,
            sb0_ptr,
            sb1_ptr,
            sb2_ptr,
            row,
            hidden,
            offs,
            mask,
            B_FP8,
        )


@triton.jit
def _boundary_chunked_kernel(
    x_ptr,
    x_stride,
    u1_ptr,
    u1_stride,
    ret1_ptr,
    gain1_ptr,
    u2_ptr,
    u2_stride,
    ret2_ptr,
    gain2_ptr,
    streams_out_ptr,
    fa_ptr,
    wa_ptr,
    oa_ptr,
    fb_ptr,
    wb_ptr,
    ob_ptr,
    ob1_ptr,
    ob2_ptr,
    sb0_ptr,
    sb1_ptr,
    sb2_ptr,
    sb_tmp_ptr,
    hidden,
    eps_a,
    eps_b,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BROADCAST_X: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE: tl.constexpr,
    NUM_READS: tl.constexpr,
    B_FP8: tl.constexpr,
):
    """Two passes over BLOCK-wide chunks, so a program holds one chunk (large T).
    Pass 1 stores each read's BF16 sum where pass 2 reads it back: oa / ob, or
    sb_tmp when read B is FP8."""
    row = tl.program_id(0).to(tl.int64)
    base = tl.arange(0, BLOCK)
    acc_a = tl.zeros([BLOCK], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK], dtype=tl.float32)
    for c in tl.range(NUM_CHUNKS):
        offs = c * BLOCK + base
        mask = offs < hidden
        x0, x1, x2 = _boundary_streams(
            x_ptr,
            x_stride,
            u1_ptr,
            u1_stride,
            ret1_ptr,
            gain1_ptr,
            u2_ptr,
            u2_stride,
            ret2_ptr,
            gain2_ptr,
            streams_out_ptr,
            row,
            hidden,
            offs,
            mask,
            BROADCAST_X,
            HAS_U1,
            HAS_U2,
            STORE,
        )
        if NUM_READS >= 1:
            sa = _mix(x0, x1, x2, fa_ptr)
            tl.store(oa_ptr + row * hidden + offs, sa.to(tl.bfloat16), mask=mask)
            acc_a += sa * sa
        if NUM_READS >= 2:
            sb = _mix(x0, x1, x2, fb_ptr)
            if B_FP8:
                tl.store(
                    sb_tmp_ptr + row * hidden + offs, sb.to(tl.bfloat16), mask=mask
                )
            else:
                tl.store(ob_ptr + row * hidden + offs, sb.to(tl.bfloat16), mask=mask)
            acc_b += sb * sb
    rstd_a = tl.rsqrt(tl.sum(acc_a, axis=0) / hidden + eps_a)
    rstd_b = tl.rsqrt(tl.sum(acc_b, axis=0) / hidden + eps_b)
    # Each thread reads back only the elements it stored above.
    for c in tl.range(NUM_CHUNKS):
        offs = c * BLOCK + base
        mask = offs < hidden
        if NUM_READS >= 1:
            sa = tl.load(oa_ptr + row * hidden + offs, mask=mask, other=0.0)
            _store_norm(
                sa.to(tl.float32),
                rstd_a,
                wa_ptr,
                oa_ptr,
                oa_ptr,
                oa_ptr,
                fa_ptr,
                fa_ptr,
                fa_ptr,
                row,
                hidden,
                offs,
                mask,
                False,
            )
        if NUM_READS >= 2:
            if B_FP8:
                sb = tl.load(sb_tmp_ptr + row * hidden + offs, mask=mask, other=0.0)
            else:
                sb = tl.load(ob_ptr + row * hidden + offs, mask=mask, other=0.0)
            _store_norm(
                sb.to(tl.float32),
                rstd_b,
                wb_ptr,
                ob_ptr,
                ob1_ptr,
                ob2_ptr,
                sb0_ptr,
                sb1_ptr,
                sb2_ptr,
                row,
                hidden,
                offs,
                mask,
                B_FP8,
            )


# Measured on GB300 at the checkpoint's hidden size (cold L2, CUDA graph): the
# register-resident row kernel wins up to 128 rows; past that the chunked kernel
# keeps more rows in flight per SM.
_ROW_KERNEL_MAX_ROWS = 128
_CHUNK = 1024
_CHUNK_WARPS = 8


def _row_kernel_warps(block: int) -> int:
    # Five row vectors live at once; 16 warps hold a row of up to 8192 lanes at
    # 16 elements per vector without spills.
    return max(4, min(16, block // 512))


def _read_outputs(read: WideResidualRead, rows: int, hidden: int, device):
    if read.fp8_linears:
        return tuple(
            torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
            for _ in read.fp8_linears
        )
    return torch.empty(rows, hidden, dtype=read.out_dtype, device=device)


def wide_residual_boundary(
    streams: torch.Tensor,
    *,
    num_streams: int,
    writes: tuple[WideResidualWrite, ...],
    reads: tuple[WideResidualRead, ...],
    store: bool,
    broadcast: bool = False,
) -> tuple[Optional[torch.Tensor], tuple[ReadOutput, ...]]:
    """Apply ``writes`` in order to ``streams`` [T, S * H] (FP32), or to
    ``streams`` [T, H] copied to every stream when ``broadcast``; return the new
    streams (None unless ``store``) and each read's norm output: [T, H] in its
    out_dtype, or one FP8 [T, H] per FP8 linear."""
    assert num_streams == FUSED_NUM_STREAMS and len(writes) <= 2 and len(reads) <= 2
    assert not any(r.fp8_linears for r in reads[:1])
    rows = streams.shape[0]
    hidden = streams.shape[1] if broadcast else streams.shape[1] // num_streams
    device = streams.device
    new_streams = None
    if store:
        new_streams = torch.empty(
            rows, num_streams * hidden, dtype=torch.float32, device=device
        )
    outputs = tuple(_read_outputs(r, rows, hidden, device) for r in reads)
    if rows == 0:
        return new_streams, outputs

    assert streams.stride(-1) == 1
    write_args = []
    for i in range(2):
        if i < len(writes):
            w = writes[i]
            assert w.update.shape[0] == rows and w.update.stride(-1) == 1
            write_args += [w.update, w.update.stride(0), w.retention, w.gain]
        else:
            write_args += [streams, 0, streams, streams]
    read_a = reads[0] if reads else None
    read_b = reads[1] if len(reads) > 1 else None
    b_fp8 = read_b is not None and bool(read_b.fp8_linears)
    if b_fp8:
        assert len(read_b.fp8_linears) == 3
        ob = [o.view(torch.uint8) for o in outputs[1]]
        scales = [linear.input_scale for linear in read_b.fp8_linears]
    else:
        ob = [outputs[1] if read_b is not None else streams] + [streams] * 2
        scales = [streams] * 3
    sb_tmp = streams
    if rows <= _ROW_KERNEL_MAX_ROWS:
        kernel, block = _boundary_row_kernel, triton.next_power_of_2(hidden)
        num_warps = _row_kernel_warps(block)
    else:
        kernel, block, num_warps = _boundary_chunked_kernel, _CHUNK, _CHUNK_WARPS
        if b_fp8:
            sb_tmp = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    kernel[(rows,)](
        streams,
        streams.stride(0),
        *write_args,
        new_streams if store else streams,
        read_a.factors if read_a is not None else streams,
        read_a.norm_weight if read_a is not None else streams,
        outputs[0] if read_a is not None else streams,
        read_b.factors if read_b is not None else streams,
        read_b.norm_weight if read_b is not None else streams,
        *ob,
        *scales,
        sb_tmp,
        hidden,
        read_a.eps if read_a is not None else 0.0,
        read_b.eps if read_b is not None else 0.0,
        BLOCK=block,
        NUM_CHUNKS=triton.cdiv(hidden, block),
        BROADCAST_X=broadcast,
        HAS_U1=len(writes) >= 1,
        HAS_U2=len(writes) >= 2,
        STORE=store,
        NUM_READS=len(reads),
        B_FP8=b_fp8,
        num_warps=num_warps,
    )
    return new_streams, outputs
