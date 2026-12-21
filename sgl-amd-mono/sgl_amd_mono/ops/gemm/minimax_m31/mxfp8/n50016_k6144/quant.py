# SPDX-License-Identifier: Apache-2.0
"""FlyDSL BF16 -> MXFP8 quantizer (K=6144) with optional row_indices gather and 4x128K lane-packed scales.

Each workgroup (4 waves = 256 threads) quantizes a 16-row x 512-K tile:
- One wave handles 4 consecutive rows, 64 lanes x 8 bf16 = 512 K (1024 B coalesced load per row).
- 4 adjacent lanes = one 32-K scale group (quad DPP max -> _e8m0_bf16 -> v_cvt_scalef32_pk_fp8_bf16).
- Writes row-major FP8 codes Q [M, 6144] (already in row_indices order when indexed=True).
- Writes packed E8M0 scales S [ceil(M/16), 12, 64] int32 where lane = g * 16 + l16 holds
  4 consecutive 128-K blocks in bytes 0..3 (direct op_sel / op_sel_hi feed for v_mfma_scale_f32_16x16x128_f8f6f4).
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_decode import (
    _amax_bf16,
    _e8m0_bf16,
    _i32_max,
    _quant_bf16,
    _raw,
)
from .reference import K

K4_BLOCKS = K // 512  # 12
WAVES = 4
QUAD_SWAP_ADJ = 0xB1
QUAD_SWAP_PAIR = 0x4E


def _dpp(v, ctrl):
    return fx.Int32(
        fx.rocdl.update_dpp(T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True)
    )


def _quad_max(v):
    m = _i32_max(v, _dpp(v, QUAD_SWAP_ADJ))
    return _i32_max(m, _dpp(m, QUAD_SWAP_PAIR))


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


@functools.cache
def compile_mxfp8_quant_k6144(indexed: bool = False):
    name = "flydsl_mxfp8_quant_k6144_4x128" + ("_indexed" if indexed else "")

    @fx.struct
    class Shared:
        sc: fx.Array[fx.Uint8, 256, 16]

    if indexed:
        @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
        def kernel_idx(
            arg_x: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64, arg_indices: fx.Tensor,
            i32_xrows: fx.Int32, i32_m: fx.Int32, i32_m16: fx.Int32,
        ):
            smem = fx.SharedAllocator().allocate(Shared).peek()
            tx = fx.thread_idx.x
            bx = fx.block_idx.x
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            mb = bx // K4_BLOCKS
            k4 = bx % K4_BLOCKS
            group = lane // 4
            b_in_4 = group // 4
            g = group % 4
            quad = lane % 4

            x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_x, num_records_bytes=fx.Int64(i32_xrows) * fx.Int64(K * 2)
            )
            q_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K)
            )
            s_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS * 256)
            )
            lds_base = fx.Int32(fx.ptrtoint(smem.sc.ptr))

            rows = []
            in_b = []
            raw_loads = []
            for j in range_constexpr(4):
                r_in_16 = wave * 4 + j
                row = mb * 16 + r_in_16
                ok = row < i32_m
                rows.append(row)
                in_b.append(ok)
                safe_row = ok.select(row, i32_m - 1)
                src_row = fx.Int32(arg_indices[safe_row])
                x_dw = (src_row * (K * 2) + k4 * 1024 + lane * 16) // 4
                raw_loads.append(
                    buffer_ops.buffer_load(x_rsrc, x_dw, vec_width=4, dtype=fx.Int32, cache_modifier=2)
                )

            for j in range_constexpr(4):
                r_in_16 = wave * 4 + j
                row = rows[j]
                ok = in_b[j]
                vals = [Vec(raw_loads[j])[e] for e in range_constexpr(4)]
                sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
                codes = _quant_bf16(vals, scale)
                q_off = row * K + k4 * 512 + lane * 8
                buffer_ops.buffer_store(codes, q_rsrc, q_off, mask=ok, offset_is_bytes=True)
                sb_out = ok.select(sb, fx.Int32(0))
                if quad == 0:
                    llvm.StoreOp(
                        llvm.TruncOp(T.i8, _raw(sb_out), llvm.IntegerOverflowFlags.none).result,
                        _lds_ptr(lds_base + (g * 16 + r_in_16) * 4 + b_in_4),
                    )

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if wave == 0:
                s_dw = fx.Int32(llvm.load(T.i32, _lds_ptr(lds_base + lane * 4), alignment=4))
                s_off = ((mb * K4_BLOCKS + k4) * 64 + lane) * 4
                buffer_ops.buffer_store(s_dw, s_rsrc, s_off, offset_is_bytes=True)

        @flyc.jit
        def launch_idx(
            arg_x: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64, arg_indices: fx.Tensor,
            i32_xrows: fx.Int32, i32_m: fx.Int32, i32_m16: fx.Int32, stream: fx.Stream,
        ):
            kernel_idx(arg_x, arg_q, arg_s, arg_indices, i32_xrows, i32_m, i32_m16).launch(
                grid=(fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS), 1, 1),
                block=(64 * WAVES, 1, 1),
                stream=stream,
            )

        return launch_idx

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def kernel_plain(
        arg_x: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i32_xrows: fx.Int32, i32_m: fx.Int32, i32_m16: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        mb = bx // K4_BLOCKS
        k4 = bx % K4_BLOCKS
        group = lane // 4
        b_in_4 = group // 4
        g = group % 4
        quad = lane % 4

        x_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=fx.Int64(i32_xrows) * fx.Int64(K * 2)
        )
        q_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K)
        )
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_s, num_records_bytes=fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS * 256)
        )
        lds_base = fx.Int32(fx.ptrtoint(smem.sc.ptr))

        rows = []
        in_b = []
        raw_loads = []
        for j in range_constexpr(4):
            r_in_16 = wave * 4 + j
            row = mb * 16 + r_in_16
            ok = row < i32_m
            rows.append(row)
            in_b.append(ok)
            safe_row = ok.select(row, i32_m - 1)
            x_dw = (safe_row * (K * 2) + k4 * 1024 + lane * 16) // 4
            raw_loads.append(
                buffer_ops.buffer_load(x_rsrc, x_dw, vec_width=4, dtype=fx.Int32, cache_modifier=2)
            )

        for j in range_constexpr(4):
            r_in_16 = wave * 4 + j
            row = rows[j]
            ok = in_b[j]
            vals = [Vec(raw_loads[j])[e] for e in range_constexpr(4)]
            sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
            codes = _quant_bf16(vals, scale)
            q_off = row * K + k4 * 512 + lane * 8
            buffer_ops.buffer_store(codes, q_rsrc, q_off, mask=ok, offset_is_bytes=True)
            sb_out = ok.select(sb, fx.Int32(0))
            if quad == 0:
                llvm.StoreOp(
                    llvm.TruncOp(T.i8, _raw(sb_out), llvm.IntegerOverflowFlags.none).result,
                    _lds_ptr(lds_base + (g * 16 + r_in_16) * 4 + b_in_4),
                )

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            s_dw = fx.Int32(llvm.load(T.i32, _lds_ptr(lds_base + lane * 4), alignment=4))
            s_off = ((mb * K4_BLOCKS + k4) * 64 + lane) * 4
            buffer_ops.buffer_store(s_dw, s_rsrc, s_off, offset_is_bytes=True)

    @flyc.jit
    def launch_plain(
        arg_x: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64,
        i32_xrows: fx.Int32, i32_m: fx.Int32, i32_m16: fx.Int32, stream: fx.Stream,
    ):
        kernel_plain(arg_x, arg_q, arg_s, i32_xrows, i32_m, i32_m16).launch(
            grid=(fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS), 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
        )

    return launch_plain


def _run(exe, *args):
    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def quantize_k6144(
    x: torch.Tensor,
    q_out: torch.Tensor,
    s_out: torch.Tensor,
    row_indices: torch.Tensor | None = None,
) -> None:
    """Quantize x [X_rows, 6144] bf16 (or x[row_indices]) -> q_out [M, 6144] u8, s_out [ceil(M/16), 12, 64] i32."""
    m = row_indices.numel() if row_indices is not None else x.shape[0]
    m16 = (m + 15) // 16
    stream = torch.cuda.current_stream(x.device)
    if row_indices is not None:
        exe = compile_mxfp8_quant_k6144(indexed=True)
        _run(exe, x.data_ptr(), q_out.data_ptr(), s_out.data_ptr(), row_indices, x.shape[0], m, m16, stream)
    else:
        exe = compile_mxfp8_quant_k6144(indexed=False)
        _run(exe, x.data_ptr(), q_out.data_ptr(), s_out.data_ptr(), x.shape[0], m, m16, stream)
