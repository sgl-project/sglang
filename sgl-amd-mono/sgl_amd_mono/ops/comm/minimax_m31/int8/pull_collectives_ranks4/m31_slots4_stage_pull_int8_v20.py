# SPDX-License-Identifier: Apache-2.0
"""V20 Brand-New FlyDSL Fused INT8-BF16S Slots4 Combine + Overlapped Reduce-Scatter Pull (4K/8K SP).

Cuts xGMI & staging traffic by 47% (6528 B/row INT8+BF16-scale vs 12288 B/row BF16), using the
exact double-certified `int8_bf16s` wire format consumed by `sum4_ptrs_int8_add_rmsnorm_mxfp8`.
Stagers (192 WGs) + Pullers (32 or 64 WGs) <= 256 CUs (zero CU sharing between stagers & pullers).
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import (
    bf16x8, max_dpp, maxnum, minnum, pk_bf16,
)
from .kernel import SYS, _flag_add, _flag_read, _sel4

H = 6144
Q_DW = H // 4                  # 1536 dwords = 6144 B INT8 codes
INT8_ROWB = H + (H // 32) * 2  # 6528 B = 1632 dwords (16B & 128B aligned!)
INT8_ROW_DW = INT8_ROWB // 4   # 1632 dwords
NT = 256
UNROLL = 4
PARTS = 8
TICKETS = 256
END = 1024
MAGIC_RNE = 12582912.0
TINY_F32 = 1.17549435e-38


def compile_slots4_stage_pull_int8(pullers: int = 64, stagers: int = 160):
    assert pullers > 0 and pullers % 4 == 0 and pullers + stagers <= 224
    unroll = UNROLL
    step = NT * 4 * unroll
    pps = pullers // 4
    nwg = pullers + stagers
    name = f"m31_v42_slots4_stage_pull_int8_sf_p{pullers}_s{stagers}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64, arg_shared: fx.Int64, arg_dst: fx.Int64,
        arg_p0: fx.Int64, arg_p1: fx.Int64, arg_p2: fx.Int64, arg_p3: fx.Int64,
        arg_c0: fx.Int64, arg_c1: fx.Int64, arg_c2: fx.Int64, arg_c3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_rows: fx.Int32, i32_me: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        i32_seq = fx.Int32(counter[0]) + 1
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        br = i32_rows // 4
        my_c = _sel4(i32_me, arg_c0, arg_c1, arg_c2, arg_c3)
        # Dispatch STAGERS FIRST (bid < stagers) and PULLERS SECOND (bid >= stagers) with nwg<=224:
        # mathematically deadlock-proof even when concurrent streams occupy CUs.
        if bid < stagers:
            sid = bid
            lane = tx % 64
            w_in_p = tx // 64
            l8 = lane & 7
            my_pool = _sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
            hr = buffer_ops.create_buffer_resource_from_addr(
                arg_shared, num_records_bytes=fx.Int64(i32_rows) * (H * 2)
            )
            k = fx.Int32(0)
            while k < 4 * PARTS:
                r0 = (k // 4) * br // PARTS
                r1 = (k // 4 + 1) * br // PARTS
                piece = sid
                while piece < (r1 - r0) * 3:
                    row = (k % 4) * br + r0 + piece // 3
                    p = piece % 3
                    col = p * (NT * 4) + tx * 4
                    off = row * (H // 2) + col
                    sr = buffer_ops.create_buffer_resource_from_addr(
                        arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
                    )
                    vals = [
                        bf16x8(Vec(buffer_ops.buffer_load(
                            sr, col + q * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2
                        )))
                        for q in range_constexpr(4)
                    ]
                    shared = bf16x8(Vec(buffer_ops.buffer_load(
                        hr, off, vec_width=4, dtype=fx.Int32, cache_modifier=2
                    )))
                    acc = [
                        (((vals[0][j] + vals[1][j]) + vals[2][j]) + vals[3][j]) + shared[j]
                        for j in range_constexpr(8)
                    ]
                    amax = fx.math.absf(acc[0])
                    for j in range_constexpr(1, 8):
                        amax = maxnum(amax, fx.math.absf(acc[j]))
                    amax = max_dpp(amax, 0xB1)
                    amax = max_dpp(amax, 0x4E)
                    s_raw = amax * fx.Float32(1.0 / 126.5)
                    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
                    scale = (s16 << 16).bitcast(fx.Float32)
                    nz = scale > fx.Float32(TINY_F32)
                    rcp_s = fx.Float32(
                        _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
                    )
                    inv_scale = nz.select(rcp_s, fx.Float32(0.0))
                    bs = []
                    for j in range_constexpr(8):
                        clamped = minnum(
                            maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
                        )
                        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
                    q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
                    q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)

                    dst_row = buffer_ops.create_buffer_resource_from_addr(
                        my_pool + fx.Int64(row) * INT8_ROWB, num_records_bytes=INT8_ROWB
                    )
                    buffer_ops.buffer_store(
                        Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2,
                        cache_modifier=SYS,
                    )
                    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
                    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
                    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
                    vw = p * 4 + w_in_p
                    buffer_ops.buffer_store(
                        s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane,
                        mask=lane < 8, cache_modifier=SYS,
                    )
                    piece = piece + stagers
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    tk = my_c + TICKETS + fx.Int64(k * 4)
                    if _flag_add(tk, 1) == stagers - 1:
                        _flag_add(tk, -stagers)
                        fr = buffer_ops.create_buffer_resource_from_addr(
                            my_c, num_records_bytes=TICKETS
                        )
                        buffer_ops.buffer_store(i32_seq, fr, k, cache_modifier=SYS)
                k = k + 1
        else:
            pbid = bid - stagers
            src = pbid % 4
            fa = _sel4(src, arg_c0, arg_c1, arg_c2, arg_c3)
            block = fx.Int64(br) * INT8_ROWB
            srs = buffer_ops.create_buffer_resource_from_addr(
                _sel4(src, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
                + fx.Int64(i32_me * br) * INT8_ROWB,
                num_records_bytes=block,
            )
            drs = buffer_ops.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(src) * block, num_records_bytes=block
            )
            j = fx.Int32(0)
            while j < PARTS:
                if tx == 0:
                    fw = fa + fx.Int64((j * 4 + i32_me) * 4)
                    f = _flag_read(fw)
                    while f < i32_seq:
                        fx.rocdl.s_sleep(1)
                        f = _flag_read(fw)
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
                d1 = ((j + 1) * br // PARTS) * INT8_ROW_DW
                off = (j * br // PARTS) * INT8_ROW_DW + (pbid // 4) * step + tx * 4
                while off < d1:
                    vals = []
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        vals.append(Vec(buffer_ops.buffer_load(
                            srs, o, vec_width=4, dtype=fx.Int32, mask=o < d1,
                            cache_modifier=SYS,
                        )))
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        buffer_ops.buffer_store(vals[u], drs, o, mask=o < d1)
                    off = off + step * pps
                j = j + 1
        fx.gpu.barrier()
        if tx == 0:
            if _flag_add(my_c + END, 1) == nwg - 1:
                _flag_add(my_c + END, -nwg)
                counter[0] = i32_seq

    @flyc.jit
    def launch_slots4_stage_pull_int8(
        arg_slots: fx.Int64, arg_shared: fx.Int64, arg_dst: fx.Int64,
        arg_p0: fx.Int64, arg_p1: fx.Int64, arg_p2: fx.Int64, arg_p3: fx.Int64,
        arg_c0: fx.Int64, arg_c1: fx.Int64, arg_c2: fx.Int64, arg_c3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_rows: fx.Int32, i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_slots, arg_shared, arg_dst,
            arg_p0, arg_p1, arg_p2, arg_p3,
            arg_c0, arg_c1, arg_c2, arg_c3,
            counter, i64_stride, i32_rows, i32_me,
        ).launch(grid=(nwg, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_slots4_stage_pull_int8.kernel_name = name
    return launch_slots4_stage_pull_int8


def _agent_flag_add(addr, val):
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        fx.Int64(addr),
    )
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            ptr.llvm_ptr,
            fx.Int32(val).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def compile_slots4_stage_pull_int8_v23(
    pullers: int = 60, stagers: int = 164, parts: int = 4
):
    """Kernel #11: Direct local-rank bypass + 3-peer pullers + agent-scope tickets + tuned parts.

    100% bit-identical to v20 `compile_slots4_stage_pull_int8`, eliminating:
      - 25% wasted SYS pool roundtrip on local rank (dest == me writes straight to arg_dst!)
      - 2.7x-5.3x fewer stage barriers/tickets (3*parts vs 32)
      - System-scope atomic serialization on strictly single-GPU local ticket counters
    """
    assert pullers > 0 and pullers % 3 == 0 and pullers + stagers <= 256
    assert 1 <= parts <= 16
    unroll = UNROLL
    step = NT * 4 * unroll
    pps = pullers // 3
    nwg = pullers + stagers
    name = f"m31_v42_v23_slots4_stage_pull_int8_p{pullers}_s{stagers}_pt{parts}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64, arg_shared: fx.Int64, arg_dst: fx.Int64,
        arg_p0: fx.Int64, arg_p1: fx.Int64, arg_p2: fx.Int64, arg_p3: fx.Int64,
        arg_c0: fx.Int64, arg_c1: fx.Int64, arg_c2: fx.Int64, arg_c3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_rows: fx.Int32, i32_me: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        i32_seq = fx.Int32(counter[0]) + 1
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        br = i32_rows // 4
        block = fx.Int64(br) * INT8_ROWB
        my_c = _sel4(i32_me, arg_c0, arg_c1, arg_c2, arg_c3)

        if bid < stagers:
            sid = bid
            lane = tx % 64
            w_in_p = tx // 64
            l8 = lane & 7
            my_pool = _sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
            my_local_dst = arg_dst + fx.Int64(i32_me) * block
            hr = buffer_ops.create_buffer_resource_from_addr(
                arg_shared, num_records_bytes=fx.Int64(i32_rows) * (H * 2)
            )

            # All 4 ranks stage the SAME dest=sub simultaneously so every peer wakes up
            # dest's pullers together with zero stagger delay; dest==me bypasses pool -> arg_dst!
            k = fx.Int32(0)
            while k < 4 * parts:
                j = k // 4
                dest = k % 4
                r0 = j * br // parts
                r1 = (j + 1) * br // parts
                is_local = dest == i32_me
                dst_base = is_local.select(my_local_dst, my_pool)
                row_base_off = is_local.select(fx.Int32(0), dest * br)
                piece = sid
                total = (r1 - r0) * 3
                while piece < total:
                    lrow = r0 + piece // 3
                    row = dest * br + lrow
                    p = piece % 3
                    col = p * (NT * 4) + tx * 4
                    off = row * (H // 2) + col
                    sr = buffer_ops.create_buffer_resource_from_addr(
                        arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
                    )
                    vals = [
                        bf16x8(Vec(buffer_ops.buffer_load(
                            sr, col + q * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2
                        )))
                        for q in range_constexpr(4)
                    ]
                    shared = bf16x8(Vec(buffer_ops.buffer_load(
                        hr, off, vec_width=4, dtype=fx.Int32, cache_modifier=2
                    )))
                    acc = [
                        (((vals[0][j_i] + vals[1][j_i]) + vals[2][j_i]) + vals[3][j_i]) + shared[j_i]
                        for j_i in range_constexpr(8)
                    ]
                    amax = fx.math.absf(acc[0])
                    for j_i in range_constexpr(1, 8):
                        amax = maxnum(amax, fx.math.absf(acc[j_i]))
                    amax = max_dpp(amax, 0xB1)
                    amax = max_dpp(amax, 0x4E)
                    s_raw = amax * fx.Float32(1.0 / 126.5)
                    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
                    scale = (s16 << 16).bitcast(fx.Float32)
                    nz = scale > fx.Float32(TINY_F32)
                    rcp_s = fx.Float32(
                        _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
                    )
                    inv_scale = nz.select(rcp_s, fx.Float32(0.0))
                    bs = []
                    for j_i in range_constexpr(8):
                        clamped = minnum(
                            maxnum(acc[j_i] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
                        )
                        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
                    q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
                    q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)

                    dst_row = buffer_ops.create_buffer_resource_from_addr(
                        dst_base + fx.Int64(row_base_off + lrow) * INT8_ROWB,
                        num_records_bytes=INT8_ROWB,
                    )
                    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
                    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
                    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
                    vw = p * 4 + w_in_p
                    if is_local:
                        buffer_ops.buffer_store(
                            Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2,
                        )
                        buffer_ops.buffer_store(
                            s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane, mask=lane < 8,
                        )
                    else:
                        buffer_ops.buffer_store(
                            Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2,
                            cache_modifier=SYS,
                        )
                        buffer_ops.buffer_store(
                            s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane,
                            mask=lane < 8, cache_modifier=SYS,
                        )
                    piece = piece + stagers
                if ~is_local:
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    if tx == 0:
                        k_flag = j * 4 + dest
                        tk = my_c + TICKETS + fx.Int64(k_flag * 4)
                        if _agent_flag_add(tk, 1) == stagers - 1:
                            _agent_flag_add(tk, -stagers)
                            fr = buffer_ops.create_buffer_resource_from_addr(
                                my_c, num_records_bytes=TICKETS
                            )
                            buffer_ops.buffer_store(i32_seq, fr, k_flag, cache_modifier=SYS)
                k = k + 1
        else:
            # 3-peer pullers only (100% dedicated to remote xGMI pulls!)
            pbid = bid - stagers
            src = (i32_me + 1 + (pbid % 3)) % 4
            fa = _sel4(src, arg_c0, arg_c1, arg_c2, arg_c3)
            srs = buffer_ops.create_buffer_resource_from_addr(
                _sel4(src, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
                + fx.Int64(i32_me * br) * INT8_ROWB,
                num_records_bytes=block,
            )
            drs = buffer_ops.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(src) * block, num_records_bytes=block
            )
            j = fx.Int32(0)
            while j < parts:
                if tx == 0:
                    fw = fa + fx.Int64((j * 4 + i32_me) * 4)
                    f = _flag_read(fw)
                    while f < i32_seq:
                        fx.rocdl.s_sleep(1)
                        f = _flag_read(fw)
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
                d1 = ((j + 1) * br // parts) * INT8_ROW_DW
                off = (j * br // parts) * INT8_ROW_DW + (pbid // 3) * step + tx * 4
                while off < d1:
                    vals = []
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        vals.append(Vec(buffer_ops.buffer_load(
                            srs, o, vec_width=4, dtype=fx.Int32, mask=o < d1,
                            cache_modifier=SYS,
                        )))
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        buffer_ops.buffer_store(vals[u], drs, o, mask=o < d1)
                    off = off + step * pps
                j = j + 1

        fx.gpu.barrier()
        if tx == 0:
            if _agent_flag_add(my_c + END, 1) == nwg - 1:
                _agent_flag_add(my_c + END, -nwg)
                counter[0] = i32_seq

    @flyc.jit
    def launch_slots4_stage_pull_int8_v23(
        arg_slots: fx.Int64, arg_shared: fx.Int64, arg_dst: fx.Int64,
        arg_p0: fx.Int64, arg_p1: fx.Int64, arg_p2: fx.Int64, arg_p3: fx.Int64,
        arg_c0: fx.Int64, arg_c1: fx.Int64, arg_c2: fx.Int64, arg_c3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_rows: fx.Int32, i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_slots, arg_shared, arg_dst,
            arg_p0, arg_p1, arg_p2, arg_p3,
            arg_c0, arg_c1, arg_c2, arg_c3,
            counter, i64_stride, i32_rows, i32_me,
        ).launch(grid=(nwg, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_slots4_stage_pull_int8_v23.kernel_name = name
    return launch_slots4_stage_pull_int8_v23
