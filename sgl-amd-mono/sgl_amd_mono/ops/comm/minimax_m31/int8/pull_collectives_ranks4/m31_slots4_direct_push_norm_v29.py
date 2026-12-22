# SPDX-License-Identifier: Apache-2.0
"""V29 Pure-FlyDSL 1-Launch Direct-Push INT8-b32 Slots4 Combine + Reduce-Scatter + Add-RMSNorm + MXFP8 Quant.

Eliminates:
  - Separate puller WGs and all 32 sequential stage/pull chunk barriers
  - Staging buffer allocation & 2-hop HBM copy (26-213 MB/layer x 56 layers)
  - 8-byte SYS stores -> 16-byte coalesced dwordx4 SYS direct-push over xGMI
  - Local rank combine overlapped with remote peer xGMI arrival
  - Separate sum4_ptrs_int8_add_rmsnorm_mxfp8 launch (fused into Phase 2, 384 threads = 6 active waves)

100% bit-exact vs `compile_slots4_stage_pull_int8` + `compile_sum4_ptrs_int8_add_rmsnorm_mxfp8`.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.add_rmsnorm_mxfp8 import (
    _set_fp16_ovfl,
)
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import (
    PRELOAD_HINTS,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    wave_sum_lane63,
)

from .kernel import SYS, _flag_read, _global_i32_ptr, _sel4
from .m31_slots4_stage_pull_int8_v20 import (
    END,
    H,
    INT8_ROWB,
    MAGIC_RNE,
    Q_DW,
    TICKETS,
    TINY_F32,
    _agent_flag_add,
)
from .sum4_add_rmsnorm_mxfp8 import (
    _INT8_BIAS,
    _INT8_Q_DW,
    _INT8_ROWB,
    _INT8_SIGN_XOR,
    _tail_rowq,
)

NW_DP = 6       # 384 threads = exact 16 cols/thread across H=6144 (0 idle waves)
NT_DP = 64 * NW_DP
# Disjoint slice of chunk_flags (FLAG_BYTES=4096), never colliding with stage_pull [0..1027]:
DP_FLAGS_OFF = 2048   # 4x int32 peer arrival seqs [2048..2063]
DP_TICKET_OFF = 2112  # int32 Phase 1A completion counter
DP_READY_OFF = 2176   # int32 intra-GPU all-peers-ready broadcast
DP_END_OFF = 2240     # int32 kernel completion counter -> counter[0] = i32_seq
SC1 = 1               # device-coherent across all 8 XCDs, MALL-cached


def _flag_store_agent(addr, val):
    fr = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=4)
    buffer_ops.buffer_store(fx.Int32(val), fr, fx.Int32(0), cache_modifier=SYS)


def _flag_read_agent(addr):
    return fx.Int32(
        _llvm.LoadOp(
            T.i32,
            _global_i32_ptr(addr).llvm_ptr,
            alignment=4,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        ).result
    )


@flyc.jit
def _load_rank_slab(xr, tx, sc_off, m_sc, is_local):
    qv = Vec.from_elements([fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32)
    sdw = fx.Int32(0)
    if is_local:
        qv = Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=0))
        sdw = fx.Int32(
            buffer_ops.buffer_load(xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=0)
        )
    else:
        qv = Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=SYS))
        sdw = fx.Int32(
            buffer_ops.buffer_load(xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=SYS)
        )
    return qv, sdw


def _quant_push_row(arg_slots, hr, dst_row_addr, row, tx, lane, wave, store_cm: int, has_shared: bool = True):
    """Combine 4 MoE slots (+ optional shared) for one full H=6144 row, quantize INT8-b32, store 16B dwordx4 + scales."""
    sr = buffer_ops.create_buffer_resource_from_addr(
        arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
    )
    col0 = tx * 8  # 16 bf16 = 8 dwords per thread
    row_sh_off = row * (H // 2) + col0
    acc = []
    for v in range_constexpr(2):
        c_v = col0 + v * 4
        v0 = bf16x8(Vec(buffer_ops.buffer_load(sr, c_v + 0 * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2)))
        v1 = bf16x8(Vec(buffer_ops.buffer_load(sr, c_v + 1 * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2)))
        v2 = bf16x8(Vec(buffer_ops.buffer_load(sr, c_v + 2 * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2)))
        v3 = bf16x8(Vec(buffer_ops.buffer_load(sr, c_v + 3 * (H // 2), vec_width=4, dtype=fx.Int32, cache_modifier=2)))
        if const_expr(has_shared):
            sh_v = bf16x8(
                Vec(buffer_ops.buffer_load(hr, row_sh_off + v * 4, vec_width=4, dtype=fx.Int32, cache_modifier=2))
            )
            for j in range_constexpr(8):
                acc.append((((v0[j] + v1[j]) + v2[j]) + v3[j]) + sh_v[j])
        else:
            for j in range_constexpr(8):
                acc.append(((v0[j] + v1[j]) + v2[j]) + v3[j])

    amax = fx.math.absf(acc[0])
    for j in range_constexpr(1, 16):
        amax = maxnum(amax, fx.math.absf(acc[j]))
    # Pair of adjacent lanes holds 32 elements = 1 INT8 scale block
    amax = max_dpp(amax, 0xB1)
    s_raw = amax * fx.Float32(1.0 / 126.5)
    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
    scale = (s16 << 16).bitcast(fx.Float32)
    nz = scale > fx.Float32(TINY_F32)
    rcp_s = fx.Float32(_rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32)))))
    inv_scale = nz.select(rcp_s, fx.Float32(0.0))

    bs = []
    for j in range_constexpr(16):
        clamped = minnum(maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0))
        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
    qs = [
        bs[4 * d] | (bs[4 * d + 1] << 8) | (bs[4 * d + 2] << 16) | (bs[4 * d + 3] << 24)
        for d in range_constexpr(4)
    ]

    dst_r = buffer_ops.create_buffer_resource_from_addr(dst_row_addr, num_records_bytes=INT8_ROWB)
    buffer_ops.buffer_store(
        Vec.from_elements(qs, fx.Int32), dst_r, tx * 4, cache_modifier=store_cm
    )
    # 32 blocks per wave -> 16 dwords packed by lanes 0..15
    l_s = lane & 15
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l_s * 4) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l_s * 4 + 2) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    buffer_ops.buffer_store(
        s_dw, dst_r, fx.Int32(Q_DW) + wave * 16 + lane, mask=lane < 16, cache_modifier=store_cm
    )


def compile_slots4_direct_push_norm_v29(nwg: int = 224, has_shared_local: bool = False):
    assert 32 <= nwg <= 256
    _sl = "_sl" if has_shared_local else ""
    name = f"m31_v43_slots4_direct_push_norm_int8{_sl}_w{nwg}_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW_DP]

    @flyc.kernel(name=name, known_block_size=[NT_DP, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))

        i32_seq = fx.Int32(counter[0]) + 1
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        br = i32_rows // 4
        block = fx.Int64(br) * INT8_ROWB
        my_pool = _sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
        my_c = _sel4(i32_me, arg_c0, arg_c1, arg_c2, arg_c3)
        hr = (
            None
            if has_shared_local
            else buffer_ops.create_buffer_resource_from_addr(
                arg_shared, num_records_bytes=fx.Int64(i32_rows) * (H * 2)
            )
        )

        # ---- Phase 1A: Direct-push remote destinations (all 3 xGMI links interleaved!) ----
        remote_total = br * 3
        idx = bid
        while idx < remote_total:
            d_off = idx % 3
            lrow = idx // 3
            dest = (i32_me + 1 + d_off) % 4
            row = dest * br + lrow
            peer_pool = _sel4(dest, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
            dst_addr = peer_pool + fx.Int64(i32_me) * block + fx.Int64(lrow) * INT8_ROWB
            _quant_push_row(arg_slots, hr, dst_addr, row, tx, lane, wave, SYS, has_shared=not has_shared_local)
            idx = idx + nwg

        # Flush all xGMI SYS writes from this WG, then publish sequence to all 3 peers once all WGs finish.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            tk = my_c + DP_TICKET_OFF
            if _agent_flag_add(tk, 1) == nwg - 1:
                _agent_flag_add(tk, -nwg)
                for r_off in range_constexpr(1, 4):
                    peer = (i32_me + r_off) % 4
                    pc = _sel4(peer, arg_c0, arg_c1, arg_c2, arg_c3) + DP_FLAGS_OFF
                    fr = buffer_ops.create_buffer_resource_from_addr(pc, num_records_bytes=16)
                    buffer_ops.buffer_store(i32_seq, fr, i32_me, cache_modifier=SYS)

        # ---- Phase 1B: Local rank combine (overlapped with remote peers' xGMI tail!) ----
        my_local_pool = my_pool + fx.Int64(i32_me) * block
        lrow = bid
        while lrow < br:
            row = i32_me * br + lrow
            dst_addr = my_local_pool + fx.Int64(lrow) * INT8_ROWB
            _quant_push_row(arg_slots, hr, dst_addr, row, tx, lane, wave, 0, has_shared=not has_shared_local)
            lrow = lrow + nwg

        # ---- Single Cross-GPU Synchronization Barrier ----
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            if bid == 0:
                for r_off in range_constexpr(1, 4):
                    peer = (i32_me + r_off) % 4
                    fw = my_c + DP_FLAGS_OFF + fx.Int64(peer * 4)
                    f = _flag_read(fw)
                    while f < i32_seq:
                        fx.rocdl.s_sleep(1)
                        f = _flag_read(fw)
                _flag_store_agent(my_c + DP_READY_OFF, i32_seq)
            else:
                rf = _flag_read_agent(my_c + DP_READY_OFF)
                while rf < i32_seq:
                    fx.rocdl.s_sleep(1)
                    rf = _flag_read_agent(my_c + DP_READY_OFF)
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

        # ---- Phase 2: Fused Sum4-INT8 + Residual + Gemma RMSNorm + MXFP8 Quant ----
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        nb_row = H * 2
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb_row)
        wv = bf16x8(Vec(buffer_ops.buffer_load(wr, tx * 8, vec_width=4, dtype=fx.Int32))) + bf16x8(
            Vec(buffer_ops.buffer_load(wr, tx * 8 + 4, vec_width=4, dtype=fx.Int32))
        )
        qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
        sr_out = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
        srcs = (
            my_pool,
            my_pool + block,
            my_pool + fx.Int64(2) * block,
            my_pool + fx.Int64(3) * block,
        )
        m_sc = lane < 16
        sc_off = fx.Int32(_INT8_Q_DW) + wave * 16 + lane
        bperm_addr = (lane // 4) * 4
        even_grp = ((lane // 2) & 1) == 0
        always_true = tx < NT_DP

        lrow = bid
        while lrow < br:
            row_off = fx.Int64(lrow) * _INT8_ROWB
            rr = buffer_ops.create_buffer_resource_from_addr(
                arg_r + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
            )
            resr = buffer_ops.create_buffer_resource_from_addr(
                arg_res + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
            )
            rv = bf16x8(Vec(buffer_ops.buffer_load(rr, tx * 8, vec_width=4, dtype=fx.Int32))) + bf16x8(
                Vec(buffer_ops.buffer_load(rr, tx * 8 + 4, vec_width=4, dtype=fx.Int32))
            )
            # Load all 4 rank slabs (cm=0 L1/L2 hit for local rank written by same WG in Ph1B; SYS for peer xGMI)
            qvs, sdws = [], []
            for rank in range_constexpr(4):
                xr = buffer_ops.create_buffer_resource_from_addr(
                    srcs[rank] + row_off, num_records_bytes=_INT8_ROWB
                )
                qv_r, sdw_r = _load_rank_slab(xr, tx, sc_off, m_sc, i32_me == rank)
                qvs.append(qv_r)
                sdws.append(sdw_r)
            acc = [fx.Float32(0.0)] * 16
            for rank in range_constexpr(4):
                w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, bperm_addr, sdws[rank]))
                s16 = even_grp.select(w_sc & 0xFFFF, (w_sc >> 16) & 0xFFFF)
                scale = (s16 << 16).bitcast(fx.Float32)
                qv = qvs[rank]
                for d in range_constexpr(4):
                    u = fx.Int32(qv[d]) ^ fx.Int32(_INT8_SIGN_XOR)
                    for i in range_constexpr(4):
                        b = (u >> (8 * i)) & 0xFF
                        kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(_INT8_BIAS)
                        acc[d * 4 + i] = fx.Float32(fx.math.fma(kf, scale, acc[d * 4 + i]))
            packed = [pk_bf16(acc[2 * i], acc[2 * i + 1]) for i in range_constexpr(8)]
            xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
            if const_expr(has_shared_local):
                shr = buffer_ops.create_buffer_resource_from_addr(
                    arg_shared + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
                )
                shv = bf16x8(Vec(buffer_ops.buffer_load(shr, tx * 8, vec_width=4, dtype=fx.Int32))) + bf16x8(
                    Vec(buffer_ops.buffer_load(shr, tx * 8 + 4, vec_width=4, dtype=fx.Int32))
                )
                s = [(xv[i] + shv[i]) + rv[i] for i in range_constexpr(16)]
            else:
                s = [xv[i] + rv[i] for i in range_constexpr(16)]
            res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
            for v in range_constexpr(2):
                buffer_ops.buffer_store(
                    Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
                    resr,
                    tx * 8 + v * 4,
                )
            fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
            e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
            o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
            ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
            acc2 = wave_sum_lane63(ssq)
            if lane == 63:
                part[wave] = acc2
            fx.gpu.barrier()
            p0 = fx.Float32(part[0])
            p1 = fx.Float32(part[1])
            p2 = fx.Float32(part[2])
            p3 = fx.Float32(part[3])
            p4 = fx.Float32(part[4])
            p5 = fx.Float32(part[5])
            # Exact _block_sum order ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)) with w6=w7=0.0
            tot_ssq = ((p0 + p4) + p2) + ((p1 + p5) + p3)
            rstd = rsqrt_rn(tot_ssq, i32_eps.bitcast(fx.Float32))
            _tail_rowq(tx, lrow, lane, s, wv, rstd, always_true, qr, sr_out)
            fx.gpu.barrier()
            lrow = lrow + nwg

        if tx == 0:
            if _agent_flag_add(my_c + DP_END_OFF, 1) == nwg - 1:
                _agent_flag_add(my_c + DP_END_OFF, -nwg)
                counter[0] = i32_seq

    @flyc.jit
    def launch_slots4_direct_push_norm_v29(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_slots, arg_shared, arg_r, arg_w, arg_res, arg_q, arg_s,
            arg_p0, arg_p1, arg_p2, arg_p3,
            arg_c0, arg_c1, arg_c2, arg_c3,
            counter, i64_stride, i64_q_bytes, i64_s_bytes,
            i32_rows, i32_me, i32_eps,
        ).launch(grid=(nwg, 1, 1), block=(NT_DP, 1, 1), stream=stream)

    launch_slots4_direct_push_norm_v29.kernel_name = name
    launch_slots4_direct_push_norm_v29.compile_hints = PRELOAD_HINTS
    return launch_slots4_direct_push_norm_v29
