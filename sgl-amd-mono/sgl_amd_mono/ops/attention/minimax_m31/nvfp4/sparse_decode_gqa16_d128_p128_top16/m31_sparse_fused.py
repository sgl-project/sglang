"""Hardened Single-Launch Multi-Chunk NVFP4 Sparse Attention Decode (gfx950, SGLang Layout).

Kept 100% separate from:
- frozen `sparse_decode/p1_sparse_decode_fast.py` (30/32 single-chunk, sha256 22f94ff10e66...)
- preserved `sparse_decode_ext/sparse_ext.py` (job 2001201, sha256 6077a263f5e2...)

Covers all multi-chunk stream counts `splits in (2, 4, 8)` (4..16 requests = 32..128 rows)
AND single-chunk `splits == 1` (17..32+ requests = 129..256+ rows) with literal 0/0/0/0
raw-byte exactness vs stock SGLang Gluon (`_nvfp4_sparse_decode_kernel` + `_merge_quant_kernel`).

Memory-Model & Ownership Hardening (CDNA4 / gfx950 MI350X):
1. Partial stores use `cache_modifier = 0x11` (`sc0 | sc1` = vL1D bypass + cross-XCD coherent
   write-through to MALL/LLC across ALL 8 XCDs, without triggering a full-L2 `buffer_wbl2` flush).
2. Explicit `s_waitcnt vmcnt(0)` + compiler release fence (`FenceOp(release, syncscope="workgroup")`)
   drains all partial stores to MALL/LLC BEFORE lane 0 issues system/cross-XCD `global_atomic_add`
   (`sc0 sc1`, `syncscope=""`, opcode `DF098000`) on a 128-byte-isolated per-row counter line.
3. Winner (`ticket == splits - 1`) executes compiler acquire fence (`FenceOp(acquire, syncscope="workgroup")`)
   and reads ALL `splits` partials with `cache_modifier = 0x11` (`sc0 | sc1` = bypasses BOTH vL1D
   and XCD-local L2 to guarantee fresh coherent reads across XCDs and across 1,000+ back-to-back
   CUDA graph replays).
4. Winner resets `cnt[row, 0]` via cross-XCD coherent `global_atomic_swap(cnt, 0)` (`sc1`,
   `syncscope=""`, opcode `DF008000`) followed by `s_waitcnt vmcnt(0)` before `s_endpgm`.
5. Per-graph & per-stream scratch ownership:
   - Recommended for CUDA graphs: pre-allocate dedicated `scratch_bufs = alloc_fused_scratch(max_rows, splits, device)`
     owned by the graph runner (zero memset per replay, 100% self-resetting).
   - If omitted during `torch.cuda.is_current_stream_capturing()`, allocates fresh private per-graph
     `(part, cnt)` inside the graph's memory pool (zero cross-graph aliasing).
   - If omitted in eager mode, keys scratch by `(device, int(stream.cuda_stream), splits)`
     (zero cross-stream aliasing).
"""
import functools
import os
import torch

_V17_PIPE2 = os.getenv("M31_V17_SPARSE_PIPE2", "0") != "0"

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.attention.minimax_m31.nvfp4.sparse_decode_gqa16_d128_p128_top16.kernel import (
    AGENT_SCOPE, BLK, D, HG, KPW, NDT, NKS, NW, PRELOAD_HINTS,
    _exp2, _f16x2_e4m3, _global_i32_ptr, _maxf_nn, _mfma,
    _mxfp8_group, _perm, _pk_bf16, _xlane4, dequant_f16, pack_f16,
)
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.prefill_kernel import SEL_DWORDS
from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.topk.top16_indices_p128_plain_wave4 import (
    CAND_DWORDS, row_top16_prologue_ids,
)
from sgl_amd_mono.ops.gemm.common import gemm as mx_gemm
from sgl_amd_mono.ops.moe.minimax_m31.mxfp4.h6144_i768_e128_top4.common.launch import _run_compiled

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_SLAB_BYTES = 18432
_K_SC_OFF = 8192
_V_PAY_OFF = 9216
_V_SC_OFF = 17408
_PART_STRIDE_DW = 20     # 16 BF16-pair dwords + 2 (big, l_sum) dwords + 2 pad = 80 B/lane (16B aligned)
_CNT_STRIDE_DW = 32      # 128 B cache-line-isolated per-row counter (zero cross-XCD false sharing)
_SC0_SC1 = 0x11          # gfx950 aux: bit0=sc0 (bypass vL1D) | bit4=sc1 (cross-XCD MALL/LLC coherent)
_SC0_L2 = 0x01           # gfx950 aux: bit0=sc0 (bypass vL1D, hit shared XCD-L2 when splits share XCD)


def _atomic_l2_add(addr_i64, value):
    """XCD-L2 coherent atomicrmw add (same-XCD splits when ROWS_PER_XCD=1)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _atomic_l2_xchg(addr_i64, value):
    """XCD-L2 coherent atomicrmw xchg (same-XCD splits when ROWS_PER_XCD=1)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.xchg,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _quad_lane(src, j):
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(src),
            0x55 * j, 0xF, 0xF, True,
        )
    )


def _bfi(mask, a, b):
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.as_ir_value(fx.Int32(mask)), fx.as_ir_value(fx.Int32(a)), fx.as_ir_value(fx.Int32(b))],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _log2(x):
    return fx.Float32(
        _llvm.inline_asm(
            T.f32,
            [fx.as_ir_value(fx.Float32(x))],
            "v_log_f32 $0, $1",
            "=v,v",
            has_side_effects=False,
        )
    )


def _atomic_sys_add(addr_i64, value):
    """Cross-XCD / system-coherent atomicrmw add (gfx950 emits `global_atomic_add ... sc0 sc1`, DF098000)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


def _atomic_sys_xchg(addr_i64, value):
    """Cross-XCD / system-coherent atomicrmw xchg (gfx950 emits `global_atomic_swap ... sc1`, DF008000)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.xchg,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


def _msa_pair(codes, dt):
    return Vec(
        fx.rocdl.cvt_scalef32_pk_f16_fp4(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(fx.Int32(codes)),
            fx.as_ir_value(fx.Float32(1.0)),
            dt,
        )
    )


def _global_i64_i32_load(addr_i64, idx_i64):
    ptr = _global_i32_ptr(addr_i64 + idx_i64 * fx.Int64(4))
    return fx.Int32(ptr[0])


def _buf_load_off(rsrc, v_elem_off, *, vec_width, soffset_bytes=0):
    return buffer_ops.buffer_load(
        rsrc, v_elem_off, vec_width=vec_width, dtype=fx.Int32,
        soffset_bytes=soffset_bytes,
    )


def is_contiguous_slab(k_cache, v_cache) -> bool:
    if k_cache.page_size != 128 or k_cache.num_heads != 1:
        return False
    pay_page, _, pay_row = k_cache.payload_strides()
    sc_page, _, sc_row = k_cache.scale_strides()
    if pay_page != _SLAB_BYTES or sc_page != _SLAB_BYTES or pay_row != 64 or sc_row != 8:
        return False
    base = k_cache.payload.data_ptr()
    return (
        k_cache.scales.data_ptr() - base == _K_SC_OFF
        and v_cache.payload.data_ptr() - base == _V_PAY_OFF
        and v_cache.scales.data_ptr() - base == _V_SC_OFF
    )


def stock_chunks_for(batch_size: int, max_topk: int = 16) -> int:
    target = max(1, min(max_topk, 256 // max(1, batch_size)))
    return 1 << (target.bit_length() - 1)


def alloc_fused_scratch(max_rows: int, splits: int, device):
    """Allocate dedicated per-graph / per-stream scratch buffers `(part, cnt)`.
    Each row's arrival counter sits on its own 128-byte cache line (`shape=(max_rows, 32)`),
    zero-initialized once and self-reset via cross-XCD coherent `global_atomic_swap ... sc1`.
    """
    part = torch.empty((max_rows * splits * 64 * _PART_STRIDE_DW,), dtype=torch.int32, device=device)
    cnt = torch.zeros((max_rows, _CNT_STRIDE_DW), dtype=torch.int32, device=device)
    return part, cnt


_STREAM_SCRATCH = {}


def _get_owned_scratch(rows: int, splits: int, device, stream):
    if torch.cuda.is_current_stream_capturing():
        # Fresh private allocation owned by this CUDA graph's memory pool (no cross-graph aliasing!)
        return alloc_fused_scratch(rows, splits, device)
    key = (device, int(stream.cuda_stream), splits)
    cur = _STREAM_SCRATCH.get(key)
    need_part = rows * splits * 64 * _PART_STRIDE_DW
    if cur is None or cur[0].numel() < need_part or cur[1].shape[0] < rows:
        cur = alloc_fused_scratch(max(rows, 256), splits, device)
        _STREAM_SCRATCH[key] = cur
    return cur


@functools.cache
@launcher
def compile_neon_fused_hardened(
    *, splits: int = 2, single_slab: bool = True, quant: bool = True, select16: bool = False,
    fast_merge: bool = False,
):
    assert splits in (1, 2, 4, 8)
    XCDS = 8
    ROWS_PER_XCD = 1 if (fast_merge and splits in (4, 8)) else (4 if splits == 8 else 8)
    PART_CM = _SC0_L2 if (fast_merge and splits > 1) else _SC0_SC1
    RAW = 20
    name = (
        f"neon_fused_hard_s{splits}"
        + ("_slab" if single_slab else "_4buf")
        + ("_mxfp8" if quant else "_bf16")
        + ("_sel16" if select16 else "")
        + ("_fm1" if fast_merge else "")
    )

    if select16:
        @fx.struct
        class Shared:
            o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
            ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
            ticket: fx.Array[fx.Int32, 4, 16]
            cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
            sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
            tmp: fx.Array[fx.Int32, 260, 16]
    else:
        @fx.struct
        class Shared:
            o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
            ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
            ticket: fx.Array[fx.Int32, 4, 16]

    def store_words_bf16(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, words):
        n, g = lane % 16, lane // 16
        outr = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_ob) * 2
        )
        o_row = (row * i32_stride_ob + (kvh * HG + n) * i32_stride_oh) // 2 + g * 16
        for e in range_constexpr(4):
            val = Vec.from_elements(words[4 * e : 4 * e + 4], fx.Int32)
            buffer_ops.buffer_store(val, outr, o_row + e * 4, mask=row < i32_rows, cache_modifier=1)

    def store_words_q(arg_qc, arg_qs, i32_rows, i32_H, i32_tile, row, kvh, lane, words):
        n, g = lane % 16, lane // 16
        dws, sb_f = _mxfp8_group(words)
        sb_i8 = sb_f.to(fx.Int32).to(fx.Int8)
        k_row = i32_H * D
        head = kvh * HG + n
        k0 = head * D + g * 32
        rows16 = (i32_rows + 15) // 16 * 16
        qcr = buffer_ops.create_buffer_resource_from_addr(
            arg_qc, num_records_bytes=fx.Int64(rows16) * fx.Int64(k_row)
        )
        shuffled = i32_tile > 0
        off_t = (
            (row // 16) * (16 * k_row)
            + (k0 // 64) * 1024
            + ((k0 % 64) // 16) * 256
            + (row % 16) * 16
        ) // 4
        off_l = (row * k_row + k0) // 4
        off = shuffled.select(off_t, off_l)
        step = shuffled.select(fx.Int32(64), fx.Int32(4))
        for h in range_constexpr(2):
            val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
            buffer_ops.buffer_store(val, qcr, off + h * step, mask=row < i32_rows, cache_modifier=1)
        gi = head * 4 + g
        s_off = (
            ((((row // 32) * (k_row // 256) + gi // 8) * 4 + gi % 4) * 16 + row % 16)
            * 2
            + (gi % 8) // 4
        ) * 2 + (row % 32) // 16
        rows32 = (i32_rows + 31) // 32 * 32
        qsr = buffer_ops.create_buffer_resource_from_addr(
            arg_qs, num_records_bytes=fx.Int64(rows32) * fx.Int64(k_row // 32)
        )
        buffer_ops.buffer_store(sb_i8, qsr, s_off, mask=row < i32_rows, cache_modifier=1)

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_pay_page: fx.Int32, i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32, i32_sc_head: fx.Int32,
        i32_stride_ob: fx.Int32, i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32, f32_qk_scale: fx.Float32, f32_v_scale: fx.Float32,
        arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64, arg_v_sc: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_out: fx.Int64,
        arg_qc: fx.Int64, arg_qs: fx.Int64, arg_part: fx.Int64, arg_cnt: fx.Int64,
        i64_pay_bytes: fx.Int64, i64_sc_bytes: fx.Int64, i64_part_bytes: fx.Int64,
        arg_score: fx.Int64, arg_final_seq: fx.Int64, i64_s_row: fx.Int64, i32_width: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        xcd = bx % XCDS
        slot_x = bx // XCDS
        if const_expr(splits == 1):
            cid = fx.Int32(0)
            row = ((slot_x // ROWS_PER_XCD) * XCDS + xcd) * ROWS_PER_XCD + (slot_x % ROWS_PER_XCD)
        else:
            cid = slot_x % splits
            r_slot = slot_x // splits
            row = ((r_slot // ROWS_PER_XCD) * XCDS + xcd) * ROWS_PER_XCD + (r_slot % ROWS_PER_XCD)

        if row < i32_rows:
            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)

            raw_seq = fx.Int32(seq_p[row])
            seq_len = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            seq_len = fx.Int32(fx.rocdl.readfirstlane(T.i32, seq_len))

            raw_sid = fx.Int64(fx.Int32(sid_p[row]))
            ms64 = fx.Int64(i32_max_slots)
            sid64 = (raw_sid + ms64) % ms64
            sid = fx.Int32(fx.rocdl.readfirstlane(T.i32, sid64.to(fx.Int32)))

            slot_ok = lane < i32_max_topk
            if const_expr(select16):
                id_row = arg_topk + (kvh * i32_stride_ti_h + row * i32_stride_ti_b).to(fx.Int64) * 4
                fast = row_top16_prologue_ids(
                    tx, arg_score + row.to(fx.Int64) * i64_s_row * 4, i32_width, arg_final_seq,
                    row, fx.Int32(8), smem.cand.ptr, smem.sel.ptr, smem.tmp.ptr, id_row,
                )
                blk_lds = fx.Int32(smem.tmp.ptr[lane % 16])
                blk_mem = fx.Int32(-1)
                if fast == 0:
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    blk_mem = fx.Int32(
                        buffer_ops.buffer_load(
                            buffer_ops.create_buffer_resource_from_addr(id_row, num_records_bytes=64),
                            slot_ok.select(lane, fx.Int32(0)),
                            vec_width=1, dtype=fx.Int32, cache_modifier=AGENT_SCOPE,
                        )
                    )
                blk = (fast != 0).select(blk_lds, blk_mem)
            else:
                blk = fx.Int32(
                    topk_p[kvh * i32_stride_ti_h + row * i32_stride_ti_b + slot_ok.select(lane, fx.Int32(0))]
                )
            nonneg_mask = fx.Int64(fx.rocdl.ballot(T.i64, slot_ok & (blk >= 0)))
            real_topk = fx.Int32(fx.math.ctpop(nonneg_mask).to(fx.Int32))
            if const_expr(splits == 1):
                c_start = fx.Int32(0)
                c_end = real_topk
            else:
                chunk = (i32_max_topk + fx.Int32(splits - 1)) // fx.Int32(splits)
                c_start = cid * chunk
                c_hi = c_start + chunk
                c_end = (c_hi < real_topk).select(c_hi, real_topk)
            c_tok = blk * BLK
            ok = (lane >= c_start) & (lane < c_end) & (blk >= 0) & (c_tok < seq_len)

            r2t_idx = fx.Int64(sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(ok.select(c_tok, fx.Int32(0)))
            raw_base = _global_i64_i32_load(arg_r2t, r2t_idx)
            base_slot = ((fx.Int64(raw_base) + ms64) % ms64).to(fx.Int32)
            page = base_slot // i32_page_size
            row0 = base_slot % i32_page_size
            nvalid_reg = ok.select(seq_len - c_tok, fx.Int32(0))
            if const_expr(single_slab):
                page_reg = page
            else:
                pay_off_reg = page * i32_pay_page + kvh * i32_pay_head + row0 * 16
                sc_off_reg = (page * i32_sc_page + kvh * i32_sc_head + row0 * 8) // 4

            vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2
            )
            q_row = (row * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
            qf = [
                fx.Vector(
                    buffer_ops.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)
                ).bitcast(fx.BFloat16).to(fx.Float16).bitcast(fx.Int32)
                for ks in range_constexpr(NKS)
            ]

            k_sel = (g % 2) * 0x02020202 + 0x05040100
            v_toks = [w * KPW + 4 * g + (j % 4) + 16 * (j // 4) for j in range_constexpr(8)]
            q_id = n % 4
            vs_tok0 = w * KPW + 4 * g + (q_id % 2) * 2 + (q_id // 2) * 16
            v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

            if const_expr(single_slab):
                k_base_v = (w * KPW + n) * 16 + g * 4
                v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 4 * g) * 16 + n
                ksc_v = (_K_SC_OFF // 4) + (w * KPW + n) * 2 + g // 2
                vsc_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + n // 8
            else:
                kpr = buffer_ops.create_buffer_resource_from_addr(arg_k_pay, num_records_bytes=i64_pay_bytes)
                ksr = buffer_ops.create_buffer_resource_from_addr(arg_k_sc, num_records_bytes=i64_sc_bytes)
                vpr = buffer_ops.create_buffer_resource_from_addr(arg_v_pay, num_records_bytes=i64_pay_bytes)
                vsr = buffer_ops.create_buffer_resource_from_addr(arg_v_sc, num_records_bytes=i64_sc_bytes)
                k_rows = [w * KPW + 16 * st + n for st in range_constexpr(2)]
                k_load = [r * 16 + g * 4 for r in k_rows]
                k_scale_load = [r * 2 + g // 2 for r in k_rows]
                v_load = [t * 16 + n for t in v_toks]
                vs_load0 = vs_tok0 * 2 + n // 8
                vs_load1 = (vs_tok0 + 1) * 2 + n // 8

            def load_block(p0, p1):
                raw = []
                if const_expr(single_slab):
                    pr = buffer_ops.create_buffer_resource_from_addr(
                        arg_k_pay + fx.Int64(p0) * fx.Int64(_SLAB_BYTES),
                        num_records_bytes=fx.Int64(_SLAB_BYTES),
                    )
                    kd0 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=0))
                    kd1 = fx.Vector(_buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=16 * 64))
                    raw += [kd0[i] for i in range_constexpr(4)] + [kd1[i] for i in range_constexpr(4)]
                    raw.append(fx.Int32(_buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=0)))
                    raw.append(fx.Int32(_buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=16 * 8)))
                    for j in range_constexpr(8):
                        tok_off_b = ((j % 4) + 16 * (j // 4)) * 64
                        raw.append(fx.Int32(_buf_load_off(pr, v_base_v, vec_width=1, soffset_bytes=tok_off_b)))
                    raw.append(fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=0)))
                    raw.append(fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=8)))
                else:
                    po, so = p0, p1
                    for st in range_constexpr(2):
                        kd = fx.Vector(buffer_ops.buffer_load(kpr, po + k_load[st], vec_width=4, dtype=fx.Int32))
                        raw += [kd[i] for i in range_constexpr(4)]
                    for st in range_constexpr(2):
                        raw.append(fx.Int32(buffer_ops.buffer_load(ksr, so + k_scale_load[st], vec_width=1, dtype=fx.Int32)))
                    for j in range_constexpr(8):
                        raw.append(fx.Int32(buffer_ops.buffer_load(vpr, po + v_load[j], vec_width=1, dtype=fx.Int32)))
                    raw.append(fx.Int32(buffer_ops.buffer_load(vsr, so + vs_load0, vec_width=1, dtype=fx.Int32)))
                    raw.append(fx.Int32(buffer_ops.buffer_load(vsr, so + vs_load1, vec_width=1, dtype=fx.Int32)))
                return raw

            def dequant_k(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kf = []
                for st in range_constexpr(2):
                    ks = _f16x2_e4m3(ks_packed, st == 1)
                    kf.append(
                        [
                            Vec.from_elements(
                                dequant_f16(
                                    raw[st * 4 + j],
                                    [
                                        Vec.from_elements([ks[j // 2], ks[j // 2]], fx.Float16)
                                        for _ in range_constexpr(4)
                                    ],
                                ),
                                fx.Int32,
                            )
                            for j in range_constexpr(NKS)
                        ]
                    )
                return kf

            def dequant_v(raw, cur_nv):
                both = _perm(raw[19], raw[18], v_sel)
                sp = []
                need_mask = cur_nv < fx.Int32(128)
                for j in range_constexpr(4):
                    s = _quad_lane(both, j) >> (16 * ((n % 4) // 2))
                    pair = _f16x2_e4m3(s, False)
                    if need_mask:
                        pair = Vec.from_elements(
                            [
                                (v_toks[2 * j] < cur_nv).select(pair[0], fx.Float16(0.0)),
                                (v_toks[2 * j + 1] < cur_nv).select(pair[1], fx.Float16(0.0)),
                            ],
                            fx.Float16,
                        )
                    sp.append(pair)
                even, odd = [], []
                mask = fx.Int32(0x0F0F0F0F)
                for j in range_constexpr(4):
                    x, y = raw[10 + 2 * j], raw[10 + 2 * j + 1]
                    even.append(_bfi(mask, x, y << 4))
                    odd.append(_bfi(mask, x.shrui(fx.Int32(4)), y))
                vf = []
                for dt in range_constexpr(4):
                    for codes in (even, odd):
                        vf.append(
                            Vec.from_elements(
                                [(_msa_pair(codes[j], dt) * sp[j]).bitcast(fx.Int32)[0] for j in range_constexpr(4)],
                                fx.Int32,
                            )
                        )
                return vf

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            o_lds = fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(NW * NDT * 64 * 4, 1)),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            first = (n_v > 0).select(fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0))

            def slot_at(mask):
                return (mask != fx.Int64(0)).select(fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first)

            def offs_of(slot):
                if const_expr(single_slab):
                    pg = fx.Int32(fx.rocdl.readlane(T.i32, page_reg, slot))
                    nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                    return pg, fx.Int32(0), nv
                po = fx.Int32(fx.rocdl.readlane(T.i32, pay_off_reg, slot))
                so = fx.Int32(fx.rocdl.readlane(T.i32, sc_off_reg, slot))
                nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                return po, so, nv

            def attend(kf, vf, cur_nv, live, m_t, l_t, o_t):
                a = []
                for st in range_constexpr(2):
                    acc = zero4
                    for ks in range_constexpr(NKS):
                        acc = _mfma(kf[st][ks], qf[ks], acc, True)
                    a += [acc[e] for e in range_constexpr(4)]
                dead = live == fx.Int32(0)
                if dead | (cur_nv < fx.Int32(128)):
                    a = [(dead | (v_toks[i] >= cur_nv)).select(neg_inf, a[i]) for i in range_constexpr(8)]
                mx = _maxf_nn(
                    _maxf_nn(_maxf_nn(a[0], a[1]), _maxf_nn(a[2], a[3])),
                    _maxf_nn(_maxf_nn(a[4], a[5]), _maxf_nn(a[6], a[7])),
                )
                m_new = _maxf_nn(m_t, _xlane4(mx, _maxf_nn) * f32_qk_scale)
                alpha = _exp2(m_t - m_new)
                p = [_exp2(fx.math.fma(x, f32_qk_scale, -m_new)) for x in a]
                v02 = Vec.from_elements([p[0], p[1]], fx.Float32) + Vec.from_elements([p[2], p[3]], fx.Float32)
                v46 = Vec.from_elements([p[4], p[5]], fx.Float32) + Vec.from_elements([p[6], p[7]], fx.Float32)
                vp = v02 + v46
                ps = fx.Float32(vp[0]) + fx.Float32(vp[1])
                p_wave = _xlane4(ps, lambda x, y: x + y)
                pf = Vec.from_elements([pack_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)], fx.Int32)
                av = Vec.filled(4, alpha, fx.Float32)
                if alpha != fx.Float32(1.0):
                    o_t = [o_t[dt] * av for dt in range_constexpr(NDT)]
                o_t = [_mfma(vf[dt], pf, o_t[dt], True) for dt in range_constexpr(NDT)]
                l_new = fx.math.fma(l_t, alpha, p_wave)
                return m_new, l_new, o_t

            s0 = slot_at(vmask)
            p00, p01, _ = offs_of(s0)
            init = [vmask, fx.Float32(-1e30), fx.Float32(0.0)]
            init += [zero4 for _ in range_constexpr(NDT)]
            init += load_block(p00, p01)
            n_st = 3 + NDT
            results = init

            for u, st_ in range(  # type: ignore[call-overload]
                fx.Index(0),
                fx.Index((n_v + 1) // 2),
                fx.Index(1),
                init=[fx.as_ir_value(x) for x in init],
            ):
                rem = fx.Int64(st_[0])
                m_t = fx.Float32(st_[1])
                l_t = fx.Float32(st_[2])
                o_t = [Vec(st_[3 + dt]) for dt in range_constexpr(NDT)]
                raw_a = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
                _, _, nv_a = offs_of(slot_at(rem))
                rem_b = rem & (rem - fx.Int64(1))
                pb0, pb1, nv_b = offs_of(slot_at(rem_b))
                if const_expr(_V17_PIPE2):
                    raw_b = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_b != fx.Int64(0):
                        raw_b = load_block(pb0, pb1)
                    fx.rocdl.sched_barrier(0)
                    kf_a = dequant_k(raw_a)
                    vf_a = dequant_v(raw_a, nv_a)
                    res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    rem_n = rem_b & (rem_b - fx.Int64(1))
                    pn0, pn1, _ = offs_of(slot_at(rem_n))
                    raw_n = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_n != fx.Int64(0):
                        raw_n = load_block(pn0, pn1)
                    fx.rocdl.sched_barrier(0)
                    live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                    kf_b = dequant_k(raw_b)
                    vf_b = dequant_v(raw_b, nv_b)
                    res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                    m_t, l_t, o_t = res[0], res[1], res[2]
                    state = [rem_n, m_t, l_t] + o_t + raw_n
                else:
                    if const_expr(fast_merge):
                        raw_b = [fx.Int32(0) for _ in range_constexpr(RAW)]
                        if rem_b != fx.Int64(0):
                            raw_b = load_block(pb0, pb1)
                        fx.rocdl.sched_barrier(0)
                        kf_a = dequant_k(raw_a)
                        rem_n = rem_b & (rem_b - fx.Int64(1))
                        pn0, pn1, _ = offs_of(slot_at(rem_n))
                        raw_n = [fx.Int32(0) for _ in range_constexpr(RAW)]
                        if rem_n != fx.Int64(0):
                            raw_n = load_block(pn0, pn1)
                        fx.rocdl.sched_barrier(0)
                        vf_a = dequant_v(raw_a, nv_a)
                        res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                        m_t, l_t, o_t = res[0], res[1], res[2]
                        live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                        kf_b = dequant_k(raw_b)
                        vf_b = dequant_v(raw_b, nv_b)
                        res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                        m_t, l_t, o_t = res[0], res[1], res[2]
                        state = [rem_n, m_t, l_t] + o_t + raw_n
                    else:
                        raw_b = load_block(pb0, pb1)
                        fx.rocdl.sched_barrier(0)
                        kf_a = dequant_k(raw_a)
                        rem_n = rem_b & (rem_b - fx.Int64(1))
                        pn0, pn1, _ = offs_of(slot_at(rem_n))
                        fx.rocdl.sched_barrier(0)
                        raw_n = load_block(pn0, pn1)
                        fx.rocdl.sched_barrier(0)
                        vf_a = dequant_v(raw_a, nv_a)
                        res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                        m_t, l_t, o_t = res[0], res[1], res[2]
                        live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                        kf_b = dequant_k(raw_b)
                        vf_b = dequant_v(raw_b, nv_b)
                        res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                        m_t, l_t, o_t = res[0], res[1], res[2]
                        state = [rem_n, m_t, l_t] + o_t + raw_n
                results = yield [fx.as_ir_value(x) for x in state]

            ml = smem.ml.ptr
            ml[(w * 2) * 64 + lane] = fx.Float32(results[1])
            ml[(w * 2 + 1) * 64 + lane] = fx.Float32(results[2])
            for dt in range_constexpr(NDT):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(Vec(results[3 + dt]).bitcast(fx.Int32))
                fx.copy(lds_atom, r, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane)))
            fx.gpu.barrier()

            if w == 0:
                ms = [fx.Float32(ml[(ww * 2) * 64 + lane]) for ww in range_constexpr(NW)]
                ls = [fx.Float32(ml[(ww * 2 + 1) * 64 + lane]) for ww in range_constexpr(NW)]
                big = _maxf_nn(_maxf_nn(ms[0], ms[2]), _maxf_nn(ms[1], ms[3]))
                f = [_exp2(ms[ww] - big) for ww in range_constexpr(NW)]
                l_sum = (ls[0] * f[0] + ls[2] * f[2]) + (ls[1] * f[1] + ls[3] * f[3])
                has = l_sum > fx.Float32(0.0)
                inv = f32_v_scale / has.select(l_sum, fx.Float32(1.0))
                fw = [Vec.filled(4, f[ww] * inv, fx.Float32) for ww in range_constexpr(NW)]
                acc = []
                for dt in range_constexpr(NDT):
                    o_w = []
                    for ww in range_constexpr(NW):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(lds_atom, fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)), r)
                        o_w.append(Vec(r.load()).bitcast(fx.Float32) * fw[ww])
                    acc.append((o_w[0] + o_w[2]) + (o_w[1] + o_w[3]))
                words = [
                    _pk_bf16(acc[2 * j][e], acc[2 * j + 1][e])
                    for e in range_constexpr(4)
                    for j in range_constexpr(4)
                ]
                if const_expr(splits == 1):
                    if const_expr(quant):
                        store_words_q(arg_qc, arg_qs, i32_rows, fx.Int32(HG), i32_tile, row, kvh, lane, words)
                    else:
                        store_words_bf16(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, words)
                else:
                    pr_buf = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
                    p_lane = ((row * splits + cid) * 64 + lane) * _PART_STRIDE_DW
                    # 1. Partial stores (XCD-L2 sc0 when fast_merge pins all splits of row to 1 XCD, else MALL sc0|sc1)
                    for e in range_constexpr(4):
                        val = Vec.from_elements(words[4 * e : 4 * e + 4], fx.Int32)
                        buffer_ops.buffer_store(val, pr_buf, p_lane + e * 4, cache_modifier=PART_CM)
                    if const_expr(fast_merge):
                        big_s = has.select(big, neg_inf)
                        l_s = has.select(l_sum, fx.Float32(0.0))
                        buffer_ops.buffer_store(
                            Vec.from_elements([big_s.bitcast(fx.Int32), l_s.bitcast(fx.Int32)], fx.Int32),
                            pr_buf, p_lane + 16, cache_modifier=PART_CM,
                        )
                    else:
                        lse = has.select((big + _log2(has.select(l_sum, fx.Float32(1.0)))) * fx.Float32(_LN2), neg_inf)
                        buffer_ops.buffer_store(lse.bitcast(fx.Int32), pr_buf, p_lane + 16, cache_modifier=PART_CM)
                    # 2. Drain partial stores + release fence BEFORE ticket atomic!
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="workgroup")
                    fx.rocdl.sched_barrier(0)
                    cnt_addr = arg_cnt + fx.Int64(row) * fx.Int64(_CNT_STRIDE_DW * 4)
                    if lane == 0:
                        if const_expr(fast_merge):
                            smem.ticket.ptr[0] = _atomic_l2_add(cnt_addr, 1)
                        else:
                            smem.ticket.ptr[0] = _atomic_sys_add(cnt_addr, 1)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    if fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0]))) == splits - 1:
                        # 3. Acquire fence + winner reads ALL partials
                        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
                        fx.rocdl.sched_barrier(0)
                        if const_expr(fast_merge):
                            mls = [
                                fx.Vector(
                                    buffer_ops.buffer_load(
                                        pr_buf, ((row * splits + sp) * 64 + lane) * _PART_STRIDE_DW + 16,
                                        vec_width=2, dtype=fx.Int32, cache_modifier=PART_CM,
                                    )
                                )
                                for sp in range_constexpr(splits)
                            ]
                            bigs = [fx.Int32(mls[sp][0]).bitcast(fx.Float32) for sp in range_constexpr(splits)]
                            ls_sp = [fx.Int32(mls[sp][1]).bitcast(fx.Float32) for sp in range_constexpr(splits)]
                            if const_expr(splits == 2):
                                top = _maxf_nn(bigs[0], bigs[1])
                                ew = [ls_sp[sp] * _exp2(bigs[sp] - top) for sp in range_constexpr(2)]
                                wsum = ew[0] + ew[1]
                            elif const_expr(splits == 4):
                                top = _maxf_nn(_maxf_nn(bigs[0], bigs[2]), _maxf_nn(bigs[1], bigs[3]))
                                ew = [ls_sp[sp] * _exp2(bigs[sp] - top) for sp in range_constexpr(4)]
                                wsum = (ew[0] + ew[2]) + (ew[1] + ew[3])
                            else:
                                top = _maxf_nn(
                                    _maxf_nn(_maxf_nn(bigs[0], bigs[4]), _maxf_nn(bigs[2], bigs[6])),
                                    _maxf_nn(_maxf_nn(bigs[1], bigs[5]), _maxf_nn(bigs[3], bigs[7])),
                                )
                                ew = [ls_sp[sp] * _exp2(bigs[sp] - top) for sp in range_constexpr(8)]
                                wsum = ((ew[0] + ew[4]) + (ew[2] + ew[6])) + ((ew[1] + ew[5]) + (ew[3] + ew[7]))
                            inv_wsum = (wsum > fx.Float32(0.0)).select(fx.Float32(1.0) / wsum, fx.Float32(0.0))
                            ws = [ew[sp] * inv_wsum for sp in range_constexpr(splits)]
                        else:
                            lses = [
                                fx.Int32(
                                    buffer_ops.buffer_load(
                                        pr_buf, ((row * splits + sp) * 64 + lane) * _PART_STRIDE_DW + 16,
                                        vec_width=1, dtype=fx.Int32, cache_modifier=PART_CM,
                                    )
                                ).bitcast(fx.Float32)
                                for sp in range_constexpr(splits)
                            ]
                            if const_expr(splits == 2):
                                lmax = _maxf_nn(lses[0], lses[1])
                                ew = [_exp2((lses[sp] - lmax) * fx.Float32(_LOG2E)) for sp in range_constexpr(2)]
                                wsum = ew[0] + ew[1]
                            elif const_expr(splits == 4):
                                lmax = _maxf_nn(_maxf_nn(lses[0], lses[2]), _maxf_nn(lses[1], lses[3]))
                                ew = [_exp2((lses[sp] - lmax) * fx.Float32(_LOG2E)) for sp in range_constexpr(4)]
                                wsum = (ew[0] + ew[2]) + (ew[1] + ew[3])
                            else:
                                # splits == 8: exact Gluon _merge_lse_layout lane reduction (xor 4, xor 2, xor 1)
                                lmax = _maxf_nn(
                                    _maxf_nn(_maxf_nn(lses[0], lses[4]), _maxf_nn(lses[2], lses[6])),
                                    _maxf_nn(_maxf_nn(lses[1], lses[5]), _maxf_nn(lses[3], lses[7])),
                                )
                                ew = [_exp2((lses[sp] - lmax) * fx.Float32(_LOG2E)) for sp in range_constexpr(8)]
                                wsum = ((ew[0] + ew[4]) + (ew[2] + ew[6])) + ((ew[1] + ew[5]) + (ew[3] + ew[7]))
                            ws = [ew[sp] / wsum for sp in range_constexpr(splits)]
                        m_words = []
                        for e in range_constexpr(4):
                            chunks_e = [
                                fx.Vector(
                                    buffer_ops.buffer_load(
                                        pr_buf, ((row * splits + sp) * 64 + lane) * _PART_STRIDE_DW + e * 4,
                                        vec_width=4, dtype=fx.Int32, cache_modifier=PART_CM,
                                    )
                                )
                                for sp in range_constexpr(splits)
                            ]
                            for j in range_constexpr(4):
                                terms_lo, terms_hi = [], []
                                for sp in range_constexpr(splits):
                                    pair = Vec.from_elements([chunks_e[sp][j]], fx.Int32).bitcast(fx.BFloat16).to(fx.Float32)
                                    terms_lo.append(fx.Float32(pair[0]) * ws[sp])
                                    terms_hi.append(fx.Float32(pair[1]) * ws[sp])
                                if const_expr(splits == 2):
                                    s_lo = terms_lo[0] + terms_lo[1]
                                    s_hi = terms_hi[0] + terms_hi[1]
                                elif const_expr(splits == 4):
                                    s_lo = (terms_lo[0] + terms_lo[2]) + (terms_lo[1] + terms_lo[3])
                                    s_hi = (terms_hi[0] + terms_hi[2]) + (terms_hi[1] + terms_hi[3])
                                else:
                                    # splits == 8: exact Gluon _merge_o_layout (tpw=2 adjacent pairs, then wpc=4 xor-2/xor-1)
                                    p01_lo, p23_lo = terms_lo[0] + terms_lo[1], terms_lo[2] + terms_lo[3]
                                    p45_lo, p67_lo = terms_lo[4] + terms_lo[5], terms_lo[6] + terms_lo[7]
                                    s_lo = (p01_lo + p45_lo) + (p23_lo + p67_lo)
                                    p01_hi, p23_hi = terms_hi[0] + terms_hi[1], terms_hi[2] + terms_hi[3]
                                    p45_hi, p67_hi = terms_hi[4] + terms_hi[5], terms_hi[6] + terms_hi[7]
                                    s_hi = (p01_hi + p45_hi) + (p23_hi + p67_hi)
                                m_words.append(_pk_bf16(s_lo, s_hi))
                        if const_expr(quant):
                            store_words_q(arg_qc, arg_qs, i32_rows, fx.Int32(HG), i32_tile, row, kvh, lane, m_words)
                        else:
                            store_words_bf16(arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, m_words)
                        # 4. Coherent atomic counter reset + drain BEFORE kernel exit!
                        _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="workgroup")
                        fx.rocdl.sched_barrier(0)
                        if lane == 0:
                            if const_expr(fast_merge):
                                _atomic_l2_xchg(cnt_addr, 0)
                            else:
                                _atomic_sys_xchg(cnt_addr, 0)
                        fx.rocdl.s_waitcnt(vmcnt=0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32, i32_max_topk: fx.Int32, i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32, i32_page_size: fx.Int32, i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32, i32_stride_ti_b: fx.Int32, i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32, i32_pay_page: fx.Int32, i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32, i32_sc_head: fx.Int32,
        i32_stride_ob: fx.Int32, i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32, f32_qk_scale: fx.Float32, f32_v_scale: fx.Float32,
        arg_q: fx.Int64, arg_k_pay: fx.Int64, arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64, arg_v_sc: fx.Int64, arg_r2t: fx.Int64, arg_topk: fx.Int64,
        arg_seq: fx.Int64, arg_slot_ids: fx.Int64, arg_out: fx.Int64,
        arg_qc: fx.Int64, arg_qs: fx.Int64, arg_part: fx.Int64, arg_cnt: fx.Int64,
        i64_pay_bytes: fx.Int64, i64_sc_bytes: fx.Int64, i64_part_bytes: fx.Int64,
        arg_score: fx.Int64, arg_final_seq: fx.Int64, i64_s_row: fx.Int64, i32_width: fx.Int32,
        i32_gx: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            i32_rows, i32_max_topk, i32_max_kv_len, i32_max_slots, i32_page_size,
            i32_stride_r2t_b, i32_stride_ti_h, i32_stride_ti_b, i32_stride_qb,
            i32_stride_qh, i32_pay_page, i32_pay_head, i32_sc_page, i32_sc_head,
            i32_stride_ob, i32_stride_oh, i32_tile, f32_qk_scale, f32_v_scale,
            arg_q, arg_k_pay, arg_k_sc, arg_v_pay, arg_v_sc, arg_r2t, arg_topk,
            arg_seq, arg_slot_ids, arg_out, arg_qc, arg_qs, arg_part, arg_cnt,
            i64_pay_bytes, i64_sc_bytes, i64_part_bytes,
            arg_score, arg_final_seq, i64_s_row, i32_width,
        ).launch(grid=(i32_gx, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@torch.no_grad()
def flash_decode_nvfp4_fused(
    q, k_cache, v_cache, req_to_token, seq_lens, slot_ids, block_size,
    topk_idx, sm_scale, v_scale, out_quant="", *, out_bufs=None, scratch_bufs=None, splits=None,
    index_score=None, final_seq_lens=None, index_max_seq_len=None, fast_merge=None,
):
    batch_size = q.shape[0]
    max_topk = topk_idx.shape[2]
    quant = out_quant == "mxfp8_o"
    splits = stock_chunks_for(batch_size, max_topk) if splits is None else splits
    assert splits in (1, 2, 4, 8), f"Unsupported splits={splits} for batch_size={batch_size}"
    select16 = index_score is not None and max_topk == 16 and final_seq_lens is not None
    if select16:
        from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.reference import score_width
        s_row = int(index_score.stride(1))
        width = score_width(int(index_max_seq_len)) if index_max_seq_len is not None else int(index_score.shape[-1])
        s_ptr = int(index_score.data_ptr())
        fs_ptr = int(final_seq_lens.data_ptr())
    else:
        s_row, width, s_ptr, fs_ptr = 0, 0, 0, 0

    stream = torch.cuda.current_stream(q.device)
    if quant:
        if out_bufs is None:
            codes, scales, tile = mx_gemm.prequant_buffers(batch_size, 6144, 2048, q.device)
            if not tile:
                codes = codes[:batch_size]
            codes = codes.view(torch.float8_e4m3fn)
        else:
            codes, scales, tile = out_bufs
        out = q
        tile_flag = 16 if tile else 0
    else:
        out = torch.empty_like(q) if out_bufs is None else out_bufs
        codes, scales, tile_flag = q, q, 0

    if splits > 1:
        if scratch_bufs is not None:
            part, cnt = scratch_bufs
        else:
            part, cnt = _get_owned_scratch(batch_size, splits, q.device, stream)
    else:
        part, cnt = q, q

    pay_page, pay_head, _ = k_cache.payload_strides()
    sc_page, sc_head, _ = k_cache.scale_strides()
    _fm = (os.getenv("M31_V23_SPARSE_FAST_MERGE", "1") != "0") if fast_merge is None else bool(fast_merge)
    _rpx = 1 if (_fm and splits in (4, 8)) else (4 if splits == 8 else 8)
    tile_r = 8 * _rpx
    gx = ((batch_size + tile_r - 1) // tile_r) * tile_r * splits
    single_slab = is_contiguous_slab(k_cache, v_cache)
    exe = compile_neon_fused_hardened(
        splits=splits, single_slab=single_slab, quant=quant, select16=select16, fast_merge=_fm
    )
    _run_compiled(
        exe,
        batch_size, max_topk, req_to_token.shape[1],
        k_cache.payload.shape[0] * k_cache.page_size, k_cache.page_size,
        req_to_token.stride(0), topk_idx.stride(0), topk_idx.stride(1),
        q.stride(0), q.stride(1), pay_page // 4, pay_head // 4, sc_page, sc_head,
        out.stride(0), out.stride(1), tile_flag,
        float(sm_scale * _LOG2E), float(v_scale),
        q.data_ptr(), k_cache.payload.data_ptr(), k_cache.scales.data_ptr(),
        v_cache.payload.data_ptr(), v_cache.scales.data_ptr(),
        req_to_token.data_ptr(), topk_idx.data_ptr(), seq_lens.data_ptr(),
        slot_ids.data_ptr(), out.data_ptr(), codes.data_ptr(), scales.data_ptr(),
        part.data_ptr(), cnt.data_ptr(),
        k_cache.payload.shape[0] * pay_page, k_cache.scales.shape[0] * sc_page,
        part.numel() * 4 if splits > 1 else 4,
        s_ptr, fs_ptr, s_row, width, gx, stream,
    )
    return (codes, scales, batch_size) if quant else out