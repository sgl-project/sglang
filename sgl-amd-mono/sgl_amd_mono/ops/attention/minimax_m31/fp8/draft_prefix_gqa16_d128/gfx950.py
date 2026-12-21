# SPDX-License-Identifier: Apache-2.0
"""FlyDSL gfx950 exact FP8 DSpark draft prefix attention (Stage 1) for MiniMax-M3.1.

Preserves exact WindowedVerifyMLA ``num_splits``, ``split_start/split_end``,
``BLOCK_N=32`` sequential chunk order, sliding window masking, unpermuted
``D=0..127`` MFMA K-steps, and exact FP32 softmax & LIVE_FP8 draft numerics,
using 4-wave row-parallel execution with double-buffered 16 KiB K/V LDS.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

LOG2E = 1.4426950408889634  # 0x3fb8aa3b (exact f32 log2(e))
LN2 = 0.6931471824645996    # 0x3f317218 (exact f32 ln(2))
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def _run_compiled(exe, *args):
    """First call compiles and runs (``flyc.compile``); later calls dispatch cached CompiledFunction."""
    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def _global_i32_ptr(addr_i64):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _global_i64_ptr(addr_i64):
    ptr_ty = fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _global_f32_ptr(addr_i64):
    ptr_ty = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _global_load_v4_i32(addr_i64):
    ty = Vec.make_type(4, fx.Int32)
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=16)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    return Vec(_llvm.LoadOp(ty, p.llvm_ptr, alignment=16).result)


def _global_store_v4_f32(addr_i64, vec4_f32):
    ty = Vec.make_type(4, fx.Float32)
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=16)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    _llvm.StoreOp(fx.as_ir_value(vec4_f32), p.llvm_ptr, alignment=16)


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _nnan():
    return _ir.Attribute.parse("#arith.fastmath<nnan>")


def _maxf_nn(a, b):
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=_nnan()).result
    )


def _permlane_swap(op, d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(T.i32, res, [1])
    )


def _xlane4(x, op):
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _perm(hi, lo, sel):
    return fx.Int32(_rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _bf16x2_e4m3(word, hi):
    return Vec(
        fx.rocdl.cvt_scalef32_pk_bf16_fp8(
            Vec.make_type(2, fx.BFloat16),
            fx.as_ir_value(fx.Int32(word)),
            fx.as_ir_value(fx.Float32(1.0)),
            hi,
        )
    ).bitcast(fx.Int32)[0]


def _bf16x8_e4m3(lo, hi):
    return Vec.from_elements(
        [
            _bf16x2_e4m3(lo, False),
            _bf16x2_e4m3(lo, True),
            _bf16x2_e4m3(hi, False),
            _bf16x2_e4m3(hi, True),
        ],
        fx.Int32,
    )


def _pk_bf16(a, b):
    return fx.Int32(
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )


def _mfma(a4, b4, acc):
    a = Vec(a4).bitcast(fx.BFloat16)
    b = Vec(b4).bitcast(fx.BFloat16)
    return Vec(
        fx.rocdl.mfma_f32_16x16x32_bf16(
            Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]
        )
    )


def _transpose4(a, b, c, d):
    x = _perm(b, a, 0x06020400)
    y = _perm(b, a, 0x07030501)
    u = _perm(d, c, 0x06020400)
    v = _perm(d, c, 0x07030501)
    return [
        _perm(u, x, 0x05040100),
        _perm(v, y, 0x05040100),
        _perm(u, x, 0x07060302),
        _perm(v, y, 0x07060302),
    ]


def _tree_reduce(vals, op):
    cur = list(vals)
    while len(cur) > 1:
        cur = [op(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
    return cur[0]


@functools.cache
def compile_stage1(waves_per_eu: int, sliding_window_size: int, balanced: bool = False):
    """4-wave row-parallel FlyDSL Stage 1 with double-buffered 16 KiB K/V LDS."""
    NW = 4
    RPW = 2  # 4 waves * 2 rows = 8 rows (covers L_EXT <= 8)
    name = f"neon_dspark_s1_w{sliding_window_size}_bal{int(balanced)}_wpe{waves_per_eu}"

    @fx.struct
    class Shared:
        k: fx.Array[fx.Int32, 2 * 32 * 32, 16]  # 2 buffers x 32 tok x 32 dw (8 KiB)
        v: fx.Array[fx.Int32, 2 * 32 * 32, 16]  # 2 buffers x 32 tok x 32 dw (8 KiB)

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,
        arg_k: fx.Int64,
        arg_v: fx.Int64,
        arg_qo_indptr: fx.Int64,
        arg_kv_indptr: fx.Int64,
        arg_kv_indices: fx.Int64,
        arg_att_out: fx.Int64,
        arg_att_lse: fx.Int64,
        i32_num_splits: fx.Int32,
        i32_stride_qbs_b: fx.Int32,
        i32_stride_qh_b: fx.Int32,
        i32_stride_kbs_b: fx.Int32,
        i32_stride_vbs_b: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_stride_os: fx.Int32,
        i32_stride_ol: fx.Int32,
        i32_stride_lb: fx.Int32,
        i32_stride_lh: fx.Int32,
        i32_stride_ls: fx.Int32,
        f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        cur_batch = fx.block_idx.x
        split_kv_id = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n = lane % 16
        g = lane // 16

        qo_p = _global_i64_ptr(arg_qo_indptr)
        kv_p = _global_i32_ptr(arg_kv_indptr)
        kv_idx_p = _global_i64_ptr(arg_kv_indices)

        kv_start = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(kv_p[cur_batch])))
        kv_end = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(kv_p[cur_batch + 1])))
        seq_len = kv_end - kv_start

        if const_expr(balanced):
            s_div = (seq_len + 31) // 32
            act = (s_div < i32_num_splits).select(s_div, i32_num_splits)
            active = (seq_len > 0).select((act > 1).select(act, fx.Int32(1)), fx.Int32(0))
        else:
            # Exact stock _active_splits(seq_len, num_splits, 32)
            s_div = seq_len // 32
            act = (s_div < i32_num_splits).select(s_div, i32_num_splits)
            active = (act > 1).select(act, fx.Int32(1))

        cur_q_start = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(qo_p[cur_batch])))
        cur_q_end = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(qo_p[cur_batch + 1])))
        l_ext = cur_q_end - cur_q_start

        if (split_kv_id < active) & (l_ext > 0):
            if const_expr(balanced):
                split_start = (seq_len * split_kv_id) // active
                split_end = (seq_len * (split_kv_id + 1)) // active
            else:
                kv_len_per_split = seq_len // active
                split_start = kv_len_per_split * split_kv_id
                split_end = (split_kv_id == active - 1).select(
                    seq_len, split_start + kv_len_per_split
                )
            n_chunks = (split_end - split_start + 31) // 32

            # Cooperative load geometry: 256 threads -> 32 tokens x 8 (16-byte chunks)
            ld_tok = tx // 8
            ld_col16 = tx % 8
            # Swizzle K 16B column to cut LDS read bank conflicts to <= 2-way with zero padding
            ld_k_swiz = ld_col16 ^ (((ld_tok // 8) & 1) * 4 + (ld_tok % 4))
            ld_k_dw = ld_tok * 32 + ld_k_swiz * 4
            ld_v_dw = ld_tok * 32 + ld_col16 * 4

            lds_atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            k_lds_v = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.k.ptr),
                    fx.make_layout(2 * 32 * 32, 1),
                ),
                fx.make_layout(4, 1),
            )
            v_lds_v = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.v.ptr),
                    fx.make_layout(2 * 32 * 32, 1),
                ),
                fx.make_layout(4, 1),
            )

            zero4_f32 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            f_log2e = fx.Float32(LOG2E)

            def load_kv(chunk_idx):
                tok_idx = split_start + chunk_idx * 32 + ld_tok
                tok_ok = tok_idx < split_end
                safe_idx = tok_ok.select(tok_idx, split_start)
                loc = fx.Int64(kv_idx_p[fx.Int64(kv_start + safe_idx)])
                col_b = fx.Int64(ld_col16 * 16)
                kv = _global_load_v4_i32(arg_k + loc * fx.Int64(i32_stride_kbs_b) + col_b)
                vv = _global_load_v4_i32(arg_v + loc * fx.Int64(i32_stride_vbs_b) + col_b)
                kv_m = Vec.from_elements(
                    [tok_ok.select(kv[i], fx.Int32(0)) for i in range_constexpr(4)],
                    fx.Int32,
                )
                vv_m = Vec.from_elements(
                    [tok_ok.select(vv[i], fx.Int32(0)) for i in range_constexpr(4)],
                    fx.Int32,
                )
                return kv_m, vv_m

            def store_kv_lds(buf_idx, kv, vv):
                base_tile = buf_idx * (32 * 8)  # in 16-byte (4-dword) tiles
                rk = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                rk.store(kv)
                fx.copy(lds_atom128, rk, fx.slice(k_lds_v, (None, base_tile + (ld_k_dw // 4))))
                rv = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                rv.store(vv)
                fx.copy(lds_atom128, rv, fx.slice(v_lds_v, (None, base_tile + (ld_v_dw // 4))))

            # Pre-compute K and V LDS read offsets for this lane (n, g)
            k_rows = [4 * (n // 4) + 16 * st + (n % 4) for st in range_constexpr(2)]
            k_swiz_row = [((kr // 8) & 1) * 4 + (kr % 4) for kr in k_rows]

            # Wave w owns rows [2*w, 2*w + 1]
            row_ids = [2 * w + r for r in range_constexpr(RPW)]
            row_oks = [row_ids[r] < l_ext for r in range_constexpr(RPW)]
            win_starts = [
                seq_len + row_ids[r] - fx.Int32(sliding_window_size)
                for r in range_constexpr(RPW)
            ]
            # Max window_start across this wave's rows (for fast interior-chunk check)
            win_start_max = win_starts[RPW - 1]

            # Load Q directly into VGPRs: q_reg[r][ks] = 4 dwords (8 BF16s)
            # Exact unpermuted D order: dims 32*ks + 8*g .. +7 of head n
            q_reg = []
            for r in range_constexpr(RPW):
                safe_q_row = cur_q_start + row_oks[r].select(row_ids[r], fx.Int32(0))
                q_row_b = (
                    arg_q
                    + fx.Int64(safe_q_row) * fx.Int64(i32_stride_qbs_b)
                    + fx.Int64(n) * fx.Int64(i32_stride_qh_b)
                )
                qr_list = []
                for ks in range_constexpr(4):
                    dim_b = fx.Int64((32 * ks + 8 * g) * 2)
                    qv = _global_load_v4_i32(q_row_b + dim_b)
                    qv_m = Vec.from_elements(
                        [row_oks[r].select(qv[i], fx.Int32(0)) for i in range_constexpr(4)],
                        fx.Int32,
                    )
                    qr_list.append(qv_m)
                q_reg.append(qr_list)

            def attend(buf_idx, k0, m_in, l_in, o_in):
                base_dw = buf_idx * (32 * 32)
                # 1) S^T = K @ Q^T over exact ks = 0, 1, 2, 3
                s_all = [[zero4_f32, zero4_f32] for _ in range_constexpr(RPW)]
                for ks in range_constexpr(4):
                    c8 = 4 * ks + g
                    col16 = c8 // 2
                    half_dw = (c8 % 2) * 2
                    kf = []
                    for st in range_constexpr(2):
                        phys_col16 = col16 ^ k_swiz_row[st]
                        off = base_dw + k_rows[st] * 32 + phys_col16 * 4 + half_dw
                        lo = fx.Int32(smem.k.ptr[off])
                        hi = fx.Int32(smem.k.ptr[off + 1])
                        kf.append(_bf16x8_e4m3(lo, hi))
                    for r in range_constexpr(RPW):
                        qv = q_reg[r][ks]
                        s_all[r] = [
                            _mfma(kf[st], qv, s_all[r][st]) for st in range_constexpr(2)
                        ]

                # 2) Load & widen V^T from LDS (ZERO bank conflicts: n=0..15 hits all 16 8B banks!)
                vlo = []
                vhi = []
                for j in range_constexpr(8):
                    v_off = base_dw + (4 * g + (j % 4) + 16 * (j // 4)) * 32 + n * 2
                    vlo.append(fx.Int32(smem.v.ptr[v_off]))
                    vhi.append(fx.Int32(smem.v.ptr[v_off + 1]))
                t_lo_a = _transpose4(vlo[0], vlo[1], vlo[2], vlo[3])
                t_lo_b = _transpose4(vlo[4], vlo[5], vlo[6], vlo[7])
                t_hi_a = _transpose4(vhi[0], vhi[1], vhi[2], vhi[3])
                t_hi_b = _transpose4(vhi[4], vhi[5], vhi[6], vhi[7])
                vf = []
                for dt in range_constexpr(8):
                    a = t_lo_a[dt] if dt < 4 else t_hi_a[dt - 4]
                    b = t_lo_b[dt] if dt < 4 else t_hi_b[dt - 4]
                    vf.append(_bf16x8_e4m3(a, b))

                # 3) Scale, mask (edge chunks only), online softmax, PV MFMA per row
                need_mask = (k0 < win_start_max) | (k0 + 32 > split_end)
                key_base = k0 + 4 * g
                m_out = []
                l_out = []
                o_out = []
                for r in range_constexpr(RPW):
                    sc = [
                        fx.Float32(s_all[r][i // 4][i % 4]) * f32_qk_scale
                        for i in range_constexpr(8)
                    ]
                    if need_mask:
                        ws = win_starts[r]
                        sc = [
                            (
                                (key_base + (i % 4) + 16 * (i // 4) < split_end)
                                & (key_base + (i % 4) + 16 * (i // 4) >= ws)
                            ).select(sc[i], neg_inf)
                            for i in range_constexpr(8)
                        ]
                    # Exact binary-tree max over 32 keys
                    m_loc = _tree_reduce(sc, _maxf_nn)
                    m_chk = _xlane4(m_loc, _maxf_nn)
                    n_em = _maxf_nn(m_chk, m_in[r])
                    n_em_safe = (n_em == neg_inf).select(fx.Float32(0.0), n_em)
                    re_scale = _exp2((m_in[r] - n_em_safe) * f_log2e)
                    p = [_exp2((sc[i] - n_em_safe) * f_log2e) for i in range_constexpr(8)]

                    # Skip acc *= re_scale when no lane's max grew (exact: x * 1.0 == x)
                    o_r = o_in[r]
                    grew = n_em != m_in[r]
                    if fx.Int64(fx.rocdl.ballot(T.i64, grew)) != fx.Int64(0):
                        rs4 = Vec.filled(4, re_scale, fx.Float32)
                        o_r = [o_r[dt] * rs4 for dt in range_constexpr(8)]

                    pf = Vec.from_elements(
                        [
                            _pk_bf16(p[0], p[1]),
                            _pk_bf16(p[2], p[3]),
                            _pk_bf16(p[4], p[5]),
                            _pk_bf16(p[6], p[7]),
                        ],
                        fx.Int32,
                    )
                    o_r = [_mfma(vf[dt], pf, o_r[dt]) for dt in range_constexpr(8)]

                    # Exact binary-tree sum over 32 keys
                    sp_loc = ((p[0] + p[2]) + (p[4] + p[6])) + ((p[1] + p[3]) + (p[5] + p[7]))
                    u, v = _permlane_swap(_rocdl.permlane32_swap, _bits(sp_loc), _bits(sp_loc))
                    low = _as_f32(u) + _as_f32(v)
                    u, v = _permlane_swap(_rocdl.permlane16_swap, _bits(low), _bits(low))
                    sp = _as_f32(u) + _as_f32(v)
                    m_out.append(n_em)
                    l_out.append(fx.Float32(fx.math.fma(l_in[r], re_scale, sp)))
                    o_out.append(o_r)
                return m_out, l_out, o_out

            def store_epilogue(m_fin, l_fin, o_fin):
                for r in range_constexpr(RPW):
                    if row_oks[r]:
                        row_i = row_ids[r]
                        out_base_b = arg_att_out + fx.Int64(
                            cur_batch * i32_stride_ob
                            + n * i32_stride_oh
                            + split_kv_id * i32_stride_os
                            + row_i * i32_stride_ol
                        ) * fx.Int64(4)
                        es = l_fin[r]
                        has_pos = es > fx.Float32(0.0)
                        for e in range_constexpr(4):
                            lo_vals = []
                            hi_vals = []
                            for dt in range_constexpr(4):
                                v_lo = (fx.Float32(o_fin[r][dt][e]) * f32_v_scale) / es
                                lo_vals.append(has_pos.select(v_lo, fx.Float32(0.0)))
                                v_hi = (fx.Float32(o_fin[r][dt + 4][e]) * f32_v_scale) / es
                                hi_vals.append(has_pos.select(v_hi, fx.Float32(0.0)))
                            d_off_b = fx.Int64((32 * g + 8 * e) * 4)
                            _global_store_v4_f32(
                                out_base_b + d_off_b,
                                Vec.from_elements(lo_vals, fx.Float32),
                            )
                            _global_store_v4_f32(
                                out_base_b + d_off_b + fx.Int64(16),
                                Vec.from_elements(hi_vals, fx.Float32),
                            )
                        if g == 0:
                            lse_addr = arg_att_lse + fx.Int64(
                                cur_batch * i32_stride_lb
                                + n * i32_stride_lh
                                + split_kv_id * i32_stride_ls
                                + row_i
                            ) * fx.Int64(4)
                            lse_val = m_fin[r] + fx.Float32(fx.math.log(es))
                            _global_f32_ptr(lse_addr)[0] = lse_val

            init_state = (
                [neg_inf for _ in range_constexpr(RPW)]
                + [fx.Float32(0.0) for _ in range_constexpr(RPW)]
                + [zero4_f32 for _ in range_constexpr(RPW * 8)]
            )
            if n_chunks > 0:
                # Prologue: prefetch chunk 0 into buf 0
                kv0, vv0 = load_kv(fx.Int32(0))
                store_kv_lds(fx.Int32(0), kv0, vv0)
                fx.gpu.barrier()

                # Double-buffered main loop: c = 0 .. n_chunks - 2
                n_main = n_chunks - 1
                results = init_state
                for c_idx, st_ in range(  # type: ignore[call-overload]
                    fx.Index(0),
                    fx.Index(n_main),
                    fx.Index(1),
                    init=[fx.as_ir_value(x) for x in init_state],
                ):
                    m_cur = [fx.Float32(st_[r]) for r in range_constexpr(RPW)]
                    l_cur = [fx.Float32(st_[RPW + r]) for r in range_constexpr(RPW)]
                    o_cur = [
                        [Vec(st_[2 * RPW + r * 8 + dt]) for dt in range_constexpr(8)]
                        for r in range_constexpr(RPW)
                    ]
                    c = fx.Int32(c_idx)
                    cur_buf = c & 1
                    nxt_buf = cur_buf ^ 1
                    kv_nxt, vv_nxt = load_kv(c + 1)
                    fx.rocdl.sched_barrier(0)
                    m_cur, l_cur, o_cur = attend(cur_buf, split_start + c * 32, m_cur, l_cur, o_cur)
                    store_kv_lds(nxt_buf, kv_nxt, vv_nxt)
                    fx.gpu.barrier()
                    nxt_state = m_cur + l_cur + [o for row in o_cur for o in row]
                    results = yield [fx.as_ir_value(x) for x in nxt_state]

                # Epilogue chunk: n_chunks - 1
                m_fin = [fx.Float32(results[r]) for r in range_constexpr(RPW)]
                l_fin = [fx.Float32(results[RPW + r]) for r in range_constexpr(RPW)]
                o_fin = [
                    [Vec(results[2 * RPW + r * 8 + dt]) for dt in range_constexpr(8)]
                    for r in range_constexpr(RPW)
                ]
                last_c = n_chunks - 1
                m_fin, l_fin, o_fin = attend(
                    last_c & 1, split_start + last_c * 32, m_fin, l_fin, o_fin
                )
                store_epilogue(m_fin, l_fin, o_fin)
            else:
                store_epilogue(
                    [neg_inf for _ in range_constexpr(RPW)],
                    [fx.Float32(0.0) for _ in range_constexpr(RPW)],
                    [[zero4_f32 for _ in range_constexpr(8)] for _ in range_constexpr(RPW)],
                )

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_k: fx.Int64,
        arg_v: fx.Int64,
        arg_qo_indptr: fx.Int64,
        arg_kv_indptr: fx.Int64,
        arg_kv_indices: fx.Int64,
        arg_att_out: fx.Int64,
        arg_att_lse: fx.Int64,
        i32_num_splits: fx.Int32,
        i32_stride_qbs_b: fx.Int32,
        i32_stride_qh_b: fx.Int32,
        i32_stride_kbs_b: fx.Int32,
        i32_stride_vbs_b: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_stride_os: fx.Int32,
        i32_stride_ol: fx.Int32,
        i32_stride_lb: fx.Int32,
        i32_stride_lh: fx.Int32,
        i32_stride_ls: fx.Int32,
        f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32,
        i32_bs: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_q,
            arg_k,
            arg_v,
            arg_qo_indptr,
            arg_kv_indptr,
            arg_kv_indices,
            arg_att_out,
            arg_att_lse,
            i32_num_splits,
            i32_stride_qbs_b,
            i32_stride_qh_b,
            i32_stride_kbs_b,
            i32_stride_vbs_b,
            i32_stride_ob,
            i32_stride_oh,
            i32_stride_os,
            i32_stride_ol,
            i32_stride_lb,
            i32_stride_lh,
            i32_stride_ls,
            f32_qk_scale,
            f32_v_scale,
        ).launch(
            grid=(i32_bs, i32_num_splits, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": waves_per_eu}
    return launch
