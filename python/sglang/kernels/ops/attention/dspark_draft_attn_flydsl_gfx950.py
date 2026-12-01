# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM's vllm/models/kimi_k3/amd/ops/flydsl_swa_gqa_gfx950.py
# (vllm-project/vllm @ 020490af6, the KIMI_K3_FLYDSL_SWA_GQA draft backend;
# Copyright contributors to the vLLM project, Apache-2.0).
# mypy: ignore-errors
"""FlyDSL sliding-window GQA verify attention for DSpark drafts, gfx950 (device side).

Same math and tiling as vLLM's kernel (head_dim 64, GQA group 6, causal
sliding window, a few query rows per request, one wave per (request, kv head,
split), every (row, head) pair of a kv head packed into the N columns of
16-wide MFMA tiles, softmax without online rescale, Triton split combine).
What differs is the key source, which follows SGLang's Triton backend:

  * keys [0, L) of a request are its window rail: ``kv_indices[kv_indptr[r] + j]``
    is a token slot of the separate K / V buffers ``[slots, Hkv, 64]`` (bf16, or
    fp8 e4m3 widened exactly to bf16). Each lane gathers its own token, so any
    page size and any rail order work;
  * keys [L, L + q_len) are the draft block itself, read in BF16 from
    ``k_extend`` / ``v_extend`` rows ``qo_indptr[r] + j - L`` (as
    ``extend_attention_fwd`` does; they are never re-read from an fp8 cache);
  * query row i sits at relative position L + i and attends keys in
    (pos - W, pos] with W = window_left + 1 (``q - k <= window_left``).

All offsets are 32-bit: the caller checks each buffer is below 2 GiB.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

HEAD_DIM = 64
TILE = 16
WARP = 64
NEG_INF = float("-inf")
_VIEW_ELEMS = 0xFFFFFFFF


# ---- helpers (vLLM v1/attention/ops/flydsl_kernels/{buffer,mma}_utils.py) ----
def buffer_view(tensor, elem, unit_elems=1):
    it = fx.get_iter(tensor)
    elem_ptr = fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, elem.width // 8)
    it = fx.recast_iter(elem_ptr, it)
    if unit_elems == 1:
        layout = fx.make_layout(_VIEW_ELEMS, 1)
    else:
        layout = fx.make_layout((_VIEW_ELEMS, unit_elems), (1, 1))
    return fx.rocdl.make_buffer_tensor(fx.make_view(it, layout))


def _copy_atom(elem, n):
    return fx.make_copy_atom(fx.rocdl.BufferCopy(n * elem.width, 0), elem)


def load_vec(view, index, n):
    elem = view.element_type
    frag = fx.make_rmem_tensor(n, elem)
    fx.copy(_copy_atom(elem, n), fx.slice(view, (index, None)), frag)
    return fx.Vector(frag.load())


def store_vec(view, index, value, n):
    elem = view.element_type
    frag = fx.make_rmem_tensor(n, elem)
    frag.store(value)
    fx.copy(_copy_atom(elem, n), frag, fx.slice(view, (index, None)))


def _fragment(v):
    v = fx.Vector(v)
    frag = fx.make_rmem_tensor(v.numel, v.dtype)
    frag.store(v)
    return frag


def mma(atom, acc, a, b):
    c = _fragment(acc)
    fx.gemm(atom, c, _fragment(a), _fragment(b), c)
    return fx.Vector(c.load())


def _rfl(v):
    """Make a wave-uniform i32 scalar."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _fp8x4_to_f32(word):
    w = fx.Int32(word)
    a = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), w, False))
    b = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), w, True))
    return [a[0], a[1], b[0], b[1]]


def _fp8x16_to_bf16x2_i64(words):
    """16 e4m3 values (4 i32) -> two 8-element bf16 halves as i64x2 (exact)."""
    vals = []
    for i in range(4):
        vals += _fp8x4_to_f32(words[i])
    v = fx.Vector.from_elements(vals, dtype=fx.Float32).to(fx.BFloat16)
    lo = v.shuffle(v, list(range(8)))
    hi = v.shuffle(v, list(range(8, 16)))
    return lo.bitcast(fx.Int64), hi.bitcast(fx.Int64)


def _sel_i64x2(cond, a, b):
    return fx.Vector.from_elements(
        [cond.select(a[0], b[0]), cond.select(a[1], b[1])], dtype=fx.Int64
    )


def num_splits(window: int, max_rows: int, tiles_per_cta: int) -> int:
    """Splits that cover the keys of ``max_rows`` rows at any alignment."""
    max_tiles = (window - 1 + max_rows + TILE - 1) // TILE + 1
    return (max_tiles + tiles_per_cta - 1) // tiles_per_cta


def build_dspark_draft_attn_module(
    *,
    qg: int,
    num_kv_heads: int,
    n_qtiles: int,
    tiles_per_cta: int,
    window: int,
    kv_fp8: bool,
    qo_i64: bool,
    kv_indptr_i64: bool,
    kv_indices_i64: bool,
):
    QG = int(qg)
    KVH = int(num_kv_heads)
    NT = int(n_qtiles)
    TPC = int(tiles_per_cta)
    W = int(window)
    FP8 = bool(kv_fp8)
    QOS = 2 if qo_i64 else 1
    KPS = 2 if kv_indptr_i64 else 1
    KIS = 2 if kv_indices_i64 else 1
    NP = NT * 16
    D = HEAD_DIM
    ESZ = 1 if FP8 else 2
    TILE_LDS_I64 = TILE * D * 2 // 8

    @fx.struct
    class SharedStorage:
        v: fx.Array[fx.Int64, TPC * TILE_LDS_I64, 16]

    name = (
        f"sgl_dspark_draft_attn_qg{QG}_kvh{KVH}_nt{NT}_tpc{TPC}_w{W}_"
        f"{'fp8' if FP8 else 'bf16'}_i{QOS}{KPS}{KIS}"
    )

    @flyc.kernel(name=name, known_block_size=[WARP, 1, 1])
    def dspark_draft_attn_kernel(
        Q: fx.Tensor,
        KE: fx.Tensor,
        VE: fx.Tensor,
        KB: fx.Tensor,
        VB: fx.Tensor,
        QOP: fx.Tensor,
        KVP: fx.Tensor,
        KVI: fx.Tensor,
        PO: fx.Tensor,
        PML: fx.Tensor,
        stride_qt: fx.Int32,
        stride_qh: fx.Int32,
        stride_ket: fx.Int32,
        stride_keh: fx.Int32,
        stride_vet: fx.Int32,
        stride_veh: fx.Int32,
        stride_kbt: fx.Int32,
        stride_kbh: fx.Int32,
        stride_vbt: fx.Int32,
        stride_vbh: fx.Int32,
        kvi_last: fx.Int32,
        c_log2: fx.Float32,
        n_split: fx.Int32,
    ):
        lane = gpu.thread_idx.x
        r = gpu.block_idx.x
        kvh = gpu.block_idx.y
        sp = gpu.block_idx.z
        col = lane & 15
        g = lane >> 4

        qop_buf = buffer_view(QOP, fx.Int32)
        kvp_buf = buffer_view(KVP, fx.Int32)
        q_start = _rfl(qop_buf[r * QOS])
        q_len = _rfl(qop_buf[(r + 1) * QOS]) - q_start
        kv0 = _rfl(kvp_buf[r * KPS])
        rail = _rfl(kvp_buf[(r + 1) * KPS]) - kv0
        seq_len = rail + q_len
        p0 = rail
        kfirst = p0 - (W - 1)
        kfirst = (kfirst > 0).select(kfirst, 0)
        t_hi = (seq_len - 1) >> 4
        t0 = (kfirst >> 4) + sp * TPC
        lim = (q_len > 0).select(t_hi, -1)

        if t0 <= lim:
            q_buf = buffer_view(Q, fx.Int32, 4)
            ke_buf = buffer_view(KE, fx.Int32, 4)
            ve_buf = buffer_view(VE, fx.Int32, 4)
            kb_buf = buffer_view(KB, fx.Int32, 4)
            vb_buf = buffer_view(VB, fx.Int32, 4)
            kvi_buf = buffer_view(KVI, fx.Int32)
            qk_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
            pv_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            v_lds_i64 = lds.v.ptr
            v_lds_u8 = fx.recast_iter(fx.Uint8, v_lds_i64)
            neg_inf = fx.Float32(NEG_INF)
            zero_f = fx.Float32(0.0)
            zero_v4 = fx.Vector.filled(4, 0.0, fx.Float32)
            c = c_log2
            rail_m1 = (rail > 0).select(rail - 1, 0)
            q_m1 = q_len - 1

            def _slot(tok):
                """Rail slot of key ``tok`` (clamped into the rail; masked later)."""
                j = (tok < rail_m1).select(tok, rail_m1)
                idx = kv0 + j
                idx = (idx < kvi_last).select(idx, kvi_last)
                return fx.Int32(kvi_buf[idx * KIS])

            def _ext_row(tok):
                """k_extend / v_extend row of key ``tok`` >= rail (clamped)."""
                j = tok - rail
                j = (j > 0).select(j, 0)
                j = (j < q_m1).select(j, q_m1)
                return q_start + j

            def _load16(pref_buf, pref_off, ext_buf, ext_off, is_pref):
                """16 dims of one key as two bf16x8 halves (i64x2 each)."""
                if const_expr(FP8):
                    pw = load_vec(pref_buf, pref_off // 4, 4)
                    pa, pb = _fp8x16_to_bf16x2_i64([pw[j] for j in range(4)])
                else:
                    pa = load_vec(pref_buf, pref_off // 4, 4).bitcast(fx.Int64)
                    pb = load_vec(pref_buf, pref_off // 4 + 4, 4).bitcast(fx.Int64)
                ea = load_vec(ext_buf, ext_off // 2, 4).bitcast(fx.Int64)
                eb = load_vec(ext_buf, ext_off // 2 + 4, 4).bitcast(fx.Int64)
                return _sel_i64x2(is_pref, pa, ea), _sel_i64x2(is_pref, pb, eb)

            # ---- K / V tiles: issue every load up front ------------------
            k_ops = []
            tok_base = []
            v_tok = lane >> 2
            v_part = lane & 3
            for i in range_constexpr(TPC):
                ti = t0 + i
                tok_base.append(ti * TILE)
                ti_c = (ti <= t_hi).select(ti, t_hi)
                tb = ti_c * TILE
                # K: lane (col, g) holds dims [16g, 16g + 16) of token tb + col.
                tk = tb + col
                ka, kb = _load16(
                    kb_buf,
                    _slot(tk) * stride_kbt + kvh * stride_kbh + g * (16 * ESZ),
                    ke_buf,
                    _ext_row(tk) * stride_ket + kvh * stride_keh + g * 16,
                    tk < rail,
                )
                k_ops.append((ka.bitcast(fx.BFloat16), kb.bitcast(fx.BFloat16)))
                # V: lane (v_tok, v_part) holds dims [16 v_part, +16) of token tb + v_tok.
                tv = tb + v_tok
                va, vb = _load16(
                    vb_buf,
                    _slot(tv) * stride_vbt + kvh * stride_vbh + v_part * (16 * ESZ),
                    ve_buf,
                    _ext_row(tv) * stride_vet + kvh * stride_veh + v_part * 16,
                    tv < rail,
                )
                # V row-major [tile][token][64] bf16.
                v_idx = i * TILE_LDS_I64 + v_tok * (D // 4) + v_part * 4
                (v_lds_i64 + v_idx).store(va)
                (v_lds_i64 + (v_idx + 2)).store(vb)

            # ---- Q operands and per-column positions ---------------------
            q_ops = []
            pos = []
            for nt in range_constexpr(NT):
                n = nt * 16 + col
                row = n // QG
                hh = n - row * QG
                row_c = (row < q_len).select(row, 0)
                q_off = (q_start + row_c) * stride_qt + (kvh * QG + hh) * stride_qh
                q_off = q_off + g * 16
                qa = load_vec(q_buf, q_off // 2, 4).bitcast(fx.BFloat16)
                qb = load_vec(q_buf, q_off // 2 + 4, 4).bitcast(fx.BFloat16)
                q_ops.append((qa, qb))
                pos.append(p0 + row)

            # ---- QK + mask, then the column max over all tiles ------------
            s_all = []
            mx = [neg_inf for _ in range(NT)]
            for i in range_constexpr(TPC):
                s_i = []
                for nt in range_constexpr(NT):
                    acc = mma(qk_atom, zero_v4, k_ops[i][0], q_ops[nt][0])
                    acc = mma(qk_atom, acc, k_ops[i][1], q_ops[nt][1])
                    acc = acc * c
                    els = []
                    for e in range_constexpr(4):
                        tok = tok_base[i] + g * 4 + e
                        ok = (tok <= pos[nt]) & (tok > pos[nt] - W)
                        els.append(ok.select(acc[e], neg_inf))
                    v = fx.Vector.from_elements(els, dtype=fx.Float32)
                    s_i.append(v)
                    mx[nt] = fx.max(mx[nt], v.reduce(fx.ReductionOp.MAX))
                s_all.append(s_i)
            m_safe = []
            for nt in range_constexpr(NT):
                m = mx[nt]
                m = fx.max(m, m.shuffle_xor(16, WARP))
                m = fx.max(m, m.shuffle_xor(32, WARP))
                mx[nt] = m
                m_safe.append((m > neg_inf).select(m, zero_f))

            # V tiles were written by other lanes: drain the LDS writes.
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()

            # ---- P = exp2(s - m), PV --------------------------------------
            acc_o = [[zero_v4 for _ in range(4)] for _ in range(NT)]
            lsum = [zero_f for _ in range(NT)]
            v_lane_byte = v_tok * (D * 2) + v_part * 8
            for i in range_constexpr(TPC):
                v_ops = []
                for h in range_constexpr(4):
                    ptr = fx.to_llvm_ptr(
                        v_lds_u8 + (v_lane_byte + i * (TILE * D * 2) + h * 32)
                    )
                    raw = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), ptr).result
                    v_ops.append(fx.Vector(raw).bitcast(fx.BFloat16))
                for nt in range_constexpr(NT):
                    ps = []
                    for e in range_constexpr(4):
                        d = s_all[i][nt][e] - m_safe[nt]
                        ps.append(d.exp2(fastmath=arith.FastMathFlags.fast))
                    p = fx.Vector.from_elements(ps, dtype=fx.Float32)
                    lsum[nt] = lsum[nt] + p.reduce(fx.ReductionOp.ADD)
                    p_op = p.to(fx.BFloat16)
                    for h in range_constexpr(4):
                        acc_o[nt][h] = mma(pv_atom, acc_o[nt][h], v_ops[h], p_op)

            # ---- partials --------------------------------------------------
            po_buf = buffer_view(PO, fx.Float32, 4)
            pml_buf = buffer_view(PML, fx.Float32)
            cta = (r * KVH + kvh) * n_split + sp
            for nt in range_constexpr(NT):
                n = nt * 16 + col
                for h in range_constexpr(4):
                    off = (cta * NP + n) * D + h * 16 + g * 4
                    store_vec(po_buf, off, acc_o[nt][h], 4)
                l = lsum[nt]
                l = l + l.shuffle_xor(16, WARP)
                l = l + l.shuffle_xor(32, WARP)
                lsum[nt] = l
            if g == 0:
                for nt in range_constexpr(NT):
                    n = nt * 16 + col
                    pml_buf[(cta * 2) * NP + n] = mx[nt]
                    pml_buf[(cta * 2 + 1) * NP + n] = lsum[nt]

    @flyc.jit
    def launch_dspark_draft_attn(
        Q,
        KE,
        VE,
        KB,
        VB,
        QOP,
        KVP,
        KVI,
        PO,
        PML,
        stride_qt,
        stride_qh,
        stride_ket,
        stride_keh,
        stride_vet,
        stride_veh,
        stride_kbt,
        stride_kbh,
        stride_vbt,
        stride_vbh,
        kvi_last,
        c_log2,
        n_split,
        n_req,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dspark_draft_attn_kernel(
            Q,
            KE,
            VE,
            KB,
            VB,
            QOP,
            KVP,
            KVI,
            PO,
            PML,
            stride_qt,
            stride_qh,
            stride_ket,
            stride_keh,
            stride_vet,
            stride_veh,
            stride_kbt,
            stride_kbh,
            stride_vbt,
            stride_vbh,
            kvi_last,
            c_log2,
            n_split,
        ).launch(
            grid=(fx.Int64(n_req), KVH, fx.Int64(n_split)),
            block=(WARP, 1, 1),
            stream=stream,
        )

    return launch_dspark_draft_attn
