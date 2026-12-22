"""Head-to-Head Exact BF16-Input Target Writer v3 + Exact KS=4 QKV on Real SGLang NVFP4 Layouts.

Compares directly on MI350X against:
  - Stock QKV + Stock Triton (AKR_NORM_ROPE=True)
  - Stock QKV + Codex's existing BF16 writer (`_sg_msa_ordered_bf16`)
  - Exact KS=4 QKV (`ks4_m64_n160_w5_l1_lw3_w2`, 14.15B live bytes) + Codex's existing BF16 writer
  - Stock QKV + Neon Writer v3 (`multi-head Q cos/sin sharing, KV/Index-first scheduling, 0 wasted waves, coalesced i64 NVFP4 stores`)
  - Exact KS=4 QKV + Neon Writer v3

Exact real SGLang NVFP4 live layouts:
  - Main KV: `[num_pages, 18432]` uint8 (`K pay 0..8192`, `K sc 8192..9216`, `V pay 9216..17408`, `V sc 17408..18432`)
  - Index K: `[num_pages, 9216]` uint8 (`IK pay 0..8192`, `IK sc 8192..9216`)
  - Unified backing buffer `[m * 2432]` bf16 -> `(q[m,2048], k[m,128], v[m,128], ik[m,128])` + `iq[m,128]` float8_e4m3fn
  - BF16 `cos_sin_cache`, `AKR_NORM_ROPE=True` FP32 pre-RoPE FMA math, `[-448, 448]` FP8 clamp for heavy tails.
"""
import functools
import struct
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.attention.minimax_m31.nvfp4.norm_rope_insert_d128_rot64_p128.kernel import (
    BLK,
    D,
    F448,
    F448N,
    PRELOAD_HINTS as NR_PRELOAD_HINTS,
    _bf16x4,
    _bits,
    _f32,
    _gptr,
    _iq_fp8,
    _maxnum,
    _minnum,
    _pk_bf16,
    _quant4,
    _rsq,
    _xor_lane,
    _xsum,
)
from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.tensor_shim import _run_compiled
from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_decode import PRELOAD_HINTS as GEMM_PRELOAD_HINTS
from sgl_amd_mono.ops.common.warm_up import launcher
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl.experimental import sched_vgpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

N, K = 2560, 6144
NQ, NKV, NIQ = 16, 1, 1
ROTARY_DIM = 64
HALF = ROTARY_DIM // 2
ROW = 2560
SIDE = NKV * BLK * 72  # 9216 bytes
LDS_MAX = 160 * 1024
CNT_STRIDE = 32
EPOCH = 8
VMCNT_MAX = 63


def _raw(v):
    return v.ir_value() if (not isinstance(v, ir.Value) and hasattr(v, "ir_value")) else v


def _addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _asm_void(operands, asm_string, constraints, clobbers=""):
    if clobbers:
        constraints = f"{constraints},{clobbers}"
    llvm.inline_asm(None, operands, asm_string, constraints, has_side_effects=True)


def _uniform_i32(value):
    raw = fx.as_ir_value(value) if not isinstance(value, ir.Value) else value
    if raw.type != T.i32:
        raw = fx.as_ir_value(fx.Int32(raw))
    return fx.rocdl.readfirstlane(T.i32, raw)


def _pack8(h0, h1):
    a, b = Vec(h0), Vec(h1)
    return Vec.from_elements([a[k] for k in range(4)] + [b[k] for k in range(4)], fx.Int32)


def _mfma_v(w_op, a_op, acc, sw, sa, jw, ia, k2, vgpr_reg):
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else sched_vgpr(acc, regnum=vgpr_reg)
    r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [
            fx.as_ir_value(w_op), fx.as_ir_value(a_op), fx.as_ir_value(c), 0, 0,
            jw + 2 * k2, fx.as_ir_value(sw), ia + 2 * k2, fx.as_ir_value(sa),
        ],
    )
    return sched_vgpr(r, regnum=vgpr_reg)


def _exact_sglang_sum_sq(e, hl, hi16):
    """Exact bit-for-bit match to SGLang _chunk_pair_sum_of_squares & Codex _sg_msa_ordered_bf16."""
    lower = (hl & 2) == 0
    ss_parts = []
    for i in range_constexpr(4):
        peer = _xor_lane(_bits(e[i]), 2, hi16).bitcast(fx.Float32)
        lo_val = lower.select(e[i], peer)
        hi_val = lower.select(peer, e[i])
        folded = fx.math.fma(hi_val, hi_val, lo_val * lo_val)
        ss_parts.append(_xsum(folded, 1))
    ss = (ss_parts[0] + ss_parts[2]) + (ss_parts[1] + ss_parts[3])
    for m in (4, 8, 16):
        ss = _xsum(ss, m)
    return ss


# === PART 1: NEON WRITER V3 (MULTI-HEAD Q SHARING + KV/IDX-FIRST + COALESCED I64 NVFP4 STORES) ===
@functools.cache
@launcher
def compile_neon_writer_v3(q_hpw: int = 4, nw: int = 4, vec_kv_store: bool = True, kv_first: bool = True):
    """Exact zero-scratch, zero-LDS BF16-input target writer for real SGLang NVFP4 layouts.

    Parameters:
      q_hpw: Q heads per wave (2, 4, or 8; 16 % q_hpw == 0). Shares ONE pos, ONE cos/sin, ONE qw load across q_hpw heads!
      nw: waves per workgroup (2 or 4).
      vec_kv_store: if True, packs NVFP4 payload into 8x i64 coalesced stores and scales into 1x i64 store per token!
      kv_first: if True, launches KV/Index WGs (K, V, IK, IQ) at bx=0.. before Q WGs so slow scattered stores finish early.

    Grid geometry at M=256 (128 token-pairs):
      - Non-Q: 128 pairs x 4 heads (K, V, IK, IQ) = 512 waves -> 512 // nw WGs (0 wasted padding waves!)
      - Q: 128 pairs x (16 // q_hpw) waves -> (128 * (16 // q_hpw)) // nw WGs
      - e.g. (q_hpw=4, nw=4): 128 non-Q WGs + 128 Q WGs = EXACTLY 256 WGs (1.0x MI350X CU wave!)
      - e.g. (q_hpw=2, nw=4): 128 non-Q WGs + 256 Q WGs = 384 WGs (1.5x CUs)
      - e.g. (q_hpw=4, nw=2): 256 non-Q WGs + 256 Q WGs = 512 WGs (2.0x CUs)
    """
    assert q_hpw in (1, 2, 4, 8) and (NQ % q_hpw == 0)
    assert nw in (2, 4)
    q_waves_per_pair = NQ // q_hpw
    name = f"neon_ordered_bf16_v3_qhpw{q_hpw}_nw{nw}_v{int(vec_kv_store)}_kvf{int(kv_first)}"

    @flyc.kernel(name=name, known_block_size=[64 * nw, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_slab: fx.Int64,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_cs: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_iq_st: fx.Int32,
        i32_eps: fx.Int32,
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        hl = lane % 32
        hi16 = (hl & 16) != 0
        dim0 = hl * 4
        first = dim0 < HALF
        in_rope = dim0 < ROTARY_DIM
        eps = i32_eps.bitcast(fx.Float32)

        n_pairs = (i32_n + 1) // 2
        n_nonq_wgs = (n_pairs * 4 + (nw - 1)) // nw
        n_q_wgs = (n_pairs * q_waves_per_pair + (nw - 1)) // nw

        slab = buffer_ops.create_buffer_resource_from_addr(arg_slab, num_records_bytes=fx.Int64(i32_n) * (ROW * 2))
        pos_r = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
        cs_r = buffer_ops.create_buffer_resource_from_addr(arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROTARY_DIM * 2))

        def load_bf16x4(tok, col_elem, live):
            raw = Vec(buffer_ops.buffer_load(slab, (tok * ROW + col_elem + dim0) // 2, vec_width=2, dtype=fx.Int32, mask=live))
            return _bf16x4(raw)

        def load_paired_cs(pos32, live):
            raw = Vec(buffer_ops.buffer_load(cs_r, (pos32 * ROTARY_DIM + dim0) // 2, vec_width=2, dtype=fx.Int32, mask=live & in_rope))
            other = [_xor_lane(raw[i], HALF // 4, hi16) for i in range_constexpr(2)]
            cosv = Vec.from_elements([first.select(raw[i], other[i]) for i in range_constexpr(2)], fx.Int32)
            sinv = Vec.from_elements([first.select(other[i], raw[i]) for i in range_constexpr(2)], fx.Int32)
            return _bf16x4(cosv), _bf16x4(sinv)

        def norm_rope_bf16(e, w, cos, sin):
            ss = _exact_sglang_sum_sq(e, hl, hi16)
            r = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))
            nrm = [(e[i] * r) * (fx.Float32(1.0) + w[i]) for i in range_constexpr(4)]
            out = []
            for i in range_constexpr(4):
                pr = _xor_lane(_bits(nrm[i]), HALF // 4, hi16).bitcast(fx.Float32)
                ps = pr * sin[i]
                roped = fx.math.fma(nrm[i], cos[i], first.select(-ps, ps))
                out.append(in_rope.select(roped, nrm[i]))
            return Vec.from_elements([_pk_bf16(out[0], out[1]), _pk_bf16(out[2], out[3])], fx.Int32)

        def store_nvfp4_page(page_base, tp_, codes_u32, sf8_u32, do_store):
            if const_expr(vec_kv_store):
                # Coalesce 4 lanes -> 8-byte i64 payload store (8 stores/row instead of 32 i16 stores!)
                p_hi = _xor_lane(codes_u32, 1, hi16)
                dw = (codes_u32 & 0xFFFF) | ((p_hi & 0xFFFF) << 16)
                dw_hi = _xor_lane(dw, 2, hi16)
                qw_pay = (dw.to(fx.Uint32).to(fx.Uint64) | (dw_hi.to(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Int64)
                # Coalesce all 8 scale bytes -> ONE 8-byte i64 scale store per token!
                s0 = sf8_u32 & 0xFF
                s1 = _xor_lane(s0, 4, hi16) & 0xFF
                pair16 = s0 | (s1 << 8)
                p2 = _xor_lane(pair16, 8, hi16) & 0xFFFF
                sdw = pair16 | (p2 << 16)
                sdw_hi = _xor_lane(sdw, 16, hi16)
                qw_sc = (sdw.to(fx.Uint32).to(fx.Uint64) | (sdw_hi.to(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Int64)
                if do_store:
                    if (hl & 3) == 0:
                        dp = _gptr(page_base + fx.Int64(tp_ * 64 + (hl >> 2) * 8), T.i64, 8)
                        dp[0] = qw_pay
                    if hl == 0:
                        sp = _gptr(page_base + fx.Int64(BLK * 64 + tp_ * 8), T.i64, 8)
                        sp[0] = qw_sc
            else:
                dp = _gptr(page_base + fx.Int64(tp_ * 64 + hl * 2), T.i16, 2)
                sp = _gptr(page_base + fx.Int64(BLK * 64 + tp_ * 8 + (hl // 4)), T.i8, 1)
                if do_store:
                    dp[0] = codes_u32.to(fx.Int16)
                    if (hl & 3) == 0:
                        sp[0] = sf8_u32.to(fx.Int8)

        is_nonq_wg = (fx.Int32(bx) < n_nonq_wgs) if const_expr(kv_first) else (fx.Int32(bx) >= n_q_wgs)

        if is_nonq_wg:
            # Wave handles one of the 4 non-Q heads for a token pair: role 0=V, 1=K, 2=IK, 3=IQ
            nonq_bx = fx.Int32(bx) if const_expr(kv_first) else (fx.Int32(bx) - n_q_wgs)
            wid = nonq_bx * nw + wave
            pair_id = wid // 4
            role = wid % 4
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n
            sl_r = buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=fx.Int64(i32_n) * 8)
            isl_r = buffer_ops.create_buffer_resource_from_addr(arg_islot, num_records_bytes=fx.Int64(i32_n) * 8)
            aux = buffer_ops.create_buffer_resource_from_addr(
                arg_q + fx.Int64(i32_n) * (2048 * 2), num_records_bytes=fx.Int64(i32_n) * (3 * D * 2)
            )
            if role == 0:
                # V head: no norm/RoPE, write BF16 to aux[1] and NVFP4 to main KV side 1 (skip slot <= 0)
                slot = fx.Int32(buffer_ops.buffer_load(sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
                vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
                xs = load_bf16x4(tok, (NQ + NKV) * D, live)
                vo = Vec.from_elements([_pk_bf16(xs[0], xs[1]), _pk_bf16(xs[2], xs[3])], fx.Int32)
                buffer_ops.buffer_store(vo, aux, (i32_n + tok) * (D // 2) + hl * 2, mask=live)
                codes, sf = _quant4(xs, vs, fx.Float32(1.0) / vs)
                page_v = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
                store_nvfp4_page(page_v, slot & (BLK - 1), codes, sf, live & (slot > 0))
            elif role == 3:
                # Index-Q head: norm + RoPE + clamp[-448, 448] + E4M3 store
                pos32 = fx.Int32(buffer_ops.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
                wr = buffer_ops.create_buffer_resource_from_addr(arg_iqw, num_records_bytes=D * 2)
                w = _bf16x4(Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32)))
                cos, sin = load_paired_cs(pos32, live)
                e = load_bf16x4(tok, (NQ + 2 * NKV) * D, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                f = [_minnum(_maxnum(x, _f32(F448N)), _f32(F448)) for x in _bf16x4(qv)]
                word = _iq_fp8(f[2], f[3], _iq_fp8(f[0], f[1], fx.Int32(0), False), True)
                iq_r = buffer_ops.create_buffer_resource_from_addr(arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st))
                buffer_ops.buffer_store(word, iq_r, tok * i32_iq_st + dim0, mask=live, offset_is_bytes=True)
            else:
                # K (role == 1) or IK (role == 2)
                is_k = role == 1
                pos32 = fx.Int32(buffer_ops.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
                kslot = fx.Int32(buffer_ops.buffer_load(sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & is_k))
                islot = fx.Int32(buffer_ops.buffer_load(isl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & (role == 2)))
                slot = is_k.select(kslot, islot)
                w_addr = is_k.select(arg_kw, arg_ikw)
                wr = buffer_ops.create_buffer_resource_from_addr(w_addr, num_records_bytes=D * 2)
                w = _bf16x4(Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32)))
                cos, sin = load_paired_cs(pos32, live)
                col_elem = is_k.select(fx.Int32(NQ * D), fx.Int32((NQ + 2 * NKV + NIQ) * D))
                e = load_bf16x4(tok, col_elem, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                plane = is_k.select(fx.Int32(0), fx.Int32(2))
                buffer_ops.buffer_store(qv, aux, (plane * i32_n + tok) * (D // 2) + hl * 2, mask=live)
                gs = is_k.select(fx.Float32(_gptr(arg_ks, T.f32, 4)[0]), fx.Float32(1.0))
                codes, sf = _quant4(_bf16x4(qv), gs, fx.Float32(1.0) / gs)
                page_k = is_k.select(
                    arg_kv + fx.Int64(slot >> 7) * i64_kv_st,
                    arg_idx + fx.Int64(slot >> 7) * i64_idx_st,
                )
                min_slot = is_k.select(fx.Int32(1), fx.Int32(0))
                store_nvfp4_page(page_k, slot & (BLK - 1), codes, sf, live & (slot >= min_slot))
        else:
            # Q wave: processes q_hpw consecutive Q heads for 1 token-pair sharing ONE pos, ONE cos/sin, ONE qw!
            q_bx = (fx.Int32(bx) - n_nonq_wgs) if const_expr(kv_first) else fx.Int32(bx)
            wid = q_bx * nw + wave
            pair_id = wid // q_waves_per_pair
            h_grp = wid % q_waves_per_pair
            h0 = h_grp * q_hpw
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n

            pos32 = fx.Int32(buffer_ops.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
            wr = buffer_ops.create_buffer_resource_from_addr(arg_qw, num_records_bytes=D * 2)
            w = _bf16x4(Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32)))
            cos, sin = load_paired_cs(pos32, live)
            # Issue all q_hpw BF16 loads back-to-back to maximize MLP!
            es = [load_bf16x4(tok, (h0 + hi) * D, live) for hi in range_constexpr(q_hpw)]
            q_r = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=fx.Int64(i32_n) * (NQ * D * 2))
            for hi in range_constexpr(q_hpw):
                qv = norm_rope_bf16(es[hi], w, cos, sin)
                buffer_ops.buffer_store(qv, q_r, tok * (NQ * D // 2) + (h0 + hi) * (D // 2) + hl * 2, mask=live)

    @flyc.jit
    def launch_v3(
        arg_slab: fx.Int64, arg_q: fx.Int64, arg_iq: fx.Int64,
        arg_qw: fx.Int64, arg_kw: fx.Int64, arg_iqw: fx.Int64, arg_ikw: fx.Int64,
        arg_cs: fx.Int64, arg_pos: fx.Int64, arg_slot: fx.Int64, arg_islot: fx.Int64,
        arg_kv: fx.Int64, arg_idx: fx.Int64, arg_ks: fx.Int64, arg_vs: fx.Int64,
        i32_n: fx.Int32, i32_iq_st: fx.Int32, i64_kv_st: fx.Int64, i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32, i32_eps: fx.Int32, stream: fx.Stream,
    ):
        n_pairs = (i32_n + 1) // 2
        grid = (n_pairs * 4 + (nw - 1)) // nw + (n_pairs * q_waves_per_pair + (nw - 1)) // nw
        kernel(
            i32_n, i32_cs_rows, arg_slab, arg_pos, arg_slot, arg_islot, arg_cs,
            arg_qw, arg_kw, arg_iqw, arg_ikw, arg_q, arg_iq, arg_kv, arg_idx, arg_ks, arg_vs,
            i64_kv_st, i64_idx_st, i32_iq_st, i32_eps,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * nw, 1, 1), stream=stream)

    launch_v3.kernel_name = name
    launch_v3.compile_hints = NR_PRELOAD_HINTS
    return launch_v3


# === PART 2: EXACT KS=4 QKV (14.15B-byte live-verified ks4_m64_n160_w5_l1_lw3_w2 from job 2001280) ===
@functools.cache
@launcher
def compile_ks4_qkv():
    RT, NIW, NWM, NL, KS, LW, W_CM, SLAB_CM = 4, 2, 5, 1, 4, 3, 2, 1
    KSTEPS = K // 128
    SWG = KSTEPS // KS
    BN = 16 * NIW * NWM
    BM = 16 * RT
    SCB = K // 256
    RP = (RT + 1) // 2
    CP = NIW // 2
    NT = RT * NIW
    SLOT = RT * 2048 + RP * 256
    NWAVE = NWM + NL

    def step_blocks(s):
        bl = [("a", rt, h) for rt in range(RT) for h in range(2)]
        if s % 2 == 0:
            bl += [("s", rp, 0) for rp in range(RP)]
        return bl

    def loader_blocks(l, s):
        return [b for j, b in enumerate(step_blocks(s)) if j % NL == l]

    r_max = min(LDS_MAX // SLOT, SWG)
    while r_max > 2 and any(sum(len(loader_blocks(l, s)) for s in range(r_max - 1)) > VMCNT_MAX for l in range(NL)):
        r_max -= 1
    R = r_max
    groups = [list(range(g * NT // KS, (g + 1) * NT // KS)) for g in range(KS)]

    @fx.struct
    class Shared:
        ring: fx.Array[fx.Uint8, R * SLOT, 16]

    name = f"neon_v3_ks4_qkv_m64_n160_w5_l1_lw3_r{R}"

    @flyc.kernel(name=name, known_block_size=[64 * NWAVE, 1, 1])
    def kernel(
        i32_m: fx.Int32, a_scale_bytes: fx.Int32, n_mb: fx.Int32,
        arg_w: fx.Int64, arg_ws: fx.Int64, arg_as: fx.Int64, arg_a: fx.Int64,
        arg_out: fx.Int64, arg_slab: fx.Int64, arg_cnt: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        x = bx % 8
        kz = (bx // 8) % KS
        g = bx // (8 * KS)
        tile = g * 8 + x
        mb = g % n_mb
        nb = (g // n_mb) * 8 + x
        lds_base = fx.Int32(fx.ptrtoint(smem.ring.ptr))
        kstep0 = kz * SWG

        if wave >= NWM:
            a_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_a, num_records_bytes=n_mb * (BM * K))
            as_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_as, num_records_bytes=a_scale_bytes)
            a_voff = [(mb * RT + rt) * (16 * K) + lane * 16 for rt in range_constexpr(RT)]
            s_voff = [(((mb * RT) // 2 + rp) * SCB * 64 + lane) * 4 for rp in range_constexpr(RP)]
            ring_s = _uniform_i32(lds_base)

            def issue(s, blk):
                kind, i, h = blk
                slot = s % R
                if const_expr(kind == "a"):
                    m0 = ring_s + slot * SLOT + i * 2048 + h * 1024
                    soff = _uniform_i32((kstep0 + s) * 2048 + h * 1024)
                    _asm_void([fx.as_ir_value(fx.Int32(m0)), fx.as_ir_value(fx.Int32(a_voff[i])),
                               fx.as_ir_value(a_rsrc), fx.as_ir_value(fx.Int32(soff))],
                              "s_mov_b32 m0, $0\nbuffer_load_dwordx4 $1, $2, $3 offen lds", "s,v,s,s", "~{m0}")
                else:
                    m0 = ring_s + slot * SLOT + RT * 2048 + i * 256
                    soff = _uniform_i32(((kstep0 + s) // 2) * 256)
                    _asm_void([fx.as_ir_value(fx.Int32(m0)), fx.as_ir_value(fx.Int32(s_voff[i])),
                               fx.as_ir_value(as_rsrc), fx.as_ir_value(fx.Int32(soff))],
                              "s_mov_b32 m0, $0\nbuffer_load_dword $1, $2, $3 offen lds", "s,v,s,s", "~{m0}")

            for s in range_constexpr(R - 1):
                for blk in loader_blocks(0, s):
                    issue(s, blk)
            for s in range_constexpr(SWG):
                younger = sum(len(loader_blocks(0, t)) for t in range(s + 1, min(s + R - 1, SWG)))
                _asm_void([], f"s_waitcnt vmcnt({younger})", "")
                _asm_void([], "s_barrier", "")
                if const_expr(s + R - 1 < SWG):
                    for blk in loader_blocks(0, s + R - 1):
                        issue(s + R - 1, blk)
        else:
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K)
            ws_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_ws, num_records_bytes=(N // 32) * SCB * 256)
            n16 = [nb * (NIW * NWM) + wave * NIW + ni for ni in range_constexpr(NIW)]
            w_dw = (n16[0] * (16 * K) + kstep0 * 2048 + (lane // 16) * 256 + (lane % 16) * 16) // 4
            sc_k = (kstep0 // 2) * 64
            ws_dw = [((n16[2 * cp] // 2) * SCB) * 64 + sc_k + lane for cp in range_constexpr(CP)]

            def load_pair(ni, s):
                kw = dict(vec_width=4, dtype=fx.Int32, cache_modifier=W_CM)
                soff = ni * (16 * K) + s * 2048
                return _pack8(buffer_ops.buffer_load(w_rsrc, w_dw, soffset_bytes=soff, **kw),
                              buffer_ops.buffer_load(w_rsrc, w_dw, soffset_bytes=soff + 1024, **kw))

            def load_w_scales(p):
                return [fx.Int32(buffer_ops.buffer_load(ws_rsrc, d, vec_width=1, dtype=fx.Int32, soffset_bytes=p * 256)) for d in ws_dw]

            ring_v = lds_base + lane * 16
            sring_v = lds_base + lane * 4
            def lds_ptr(addr): return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(addr)))
            def lds_gep(ptr, byte_off): return llvm.getelementptr(ir.Type.parse("!llvm.ptr<3>"), ptr, [], [byte_off], T.i8, llvm.GEPNoWrapFlags.inbounds)

            def read_a(s, rt):
                slot_p = lds_ptr(ring_v + (s % R) * SLOT)
                return _pack8(Vec(llvm.load(T.vec(4, T.i32), lds_gep(slot_p, rt * 2048), alignment=16)),
                              Vec(llvm.load(T.vec(4, T.i32), lds_gep(slot_p, rt * 2048 + 1024), alignment=16)))

            def read_a_scale(s, rp):
                slot_p = lds_ptr(sring_v + (s % R) * SLOT)
                return fx.Int32(llvm.load(T.i32, lds_gep(slot_p, RT * 2048 + rp * 256), alignment=4))

            acc = [[None] * NIW for _ in range(RT)]
            wq = [None] * SWG
            lw_sc = min(SWG // 2, (LW + 2) // 2 + 1)
            wsc = [None] * (SWG // 2)
            for p in range_constexpr(lw_sc): wsc[p] = load_w_scales(p)
            fx.rocdl.sched_barrier(0)
            for s in range_constexpr(LW): wq[s] = [load_pair(ni, s) for ni in range_constexpr(NIW)]
            fx.rocdl.sched_barrier(0)
            sw = sa = None
            for s in range_constexpr(SWG):
                if const_expr(s + LW < SWG): wq[s + LW] = [load_pair(ni, s + LW) for ni in range_constexpr(NIW)]
                if const_expr(s % 2 == 0 and s // 2 + lw_sc < SWG // 2): wsc[s // 2 + lw_sc] = load_w_scales(s // 2 + lw_sc)
                fx.rocdl.sched_barrier(0); _asm_void([], "s_barrier", ""); fx.rocdl.sched_barrier(0)
                bb = wq[s]
                if const_expr(s % 2 == 0):
                    sw = wsc[s // 2]; wsc[s // 2] = None
                    sa = [read_a_scale(s, rp) for rp in range_constexpr(RP)]
                aq = [None] * RT
                for rt in range_constexpr(min(2, RT)): aq[rt] = read_a(s, rt)
                for rt in range_constexpr(RT):
                    if const_expr(rt + 2 < RT): aq[rt + 2] = read_a(s, rt + 2)
                    for ni in range_constexpr(NIW):
                        acc[rt][ni] = _mfma_v(bb[ni], aq[rt], acc[rt][ni], sw[ni // 2], sa[rt // 2], ni % 2, rt % 2, s % 2, vgpr_reg=8 + (rt * NIW + ni) * 4)
                    aq[rt] = None; fx.rocdl.sched_barrier(0)
                wq[s] = None

            fx.rocdl.sched_barrier(0)
            flat = [acc[rt][ni] for rt in range(RT) for ni in range(NIW)]
            slab_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_slab, num_records_bytes=0x7FFFFFFF)
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=i32_m * (N * 2))
            def slab_off(k): return ((tile * KS + k) * NWM + wave) * (NT * 1024) + lane * 16
            def store_out(i, v):
                row = mb * BM + (i // NIW) * 16 + (lane % 16)
                col = n16[i % NIW] * 16 + (lane // 16) * 4
                buffer_ops.buffer_store(v.to(fx.BFloat16).bitcast(fx.Int32), out_rsrc, (row * N + col) * 2, offset_is_bytes=True, mask=row < i32_m)
            cnt_addr = arg_cnt + fx.Int64((tile * NWM + wave) * (CNT_STRIDE * 4))
            def atomic_add(value):
                ptr = fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), cnt_addr)
                return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=4).result)
            for r in range_constexpr(KS):
                if kz == r:
                    mine = groups[r]
                    for i in [i for gi in range(KS) if gi != r for i in groups[gi]]:
                        buffer_ops.buffer_store(Vec(flat[i]).bitcast(fx.Int32), slab_rsrc, slab_off(r) + i * 1024, offset_is_bytes=True)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if lane == 0:
                        old = atomic_add(2); base = old - (old & (EPOCH - 1)); arrived = old + 2 - base
                        while arrived < EPOCH: arrived = atomic_add(0) - base
                    parts = [[None if k == r else Vec(buffer_ops.buffer_load(slab_rsrc, (slab_off(k) + i * 1024) // 4, vec_width=4, dtype=fx.Int32, cache_modifier=SLAB_CM)).bitcast(fx.Float32) for k in range_constexpr(KS)] for i in mine]
                    for j, i in enumerate(mine):
                        v = None
                        for k in range_constexpr(KS):
                            p = Vec(flat[i]) if k == r else parts[j][k]
                            v = p if v is None else v + p
                        store_out(i, v)

    @flyc.jit
    def launch(A: fx.Tensor, W: fx.Tensor, OUT: fx.Tensor, A_scale: fx.Tensor, W_scale: fx.Tensor,
               SLAB: fx.Tensor, CNT: fx.Tensor, i32_m: fx.Int32, a_scale_bytes: fx.Int32, n_mb: fx.Int32,
               grid: fx.Int32, stream: fx.Stream):
        kernel(i32_m, a_scale_bytes, n_mb, _addr(W), _addr(W_scale), _addr(A_scale), _addr(A), _addr(OUT),
               _addr(SLAB), _addr(CNT)).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * NWAVE, 1, 1), stream=stream)
    launch.kernel_name = name
    launch.compile_hints = GEMM_PRELOAD_HINTS
    return launch


_CNT_CACHE = {}
_SLAB_CACHE = {}


def get_scratch(device):
    cnt = _CNT_CACHE.get(device)
    if cnt is None:
        cnt = torch.zeros(128 * 8 * CNT_STRIDE, dtype=torch.int32, device=device)
        torch.cuda.current_stream(device).synchronize()
        _CNT_CACHE[device] = cnt
    slab = _SLAB_CACHE.get(device)
    if slab is None:
        slab = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)
        _SLAB_CACHE[device] = slab
    return slab, cnt


def run_ks4_qkv(codes, scales, w, ws, m):
    dev = codes.device
    slab, cnt = get_scratch(dev)
    qkv = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
    u8 = lambda t: t.view(torch.uint8).view(-1)  # noqa: E731
    n_mb = -(-m // 64)
    grid = 16 * n_mb * 4
    _run_compiled(
        compile_ks4_qkv(), u8(codes), u8(w), u8(qkv), u8(scales), u8(ws), slab, u8(cnt),
        m, scales.numel() * scales.element_size(), n_mb, grid, torch.cuda.current_stream(dev),
    )
    return qkv


def run_neon_writer_v3(qkv, ins, eps, *, q_hpw=4, nw=4, vec_kv_store=True, kv_first=True):
    """Exact same contract as Codex `_reduce(qkv, ins, eps)`."""
    (qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs, q, iq) = ins
    m = qkv.shape[0]
    _run_compiled(
        compile_neon_writer_v3(q_hpw=q_hpw, nw=nw, vec_kv_store=vec_kv_store, kv_first=kv_first),
        qkv.data_ptr(), q.data_ptr(), iq.data_ptr(), qw.data_ptr(), kw.data_ptr(), iqw.data_ptr(), ikw.data_ptr(),
        cs.data_ptr(), pos.data_ptr(), slot.data_ptr(), islot.data_ptr(), kv.data_ptr(), idx.data_ptr(),
        ks.data_ptr(), vs.data_ptr(), m, iq.stride(0), kv.stride(0), idx.stride(0), cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0], torch.cuda.current_stream(qkv.device),
    )


