"""MXFP4-weight x FP8-activation expert projections for many tokens on gfx950 (FlyDSL): the large-M module's
grouped GEMMs (``mxfp4_w4a16_moe_large_m_rocm``) for shapes whose column count is a multiple of 256 and whose depth
is a multiple of 512, on the scaled MFMA (``v_mfma_scale_f32_16x16x128_f8f6f4``, E2M1 weights x E4M3 activations,
one UE8M0 scale a 32-K block on both sides).

Activations are quantized to MXFP8 (E4M3, one UE8M0 scale a 32-value block along K), the rule of Ergo's Blackwell
MegaMoE (its token-row pre-dispatch and its ReLU² FC1 epilogue): amax = max(|x| of the block, 1e-10), scale =
2 ^ ceil(log2(amax * fp32(1 / 448))) (the biased exponent of the fp32 product, plus one when its mantissa is not
zero), the values multiplied by the scale's inverse (exact), clamped to +-448 and rounded to nearest even E4M3.
The token rows are quantized by ``quantize_rows`` before the up projection; the up projection quantizes its ReLU²
rows (rounded to bf16 first, as MegaMoE's epilogue does) in its epilogue for the down projection, a 32-column
block's amax shared across lane groups by lane swaps. Deterministic: a row's values and scales do not depend on
the batch or the launch.

A 1-D grid over (sorted row block of 64 routes, 256 output columns), row-block major; blocks of other ranks'
experts and blocks past ``num_tokens_post_padded`` do nothing (the down projection's first column block still
writes their routes' index, -1). Four waves take 64 columns each over all 64 rows and walk K in steps of 256 (two
MFMA K chunks of 128):

  * activations: each step's 64 rows (256 E4M3 bytes, 16-byte pieces, 16 lanes a row) and their 8 scale bytes are
    loaded two steps ahead into registers and stored to one of two LDS buffers; one workgroup barrier a step,
    ``s_waitcnt lgkmcnt(0)`` + ``s_barrier`` only, so global loads stay in flight;
  * weights: each wave reads its rows' step (128 packed bytes, a whole line) one step ahead, stages it in its own
    LDS rows and reads back the 16 bytes (K 32 g .. + 31 of a chunk) lane group g's MFMA operand holds; the
    weight scales of two steps are loaded at a time;
  * the MFMA takes the weights as its first operand (E2M1, ``cbsz`` 4) and the activations as its second (E4M3:
    a lane holds K 16 g .. + 15 and 64 + 16 g .. + 15 of a chunk), each lane supplying its row's scale of K block
    g of the chunk.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
import triton.language as tl
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import (
    SCHED_ALL_BUT_LDS,
    _i32,
    _rsrc,
)

THREADS = 256
BLOCK_M = 64  # routes a sorted block
BLOCK_N = 256  # output columns a workgroup
STEP = 256  # K a step: two MFMA chunks of 128
UNROLL = (
    2  # steps an iteration of the K loop: one weight scale load (16 blocks) a column
)
AROW = 272  # bytes of a staged activation row (256 + 16 padding)
WROW = 36  # dwords of a staged weight row (128 bytes = one step, + 16 padding)
E4M3_MAX = 448.0
INV_E4M3_MAX = float(torch.tensor(1.0 / E4M3_MAX, dtype=torch.float32))  # fp32(1 / 448)
AMAX_FLOOR = 1e-10
_E4M3_MAX = tl.constexpr(E4M3_MAX)
_INV_E4M3_MAX = tl.constexpr(INV_E4M3_MAX)
_AMAX_FLOOR = tl.constexpr(AMAX_FLOOR)


def fits(n: int, k: int) -> bool:
    """Whether a projection of ``n`` output columns and depth ``k`` runs here."""
    return n % BLOCK_N == 0 and k % (STEP * UNROLL) == 0


# ------------------------------------------------------------------ token rows -> FP8


@triton.jit(do_not_specialize=["M"])
def _quantize_rows_kernel(
    x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr
):
    """One row a program, BLOCK_K values at a time: E4M3 values and UE8M0 scales a 32-value block."""
    row = tl.program_id(0).to(tl.int64)
    for k0 in tl.static_range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row * K + offs).to(tl.float32)
        g = tl.reshape(x, (BLOCK_K // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(g), axis=1), _AMAX_FLOOR)
        bits = (amax * _INV_E4M3_MAX).to(tl.int32, bitcast=True)
        sbyte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        inv = ((254 - sbyte) << 23).to(tl.float32, bitcast=True)
        q = tl.minimum(tl.maximum(g * inv[:, None], -_E4M3_MAX), _E4M3_MAX)
        tl.store(q_ptr + row * K + offs, tl.reshape(q, (BLOCK_K,)).to(tl.float8e4nv))
        tl.store(
            s_ptr + row * (K // 32) + k0 // 32 + tl.arange(0, BLOCK_K // 32),
            sbyte.to(tl.uint8),
        )


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 ``[M, K]`` -> E4M3 ``[M, K]`` (as uint8) and UE8M0 scales ``[M, K / 32]``."""
    m, k = x.shape
    assert x.is_contiguous() and k % 256 == 0
    q = torch.empty((m, k), dtype=torch.uint8, device=x.device)
    s = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    if m:
        _quantize_rows_kernel[(m,)](
            x, q.view(torch.float8_e4m3fn), s, m, k, 256, num_warps=4
        )
    return q, s


# ------------------------------------------------------------------ the projections


def _swap(off, x):
    """(own, lane ^ off) values of x for every lane: v_permlane{32,16}_swap of x with itself."""
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    v = as_ir_value(fx.Int32(x))
    pr = swap(llvm.StructType.get_literal([T.i32, T.i32]), v, v, False, False)
    return fx.Int32(llvm.extractvalue(T.i32, pr, [0])), fx.Int32(
        llvm.extractvalue(T.i32, pr, [1])
    )


def _lane_group_max(x):
    """Max of a non-negative FP32 over lanes l, l ^ 16, l ^ 32, l ^ 48 (as integer bits: same order)."""
    b = fx.Int32(fx.Float32(x).bitcast(fx.Int32))
    for off in (32, 16):
        p, q = _swap(off, b)
        b = (p > q).select(p, q)
    return b


def _scale_byte(amax_bits):
    """UE8M0 byte of a block of amax (non-negative FP32 bits): the rule of ``_quantize_rows_kernel``."""
    amax = fx.maxnumf(fx.Int32(amax_bits).bitcast(fx.Float32), fx.Float32(AMAX_FLOOR))
    bits = fx.Int32((amax * fx.Float32(INV_E4M3_MAX)).bitcast(fx.Int32))
    sbyte = (bits >> 23) & 0xFF
    return ((bits & 0x7FFFFF) > 0).select(sbyte + 1, sbyte)


def _fp8x4(v, inv):
    """Four FP32 times inv, clamped to +-448, as four E4M3 bytes (RNE) in a dword."""
    q = [
        fx.minnumf(
            fx.maxnumf(fx.Float32(x) * inv, fx.Float32(-E4M3_MAX)), fx.Float32(E4M3_MAX)
        )
        for x in v
    ]
    w = rocdl.cvt_pk_fp8_f32(
        T.i32, _to_raw(q[0]), _to_raw(q[1]), _to_raw(fx.Int32(0)), False
    )
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, _to_raw(q[2]), _to_raw(q[3]), w, True))


def _widen(v4):
    return fx.Vector(v4).shuffle(fx.full(4, 0, fx.Int32), list(range(8)))


@functools.cache
def _build(n: int, k: int, up: bool, top_k: int):
    """The launch of one projection: ``n`` output columns, depth ``k``. Up: activation row = route // ``top_k``,
    ReLU², output MXFP8 rows and scales by window position; down: activation rows by window position, BF16 output
    rows by sorted position, and the route index."""
    nk = k // STEP
    n_blocks = n // BLOCK_N
    w_row = k // 2  # bytes of a weight row
    s_row = k // 32  # bytes of a scale row
    name = f"mxfp4_w4a8_large_m_{'up' if up else 'down'}_n{n}_k{k}"

    @fx.struct
    class Lds:
        act: fx.Array[
            fx.Int32, 2 * BLOCK_M * AROW // 4, 16
        ]  # two steps of the block's activation rows
        acs: fx.Array[
            fx.Int32, 2 * BLOCK_M * 2, 16
        ]  # their scales: 2 dwords a row and step
        wgt: fx.Array[
            fx.Int32, 4 * 64 * WROW, 16
        ]  # each wave's 64 weight rows, one step

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        a: fx.Int64,
        a_s: fx.Int64,
        w: fx.Int64,
        ws: fx.Int64,
        out: fx.Int64,
        out_s: fx.Int64,
        rindex: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        num_experts: fx.Int32,
        num_routes: fx.Int32,
        first_m_block: fx.Int32,
        a_rows: fx.Int32,
        n_sorted: fx.Int32,
    ):
        tid = _i32(fx.thread_idx.x)
        pid = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _i32(rocdl.readfirstlane(T.i32, _to_raw(tid // 64)))
        g = lane // 16
        r = lane % 16
        smem = fx.SharedAllocator().allocate(Lds).peek()
        act = smem.act.ptr
        acs = smem.acs.ptr
        wgt = smem.wgt.ptr

        window_m = pid // n_blocks
        pid_n = pid % n_blocks
        pid_m = first_m_block + window_m
        r_sid = _rsrc(sids, n_sorted * 4)
        r_np = _rsrc(npost, 4)
        r_eid = _rsrc(eids, ((n_sorted + BLOCK_M - 1) // BLOCK_M) * 4)
        live = pid_m * BLOCK_M < _i32(
            bo.buffer_load(r_np, _i32(0), vec_width=1, dtype=T.i32, is_scalar=True)
        )
        e = _i32(bo.buffer_load(r_eid, pid_m, vec_width=1, dtype=T.i32, is_scalar=True))
        local = live & (e >= 0) & (e < num_experts)

        if fx.const_expr(not up):
            # One workgroup of the row block writes its routes' rows: sorted positions, -1 for another rank's.
            if live & (pid_n == 0) & (tid < BLOCK_M):
                pos = pid_m * BLOCK_M + tid
                tok = _i32(bo.buffer_load(r_sid, pos, vec_width=1, dtype=T.i32))
                bo.buffer_store(
                    local.select(pos, _i32(-1)),
                    _rsrc(rindex, num_routes * 4),
                    tok,
                    mask=tok < num_routes,
                )

        if local:
            e64 = fx.Int64(e)
            r_w = _rsrc(w + e64 * (n * w_row), n * w_row)
            r_s = _rsrc(ws + e64 * (n * s_row), n * s_row)
            r_a = _rsrc(a, a_rows * k)
            r_as = _rsrc(a_s, a_rows * (k // 32))
            out_row0 = pid_m * BLOCK_M if fx.const_expr(not up) else window_m * BLOCK_M

            def act_row(row):
                if fx.const_expr(up):
                    tok = _i32(
                        bo.buffer_load(
                            r_sid, pid_m * BLOCK_M + row, vec_width=1, dtype=T.i32
                        )
                    )
                    return (tok < num_routes).select(
                        tok // top_k, _i32(0)
                    )  # padding rows read row 0
                return window_m * BLOCK_M + row

            # Activations: thread t loads 16-byte piece t % 16 of rows 16 p + t // 16 (p < 4) of a step; threads
            # 0-63 load their row's 8 scale bytes of the step.
            piece = tid % 16
            a_base = [
                act_row(16 * p + tid // 16) * (k // 4) + piece * 4
                for p in range_constexpr(4)
            ]
            as_base = act_row(tid % BLOCK_M) * (k // 128)
            # Weights: this wave's columns col0 + 16 j + c (j < 4); a line load takes rows 8 h + lane // 8 (h < 2)
            # of column group j, 16 bytes each from lane % 8.
            col0 = pid_n * BLOCK_N + wave * 64
            w_base = [
                [
                    (col0 + 16 * j + 8 * h + lane // 8) * (w_row // 4) + (lane % 8) * 4
                    for h in range_constexpr(2)
                ]
                for j in range_constexpr(4)
            ]
            s_base = [(col0 + 16 * j + r) * (s_row // 4) for j in range_constexpr(4)]

            def a_load(s):
                ok = s < nk
                vals = [
                    fx.Vector(
                        bo.buffer_load(
                            r_a, a_base[p] + s * 64, vec_width=4, dtype=T.i32, mask=ok
                        )
                    )
                    for p in range_constexpr(4)
                ]
                sc = fx.Vector(
                    bo.buffer_load(
                        r_as,
                        as_base + s * 2,
                        vec_width=2,
                        dtype=T.i32,
                        mask=ok & (tid < BLOCK_M),
                    )
                )
                return vals + [sc]

            def w_load(s):
                ok = s < nk
                return [
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            w_base[j][h] + s * 32,
                            vec_width=4,
                            dtype=T.i32,
                            mask=ok,
                        )
                    )
                    for j in range_constexpr(4)
                    for h in range_constexpr(2)
                ]

            def s_load(u):
                ok = u < nk // UNROLL
                return [
                    fx.Vector(
                        bo.buffer_load(
                            r_s, s_base[j] + u * 4, vec_width=4, dtype=T.i32, mask=ok
                        )
                    )
                    for j in range_constexpr(4)
                ]

            def a_store(regs, buf):
                for p in range_constexpr(4):
                    fx.ptr_store(
                        regs[p],
                        act
                        + (
                            buf * (BLOCK_M * AROW)
                            + (16 * p + tid // 16) * AROW
                            + piece * 16
                        )
                        // 4,
                    )
                if tid < BLOCK_M:
                    fx.ptr_store(regs[4], acs + (buf * BLOCK_M + tid) * 2)

            def w_store(regs):
                for j in range_constexpr(4):
                    for h in range_constexpr(2):
                        fx.ptr_store(
                            regs[j * 2 + h],
                            wgt
                            + ((wave * 4 + j) * 16 + 8 * h + lane // 8) * WROW
                            + (lane % 8) * 4,
                        )
                # the reads take dwords other lanes of this wave wrote: keep them after the writes
                rocdl.sched_barrier(SCHED_ALL_BUT_LDS)

            def barrier():
                """LDS-only workgroup barrier: global loads stay in flight."""
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()

            def mma_step(acc, buf, sw, t):
                """Step t of the iteration (activations in LDS buffer buf, weights staged): two 128-K chunks."""
                for c in range_constexpr(2):
                    wf = [
                        fx.Vector(
                            fx.ptr_load(
                                wgt + ((wave * 4 + j) * 16 + r) * WROW + 16 * c + 4 * g,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        for j in range_constexpr(4)
                    ]
                    # lane group g's weight scale: byte g of dword 2 t + c of its row's 16 scale bytes
                    wsc = [
                        fx.Int32(fx.Vector(sw[j])[2 * t + c]) >> (8 * g)
                        for j in range_constexpr(4)
                    ]
                    for i in range_constexpr(4):
                        base = (
                            act
                            + (
                                buf * (BLOCK_M * AROW)
                                + (16 * i + r) * AROW
                                + 128 * c
                                + 16 * g
                            )
                            // 4
                        )
                        lo = fx.Vector(
                            fx.ptr_load(
                                base, result_type=fx.Vector.make_type(4, fx.Int32)
                            )
                        )
                        hi = fx.Vector(
                            fx.ptr_load(
                                base + 16, result_type=fx.Vector.make_type(4, fx.Int32)
                            )
                        )
                        af = lo.shuffle(hi, list(range(8)))
                        asc = fx.Int32(
                            fx.Vector(
                                fx.ptr_load(
                                    acs + (buf * BLOCK_M + 16 * i + r) * 2 + c,
                                    result_type=fx.Vector.make_type(1, fx.Int32),
                                )
                            )[0]
                        ) >> (8 * g)
                        for j in range_constexpr(4):
                            acc[i * 4 + j] = fx.Vector(
                                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                    T.f32x4,
                                    [
                                        _to_raw(_widen(wf[j])),
                                        _to_raw(af),
                                        _to_raw(acc[i * 4 + j]),
                                        4,
                                        0,
                                        0,
                                        _to_raw(wsc[j]),
                                        0,
                                        _to_raw(asc),
                                    ],
                                )
                            )
                return acc

            # In flight at the top of iteration u: activation steps 2u and 2u + 1, weight step 2u, weight scales
            # of steps 2u and 2u + 1.
            zero4 = fx.full(4, 0.0, fx.Float32)
            init = (
                [zero4] * 16
                + a_load(_i32(0))
                + a_load(_i32(1))
                + w_load(_i32(0))
                + s_load(_i32(0))
            )
            for it, st in range(
                fx.Int32(0), fx.Int32(nk // UNROLL), fx.Int32(1), init=init
            ):
                u = _i32(it)
                acc = [fx.Vector(st[i]) for i in range_constexpr(16)]
                acts = [
                    [fx.Vector(st[16 + 5 * d + p]) for p in range_constexpr(5)]
                    for d in range_constexpr(2)
                ]
                line = [fx.Vector(st[26 + i]) for i in range_constexpr(8)]
                sv = [fx.Vector(st[34 + j]) for j in range_constexpr(4)]
                s_next = None
                for t in range_constexpr(UNROLL):
                    s = u * UNROLL + t
                    a_store(acts.pop(0), t % 2)
                    w_store(
                        line
                    )  # after this wave's reads of the step before (in order: LDS)
                    barrier()
                    # weights first: the wait before the next step's weight store then leaves the activation
                    # loads two steps ahead in flight
                    line = w_load(s + 1)
                    acts.append(a_load(s + 2))
                    if fx.const_expr(t == 0):
                        s_next = s_load(u + 1)
                    acc = mma_step(acc, t % 2, sv, t)
                results = yield list(acc) + acts[0] + acts[1] + line + s_next
            acc = [fx.Vector(results[i]) for i in range_constexpr(16)]

            # Lane (g, r) holds columns 4 g + v of column group j, block row 16 i + r.
            if fx.const_expr(up):
                # ReLU² of the bf16-rounded products, rounded to bf16; then MXFP8 a 32-column block (column groups
                # 2 b and 2 b + 1: 8 values a lane, 4 lane groups)
                for i in range_constexpr(4):
                    m = 16 * i + r
                    tok = _i32(
                        bo.buffer_load(
                            r_sid, pid_m * BLOCK_M + m, vec_width=1, dtype=T.i32
                        )
                    )
                    ok = tok < num_routes
                    row = out_row0 + m
                    vals = []
                    for j in range_constexpr(4):
                        for v in range_constexpr(4):
                            x = fx.Float32(
                                fx.Float32(acc[i * 4 + j][v]).to(fx.BFloat16)
                            )
                            x = fx.maxnumf(x, fx.Float32(0.0))
                            vals.append(fx.Float32(fx.Float32(x * x).to(fx.BFloat16)))
                    sbytes = []
                    for b in range_constexpr(2):
                        mx = vals[8 * b]
                        for x in vals[8 * b + 1 : 8 * b + 8]:
                            mx = fx.maxnumf(mx, x)
                        sbyte = _scale_byte(_lane_group_max(mx))
                        sbytes.append(sbyte)
                        inv = ((254 - sbyte) << 23).bitcast(fx.Float32)
                        for jj in range_constexpr(2):
                            j = 2 * b + jj
                            word = _fp8x4(vals[4 * j : 4 * j + 4], inv)
                            byte = fx.Int64(row) * n + col0 + 16 * j + 4 * g
                            bo.buffer_store(
                                word,
                                _rsrc(out, (out_row0 + BLOCK_M) * n),
                                _i32(byte),
                                mask=ok,
                                offset_is_bytes=True,
                            )
                    sofs = fx.Int64(row) * (n // 32) + col0 // 32
                    bo.buffer_store(
                        fx.Int32(sbytes[0] | (sbytes[1] << 8)).to(fx.Int16),
                        _rsrc(out_s, (out_row0 + BLOCK_M) * (n // 32)),
                        _i32(sofs),
                        mask=ok & (g == 0),
                        offset_is_bytes=True,
                    )
            else:
                for i in range_constexpr(4):
                    m = 16 * i + r
                    tok = _i32(
                        bo.buffer_load(
                            r_sid, pid_m * BLOCK_M + m, vec_width=1, dtype=T.i32
                        )
                    )
                    ok = tok < num_routes
                    r_out = _rsrc(out + fx.Int64(out_row0) * (n * 2), BLOCK_M * n * 2)
                    for j in range_constexpr(4):
                        vals = [
                            fx.Float32(fx.Float32(acc[i * 4 + j][v]).to(fx.BFloat16))
                            for v in range_constexpr(4)
                        ]
                        packed = (
                            fx.Vector.from_elements(vals, fx.Float32)
                            .to(fx.BFloat16)
                            .bitcast(fx.Int32)
                        )
                        bo.buffer_store(
                            packed, r_out, (m * n + col0 + 16 * j + 4 * g) // 2, mask=ok
                        )

    @flyc.jit
    def launch(
        a: fx.Int64,
        a_s: fx.Int64,
        w: fx.Int64,
        ws: fx.Int64,
        out: fx.Int64,
        out_s: fx.Int64,
        rindex: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        num_experts: fx.Int32,
        num_routes: fx.Int32,
        first_m_block: fx.Int32,
        a_rows: fx.Int32,
        n_sorted: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            a,
            a_s,
            w,
            ws,
            out,
            out_s,
            rindex,
            sids,
            eids,
            npost,
            num_experts,
            num_routes,
            first_m_block,
            a_rows,
            n_sorted,
        ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def grouped_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    num_routes: int,
    a_div: int,
    out: torch.Tensor,
    first_m_block: int,
    num_m_blocks: int,
    out_scale=None,
    route_index=None,
) -> torch.Tensor:
    """One projection on 64-row blocks of MXFP8 activations ``a`` (E4M3 as uint8 ``[rows, K]``) with ``a_scale``
    (``[rows, K / 32]``): the up projection (``out_scale`` given: activation row = route // ``a_div``, ReLU², MXFP8
    output rows and scales by window position) or the down one (``route_index`` given: activation rows by window
    position, BF16 output rows by sorted position)."""
    num_experts, n, k_packed = w.shape
    k = 2 * k_packed
    up = out_scale is not None
    assert up != (route_index is not None) and (a_div == 1 or up)
    assert (
        fits(n, k) and a.shape[1] == k and a.dtype == torch.uint8 and a.is_contiguous()
    )
    assert a_scale.shape == (a.shape[0], k // 32) and a_scale.is_contiguous()
    assert (
        w.is_contiguous()
        and w_scale.is_contiguous()
        and w_scale.shape == (num_experts, n, k // 32)
    )
    assert (
        out.is_contiguous()
        and out.shape[1] == n
        and sorted_token_ids.dtype == torch.int32
    )
    assert out.dtype == (torch.uint8 if up else torch.bfloat16)
    _run_compiled(
        _build(n, k, up, a_div),
        a.data_ptr(),
        a_scale.data_ptr(),
        w.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        out_scale.data_ptr() if up else 0,
        0 if up else route_index.data_ptr(),
        sorted_token_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_tokens_post_padded.data_ptr(),
        num_experts,
        num_routes,
        first_m_block,
        a.shape[0],
        sorted_token_ids.numel(),
        num_m_blocks * (n // BLOCK_N),
        fx.Stream(torch.cuda.current_stream(a.device).cuda_stream),
    )
    return out
