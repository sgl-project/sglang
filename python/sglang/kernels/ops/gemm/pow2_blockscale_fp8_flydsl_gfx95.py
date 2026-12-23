# SPDX-License-Identifier: Apache-2.0
# Adapted for SGLang ROCm 10 from sabreshao/sglang@sha256:0bc72579d1dc66d37d9756bb4f6364780d56bf44a64c3a50a3869b4464f2d9f6.
"""
Block-scaled FP8 dense GEMM with power-of-two scales for gfx950 (MI355X), written in FlyDSL.

    C[M, N] (bf16) = sum over K-tiles t of (A_t @ B_t^T) * a_scale[:, t] * b_scale[N // 128, t]

The operands of aiter's ``gemm_a8w8_blockscale_bpreshuffle`` -- A row-major fp8 e4m3 with one
scale per row per 128 K (1x128), B fp8 e4m3 preshuffled by ``shuffle_weight(b, (16, 16))`` (or
row-major) with one scale per 128 x 128 block -- except that every scale is a power of two, passed
as e8m0 bytes in ``e8m0_scale_words`` layout. The scaled MFMA applies both per K-tile with no
VALU work, so the kernel runs at the speed of mxfp8_flydsl_gfx95, whose pipeline, LDS layout and
epilogue it shares (8 waves, 4 quadrants, direct global -> LDS DMA, wave row 1 one barrier
behind row 0).

Lane (r, g) of an MFMA supplies the scales of row r of each operand (the step's 4 MX blocks share
the K-tile's scale): one activation word per lane per A tile, one weight word per wave per half
(a wave's 32 columns of a half lie in one 128-column block). A word holds 4 K-tiles, the MFMA's
op_sel picks the step's byte; the words of K-tiles 4q .. 4q+3 are loaded two steps ahead.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from sglang.kernels.ops.gemm.mxfp8_flydsl_gfx95 import (
    BLOCK_K,
    BLOCK_N,
    NUM_WAVES,
    _barrier,
    _buffer,
    _ceil_div,
    _default_block_m,
    _lds,
    _opaque,
    _swizzle,
    _workgroup_tile,
)

SCALE_BLOCK = 128
GROUP_STEPS = 4  # K-tiles per scale word, one byte each


def _pinned(x):
    """
    Uniform ``x``, produced here: a load addressed by it cannot be hoisted above this point.
    The scale buffers are read-only kernel arguments, so LLVM would otherwise lift every
    K-tile's scale loads into the prologue and spill them.
    """
    v = fx.Int32(x).ir_value()
    return fx.Int32(llvm.inline_asm(v.type, [v], "", "=s,0", has_side_effects=True))


def _swiglu_quant_epilogue(
    lds, stage, C, C_scale, m, n, row0, tile_n, wave, lane, block_m, swiglu
):
    """
    The swiglu GEMM's epilogue: the staged bf16 tile is [block_m rows] x [128 gate | 128 up]
    columns. 16 lanes take a row, lane c its gate and up columns 8c .. 8c+7, and compute
    swiglu_oai_fp8_rows' SwiGLU-OAI and power-of-two 1x128 quant with its op order:
    fp8 [m, n] to C, the row's e8m0 byte to its C_scale word (e8m0_scale_words layout).
    """
    alpha, limit = swiglu
    c, sub_row = lane % 16, lane // 16
    q_buf, e_buf = _buffer(C), _buffer(C_scale)
    q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int8)
    e_atom = fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Int8)
    q_reg = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Int8)
    e_reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int8)
    col = tile_n * 128 + c * 8
    e_bytes = (n + 511) // 512 * m * 4  # past the words: dropped
    for s in range_constexpr(block_m // 32):
        row = wave * (block_m // NUM_WAVES) + 4 * s + sub_row
        gate = _lds(stage(row, c), fx.BFloat16, 8).load().to(fx.Float32)
        up = _lds(stage(row, 16 + c), fx.BFloat16, 8).load().to(fx.Float32)
        act = []
        amax = fx.Float32(0.0)
        for i in range_constexpr(8):
            g = gate[i].minimumf(fx.Float32(limit))
            u = up[i].maximumf(fx.Float32(-limit)).minimumf(fx.Float32(limit))
            # precise exp and division, as Triton's tl.sigmoid: v_exp_f32 / v_rcp_f32 would
            # be ~4% faster on the GEMM but flip ~1e-7 of the fp8 bytes
            sig = 1.0 / (1.0 + fx.math.exp(-(g * alpha)))
            a = Vec.filled(1, g * sig * (u + 1.0), fx.Float32).to(fx.BFloat16)
            a = a.to(fx.Float32)[0]
            act.append(a)
            amax = amax.maximumf(fx.math.absf(a))
        for off in (1, 2, 4, 8):
            amax = amax.maximumf(amax.shuffle_xor(off, 64))
        scale = amax.maximumf(fx.Float32(1e-10)) * (1.0 / 448.0)
        bits = Vec.filled(1, scale, fx.Float32).bitcast(fx.Int32)[0]
        e8m0 = (bits + 0x7FFFFF) >> 23  # round up to a power of two
        # 1 / scale, exact for a power of two: the exponent mirrored about the bias
        inv = Vec.filled(1, (254 - e8m0) << 23, fx.Int32).bitcast(fx.Float32)[0]
        q = [
            (x * inv).maximumf(fx.Float32(-448.0)).minimumf(fx.Float32(448.0))
            for x in act
        ]
        # two e4m3 bytes per v_cvt_pk_fp8_f32 (RNE), as the Triton quant converts
        words = []
        for h in range_constexpr(2):
            w = fx.Int32(0).ir_value()
            for sel in range_constexpr(2):
                w = rocdl.cvt_pk_fp8_f32(
                    fx.Int32.ir_type, q[4 * h + 2 * sel], q[4 * h + 2 * sel + 1], w, sel
                )
            words.append(w)
        fx.memref_store_vec(
            Vec.from_elements(words, dtype=fx.Int32).bitcast(fx.Int8), q_reg
        )
        grow = row0 + row
        # rows past M land past C's end, as does every lane but the row's first's byte
        q_idx = (grow < m).select(grow * n + col, m * n)
        fx.copy(q_atom, q_reg, fx.slice(q_buf, (None, fx.Int32(q_idx))))
        fx.memref_store_vec(Vec.filled(1, e8m0, fx.Int32).to(fx.Int8), e_reg)
        e_idx = ((grow < m) & (c == 0)).select(
            tile_n // 4 * (m * 4) + grow * 4 + tile_n % 4, e_bytes
        )
        fx.copy(e_atom, e_reg, fx.slice(e_buf, (None, fx.Int32(e_idx))))


def _build(K, block_m, xcd_swizzle, b_shuffled, swiglu=None):
    """``swiglu`` = (alpha, limit) builds the gate_up GEMM with SwiGLU-OAI and the
    power-of-two 1x128 fp8 quant in its epilogue (see pow2_blockscale_swiglu_fp8_gemm)."""
    k_tiles = K // BLOCK_K
    rows = {"A": block_m // 2, "B": BLOCK_N // 2}  # rows of a half
    tiles = {"A": block_m // 64, "B": 2}  # MFMA tiles per wave per half
    n_dma = {op: rows[op] // 64 for op in "AB"}  # DMA instructions per wave per half
    # VMEM loads that may still be in flight at a step's wait: the DMAs of B0, A0 and B1
    # for two K-tiles ahead. Loads complete in order, so everything older has landed.
    in_flight = 2 * n_dma["B"] + n_dma["A"]

    buf_bytes = {op: rows[op] * BLOCK_K for op in "AB"}
    region = {"A": 0, "B": 4 * buf_bytes["A"]}

    def buf(op, h, kt):
        return (2 * h + kt % 2) * buf_bytes[op]

    @fx.struct
    class Lds:
        data: fx.Array[
            fx.Int8,
            max(4 * (buf_bytes["A"] + buf_bytes["B"]), block_m * BLOCK_N * 2),
            16,
        ]

    layout = ("_swiglu" if swiglu else "") + ("_bshuf" if b_shuffled else "")
    # columns of C per workgroup: with swiglu a tile's B halves are 128 gate and the 128 up
    # rows n further, whose SwiGLU is 128 columns of C
    tile_cols = rows["B"] if swiglu else BLOCK_N

    @flyc.kernel(
        name=f"flydsl_pow2_blockscale_fp8_gemm{layout}_{block_m}x{BLOCK_N}_x{xcd_swizzle}_k{K}",
        known_block_size=[NUM_WAVES * 64, 1, 1],
    )
    def kernel(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        C_scale: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        lane, wave = fx.thread_idx.x % 64, fx.thread_idx.x // 64
        wave_row, wave_col = wave // 4, wave % 4
        tile_m, tile_n = _workgroup_tile(
            _ceil_div(m, block_m), _ceil_div(n, tile_cols), xcd_swizzle
        )
        row0 = {"A": tile_m * block_m, "B": tile_n * tile_cols}

        def half_row0(op, h):
            """First row of half ``h`` of this workgroup's ``op`` tile."""
            if const_expr(op == "B" and swiglu is not None):
                return row0["B"] + h * n  # gate rows, then the up rows n further
            return row0[op] + h * rows[op]

        wave_tile = {"A": wave_row * tiles["A"], "B": wave_col * tiles["B"]}
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Lds).peek().data.ptr))

        gmem = {"A": _buffer(A), "B": _buffer(B)}
        dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        lds_ptr = fx.PointerType.get(fx.Int8.ir_type, 2, 512)
        k_tile_bytes = {"A": BLOCK_K, "B": BLOCK_K * 16 if b_shuffled else BLOCK_K}

        def src(op, i):
            if const_expr(op == "B" and b_shuffled):
                return (wave // 2 + 4 * i) * 16 * K + wave % 2 * 1024 + lane * 16
            x = wave * 8 + lane // 8
            return (x + 64 * i) * K + _swizzle(x, lane % 8 * 16)

        src_offsets = {op: [src(op, i) for i in range(n_dma[op])] for op in "AB"}

        def dma(op, h, kt):
            """Start the copy of K-tile ``kt`` of half ``h`` (nothing past the last K-tile)."""
            if const_expr(kt < k_tiles):
                for i in range_constexpr(n_dma[op]):
                    dst = fx.inttoptr(
                        lds_ptr,
                        lds
                        + region[op]
                        + buf(op, h, kt)
                        + (wave + NUM_WAVES * i) * 1024,
                    )
                    fx.copy(
                        dma_atom,
                        fx.slice(gmem[op], (None, fx.Int32(src_offsets[op][i]))),
                        fx.make_view(dst, fx.make_layout(1, 1)),
                        soffset=fx.Int32(half_row0(op, h) * K + kt * k_tile_bytes[op]),
                    )

        r, g = lane % 16, lane // 16

        def lane_offset(op, c):
            if const_expr(op == "B" and b_shuffled):
                return wave_tile["B"] * 16 * BLOCK_K + c * 256 + r * 16
            return (wave_tile[op] * 16 + r) * BLOCK_K + _swizzle(r, c * 16)

        lane_addr = {
            op: [_opaque(lds + region[op] + lane_offset(op, c)) for c in (g, 4 + g)]
            for op in "AB"
        }

        def read(op, h, kt):
            """This wave's MFMA operands (8 x i32 each) of half ``h``, K-tile ``kt``."""
            ops = []
            for i in range_constexpr(tiles[op]):
                lo, hi = (
                    _lds(addr + buf(op, h, kt) + i * 16 * BLOCK_K, fx.Int32, 4).load()
                    for addr in lane_addr[op]
                )
                ops.append(lo.shuffle(hi, list(range(8))))
            return ops

        # Scale words: [ceil(k_tiles / 4), m] for A, [ceil(k_tiles / 4), ceil(n / 128)] for B;
        # past their end they read 0, which scales the zero A and B rows there by 2^-127. The
        # per-lane index stays fixed and the uniform rest goes in soffset, else every load's
        # address is a live VGPR.
        n_blocks = _ceil_div(2 * n if swiglu else n, SCALE_BLOCK)
        scale_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        scale_idx = {
            "A": fx.slice(
                _buffer(A_scale),
                (None, fx.Int32(row0["A"] + wave_tile["A"] * 16 + r)),
            ),
            "B": fx.slice(_buffer(B_scale), (None, fx.Int32(0))),
        }

        def load_word(op, soffset):
            reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
            fx.copy(scale_atom, scale_idx[op], reg, soffset=_pinned(soffset))
            return Vec(fx.memref_load_vec(reg))[0]

        def load_scales(q):
            """Words of K-tiles 4q .. 4q+3: [half][tile] row words of this lane, [half] weight words."""
            a = [
                [
                    load_word("A", q * m + h * rows["A"] + i * 16)
                    for i in range(tiles["A"])
                ]
                for h in range(2)
            ]
            b = [
                load_word("B", q * n_blocks + half_row0("B", h) // SCALE_BLOCK)
                for h in range(2)
            ]
            return a, b

        # op_sel, an instruction constant, picks the step's byte of the words: one atom per byte
        atoms = [
            fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, fx.Float8E4M3FN, opsel_a=j, opsel_b=j
                )
            )
            for j in range(GROUP_STEPS)
        ]

        def regs(values, n, dtype):
            """Register tensors holding ``values``: fx.gemm takes those, not SSA values."""
            out = []
            for v in values:
                reg = fx.make_rmem_tensor(n, dtype)
                reg.store(Vec(v))
                out.append(reg)
            return out

        def mma(acc, a_ops, b_ops, a_scales, b_scale, opsel):
            """
            acc[i][j] += (A tile i x B tile j) * 2^a_scales[i] * 2^b_scale. B goes first, so
            tile (i, j) accumulates C^T and lane (r, g) gets row r, columns 4g .. 4g+3.
            """
            a, b = regs(a_ops, 8, fx.Int32), regs(b_ops, 8, fx.Int32)
            c = [regs(row, 4, fx.Float32) for row in acc]
            rocdl.s_setprio(1)
            for i in range_constexpr(len(a)):
                for j in range_constexpr(len(b)):
                    fx.gemm(
                        atoms[opsel],
                        c[i][j],
                        b[j],
                        a[i],
                        c[i][j],
                        scale_a=b_scale,
                        scale_b=a_scales[i],
                    )
            rocdl.s_setprio(0)
            return [[x.load().ir_value() for x in row] for row in c]

        # Prologue: the scale words of K-tiles 0-3, K-tile 0 of every half and the two-ahead halves of
        # K-tile 1, then wait for K-tile 0 and put wave row 1 one barrier behind.
        n_groups = _ceil_div(k_tiles, GROUP_STEPS)
        scales = {0: load_scales(0)}
        for op, h in (("B", 0), ("A", 0), ("B", 1), ("A", 1)):
            dma(op, h, 0)
        for op, h in (("B", 0), ("A", 0), ("B", 1)):
            dma(op, h, 1)
        _barrier(vmcnt=in_flight if k_tiles > 1 else 0)
        if wave_row == 1:
            _barrier()

        zero = Vec.filled(4, 0.0, fx.Float32)
        acc = {
            (qa, qb): [[zero] * tiles["B"] for _ in range(tiles["A"])]
            for qa in (0, 1)
            for qb in (0, 1)
        }
        for k in range_constexpr(k_tiles):
            q, opsel = divmod(k, GROUP_STEPS)

            def quadrant(qa, qb, a_ops, b_ops):
                sa, sb = scales[q]
                acc[qa, qb] = mma(acc[qa, qb], a_ops, b_ops, sa[qa], sb[qb], opsel)
                _barrier()

            a0, b0 = read("A", 0, k), read("B", 0, k)
            dma("A", 1, k + 1)
            _barrier(
                lds=True
            )  # the leading wave row refills B0 right after the next barrier
            quadrant(0, 0, a0, b0)

            b1 = read("B", 1, k)
            dma("B", 0, k + 2)
            _barrier()
            quadrant(0, 1, a0, b1)

            a1 = read("A", 1, k)
            dma("A", 0, k + 2)
            _barrier()
            quadrant(1, 0, a1, b0)

            dma("B", 1, k + 2)
            _barrier(
                vmcnt=in_flight if k + 2 < k_tiles else 0
            )  # K-tile k + 1 has landed
            if const_expr((k + 2) % GROUP_STEPS == 0 and q + 1 < n_groups):
                # two steps before first use: the wait there also covers K-tile k + 2's DMAs,
                # issued before these loads and due by then anyway (vmcnt counts in order)
                scales[q + 1] = load_scales(q + 1)
            quadrant(1, 1, a1, b1)

        # Epilogue: wave row 0 catches up, the bf16 tile goes to LDS (16-byte chunks XORed by
        # row % 16 against bank conflicts) and comes back as whole rows.
        if wave_row == 0:
            _barrier()

        def stage(row, chunk):
            return lds + row * (BLOCK_N * 2) + (chunk ^ (row % 16)) * 16

        for (qa, qb), tiles_ab in acc.items():
            for i in range_constexpr(tiles["A"]):
                for j in range_constexpr(tiles["B"]):
                    row = qa * rows["A"] + (wave_tile["A"] + i) * 16 + r
                    col = qb * rows["B"] + (wave_tile["B"] + j) * 16 + 4 * g
                    _lds(stage(row, col // 8) + col % 8 * 2, fx.BFloat16, 4).store(
                        Vec(tiles_ab[i][j]).to(fx.BFloat16)
                    )
        _barrier(lds=True)

        if const_expr(swiglu is not None):
            _swiglu_quant_epilogue(
                lds,
                stage,
                C,
                C_scale,
                m,
                n,
                row0["A"],
                tile_n,
                wave,
                lane,
                block_m,
                swiglu,
            )
        else:
            c_buf = _buffer(C)
            store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            out = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
            chunk = (
                lane % 32
            )  # a wave instruction stores two rows of 32 chunks (8 columns each)
            col = row0["B"] + chunk * 8
            for s in range_constexpr(block_m // 16):
                row = wave * (block_m // NUM_WAVES) + 2 * s + lane // 32
                fx.memref_store_vec(_lds(stage(row, chunk), fx.BFloat16, 8).load(), out)
                # rows past M land past C's end and columns past N are sent there: both are dropped
                idx = (col < n).select((row0["A"] + row) * n + col, m * n)
                fx.copy(store_atom, out, fx.slice(c_buf, (None, fx.Int32(idx))))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        C_scale: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        # one 512-thread workgroup per CU (its LDS fills the CU): two waves per SIMD
        kernel(
            A,
            B,
            C,
            A_scale,
            B_scale,
            C_scale,
            m,
            n,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(
            grid=(_ceil_div(m, block_m) * _ceil_div(n, tile_cols), 1, 1),
            block=(NUM_WAVES * 64, 1, 1),
            stream=stream,
        )

    return launch


_KERNELS = {}


def e8m0_scale_words(scale: torch.Tensor) -> torch.Tensor:
    """
    Power-of-two fp32 scales [rows, k_tiles] (any strides) -> int32 words
    [ceil(k_tiles / 4), rows] whose byte j is the e8m0 exponent of K-tile 4q + j (padding 127).
    For the weights at load time; producers write activation words directly.
    """
    rows, k_tiles = scale.shape
    e8m0 = (scale.float().contiguous().view(torch.int32) >> 23).to(torch.uint8)
    pad = -k_tiles % GROUP_STEPS
    if pad:
        e8m0 = torch.cat([e8m0, e8m0.new_full((rows, pad), 127)], dim=1)
    return (
        e8m0.view(rows, -1, GROUP_STEPS).transpose(0, 1).contiguous().view(torch.int32)
    ).view(-1, rows)


def pow2_blockscale_fp8_gemm(
    a, a_words, b, b_words, *, b_shuffled=True, out=None, block_m=None, xcd_swizzle=4
):
    """
    Block-scaled ``a @ b.T`` in bf16 for power-of-two scales, with K % 128 == 0 and N % 8 == 0.

    a: [M, K] fp8 e4m3, row-major. b: [N, K] fp8 e4m3, aiter's shuffle_weight(b, (16, 16)) or,
    with ``b_shuffled=False``, row-major. a_words: ``e8m0_scale_words`` of the [M, K / 128]
    activation scales; b_words: of the [ceil(N / 128), K / 128] weight scales. block_m (128 or
    256) defaults to ``_default_block_m``.
    """
    _check_words(a, a_words, b, b_words)
    (m, k), n = a.shape, b.shape[0]
    block_m = block_m or _default_block_m(m, n, a.device)
    if block_m not in (128, 256):
        raise ValueError(f"block_m must be 128 or 256, got {block_m}")
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    _launch(
        (k, block_m, xcd_swizzle, bool(b_shuffled), None),
        a,
        b,
        out,
        a_words,
        b_words,
        out,
        m,
        n,
    )
    return out


def _check_words(a, a_words, b, b_words):
    (m, k), n = a.shape, b.shape[0]
    if b.shape[1] != k or k % BLOCK_K or n % 8:
        raise ValueError(
            f"need K % {BLOCK_K} == 0 and N % 8 == 0: a {tuple(a.shape)}, b {tuple(b.shape)}"
        )
    n_groups = _ceil_div(k // BLOCK_K, GROUP_STEPS)
    for name, w, rows in (
        ("a_words", a_words, m),
        ("b_words", b_words, _ceil_div(n, SCALE_BLOCK)),
    ):
        if w.dtype != torch.int32 or tuple(w.shape) != (n_groups, rows):
            raise ValueError(
                f"{name} must come from e8m0_scale_words, got {w.dtype} {tuple(w.shape)}"
            )


def _launch(key, a, b, c, a_words, b_words, c_scale, m, n):
    args = (
        a.view(torch.int8).reshape(-1),
        b.view(torch.int8).reshape(-1),
        # bf16 C is indexed in elements, the swiglu GEMM's fp8 C and words in bytes
        c.view(-1) if c.dtype == torch.bfloat16 else c.view(torch.int8).view(-1),
        a_words.reshape(-1),
        b_words.reshape(-1),
        c_scale.view(torch.int8).view(-1),
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    if key not in _KERNELS:
        _KERNELS[key] = flyc.compile(_build(*key), *args)  # compiling runs it once
    else:
        _KERNELS[key](*args)


def pow2_blockscale_swiglu_fp8_gemm(
    a, a_words, b, b_words, alpha, limit, *, block_m=None, xcd_swizzle=4
):
    """
    ``swiglu_oai_fp8(pow2_blockscale_fp8_gemm(a, a_words, b, b_words), alpha, limit, 128,
    pow2_words=True)`` in one kernel: b is a gate_up weight [2n, K] (gate rows, then up
    rows; bpreshuffled) with n % 128 == 0. Returns (fp8 [M, n], e8m0_scale_words [n / 512
    rounded up, M]); the gate_up product never leaves the GEMM.
    """
    _check_words(a, a_words, b, b_words)
    m, k = a.shape
    n = b.shape[0] // 2
    if n % 128:
        raise ValueError(f"gate_up rows {b.shape[0]}: need n = rows / 2 % 128 == 0")
    block_m = block_m or _default_block_m(m, 2 * n, a.device)
    if block_m not in (128, 256):
        raise ValueError(f"block_m must be 128 or 256, got {block_m}")
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=a.device)
    words = torch.empty((_ceil_div(n // 128, 4), m), dtype=torch.int32, device=a.device)
    _launch(
        (k, block_m, xcd_swizzle, True, (float(alpha), float(limit))),
        a,
        b,
        q,
        a_words,
        b_words,
        words,
        m,
        n,
    )
    return q, words
