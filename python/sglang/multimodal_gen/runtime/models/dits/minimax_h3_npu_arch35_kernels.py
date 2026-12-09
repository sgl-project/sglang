# SPDX-License-Identifier: Apache-2.0
"""TileLang Ascend 950 (arch35 / dav-3510) fused DiT kernels for MiniMax-H3 MXFP8.

This module defines the DaVinci v5 (``arch35``) TileLang kernels used by
:mod:`minimax_h3_npu_arch35_opt`:

1. ``make_rmsnorm_indexed_adaln_mxfp8_v2``: RMSNorm + indexed AdaLN + ceiling-MXFP8.
2. ``make_indexed_gate_rmsnorm_adaln_mxfp8_v2``: Gated residual add (bit-exact BF16
   RMS accumulation) + RMSNorm + indexed AdaLN + ceiling-MXFP8.
3. ``make_indexed_gate_add_v2``: Indexed gated residual add (boundary blocks).
4. ``make_cv_qk_interleaved_mxfp8_v2``: Single-launch Cube+Vector interleaved Q/K
   RMSNorm + 96/128 NeoX RoPE + Hadamard-128 rotation + ceiling-MXFP8.
5. ``make_v_chunked_mxfp8_v2``: Head-chunked axis=0 V ceiling-MXFP8 with built-in
   tail-row zeroing.
6. ``make_swiglu_mxfp8_v2``: Overflow-safe SwiGLU + ceiling-MXFP8.
7. ``make_fa_chunk_to_mxfp8_v2``: FA chunk output -> out_proj ceiling-MXFP8 scatter.
8. ``make_adaln_unpack_v2``: Fused AdaLN unpack and ``(1 + scale) * norm_weight``.
9. ``make_final_norm_adaln_f32_v2``: FinalLayer RMSNorm + indexed AdaLN + FP32 cast.

All MXFP8 quantization kernels use the Zero-NaN ceiling-scale bit transform:
``sb = (max(bits_i32(amax), 0x03E00001) - 0x03E00001) >> 23``
which mathematically guarantees ``|x * inv_scale| <= 448.0`` across all finite
FP32 values on DaVinci v5 (avoiding hardware ``vcvt<fp8_e4_t>`` NaN for
``|x| > 464.0``).
"""

# Note: do NOT enable ``from __future__ import annotations`` here because
# TileLang's ``@T.prim_func`` evaluates parameter type annotations against
# closure constants at decoration time.

import math

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S
    from tvm import tirx

    _TILELANG_ASCEND_AVAILABLE = True
except Exception:
    tilelang = None
    T = None
    S = None
    tirx = None
    _TILELANG_ASCEND_AVAILABLE = False

# Zero-NaN ceiling-scale MXFP8 constants:
# If amax = m * 2^e:
#   m <= 1.75 (mantissa <= 0x00600000): (bits - 0x03E00001) >> 23 == e - 8 -> max <= 448.0
#   m >  1.75 (mantissa >  0x00600000): (bits - 0x03E00001) >> 23 == e - 7 -> max <  256.0
# Clamping bits >= 0x03E00001 keeps the shift operand non-negative for all finite FP32
# values (including 0.0 and subnormals) and bounds sb in [0, 247].
_MXFP8_CEIL_THR = 0x03E00001
_MXFP8_CEIL_NEG = -0x03E00001


def is_tilelang_ascend_available() -> bool:
    """Whether TileLang with Ascend backend support is importable."""
    return bool(_TILELANG_ASCEND_AVAILABLE and tilelang is not None)


def compile_ascend_kernel(prim_func):
    """Compile a TileLang Ascend prim_func for target='ascend'."""
    if not is_tilelang_ascend_available():
        raise RuntimeError("TileLang Ascend backend is not installed.")
    return tilelang.compile(prim_func, target="ascend")


def compute_safe_tile_schedule(
    t_real: int, tile_size: int, max_cores: int
) -> tuple[int, int, int]:
    """Compute ``(eff_cores, base_t, rem_t)`` so every active core owns >= 2 tiles
    whenever ``nt_blocks >= 2``, preventing cross-core overlap on tail tiles."""
    nt_blocks = (t_real + tile_size - 1) // tile_size
    eff_cores = min(max_cores, max(1, nt_blocks // 2))
    return eff_cores, nt_blocks // eff_cores, nt_blocks % eff_cores


def build_permuted_hadamard_and_shuf(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 128x128 normalized Hadamard matrix and 96/128 NeoX RoPE shuffle tables."""
    t0 = torch.zeros(64, dtype=torch.int64)
    t0[:16] = torch.arange(48, 64)
    t1 = torch.zeros(64, dtype=torch.int64)
    t1[16:48] = torch.arange(0, 32)
    t2 = torch.zeros(64, dtype=torch.int64)
    t2[48:64] = torch.arange(32, 48)
    # Build uint32 on CPU before moving to NPU to avoid direct NPU uint32 allocation quirks.
    shuf = (
        torch.stack([t0, t1, t2], dim=0)
        .to(torch.uint32)
        .to(device=device)
        .contiguous()
    )

    hadamard = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        hadamard = torch.cat(
            [
                torch.cat([hadamard, hadamard], dim=1),
                torch.cat([hadamard, -hadamard], dim=1),
            ],
            dim=0,
        )
    hadamard = (
        (hadamard / math.sqrt(128.0))
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )
    return hadamard, shuf


# ===========================================================================
# 1. K1 V2: RMSNorm + Indexed AdaLN + Ceiling-MXFP8
# ===========================================================================
def make_rmsnorm_indexed_adaln_mxfp8_v2(
    H: int = 5376, BR: int = 4, NUM_CORES: int = 56
):
    assert H % 128 == 0
    NG = H // 32
    NG_PAD = ((NG + 63) // 64) * 64
    NV128 = H // 128
    K64_SC = NG_PAD // 64
    INV_H = 1.0 / float(H)

    @T.prim_func
    def rmsnorm_indexed_adaln_mxfp8_v2(
        X: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        SHIFT: T.Tensor((T.dynamic("K_tbl"), H), "bfloat16"),
        W_SCALE: T.Tensor((T.dynamic("K_tbl"), H), "float32"),
        INDICES: T.Tensor((T.dynamic("M"),), "int32"),
        Q: T.Tensor((T.dynamic("M"), H), "uint8"),
        SC: T.Tensor((T.dynamic("M"), NG), "uint8"),
        M_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            sh_ub = T.alloc_shared((H,), "bfloat16")
            ws_ub = T.alloc_shared((H,), "float32")
            x_ub = T.alloc_shared((BR, H), "bfloat16")
            q_ub = T.alloc_shared((BR, H), "uint8")
            q_fp8 = T.view(q_ub, shape=(BR, H), dtype="float8_e4m3fn")
            out_sc_ub = T.alloc_shared((BR, NG_PAD), "uint8")
            sc_f32 = T.alloc_shared((NG_PAD,), "float32")
            idx_ub = T.alloc_shared((64,), "int32")

            T.annotate_buffer_versions({sh_ub: 1, ws_ub: 1, sc_f32: 1})

            total_tiles = M_val // BR
            base_t = total_tiles // NUM_CORES
            rem_t = total_tiles % NUM_CORES
            my_tiles = base_t + T.if_then_else(bx < rem_t, 1, 0)
            tile_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            cached_idx = T.alloc_var("int32")
            cached_idx = T.int32(-1)

            for ti in T.Pipelined(my_tiles, num_stages=2):
                r0 = (tile_start + ti) * BR
                T.copy(X[r0 : r0 + BR, 0:H], x_ub)
                T.copy(INDICES[r0 : r0 + BR], idx_ub[0:BR])

                for r in T.serial(BR):
                    cur_idx = idx_ub[r]
                    if cur_idx != cached_idx:
                        T.copy(SHIFT[cur_idx, 0:H], sh_ub)
                        T.copy(W_SCALE[cur_idx, 0:H], ws_ub)
                        cached_idx = cur_idx

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m32_lo = S.pset(32, "PAT_VL32")
                        m32_hi = S.pnot(m32_lo, m32)
                        m32_1 = S.pset(32, "PAT_VL1")
                        m8 = S.pset(8, "PAT_ALL")
                        v_254 = S.vdup(T.int32(254), "int32", m32)
                        v_thr = T.int32(_MXFP8_CEIL_THR)
                        v_neg = T.int32(_MXFP8_CEIL_NEG)

                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            xf0 = S.vcvt(S.vld(x_ub[r, c0], "UNPK_B16"), "float32", m32)
                            xf1 = S.vcvt(
                                S.vld(x_ub[r, c0 + 64], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], xf0, xf0, m32)
                            S.vmula(acc[1], xf1, xf1, m32)
                        s_tot = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rt = S.vsqrt(
                            S.vadds(
                                S.vmuls(s_tot, T.float32(INV_H), m32_1), eps_val, m32_1
                            ),
                            m32_1,
                            precision="ftz_true",
                        )
                        rstd_brc = S.vdupv(
                            S.vdiv(
                                S.vdup(T.float32(1.0), "float32", m32_1),
                                rt,
                                m32_1,
                                precision="ftz_true",
                            ),
                            m32,
                            "POS_LOWEST",
                        )

                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            xf0 = S.vcvt(S.vld(x_ub[r, c0], "UNPK_B16"), "float32", m32)
                            xf1 = S.vcvt(S.vld(x_ub[r, c1], "UNPK_B16"), "float32", m32)
                            ws0 = S.vld(ws_ub[c0], "NORM")
                            ws1 = S.vld(ws_ub[c1], "NORM")
                            sh0 = S.vcvt(S.vld(sh_ub[c0], "UNPK_B16"), "float32", m32)
                            sh1 = S.vcvt(S.vld(sh_ub[c1], "UNPK_B16"), "float32", m32)

                            ym0 = S.vadd(
                                S.vmul(S.vmul(xf0, rstd_brc, m32), ws0, m32), sh0, m32
                            )
                            ym1 = S.vadd(
                                S.vmul(S.vmul(xf1, rstd_brc, m32), ws1, m32), sh1, m32
                            )

                            xa0 = S.vabs(ym0, m32)
                            xa1 = S.vabs(ym1, m32)
                            mx00 = S.vcmax(xa0, m32_lo)
                            mx01 = S.vcmax(xa0, m32_hi)
                            mx10 = S.vcmax(xa1, m32_lo)
                            mx11 = S.vcmax(xa1, m32_hi)

                            S.vsts(sc_f32[g4 * 4 + 0], mx00, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 1], mx01, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 2], mx10, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 3], mx11, m32_1, "ONEPT_B32")

                            am0 = S.vsel(
                                S.vdupv(mx00, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx01, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            am1 = S.vsel(
                                S.vdupv(mx10, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx11, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )

                            sb0 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am0), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            sb1 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am1), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )

                            inv0 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                            )
                            inv1 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                            )

                            S.vsts(
                                q_fp8[r, c0],
                                S.vcvt(
                                    S.vmul(ym0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                q_fp8[r, c1],
                                S.vcvt(
                                    S.vmul(ym1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                        S.mem_bar("VST_VLD")
                        for k64 in range(K64_SC):
                            am = S.vld(sc_f32[k64 * 64], "NORM")
                            sb = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            S.vsts(
                                out_sc_ub[r, k64 * 64],
                                S.vcvt(sb, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )

                T.copy(q_ub, Q[r0 : r0 + BR, 0:H])
                T.copy(out_sc_ub[0:BR, 0:NG], SC[r0 : r0 + BR, 0:NG])

    return rmsnorm_indexed_adaln_mxfp8_v2


# ===========================================================================
# 2. K2 V2: Indexed Gate-Add + RMSNorm + Indexed AdaLN + Ceiling-MXFP8 (BR=4)
# ===========================================================================
def make_indexed_gate_rmsnorm_adaln_mxfp8_v2(
    H: int = 5376, BR: int = 4, NUM_CORES: int = 56
):
    assert H % 128 == 0
    NG = H // 32
    NG_PAD = ((NG + 63) // 64) * 64
    NV128 = H // 128
    K64_SC = NG_PAD // 64
    INV_H = 1.0 / float(H)

    @T.prim_func
    def indexed_gate_rmsnorm_adaln_mxfp8_v2(
        RES_IN: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        UPDATE: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        GATE: T.Tensor((T.dynamic("K_tbl"), H), "bfloat16"),
        SHIFT: T.Tensor((T.dynamic("K_tbl"), H), "bfloat16"),
        W_SCALE: T.Tensor((T.dynamic("K_tbl"), H), "float32"),
        INDICES: T.Tensor((T.dynamic("M"),), "int32"),
        RES_OUT: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        Q: T.Tensor((T.dynamic("M"), H), "uint8"),
        SC: T.Tensor((T.dynamic("M"), NG), "uint8"),
        M_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            gate_ub = T.alloc_shared((H,), "bfloat16")
            sh_ub = T.alloc_shared((H,), "bfloat16")
            ws_ub = T.alloc_shared((H,), "float32")

            res_ub = T.alloc_shared((BR, H), "bfloat16")
            upd_ub = T.alloc_shared((BR, H), "bfloat16")
            q_ub = T.alloc_shared((BR, H), "uint8")
            q_fp8 = T.view(q_ub, shape=(BR, H), dtype="float8_e4m3fn")
            out_sc_ub = T.alloc_shared((BR, NG_PAD), "uint8")
            sc_f32 = T.alloc_shared((NG_PAD,), "float32")
            idx_ub = T.alloc_shared((64,), "int32")

            T.annotate_buffer_versions({gate_ub: 1, sh_ub: 1, ws_ub: 1, sc_f32: 1})

            total_tiles = M_val // BR
            base_t = total_tiles // NUM_CORES
            rem_t = total_tiles % NUM_CORES
            my_tiles = base_t + T.if_then_else(bx < rem_t, 1, 0)
            tile_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            cached_idx = T.alloc_var("int32")
            cached_idx = T.int32(-1)

            for ti in T.Pipelined(my_tiles, num_stages=2):
                r0 = (tile_start + ti) * BR
                T.copy(RES_IN[r0 : r0 + BR, 0:H], res_ub)
                T.copy(UPDATE[r0 : r0 + BR, 0:H], upd_ub)
                T.copy(INDICES[r0 : r0 + BR], idx_ub[0:BR])

                for r in T.serial(BR):
                    cur_idx = idx_ub[r]
                    if cur_idx != cached_idx:
                        T.copy(GATE[cur_idx, 0:H], gate_ub)
                        T.copy(SHIFT[cur_idx, 0:H], sh_ub)
                        T.copy(W_SCALE[cur_idx, 0:H], ws_ub)
                        cached_idx = cur_idx

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m32_lo = S.pset(32, "PAT_VL32")
                        m32_hi = S.pnot(m32_lo, m32)
                        m32_1 = S.pset(32, "PAT_VL1")
                        m8 = S.pset(8, "PAT_ALL")
                        v_254 = S.vdup(T.int32(254), "int32", m32)
                        v_thr = T.int32(_MXFP8_CEIL_THR)
                        v_neg = T.int32(_MXFP8_CEIL_NEG)

                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            rf0 = S.vcvt(
                                S.vld(res_ub[r, c0], "UNPK_B16"), "float32", m32
                            )
                            rf1 = S.vcvt(
                                S.vld(res_ub[r, c1], "UNPK_B16"), "float32", m32
                            )
                            uf0 = S.vcvt(
                                S.vld(upd_ub[r, c0], "UNPK_B16"), "float32", m32
                            )
                            uf1 = S.vcvt(
                                S.vld(upd_ub[r, c1], "UNPK_B16"), "float32", m32
                            )
                            gf0 = S.vcvt(S.vld(gate_ub[c0], "UNPK_B16"), "float32", m32)
                            gf1 = S.vcvt(S.vld(gate_ub[c1], "UNPK_B16"), "float32", m32)

                            # Round gated residual to BF16 before RMS accumulation so
                            # fused K2 matches unfused (K3 -> K1) bit-for-bit.
                            nb0 = S.vcvt(
                                S.vadd(rf0, S.vmul(gf0, uf0, m32), m32), "bfloat16", m32
                            )
                            nb1 = S.vcvt(
                                S.vadd(rf1, S.vmul(gf1, uf1, m32), m32), "bfloat16", m32
                            )
                            S.vsts(res_ub[r, c0], nb0, m32, "PK_B32")
                            S.vsts(res_ub[r, c1], nb1, m32, "PK_B32")
                            nf0 = S.vcvt(nb0, "float32", m32)
                            nf1 = S.vcvt(nb1, "float32", m32)
                            S.vmula(acc[0], nf0, nf0, m32)
                            S.vmula(acc[1], nf1, nf1, m32)

                        S.mem_bar("VST_VLD")
                        s_tot = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rt = S.vsqrt(
                            S.vadds(
                                S.vmuls(s_tot, T.float32(INV_H), m32_1), eps_val, m32_1
                            ),
                            m32_1,
                            precision="ftz_true",
                        )
                        rstd_brc = S.vdupv(
                            S.vdiv(
                                S.vdup(T.float32(1.0), "float32", m32_1),
                                rt,
                                m32_1,
                                precision="ftz_true",
                            ),
                            m32,
                            "POS_LOWEST",
                        )

                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            xf0 = S.vcvt(
                                S.vld(res_ub[r, c0], "UNPK_B16"), "float32", m32
                            )
                            xf1 = S.vcvt(
                                S.vld(res_ub[r, c1], "UNPK_B16"), "float32", m32
                            )
                            ws0 = S.vld(ws_ub[c0], "NORM")
                            ws1 = S.vld(ws_ub[c1], "NORM")
                            sh0 = S.vcvt(S.vld(sh_ub[c0], "UNPK_B16"), "float32", m32)
                            sh1 = S.vcvt(S.vld(sh_ub[c1], "UNPK_B16"), "float32", m32)

                            ym0 = S.vadd(
                                S.vmul(S.vmul(xf0, rstd_brc, m32), ws0, m32), sh0, m32
                            )
                            ym1 = S.vadd(
                                S.vmul(S.vmul(xf1, rstd_brc, m32), ws1, m32), sh1, m32
                            )

                            xa0 = S.vabs(ym0, m32)
                            xa1 = S.vabs(ym1, m32)
                            mx00 = S.vcmax(xa0, m32_lo)
                            mx01 = S.vcmax(xa0, m32_hi)
                            mx10 = S.vcmax(xa1, m32_lo)
                            mx11 = S.vcmax(xa1, m32_hi)

                            S.vsts(sc_f32[g4 * 4 + 0], mx00, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 1], mx01, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 2], mx10, m32_1, "ONEPT_B32")
                            S.vsts(sc_f32[g4 * 4 + 3], mx11, m32_1, "ONEPT_B32")

                            am0 = S.vsel(
                                S.vdupv(mx00, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx01, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            am1 = S.vsel(
                                S.vdupv(mx10, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx11, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )

                            sb0 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am0), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            sb1 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am1), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )

                            inv0 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                            )
                            inv1 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                            )

                            S.vsts(
                                q_fp8[r, c0],
                                S.vcvt(
                                    S.vmul(ym0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                q_fp8[r, c1],
                                S.vcvt(
                                    S.vmul(ym1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                        S.mem_bar("VST_VLD")
                        for k64 in range(K64_SC):
                            am = S.vld(sc_f32[k64 * 64], "NORM")
                            sb = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            S.vsts(
                                out_sc_ub[r, k64 * 64],
                                S.vcvt(sb, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )

                T.copy(res_ub, RES_OUT[r0 : r0 + BR, 0:H])
                T.copy(q_ub, Q[r0 : r0 + BR, 0:H])
                T.copy(out_sc_ub[0:BR, 0:NG], SC[r0 : r0 + BR, 0:NG])

    return indexed_gate_rmsnorm_adaln_mxfp8_v2


# ===========================================================================
# 3. K3 V2: Indexed Gate-Add (boundary materialization)
# ===========================================================================
def make_indexed_gate_add_v2(H: int = 5376, BR: int = 4, NUM_CORES: int = 56):
    assert H % 128 == 0
    NV128 = H // 128

    @T.prim_func
    def indexed_gate_add_v2(
        RES_IN: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        UPDATE: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        GATE: T.Tensor((T.dynamic("K_tbl"), H), "bfloat16"),
        INDICES: T.Tensor((T.dynamic("M"),), "int32"),
        RES_OUT: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        M_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            gate_ub = T.alloc_shared((H,), "bfloat16")
            res_ub = T.alloc_shared((BR, H), "bfloat16")
            upd_ub = T.alloc_shared((BR, H), "bfloat16")
            idx_ub = T.alloc_shared((64,), "int32")

            T.annotate_buffer_versions({gate_ub: 1})

            total_tiles = M_val // BR
            base_t = total_tiles // NUM_CORES
            rem_t = total_tiles % NUM_CORES
            my_tiles = base_t + T.if_then_else(bx < rem_t, 1, 0)
            tile_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            cached_idx = T.alloc_var("int32")
            cached_idx = T.int32(-1)

            for ti in T.Pipelined(my_tiles, num_stages=2):
                r0 = (tile_start + ti) * BR
                T.copy(RES_IN[r0 : r0 + BR, 0:H], res_ub)
                T.copy(UPDATE[r0 : r0 + BR, 0:H], upd_ub)
                T.copy(INDICES[r0 : r0 + BR], idx_ub[0:BR])

                for r in T.serial(BR):
                    cur_idx = idx_ub[r]
                    if cur_idx != cached_idx:
                        T.copy(GATE[cur_idx, 0:H], gate_ub)
                        cached_idx = cur_idx
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            rf0 = S.vcvt(
                                S.vld(res_ub[r, c0], "UNPK_B16"), "float32", m32
                            )
                            rf1 = S.vcvt(
                                S.vld(res_ub[r, c1], "UNPK_B16"), "float32", m32
                            )
                            uf0 = S.vcvt(
                                S.vld(upd_ub[r, c0], "UNPK_B16"), "float32", m32
                            )
                            uf1 = S.vcvt(
                                S.vld(upd_ub[r, c1], "UNPK_B16"), "float32", m32
                            )
                            gf0 = S.vcvt(S.vld(gate_ub[c0], "UNPK_B16"), "float32", m32)
                            gf1 = S.vcvt(S.vld(gate_ub[c1], "UNPK_B16"), "float32", m32)
                            S.vsts(
                                res_ub[r, c0],
                                S.vcvt(
                                    S.vadd(rf0, S.vmul(gf0, uf0, m32), m32),
                                    "bfloat16",
                                    m32,
                                ),
                                m32,
                                "PK_B32",
                            )
                            S.vsts(
                                res_ub[r, c1],
                                S.vcvt(
                                    S.vadd(rf1, S.vmul(gf1, uf1, m32), m32),
                                    "bfloat16",
                                    m32,
                                ),
                                m32,
                                "PK_B32",
                            )

                T.copy(res_ub, RES_OUT[r0 : r0 + BR, 0:H])

    return indexed_gate_add_v2


# ===========================================================================
# 4. CV Q+K Interleaved V2 (single launch, full versions=2 pipelining)
# ===========================================================================
def make_cv_qk_interleaved_mxfp8_v2(
    NUM_HEADS: int = 56,
    CHUNK_H: int = 8,
    BT_AIC: int = 32,
    NUM_AIC: int = 28,
):
    assert NUM_HEADS % CHUNK_H == 0 and BT_AIC % 2 == 0
    NUM_CHUNKS = NUM_HEADS // CHUNK_H
    assert NUM_AIC % NUM_CHUNKS == 0
    AICS_PER_CHUNK = NUM_AIC // NUM_CHUNKS
    QKV_PART = NUM_HEADS * 128
    BT_AIV = BT_AIC // 2
    M_CUBE = BT_AIC * CHUNK_H
    M_AIV = BT_AIV * CHUNK_H
    assert M_AIV % 16 == 0, f"M_AIV={M_AIV} must be divisible by 16 for UB ND->NZ"
    CHUNK_D = CHUNK_H * 128
    CHUNK_SC = CHUNK_H * 4
    INV_D = 1.0 / 128.0
    lcm_sc = math.lcm(64, CHUNK_SC)
    SC_ELEMS = BT_AIV * CHUNK_SC
    SC_PAD = ((SC_ELEMS + lcm_sc - 1) // lcm_sc) * lcm_sc
    K64_SC = SC_PAD // 64

    @T.prim_func
    def cv_qk_interleaved_mxfp8_v2(
        QKV: T.Tensor((T.dynamic("T_pad"), NUM_HEADS * 3 * 128), "bfloat16"),
        QW: T.Tensor((128,), "bfloat16"),
        KW: T.Tensor((128,), "bfloat16"),
        H_ROT: T.Tensor((128, 128), "bfloat16"),
        COS_HALF: T.Tensor((T.dynamic("T_pad"), 64), "float32"),
        SIN_HALF: T.Tensor((T.dynamic("T_pad"), 64), "float32"),
        SHUF_TABS: T.Tensor((3, 64), "uint32"),
        Q_FP8: T.Tensor((NUM_CHUNKS, T.dynamic("T_real"), CHUNK_D), "uint8"),
        Q_SC: T.Tensor((NUM_CHUNKS, T.dynamic("T_real"), CHUNK_SC), "uint8"),
        K_FP8: T.Tensor((NUM_CHUNKS, T.dynamic("T_real"), CHUNK_D), "uint8"),
        K_SC: T.Tensor((NUM_CHUNKS, T.dynamic("T_real"), CHUNK_SC), "uint8"),
        T_real_val: T.int32,
        eff_aics_val: T.int32,
        base_t_val: T.int32,
        rem_t_val: T.int32,
        eps_val: T.float32,
    ):
        with T.MixedKernel(NUM_AIC, sids=2) as (bx, sid):
            r_l1 = T.alloc_l1((128, 128), "bfloat16")
            q_l1 = T.alloc_l1((M_CUBE, 128), "bfloat16")
            c_l0c = T.alloc_l0c((M_CUBE, 128), "float32")

            qw_ub = T.alloc_shared((128,), "bfloat16")
            kw_ub = T.alloc_shared((128,), "bfloat16")
            shuf_ub = T.alloc_shared((3, 64), "uint32")
            in_ub = T.alloc_shared((BT_AIV, CHUNK_D), "bfloat16")
            rope_ub = T.alloc_shared((M_AIV, 128), "bfloat16")
            rot_ub = T.alloc_shared((M_AIV, 128), "float32")
            cos_ub = T.alloc_shared((BT_AIV, 64), "float32")
            sin_ub = T.alloc_shared((BT_AIV, 64), "float32")

            out_ub = T.alloc_shared((BT_AIV, CHUNK_D), "uint8")
            out_fp8 = T.view(out_ub, shape=(BT_AIV, CHUNK_D), dtype="float8_e4m3fn")
            sc_flat = T.alloc_shared((SC_PAD,), "uint8")
            sc_2d = T.view(
                sc_flat, shape=(SC_PAD // CHUNK_SC, CHUNK_SC), dtype="uint8"
            )
            am_f32 = T.alloc_shared((SC_PAD,), "float32")

            T.annotate_buffer_versions(
                {r_l1: 1, qw_ub: 1, kw_ub: 1, shuf_ub: 1, am_f32: 1}
            )

            T.copy(H_ROT[0:128, 0:128], r_l1)
            T.copy(QW[0:128], qw_ub)
            T.copy(KW[0:128], kw_ub)
            T.copy(SHUF_TABS[0:3, 0:64], shuf_ub)

            c_id = bx // AICS_PER_CHUNK
            loc_aic = bx % AICS_PER_CHUNK
            q_col0 = c_id * CHUNK_D
            k_col0 = QKV_PART + c_id * CHUNK_D

            # Host precomputes (eff_aics_val, base_t_val, rem_t_val) so every
            # active AIC owns >= 2 tiles whenever nt_blocks >= 2 (eliminating
            # cross-core tail write overlap without device-side dynamic division).
            my_tiles = T.if_then_else(
                loc_aic < eff_aics_val,
                base_t_val + T.if_then_else(loc_aic < rem_t_val, 1, 0),
                0,
            )
            tile_start = loc_aic * base_t_val + T.if_then_else(
                loc_aic < rem_t_val, loc_aic, rem_t_val
            )

            for ti in T.Pipelined(my_tiles * 2, num_stages=2):
                tb = tile_start + (ti // 2)
                is_k = ti % 2
                t0_aic = T.if_then_else(
                    tb * BT_AIC + BT_AIC <= T_real_val,
                    tb * BT_AIC,
                    T_real_val - BT_AIC,
                )
                t0_aiv = t0_aic + sid * BT_AIV
                col0 = T.if_then_else(is_k == 0, q_col0, k_col0)

                T.copy(QKV[t0_aiv : t0_aiv + BT_AIV, col0 : col0 + CHUNK_D], in_ub)
                T.copy(COS_HALF[t0_aiv : t0_aiv + BT_AIV, 0:64], cos_ub)
                T.copy(SIN_HALF[t0_aiv : t0_aiv + BT_AIV, 0:64], sin_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_1 = S.pset(32, "PAT_VL1")
                    ramp = S.vci(T.int32(0), "int32")
                    m16 = S.vcmps(ramp, T.int32(16), m32, "lt")
                    m48 = S.vcmps(ramp, T.int32(48), m32, "lt")

                    sh0 = S.vld(shuf_ub[0, 0], "NORM")
                    sh1 = S.vld(shuf_ub[1, 0], "NORM")
                    sh2 = S.vld(shuf_ub[2, 0], "NORM")
                    mk_pred = S.vcmps(S.vdup(is_k, "int32", m32), T.int32(0), m32, "eq")
                    ww0 = S.vsel(
                        S.vcvt(S.vld(qw_ub[0], "UNPK_B16"), "float32", m32),
                        S.vcvt(S.vld(kw_ub[0], "UNPK_B16"), "float32", m32),
                        mk_pred,
                    )
                    ww1 = S.vsel(
                        S.vcvt(S.vld(qw_ub[64], "UNPK_B16"), "float32", m32),
                        S.vcvt(S.vld(kw_ub[64], "UNPK_B16"), "float32", m32),
                        mk_pred,
                    )
                    v_one = S.vdup(T.float32(1.0), "float32", m32_1)

                    for r in range(BT_AIV):
                        c48 = S.vld(cos_ub[r, 0], "NORM")
                        s48 = S.vld(sin_ub[r, 0], "NORM")
                        for h in range(CHUNK_H):
                            hc = h * 128
                            m_idx = r * CHUNK_H + h
                            x0 = S.vcvt(
                                S.vld(in_ub[r, hc], "UNPK_B16"), "float32", m32
                            )
                            x1 = S.vcvt(
                                S.vld(in_ub[r, hc + 64], "UNPK_B16"), "float32", m32
                            )
                            sq = S.vadd(S.vmul(x0, x0, m32), S.vmul(x1, x1, m32), m32)
                            rt = S.vsqrt(
                                S.vadds(
                                    S.vmuls(S.vcadd(sq, m32), T.float32(INV_D), m32_1),
                                    eps_val,
                                    m32_1,
                                ),
                                m32_1,
                                precision="ftz_true",
                            )
                            rstd = S.vdupv(
                                S.vdiv(v_one, rt, m32_1, precision="ftz_true"),
                                m32,
                                "POS_LOWEST",
                            )
                            y0 = S.vmul(S.vmul(x0, rstd, m32), ww0, m32)
                            y1 = S.vmul(S.vmul(x1, rstd, m32), ww1, m32)

                            rx1 = S.vsel(S.vselr(y0, sh0), S.vselr(y1, sh1), m16)
                            ry0 = S.vsub(
                                S.vmul(y0, c48, m32), S.vmul(rx1, s48, m32), m32
                            )
                            ry1 = S.vadd(
                                S.vmul(rx1, c48, m32), S.vmul(y0, s48, m32), m32
                            )
                            S.vsts(
                                rope_ub[m_idx, 0],
                                S.vcvt(S.vsel(ry0, y1, m48), "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                            S.vsts(
                                rope_ub[m_idx, 64],
                                S.vcvt(
                                    S.vsel(ry1, S.vselr(y1, sh2), m48), "bfloat16", m32
                                ),
                                m32,
                                "PK_B32",
                            )

                T.dual_copy(rope_ub, q_l1)
                T.gemm(q_l1, r_l1, c_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(c_l0c, rot_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_lo = S.pset(32, "PAT_VL32")
                    m32_hi = S.pnot(m32_lo, m32)
                    m32_1 = S.pset(32, "PAT_VL1")
                    m8 = S.pset(8, "PAT_ALL")
                    v_254 = S.vdup(T.int32(254), "int32", m32)
                    v_thr = T.int32(_MXFP8_CEIL_THR)
                    v_neg = T.int32(_MXFP8_CEIL_NEG)

                    for r in range(BT_AIV):
                        for h in range(CHUNK_H):
                            hc = h * 128
                            m_idx = r * CHUNK_H + h
                            sc_base = m_idx * 4
                            v0 = S.vld(rot_ub[m_idx, 0], "NORM")
                            v1 = S.vld(rot_ub[m_idx, 64], "NORM")
                            qa0 = S.vabs(v0, m32)
                            qa1 = S.vabs(v1, m32)
                            mx00 = S.vcmax(qa0, m32_lo)
                            mx01 = S.vcmax(qa0, m32_hi)
                            mx10 = S.vcmax(qa1, m32_lo)
                            mx11 = S.vcmax(qa1, m32_hi)
                            S.vsts(am_f32[sc_base + 0], mx00, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[sc_base + 1], mx01, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[sc_base + 2], mx10, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[sc_base + 3], mx11, m32_1, "ONEPT_B32")
                            am0 = S.vsel(
                                S.vdupv(mx00, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx01, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            am1 = S.vsel(
                                S.vdupv(mx10, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx11, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            sb0 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am0), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            sb1 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am1), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            inv0 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                            )
                            inv1 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                            )
                            S.vsts(
                                out_fp8[r, hc],
                                S.vcvt(
                                    S.vmul(v0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                out_fp8[r, hc + 64],
                                S.vcvt(
                                    S.vmul(v1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                    S.mem_bar("VST_VLD")
                    for k64 in range(K64_SC):
                        am = S.vld(am_f32[k64 * 64], "NORM")
                        sb = S.vshrs(
                            S.vadds(
                                S.vmaxs(tirx.reinterpret("int32x64", am), v_thr, m32),
                                v_neg,
                                m32,
                            ),
                            T.int32(23),
                            m32,
                        )
                        S.vsts(
                            sc_flat[k64 * 64],
                            S.vcvt(sb, "uint8", m32, part=0),
                            m8,
                            "PK4_B32",
                        )

                if is_k == 0:
                    T.copy(out_ub, Q_FP8[c_id, t0_aiv : t0_aiv + BT_AIV, 0:CHUNK_D])
                    T.copy(
                        sc_2d[0:BT_AIV, 0:CHUNK_SC],
                        Q_SC[c_id, t0_aiv : t0_aiv + BT_AIV, 0:CHUNK_SC],
                    )
                else:
                    T.copy(out_ub, K_FP8[c_id, t0_aiv : t0_aiv + BT_AIV, 0:CHUNK_D])
                    T.copy(
                        sc_2d[0:BT_AIV, 0:CHUNK_SC],
                        K_SC[c_id, t0_aiv : t0_aiv + BT_AIV, 0:CHUNK_SC],
                    )

    return cv_qk_interleaved_mxfp8_v2


# ===========================================================================
# 5. V-Chunked Axis=0 MXFP8 V2 (built-in tail zeroing)
# ===========================================================================
def make_v_chunked_mxfp8_v2(NUM_HEADS: int = 56, CHUNK_H: int = 8):
    assert NUM_HEADS % CHUNK_H == 0
    NUM_CHUNKS = NUM_HEADS // CHUNK_H
    NUM_CORES = NUM_HEADS

    @T.prim_func
    def v_chunked_mxfp8_v2(
        QKV: T.Tensor((T.dynamic("T_pad"), NUM_HEADS * 3, 128), "bfloat16"),
        V_FP8: T.Tensor((NUM_CHUNKS, T.dynamic("T_pad"), CHUNK_H, 128), "uint8"),
        V_SC: T.Tensor((NUM_CHUNKS, T.dynamic("T_blk64"), CHUNK_H, 128, 2), "uint8"),
        T_real_val: T.int32,
        T_blk64_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            v_in_ub = T.alloc_shared((64, 128), "bfloat16")
            v_out_ub = T.alloc_shared((64, 128), "uint8")
            v_out_fp8 = T.view(v_out_ub, shape=(64, 128), dtype="float8_e4m3fn")
            sc_ub = T.alloc_shared((128, 2), "uint8")
            sc_u8_pair0 = T.alloc_shared((256,), "uint8")
            sc_u8_pair1 = T.alloc_shared((256,), "uint8")
            T.annotate_buffer_versions({sc_u8_pair0: 1, sc_u8_pair1: 1})

            h_global = bx
            c_id = h_global // CHUNK_H
            h_loc = h_global % CHUNK_H

            for tb in T.Pipelined(T_blk64_val, num_stages=2):
                t0 = tb * 64
                T.copy(QKV[t0 : t0 + 64, NUM_HEADS * 2 + h_global, 0:128], v_in_ub)

                if t0 + 64 > T_real_val:
                    valid_r = T.if_then_else(T_real_val > t0, T_real_val - t0, 0)
                    for zr in T.serial(64):
                        if zr >= valid_r:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                zbf = S.vcvt(
                                    S.vdup(T.float32(0.0), "float32", m32),
                                    "bfloat16",
                                    m32,
                                )
                                S.vsts(v_in_ub[zr, 0], zbf, m32, "PK_B32")
                                S.vsts(v_in_ub[zr, 64], zbf, m32, "PK_B32")

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m8 = S.pset(8, "PAT_ALL")
                    v_254 = S.vdup(T.int32(254), "int32", m32)
                    v_thr = T.int32(_MXFP8_CEIL_THR)
                    v_neg = T.int32(_MXFP8_CEIL_NEG)

                    for p in range(2):
                        r_base = p * 32
                        am = S.alloc_local((2,), "float32")
                        am[0] = S.vdup(T.float32(0.0), "float32", m32)
                        am[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for dr in range(32):
                            r = r_base + dr
                            xf0 = S.vcvt(
                                S.vld(v_in_ub[r, 0], "UNPK_B16"), "float32", m32
                            )
                            xf1 = S.vcvt(
                                S.vld(v_in_ub[r, 64], "UNPK_B16"), "float32", m32
                            )
                            am[0] = S.vmax(am[0], S.vabs(xf0, m32), m32)
                            am[1] = S.vmax(am[1], S.vabs(xf1, m32), m32)

                        sb0 = S.vshrs(
                            S.vadds(
                                S.vmaxs(
                                    tirx.reinterpret("int32x64", am[0]), v_thr, m32
                                ),
                                v_neg,
                                m32,
                            ),
                            T.int32(23),
                            m32,
                        )
                        sb1 = S.vshrs(
                            S.vadds(
                                S.vmaxs(
                                    tirx.reinterpret("int32x64", am[1]), v_thr, m32
                                ),
                                v_neg,
                                m32,
                            ),
                            T.int32(23),
                            m32,
                        )
                        inv0 = tirx.reinterpret(
                            "float32x64",
                            S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                        )
                        inv1 = tirx.reinterpret(
                            "float32x64",
                            S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                        )

                        if p == 0:
                            S.vsts(
                                sc_u8_pair0[0],
                                S.vcvt(sb0, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                sc_u8_pair0[64],
                                S.vcvt(sb1, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )
                        else:
                            S.vsts(
                                sc_u8_pair1[0],
                                S.vcvt(sb0, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                sc_u8_pair1[64],
                                S.vcvt(sb1, "uint8", m32, part=0),
                                m8,
                                "PK4_B32",
                            )

                        for dr in range(32):
                            r = r_base + dr
                            xf0 = S.vcvt(
                                S.vld(v_in_ub[r, 0], "UNPK_B16"), "float32", m32
                            )
                            xf1 = S.vcvt(
                                S.vld(v_in_ub[r, 64], "UNPK_B16"), "float32", m32
                            )
                            S.vsts(
                                v_out_fp8[r, 0],
                                S.vcvt(
                                    S.vmul(xf0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                v_out_fp8[r, 64],
                                S.vcvt(
                                    S.vmul(xf1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                    S.mem_bar("VST_VLD")
                    s_p0 = S.vld(sc_u8_pair0[0], "NORM")
                    s_p1 = S.vld(sc_u8_pair1[0], "NORM")
                    inter_lo, _ = S.vintlv(s_p0, s_p1)
                    S.vsts(sc_ub[0, 0], inter_lo, m8, "NORM_B8")

                T.copy(v_out_ub, V_FP8[c_id, t0 : t0 + 64, h_loc, 0:128])
                T.copy(sc_ub, V_SC[c_id, tb, h_loc, 0:128, 0:2])

    return v_chunked_mxfp8_v2


# ===========================================================================
# 6. SwiGLU + Ceiling-MXFP8 V2 (BR=8, BK=2048, overflow-safe SiLU)
# ===========================================================================
def make_swiglu_mxfp8_v2(
    H_HALF: int = 14336, BR: int = 8, BK: int = 2048, NUM_CORES: int = 56
):
    assert H_HALF % BK == 0 and BK % 128 == 0
    NK_TILES = H_HALF // BK
    NG_TILE = BK // 32
    NV128 = BK // 128
    NG_TOTAL = H_HALF // 32
    SC_ELEMS = BR * NG_TILE
    SC_PAD64 = ((SC_ELEMS + 63) // 64) * 64
    K64_SC = SC_PAD64 // 64

    @T.prim_func
    def swiglu_mxfp8_v2(
        X: T.Tensor((T.dynamic("M"), H_HALF * 2), "bfloat16"),
        Q: T.Tensor((T.dynamic("M"), H_HALF), "uint8"),
        SC: T.Tensor((T.dynamic("M"), NG_TOTAL), "uint8"),
        M_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            g_ub = T.alloc_shared((BR, BK), "bfloat16")
            u_ub = T.alloc_shared((BR, BK), "bfloat16")
            q_ub = T.alloc_shared((BR, BK), "uint8")
            q_fp8 = T.view(q_ub, shape=(BR, BK), dtype="float8_e4m3fn")
            sc_flat = T.alloc_shared((SC_PAD64,), "uint8")
            sc_2d = T.view(sc_flat, shape=(SC_PAD64 // NG_TILE, NG_TILE), dtype="uint8")
            am_f32 = T.alloc_shared((SC_PAD64,), "float32")
            T.annotate_buffer_versions({am_f32: 1})

            n_row_tiles = M_val // BR
            total_tasks = n_row_tiles * NK_TILES
            base_t = total_tasks // NUM_CORES
            rem_t = total_tasks % NUM_CORES
            my_tasks = base_t + T.if_then_else(bx < rem_t, 1, 0)
            task_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            for ti in T.Pipelined(my_tasks, num_stages=2):
                tid = task_start + ti
                rt = tid // NK_TILES
                kt = tid % NK_TILES
                r0 = rt * BR
                k0 = kt * BK
                sc0 = kt * NG_TILE

                T.copy(X[r0 : r0 + BR, k0 : k0 + BK], g_ub)
                T.copy(X[r0 : r0 + BR, H_HALF + k0 : H_HALF + k0 + BK], u_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_lo = S.pset(32, "PAT_VL32")
                    m32_hi = S.pnot(m32_lo, m32)
                    m32_1 = S.pset(32, "PAT_VL1")
                    m8 = S.pset(8, "PAT_ALL")
                    v_254 = S.vdup(T.int32(254), "int32", m32)
                    v_thr = T.int32(_MXFP8_CEIL_THR)
                    v_neg = T.int32(_MXFP8_CEIL_NEG)

                    for r in range(BR):
                        r_sc = r * NG_TILE
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            gf0 = S.vcvt(S.vld(g_ub[r, c0], "UNPK_B16"), "float32", m32)
                            gf1 = S.vcvt(S.vld(g_ub[r, c1], "UNPK_B16"), "float32", m32)
                            uf0 = S.vcvt(S.vld(u_ub[r, c0], "UNPK_B16"), "float32", m32)
                            uf1 = S.vcvt(S.vld(u_ub[r, c1], "UNPK_B16"), "float32", m32)

                            # Clamp -gate <= 80.0 so exp(-gate) stays finite even for
                            # extreme negative BF16 outliers (silu(-80) ~ -1.4e-33).
                            ng0 = S.vmins(S.vneg(gf0, m32), T.float32(80.0), m32)
                            ng1 = S.vmins(S.vneg(gf1, m32), T.float32(80.0), m32)
                            den0 = S.vadds(
                                S.vexp(ng0, m32, precision="ftz_true"),
                                T.float32(1.0),
                                m32,
                            )
                            den1 = S.vadds(
                                S.vexp(ng1, m32, precision="ftz_true"),
                                T.float32(1.0),
                                m32,
                            )
                            yf0 = S.vmul(
                                S.vdiv(gf0, den0, m32, precision="ftz_true"), uf0, m32
                            )
                            yf1 = S.vmul(
                                S.vdiv(gf1, den1, m32, precision="ftz_true"), uf1, m32
                            )

                            xa0 = S.vabs(yf0, m32)
                            xa1 = S.vabs(yf1, m32)
                            mx00 = S.vcmax(xa0, m32_lo)
                            mx01 = S.vcmax(xa0, m32_hi)
                            mx10 = S.vcmax(xa1, m32_lo)
                            mx11 = S.vcmax(xa1, m32_hi)

                            S.vsts(am_f32[r_sc + g4 * 4 + 0], mx00, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 1], mx01, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 2], mx10, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 3], mx11, m32_1, "ONEPT_B32")

                            am0 = S.vsel(
                                S.vdupv(mx00, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx01, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            am1 = S.vsel(
                                S.vdupv(mx10, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx11, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )

                            sb0 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am0), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            sb1 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am1), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )

                            inv0 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                            )
                            inv1 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                            )

                            S.vsts(
                                q_fp8[r, c0],
                                S.vcvt(
                                    S.vmul(yf0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                q_fp8[r, c1],
                                S.vcvt(
                                    S.vmul(yf1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                    S.mem_bar("VST_VLD")
                    for k64 in range(K64_SC):
                        am = S.vld(am_f32[k64 * 64], "NORM")
                        sb = S.vshrs(
                            S.vadds(
                                S.vmaxs(tirx.reinterpret("int32x64", am), v_thr, m32),
                                v_neg,
                                m32,
                            ),
                            T.int32(23),
                            m32,
                        )
                        S.vsts(
                            sc_flat[k64 * 64],
                            S.vcvt(sb, "uint8", m32, part=0),
                            m8,
                            "PK4_B32",
                        )

                T.copy(q_ub, Q[r0 : r0 + BR, k0 : k0 + BK])
                T.copy(sc_2d[0:BR, 0:NG_TILE], SC[r0 : r0 + BR, sc0 : sc0 + NG_TILE])

    return swiglu_mxfp8_v2


# ===========================================================================
# 7. FA Chunk Output -> out_proj Ceiling-MXFP8 V2
# ===========================================================================
def make_fa_chunk_to_mxfp8_v2(
    CHUNK_H: int = 8, TOTAL_H: int = 56, BT: int = 32, NUM_CORES: int = 56
):
    D_CHUNK = CHUNK_H * 128
    D_TOTAL = TOTAL_H * 128
    NG_CHUNK = D_CHUNK // 32
    NG_TOTAL = D_TOTAL // 32
    NV128 = D_CHUNK // 128
    lcm_sc = math.lcm(64, NG_CHUNK)
    SC_ELEMS = BT * NG_CHUNK
    SC_PAD = ((SC_ELEMS + lcm_sc - 1) // lcm_sc) * lcm_sc
    K64_SC = SC_PAD // 64

    @T.prim_func
    def fa_chunk_to_mxfp8_v2(
        CHUNK_OUT: T.Tensor((T.dynamic("T_real"), D_CHUNK), "bfloat16"),
        Q_OUT: T.Tensor((T.dynamic("T_pad"), D_TOTAL), "uint8"),
        SC_OUT: T.Tensor((T.dynamic("T_pad"), NG_TOTAL), "uint8"),
        col_off: T.int32,
        sc_off: T.int32,
        T_real_val: T.int32,
        eff_cores_val: T.int32,
        base_t_val: T.int32,
        rem_t_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            x_ub = T.alloc_shared((BT, D_CHUNK), "bfloat16")
            q_ub = T.alloc_shared((BT, D_CHUNK), "uint8")
            q_fp8 = T.view(q_ub, shape=(BT, D_CHUNK), dtype="float8_e4m3fn")
            sc_flat = T.alloc_shared((SC_PAD,), "uint8")
            sc_2d = T.view(
                sc_flat, shape=(SC_PAD // NG_CHUNK, NG_CHUNK), dtype="uint8"
            )
            am_f32 = T.alloc_shared((SC_PAD,), "float32")
            T.annotate_buffer_versions({am_f32: 1})

            # Host precomputes (eff_cores_val, base_t_val, rem_t_val) so every
            # active core owns >= 2 tiles whenever nt_blocks >= 2.
            my_tiles = T.if_then_else(
                bx < eff_cores_val,
                base_t_val + T.if_then_else(bx < rem_t_val, 1, 0),
                0,
            )
            tile_start = bx * base_t_val + T.if_then_else(
                bx < rem_t_val, bx, rem_t_val
            )

            for ti in T.Pipelined(my_tiles, num_stages=2):
                tb = tile_start + ti
                t0 = T.if_then_else(
                    tb * BT + BT <= T_real_val, tb * BT, T_real_val - BT
                )

                T.copy(CHUNK_OUT[t0 : t0 + BT, 0:D_CHUNK], x_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_lo = S.pset(32, "PAT_VL32")
                    m32_hi = S.pnot(m32_lo, m32)
                    m32_1 = S.pset(32, "PAT_VL1")
                    m8 = S.pset(8, "PAT_ALL")
                    v_254 = S.vdup(T.int32(254), "int32", m32)
                    v_thr = T.int32(_MXFP8_CEIL_THR)
                    v_neg = T.int32(_MXFP8_CEIL_NEG)

                    for r in range(BT):
                        r_sc = r * NG_CHUNK
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            xf0 = S.vcvt(S.vld(x_ub[r, c0], "UNPK_B16"), "float32", m32)
                            xf1 = S.vcvt(S.vld(x_ub[r, c1], "UNPK_B16"), "float32", m32)
                            xa0 = S.vabs(xf0, m32)
                            xa1 = S.vabs(xf1, m32)
                            mx00 = S.vcmax(xa0, m32_lo)
                            mx01 = S.vcmax(xa0, m32_hi)
                            mx10 = S.vcmax(xa1, m32_lo)
                            mx11 = S.vcmax(xa1, m32_hi)

                            S.vsts(am_f32[r_sc + g4 * 4 + 0], mx00, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 1], mx01, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 2], mx10, m32_1, "ONEPT_B32")
                            S.vsts(am_f32[r_sc + g4 * 4 + 3], mx11, m32_1, "ONEPT_B32")

                            am0 = S.vsel(
                                S.vdupv(mx00, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx01, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )
                            am1 = S.vsel(
                                S.vdupv(mx10, m32_lo, "POS_LOWEST"),
                                S.vdupv(mx11, m32_hi, "POS_LOWEST"),
                                m32_lo,
                            )

                            sb0 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am0), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )
                            sb1 = S.vshrs(
                                S.vadds(
                                    S.vmaxs(
                                        tirx.reinterpret("int32x64", am1), v_thr, m32
                                    ),
                                    v_neg,
                                    m32,
                                ),
                                T.int32(23),
                                m32,
                            )

                            inv0 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb0, m32), T.int32(23), m32),
                            )
                            inv1 = tirx.reinterpret(
                                "float32x64",
                                S.vshls(S.vsub(v_254, sb1, m32), T.int32(23), m32),
                            )

                            S.vsts(
                                q_fp8[r, c0],
                                S.vcvt(
                                    S.vmul(xf0, inv0, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )
                            S.vsts(
                                q_fp8[r, c1],
                                S.vcvt(
                                    S.vmul(xf1, inv1, m32),
                                    "float8_e4m3fn",
                                    m32,
                                    sat=True,
                                    part=0,
                                ),
                                m8,
                                "PK4_B32",
                            )

                    S.mem_bar("VST_VLD")
                    for k64 in range(K64_SC):
                        am = S.vld(am_f32[k64 * 64], "NORM")
                        sb = S.vshrs(
                            S.vadds(
                                S.vmaxs(tirx.reinterpret("int32x64", am), v_thr, m32),
                                v_neg,
                                m32,
                            ),
                            T.int32(23),
                            m32,
                        )
                        S.vsts(
                            sc_flat[k64 * 64],
                            S.vcvt(sb, "uint8", m32, part=0),
                            m8,
                            "PK4_B32",
                        )

                T.copy(q_ub, Q_OUT[t0 : t0 + BT, col_off : col_off + D_CHUNK])
                T.copy(
                    sc_2d[0:BT, 0:NG_CHUNK],
                    SC_OUT[t0 : t0 + BT, sc_off : sc_off + NG_CHUNK],
                )

    return fa_chunk_to_mxfp8_v2


# ===========================================================================
# 8. Fused AdaLN Unpack V2
# ===========================================================================
def make_adaln_unpack_v2(H: int = 5376):
    assert H % 128 == 0
    NUM_CORES = H // 128

    @T.prim_func
    def adaln_unpack_v2(
        RAW: T.Tensor((T.dynamic("K_tbl"), 6, H), "bfloat16"),
        W12: T.Tensor((2, H), "float32"),
        SG_OUT: T.Tensor((4, T.dynamic("K_tbl"), H), "bfloat16"),
        WS_OUT: T.Tensor((2, T.dynamic("K_tbl"), H), "float32"),
        K_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            c0 = bx * 128
            w1_ub = T.alloc_shared((128,), "float32")
            w2_ub = T.alloc_shared((128,), "float32")
            in_ub = T.alloc_shared((6, 128), "bfloat16")
            ws_ub = T.alloc_shared((2, 128), "float32")

            T.copy(W12[0, c0 : c0 + 128], w1_ub)
            T.copy(W12[1, c0 : c0 + 128], w2_ub)

            for k in T.serial(K_val):
                T.copy(RAW[k, 0:6, c0 : c0 + 128], in_ub)
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    w10 = S.vld(w1_ub[0], "NORM")
                    w11 = S.vld(w1_ub[64], "NORM")
                    w20 = S.vld(w2_ub[0], "NORM")
                    w21 = S.vld(w2_ub[64], "NORM")
                    s10 = S.vadds(
                        S.vcvt(S.vld(in_ub[1, 0], "UNPK_B16"), "float32", m32),
                        T.float32(1.0),
                        m32,
                    )
                    s11 = S.vadds(
                        S.vcvt(S.vld(in_ub[1, 64], "UNPK_B16"), "float32", m32),
                        T.float32(1.0),
                        m32,
                    )
                    s20 = S.vadds(
                        S.vcvt(S.vld(in_ub[4, 0], "UNPK_B16"), "float32", m32),
                        T.float32(1.0),
                        m32,
                    )
                    s21 = S.vadds(
                        S.vcvt(S.vld(in_ub[4, 64], "UNPK_B16"), "float32", m32),
                        T.float32(1.0),
                        m32,
                    )
                    S.vsts(ws_ub[0, 0], S.vmul(s10, w10, m32), m32, "NORM_B32")
                    S.vsts(ws_ub[0, 64], S.vmul(s11, w11, m32), m32, "NORM_B32")
                    S.vsts(ws_ub[1, 0], S.vmul(s20, w20, m32), m32, "NORM_B32")
                    S.vsts(ws_ub[1, 64], S.vmul(s21, w21, m32), m32, "NORM_B32")
                T.copy(in_ub[0, 0:128], SG_OUT[0, k, c0 : c0 + 128])
                T.copy(in_ub[2, 0:128], SG_OUT[1, k, c0 : c0 + 128])
                T.copy(in_ub[3, 0:128], SG_OUT[2, k, c0 : c0 + 128])
                T.copy(in_ub[5, 0:128], SG_OUT[3, k, c0 : c0 + 128])
                T.copy(ws_ub[0, 0:128], WS_OUT[0, k, c0 : c0 + 128])
                T.copy(ws_ub[1, 0:128], WS_OUT[1, k, c0 : c0 + 128])

    return adaln_unpack_v2


# ===========================================================================
# 9. Fused FinalLayer RMSNorm + Indexed AdaLN + FP32 Cast V2
# ===========================================================================
def make_final_norm_adaln_f32_v2(H: int = 5376, BR: int = 2, NUM_CORES: int = 56):
    assert H % 128 == 0
    NV128 = H // 128
    INV_H = 1.0 / float(H)

    @T.prim_func
    def final_norm_adaln_f32_v2(
        X: T.Tensor((T.dynamic("M"), H), "bfloat16"),
        SHIFT: T.Tensor((T.dynamic("K_tbl"), H), "bfloat16"),
        W_SCALE: T.Tensor((T.dynamic("K_tbl"), H), "float32"),
        INDICES: T.Tensor((T.dynamic("M"),), "int32"),
        OUT_F32: T.Tensor((T.dynamic("M"), H), "float32"),
        M_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            sh_ub = T.alloc_shared((H,), "bfloat16")
            ws_ub = T.alloc_shared((H,), "float32")
            x_ub = T.alloc_shared((BR, H), "bfloat16")
            y_ub = T.alloc_shared((BR, H), "float32")
            idx_ub = T.alloc_shared((64,), "int32")

            T.annotate_buffer_versions({sh_ub: 1, ws_ub: 1})

            total_tiles = M_val // BR
            base_t = total_tiles // NUM_CORES
            rem_t = total_tiles % NUM_CORES
            my_tiles = base_t + T.if_then_else(bx < rem_t, 1, 0)
            tile_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            cached_idx = T.alloc_var("int32")
            cached_idx = T.int32(-1)

            for ti in T.Pipelined(my_tiles, num_stages=2):
                r0 = (tile_start + ti) * BR
                T.copy(X[r0 : r0 + BR, 0:H], x_ub)
                T.copy(INDICES[r0 : r0 + BR], idx_ub[0:BR])

                for r in T.serial(BR):
                    cur_idx = idx_ub[r]
                    if cur_idx != cached_idx:
                        T.copy(SHIFT[cur_idx, 0:H], sh_ub)
                        T.copy(W_SCALE[cur_idx, 0:H], ws_ub)
                        cached_idx = cur_idx

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m32_1 = S.pset(32, "PAT_VL1")

                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for g4 in range(NV128):
                            c0 = g4 * 128
                            xf0 = S.vcvt(S.vld(x_ub[r, c0], "UNPK_B16"), "float32", m32)
                            xf1 = S.vcvt(
                                S.vld(x_ub[r, c0 + 64], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], xf0, xf0, m32)
                            S.vmula(acc[1], xf1, xf1, m32)
                        s_tot = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rt = S.vsqrt(
                            S.vadds(
                                S.vmuls(s_tot, T.float32(INV_H), m32_1), eps_val, m32_1
                            ),
                            m32_1,
                            precision="ftz_true",
                        )
                        rstd_brc = S.vdupv(
                            S.vdiv(
                                S.vdup(T.float32(1.0), "float32", m32_1),
                                rt,
                                m32_1,
                                precision="ftz_true",
                            ),
                            m32,
                            "POS_LOWEST",
                        )

                        for g4 in range(NV128):
                            c0 = g4 * 128
                            c1 = c0 + 64
                            xf0 = S.vcvt(S.vld(x_ub[r, c0], "UNPK_B16"), "float32", m32)
                            xf1 = S.vcvt(S.vld(x_ub[r, c1], "UNPK_B16"), "float32", m32)
                            ws0 = S.vld(ws_ub[c0], "NORM")
                            ws1 = S.vld(ws_ub[c1], "NORM")
                            sh0 = S.vcvt(S.vld(sh_ub[c0], "UNPK_B16"), "float32", m32)
                            sh1 = S.vcvt(S.vld(sh_ub[c1], "UNPK_B16"), "float32", m32)
                            ym0 = S.vadd(
                                S.vmul(S.vmul(xf0, rstd_brc, m32), ws0, m32), sh0, m32
                            )
                            ym1 = S.vadd(
                                S.vmul(S.vmul(xf1, rstd_brc, m32), ws1, m32), sh1, m32
                            )
                            # Match FinalLayer bf16-then-fp32 precision contract.
                            S.vsts(
                                y_ub[r, c0],
                                S.vcvt(S.vcvt(ym0, "bfloat16", m32), "float32", m32),
                                m32,
                                "NORM_B32",
                            )
                            S.vsts(
                                y_ub[r, c1],
                                S.vcvt(S.vcvt(ym1, "bfloat16", m32), "float32", m32),
                                m32,
                                "NORM_B32",
                            )

                T.copy(y_ub, OUT_F32[r0 : r0 + BR, 0:H])

    return final_norm_adaln_f32_v2
