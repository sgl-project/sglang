# SPDX-License-Identifier: Apache-2.0
"""TileLang Ascend 950 (arch35 / dav-3510) fused VAE kernels for MiniMax-H3.

Provides three fused kernel families targeting DaVinci v5 (``arch35``):

- **VideoVAE Set V1** (``make_vae_rmsnorm_f32_to_f16``,
  ``make_vae_scale_add_rmsnorm_f32_f16``, ``make_vae_scale_add_f32_f16``):
  Fuses FP32 scaled residual add + FP32 RMSNorm + FP16 output cast into one
  ``T.SimdVF`` launch over arbitrary token counts ``M``.
- **VideoVAE Set V2** (``make_vae_qkv_qknorm_rope_bsnd``):
  De-interleaves packed FP16 QKV, runs FP32 affine-free QK RMSNorm + 48/64
  3D NeoX RoPE, and emits contiguous ``BSND`` ``Q, K, V`` tensors for Ascend
  ``npu_fusion_attention(..., "BSND")``.
- **AudioVAE Set V3** (``make_upsample1d_k12_s2``):
  Exact 6-tap polyphase even/odd FIR for BigVGAN ``UpSample1d(ratio=2,
  kernel_size=12)``, avoiding CANN's slow FP32 ``Conv3DTransposeV2`` lowering.
"""

# Note: do NOT enable ``from __future__ import annotations`` here because
# TileLang's ``@T.prim_func`` evaluates parameter type annotations against
# closure constants at decoration time.

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    _TILELANG_ASCEND_AVAILABLE = True
except Exception:
    tilelang = None
    T = None
    S = None
    _TILELANG_ASCEND_AVAILABLE = False


def is_tilelang_ascend_available() -> bool:
    """Whether TileLang with Ascend backend support is importable."""
    return bool(_TILELANG_ASCEND_AVAILABLE and tilelang is not None)


def compile_ascend_kernel(prim_func):
    """Compile a TileLang Ascend prim_func for target='ascend'."""
    if not is_tilelang_ascend_available():
        raise RuntimeError("TileLang Ascend backend is not installed.")
    return tilelang.compile(prim_func, target="ascend")


# ===========================================================================
# VideoVAE Set V1: FP32 Residual + FP32 RMSNorm -> FP16
# ===========================================================================
def make_vae_rmsnorm_f32_to_f16(H: int = 2048, NUM_CORES: int = 56):
    assert H % 128 == 0
    NV128 = H // 128
    INV_H = 1.0 / float(H)

    @T.prim_func
    def vae_rmsnorm_f32_to_f16(
        X: T.Tensor((T.dynamic("M"), H), "float32"),
        W: T.Tensor((H,), "float32"),
        Y: T.Tensor((T.dynamic("M"), H), "float16"),
        M_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            w_ub = T.alloc_shared((H,), "float32")
            x_ub = T.alloc_shared((H,), "float32")
            y_ub = T.alloc_shared((H,), "float16")
            T.annotate_buffer_versions({w_ub: 1})

            T.copy(W[0:H], w_ub)

            base_r = M_val // NUM_CORES
            rem_r = M_val % NUM_CORES
            my_rows = base_r + T.if_then_else(bx < rem_r, 1, 0)
            row_start = bx * base_r + T.if_then_else(bx < rem_r, bx, rem_r)

            for ri in T.Pipelined(my_rows, num_stages=2):
                r = row_start + ri
                T.copy(X[r, 0:H], x_ub)
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_1 = S.pset(32, "PAT_VL1")
                    acc = S.alloc_local((2,), "float32")
                    acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                    acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                    for g in range(NV128):
                        c0 = g * 128
                        xf0 = S.vld(x_ub[c0], "NORM")
                        xf1 = S.vld(x_ub[c0 + 64], "NORM")
                        S.vmula(acc[0], xf0, xf0, m32)
                        S.vmula(acc[1], xf1, xf1, m32)
                    s_tot = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                    mean_sq = S.vmuls(s_tot, T.float32(INV_H), m32_1)
                    rt = S.vsqrt(
                        S.vadds(mean_sq, eps_val, m32_1), m32_1, precision="ftz_true"
                    )
                    rstd_v = S.vdiv(
                        S.vdup(T.float32(1.0), "float32", m32_1),
                        rt,
                        m32_1,
                        precision="ftz_true",
                    )
                    rstd_brc = S.vdupv(rstd_v, m32, "POS_LOWEST")

                    for g in range(NV128):
                        c0 = g * 128
                        xf0 = S.vld(x_ub[c0], "NORM")
                        xf1 = S.vld(x_ub[c0 + 64], "NORM")
                        wf0 = S.vld(w_ub[c0], "NORM")
                        wf1 = S.vld(w_ub[c0 + 64], "NORM")
                        yn0 = S.vmul(S.vmul(xf0, rstd_brc, m32), wf0, m32)
                        yn1 = S.vmul(S.vmul(xf1, rstd_brc, m32), wf1, m32)
                        S.vsts(y_ub[c0], S.vcvt(yn0, "float16", m32), m32, "PK_B32")
                        S.vsts(
                            y_ub[c0 + 64], S.vcvt(yn1, "float16", m32), m32, "PK_B32"
                        )
                T.copy(y_ub, Y[r, 0:H])

    return vae_rmsnorm_f32_to_f16


def make_vae_scale_add_rmsnorm_f32_f16(H: int = 2048, NUM_CORES: int = 56):
    assert H % 128 == 0
    NV128 = H // 128
    INV_H = 1.0 / float(H)

    @T.prim_func
    def vae_scale_add_rmsnorm_f32_f16(
        RES: T.Tensor((T.dynamic("M"), H), "float32"),
        UPD: T.Tensor((T.dynamic("M"), H), "float16"),
        SCALE: T.Tensor((H,), "float32"),
        NORM_W: T.Tensor((H,), "float32"),
        RES_OUT: T.Tensor((T.dynamic("M"), H), "float32"),
        Y: T.Tensor((T.dynamic("M"), H), "float16"),
        M_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            sc_ub = T.alloc_shared((H,), "float32")
            nw_ub = T.alloc_shared((H,), "float32")
            res_ub = T.alloc_shared((H,), "float32")
            upd_ub = T.alloc_shared((H,), "float16")
            y_ub = T.alloc_shared((H,), "float16")
            T.annotate_buffer_versions({sc_ub: 1, nw_ub: 1})

            T.copy(SCALE[0:H], sc_ub)
            T.copy(NORM_W[0:H], nw_ub)

            base_r = M_val // NUM_CORES
            rem_r = M_val % NUM_CORES
            my_rows = base_r + T.if_then_else(bx < rem_r, 1, 0)
            row_start = bx * base_r + T.if_then_else(bx < rem_r, bx, rem_r)

            for ri in T.Pipelined(my_rows, num_stages=2):
                r = row_start + ri
                T.copy(RES[r, 0:H], res_ub)
                T.copy(UPD[r, 0:H], upd_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_1 = S.pset(32, "PAT_VL1")

                    acc = S.alloc_local((2,), "float32")
                    acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                    acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                    for g in range(NV128):
                        c0 = g * 128
                        c1 = c0 + 64
                        rf0 = S.vld(res_ub[c0], "NORM")
                        rf1 = S.vld(res_ub[c1], "NORM")
                        uf0 = S.vcvt(S.vld(upd_ub[c0], "UNPK_B16"), "float32", m32)
                        uf1 = S.vcvt(S.vld(upd_ub[c1], "UNPK_B16"), "float32", m32)
                        sf0 = S.vld(sc_ub[c0], "NORM")
                        sf1 = S.vld(sc_ub[c1], "NORM")
                        nr0 = S.vadd(rf0, S.vmul(uf0, sf0, m32), m32)
                        nr1 = S.vadd(rf1, S.vmul(uf1, sf1, m32), m32)
                        S.vsts(res_ub[c0], nr0, m32, "NORM_B32")
                        S.vsts(res_ub[c1], nr1, m32, "NORM_B32")
                        S.vmula(acc[0], nr0, nr0, m32)
                        S.vmula(acc[1], nr1, nr1, m32)

                    S.mem_bar("VST_VLD")
                    s_tot = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                    mean_sq = S.vmuls(s_tot, T.float32(INV_H), m32_1)
                    rt = S.vsqrt(
                        S.vadds(mean_sq, eps_val, m32_1), m32_1, precision="ftz_true"
                    )
                    rstd_v = S.vdiv(
                        S.vdup(T.float32(1.0), "float32", m32_1),
                        rt,
                        m32_1,
                        precision="ftz_true",
                    )
                    rstd_brc = S.vdupv(rstd_v, m32, "POS_LOWEST")

                    for g in range(NV128):
                        c0 = g * 128
                        c1 = c0 + 64
                        nr0 = S.vld(res_ub[c0], "NORM")
                        nr1 = S.vld(res_ub[c1], "NORM")
                        wf0 = S.vld(nw_ub[c0], "NORM")
                        wf1 = S.vld(nw_ub[c1], "NORM")
                        yn0 = S.vmul(S.vmul(nr0, rstd_brc, m32), wf0, m32)
                        yn1 = S.vmul(S.vmul(nr1, rstd_brc, m32), wf1, m32)
                        S.vsts(y_ub[c0], S.vcvt(yn0, "float16", m32), m32, "PK_B32")
                        S.vsts(y_ub[c1], S.vcvt(yn1, "float16", m32), m32, "PK_B32")

                T.copy(res_ub, RES_OUT[r, 0:H])
                T.copy(y_ub, Y[r, 0:H])

    return vae_scale_add_rmsnorm_f32_f16


def make_vae_scale_add_f32_f16(H: int = 2048, NUM_CORES: int = 56):
    assert H % 128 == 0
    NV128 = H // 128

    @T.prim_func
    def vae_scale_add_f32_f16(
        RES: T.Tensor((T.dynamic("M"), H), "float32"),
        UPD: T.Tensor((T.dynamic("M"), H), "float16"),
        SCALE: T.Tensor((H,), "float32"),
        RES_OUT: T.Tensor((T.dynamic("M"), H), "float32"),
        M_val: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            sc_ub = T.alloc_shared((H,), "float32")
            res_ub = T.alloc_shared((H,), "float32")
            upd_ub = T.alloc_shared((H,), "float16")
            T.annotate_buffer_versions({sc_ub: 1})

            T.copy(SCALE[0:H], sc_ub)

            base_r = M_val // NUM_CORES
            rem_r = M_val % NUM_CORES
            my_rows = base_r + T.if_then_else(bx < rem_r, 1, 0)
            row_start = bx * base_r + T.if_then_else(bx < rem_r, bx, rem_r)

            for ri in T.Pipelined(my_rows, num_stages=2):
                r = row_start + ri
                T.copy(RES[r, 0:H], res_ub)
                T.copy(UPD[r, 0:H], upd_ub)
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    for g in range(NV128):
                        c0 = g * 128
                        c1 = c0 + 64
                        rf0 = S.vld(res_ub[c0], "NORM")
                        rf1 = S.vld(res_ub[c1], "NORM")
                        uf0 = S.vcvt(S.vld(upd_ub[c0], "UNPK_B16"), "float32", m32)
                        uf1 = S.vcvt(S.vld(upd_ub[c1], "UNPK_B16"), "float32", m32)
                        sf0 = S.vld(sc_ub[c0], "NORM")
                        sf1 = S.vld(sc_ub[c1], "NORM")
                        S.vsts(
                            res_ub[c0],
                            S.vadd(rf0, S.vmul(uf0, sf0, m32), m32),
                            m32,
                            "NORM_B32",
                        )
                        S.vsts(
                            res_ub[c1],
                            S.vadd(rf1, S.vmul(uf1, sf1, m32), m32),
                            m32,
                            "NORM_B32",
                        )
                T.copy(res_ub, RES_OUT[r, 0:H])

    return vae_scale_add_f32_f16


# ===========================================================================
# VideoVAE Set V2: Packed QKV -> FP32 QK RMSNorm + 48/64 NeoX RoPE -> BSND
# ===========================================================================
def build_vae_rope_shuf(device: torch.device) -> torch.Tensor:
    """Build [64] uint32 shuffle table for 48/64 NeoX RoPE: [24..47, 0..23, 48..63]."""
    idx = torch.arange(64, dtype=torch.int64)
    idx[:24] = torch.arange(24, 48)
    idx[24:48] = torch.arange(0, 24)
    return idx.to(torch.uint32).to(device=device).contiguous()


def build_vae_cos_sin_64(
    cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(cos, sin)`` of shape ``[B, S, 1, 48]`` into ``[S, 64]`` FP32 tables."""
    c24 = cos[0, :, 0, :24].to(torch.float16).float()
    s24 = sin[0, :, 0, :24].to(torch.float16).float()
    seq_len = c24.shape[0]
    ones16 = torch.ones((seq_len, 16), device=c24.device, dtype=torch.float32)
    zeros16 = torch.zeros((seq_len, 16), device=c24.device, dtype=torch.float32)
    cos64 = torch.cat((c24, c24, ones16), dim=-1).contiguous()
    sin64 = torch.cat((-s24, s24, zeros16), dim=-1).contiguous()
    return cos64, sin64


def make_vae_qkv_qknorm_rope_bsnd(
    HEADS: int = 32, HEAD_DIM: int = 64, NUM_CORES: int = 56
):
    assert HEAD_DIM == 64
    INV_D = 1.0 / float(HEAD_DIM)

    @T.prim_func
    def vae_qkv_qknorm_rope_bsnd(
        QKV: T.Tensor((T.dynamic("M"), HEADS, 3 * HEAD_DIM), "float16"),
        COS64: T.Tensor((T.dynamic("S"), HEAD_DIM), "float32"),
        SIN64: T.Tensor((T.dynamic("S"), HEAD_DIM), "float32"),
        SHUF: T.Tensor((HEAD_DIM,), "uint32"),
        Q_OUT: T.Tensor((T.dynamic("M"), HEADS, HEAD_DIM), "float16"),
        K_OUT: T.Tensor((T.dynamic("M"), HEADS, HEAD_DIM), "float16"),
        V_OUT: T.Tensor((T.dynamic("M"), HEADS, HEAD_DIM), "float16"),
        M_val: T.int32,
        S_val: T.int32,
        eps_val: T.float32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            shuf_ub = T.alloc_shared((HEAD_DIM,), "uint32")
            qkv_ub = T.alloc_shared((HEADS, 3 * HEAD_DIM), "float16")
            q_ub = T.alloc_shared((HEADS, HEAD_DIM), "float16")
            k_ub = T.alloc_shared((HEADS, HEAD_DIM), "float16")
            v_ub = T.alloc_shared((HEADS, HEAD_DIM), "float16")
            cos_ub = T.alloc_shared((HEAD_DIM,), "float32")
            sin_ub = T.alloc_shared((HEAD_DIM,), "float32")
            T.annotate_buffer_versions({shuf_ub: 1})

            T.copy(SHUF[0:HEAD_DIM], shuf_ub)

            base_r = M_val // NUM_CORES
            rem_r = M_val % NUM_CORES
            my_rows = base_r + T.if_then_else(bx < rem_r, 1, 0)
            row_start = bx * base_r + T.if_then_else(bx < rem_r, bx, rem_r)

            for ri in T.Pipelined(my_rows, num_stages=2):
                t = row_start + ri
                s = t % S_val
                T.copy(QKV[t, 0:HEADS, 0 : 3 * HEAD_DIM], qkv_ub)
                T.copy(COS64[s, 0:HEAD_DIM], cos_ub)
                T.copy(SIN64[s, 0:HEAD_DIM], sin_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m32_1 = S.pset(32, "PAT_VL1")
                    sh = S.vld(shuf_ub[0], "NORM")
                    cv = S.vld(cos_ub[0], "NORM")
                    sv = S.vld(sin_ub[0], "NORM")

                    for h in range(HEADS):
                        qf = S.vcvt(S.vld(qkv_ub[h, 0], "UNPK_B16"), "float32", m32)
                        kf = S.vcvt(S.vld(qkv_ub[h, 64], "UNPK_B16"), "float32", m32)
                        vf = S.vld(qkv_ub[h, 128], "UNPK_B16")

                        q_sq = S.vcadd(S.vmul(qf, qf, m32), m32)
                        k_sq = S.vcadd(S.vmul(kf, kf, m32), m32)

                        q_rt = S.vsqrt(
                            S.vadds(
                                S.vmuls(q_sq, T.float32(INV_D), m32_1), eps_val, m32_1
                            ),
                            m32_1,
                            precision="ftz_true",
                        )
                        k_rt = S.vsqrt(
                            S.vadds(
                                S.vmuls(k_sq, T.float32(INV_D), m32_1), eps_val, m32_1
                            ),
                            m32_1,
                            precision="ftz_true",
                        )

                        S.vsts(v_ub[h, 0], vf, m32, "PK_B32")

                        q_rstd = S.vdupv(
                            S.vdiv(
                                S.vdup(T.float32(1.0), "float32", m32_1),
                                q_rt,
                                m32_1,
                                precision="ftz_true",
                            ),
                            m32,
                            "POS_LOWEST",
                        )
                        k_rstd = S.vdupv(
                            S.vdiv(
                                S.vdup(T.float32(1.0), "float32", m32_1),
                                k_rt,
                                m32_1,
                                precision="ftz_true",
                            ),
                            m32,
                            "POS_LOWEST",
                        )

                        qn = S.vcvt(
                            S.vcvt(S.vmul(qf, q_rstd, m32), "float16", m32),
                            "float32",
                            m32,
                        )
                        kn = S.vcvt(
                            S.vcvt(S.vmul(kf, k_rstd, m32), "float16", m32),
                            "float32",
                            m32,
                        )

                        q_rot = S.vadd(
                            S.vmul(qn, cv, m32), S.vmul(S.vselr(qn, sh), sv, m32), m32
                        )
                        k_rot = S.vadd(
                            S.vmul(kn, cv, m32), S.vmul(S.vselr(kn, sh), sv, m32), m32
                        )

                        S.vsts(q_ub[h, 0], S.vcvt(q_rot, "float16", m32), m32, "PK_B32")
                        S.vsts(k_ub[h, 0], S.vcvt(k_rot, "float16", m32), m32, "PK_B32")

                T.copy(q_ub, Q_OUT[t, 0:HEADS, 0:HEAD_DIM])
                T.copy(k_ub, K_OUT[t, 0:HEADS, 0:HEAD_DIM])
                T.copy(v_ub, V_OUT[t, 0:HEADS, 0:HEAD_DIM])

    return vae_qkv_qknorm_rope_bsnd


# ===========================================================================
# AudioVAE Set V3: Exact 6-Tap Polyphase FIR for UpSample1d(ratio=2, k=12)
# ===========================================================================
def build_shift_tables_6(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [6, 64] uint32 shuffle tables for shifting a 64-lane vector by k=1..6."""
    sh_a = torch.zeros((6, 64), dtype=torch.int64)
    sh_b = torch.zeros((6, 64), dtype=torch.int64)
    for idx, k in enumerate(range(1, 7)):
        sh_a[idx, : 64 - k] = torch.arange(k, 64)
        sh_b[idx, 64 - k :] = torch.arange(0, k)
    return (
        sh_a.to(torch.uint32).to(device=device).contiguous(),
        sh_b.to(torch.uint32).to(device=device).contiguous(),
    )


def build_polyphase_weights(
    filt_12: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Pack ``UpSample1d.filter`` [1, 1, 12] into [16] FP32 even/odd polyphase weights.

    - ``w[0..5]  = 2 * f[11, 9, 7, 5, 3, 1]`` (even output samples)
    - ``w[8..13] = 2 * f[10, 8, 6, 4, 2, 0]`` (odd output samples)
    """
    f = filt_12.detach().to(device=device, dtype=torch.float32).reshape(12)
    w = torch.zeros(16, device=device, dtype=torch.float32)
    w[0:6] = 2.0 * torch.flip(f[1::2], dims=[0])
    w[8:14] = 2.0 * torch.flip(f[0::2], dims=[0])
    return w.contiguous()


def make_upsample1d_k12_s2(BT: int = 512, NUM_CORES: int = 56):
    assert BT % 64 == 0
    NG64 = BT // 64
    OUT_BT = 2 * BT

    @T.prim_func
    def upsample1d_k12_s2(
        XP: T.Tensor((T.dynamic("N"), T.dynamic("LP")), "float32"),
        W_EO: T.Tensor((16,), "float32"),
        SH_A: T.Tensor((6, 64), "uint32"),
        SH_B: T.Tensor((6, 64), "uint32"),
        Y: T.Tensor((T.dynamic("N"), T.dynamic("LY")), "float32"),
        N_val: T.int32,
        L_blk: T.int32,
    ):
        with T.Kernel(NUM_CORES) as bx:
            sh_a_ub = T.alloc_shared((6, 64), "uint32")
            sh_b_ub = T.alloc_shared((6, 64), "uint32")
            w_ub = T.alloc_shared((16,), "float32")
            x_ub = T.alloc_shared((BT + 64,), "float32")
            y_ub = T.alloc_shared((OUT_BT,), "float32")
            T.annotate_buffer_versions({sh_a_ub: 1, sh_b_ub: 1, w_ub: 1})

            T.copy(SH_A[0:6, 0:64], sh_a_ub)
            T.copy(SH_B[0:6, 0:64], sh_b_ub)
            T.copy(W_EO[0:16], w_ub)

            total_tiles = N_val * L_blk
            base_t = total_tiles // NUM_CORES
            rem_t = total_tiles % NUM_CORES
            my_tiles = base_t + T.if_then_else(bx < rem_t, 1, 0)
            tile_start = bx * base_t + T.if_then_else(bx < rem_t, bx, rem_t)

            for ti in T.Pipelined(my_tiles, num_stages=2):
                tid = tile_start + ti
                n_idx = tid // L_blk
                b_idx = tid % L_blk
                x0 = b_idx * BT
                y0 = b_idx * OUT_BT

                T.copy(XP[n_idx, x0 : x0 + BT + 64], x_ub)

                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    ramp = S.vci(T.int32(0), "int32")
                    m63 = S.vcmps(ramp, T.int32(63), m32, "lt")
                    m62 = S.vcmps(ramp, T.int32(62), m32, "lt")
                    m61 = S.vcmps(ramp, T.int32(61), m32, "lt")
                    m60 = S.vcmps(ramp, T.int32(60), m32, "lt")
                    m59 = S.vcmps(ramp, T.int32(59), m32, "lt")
                    m58 = S.vcmps(ramp, T.int32(58), m32, "lt")

                    sa1 = S.vld(sh_a_ub[0, 0], "NORM")
                    sa2 = S.vld(sh_a_ub[1, 0], "NORM")
                    sa3 = S.vld(sh_a_ub[2, 0], "NORM")
                    sa4 = S.vld(sh_a_ub[3, 0], "NORM")
                    sa5 = S.vld(sh_a_ub[4, 0], "NORM")
                    sa6 = S.vld(sh_a_ub[5, 0], "NORM")

                    sb1 = S.vld(sh_b_ub[0, 0], "NORM")
                    sb2 = S.vld(sh_b_ub[1, 0], "NORM")
                    sb3 = S.vld(sh_b_ub[2, 0], "NORM")
                    sb4 = S.vld(sh_b_ub[3, 0], "NORM")
                    sb5 = S.vld(sh_b_ub[4, 0], "NORM")
                    sb6 = S.vld(sh_b_ub[5, 0], "NORM")

                    we0 = w_ub[0]
                    we1 = w_ub[1]
                    we2 = w_ub[2]
                    we3 = w_ub[3]
                    we4 = w_ub[4]
                    we5 = w_ub[5]
                    wo0 = w_ub[8]
                    wo1 = w_ub[9]
                    wo2 = w_ub[10]
                    wo3 = w_ub[11]
                    wo4 = w_ub[12]
                    wo5 = w_ub[13]

                    for g in range(NG64):
                        c = g * 64
                        v0 = S.vld(x_ub[c], "NORM")
                        vn = S.vld(x_ub[c + 64], "NORM")

                        v1 = S.vsel(S.vselr(v0, sa1), S.vselr(vn, sb1), m63)
                        v2 = S.vsel(S.vselr(v0, sa2), S.vselr(vn, sb2), m62)
                        v3 = S.vsel(S.vselr(v0, sa3), S.vselr(vn, sb3), m61)
                        v4 = S.vsel(S.vselr(v0, sa4), S.vselr(vn, sb4), m60)
                        v5 = S.vsel(S.vselr(v0, sa5), S.vselr(vn, sb5), m59)
                        v6 = S.vsel(S.vselr(v0, sa6), S.vselr(vn, sb6), m58)

                        ye = S.vmuls(v0, we0, m32)
                        ye = S.vadd(ye, S.vmuls(v1, we1, m32), m32)
                        ye = S.vadd(ye, S.vmuls(v2, we2, m32), m32)
                        ye = S.vadd(ye, S.vmuls(v3, we3, m32), m32)
                        ye = S.vadd(ye, S.vmuls(v4, we4, m32), m32)
                        ye = S.vadd(ye, S.vmuls(v5, we5, m32), m32)

                        yo = S.vmuls(v1, wo0, m32)
                        yo = S.vadd(yo, S.vmuls(v2, wo1, m32), m32)
                        yo = S.vadd(yo, S.vmuls(v3, wo2, m32), m32)
                        yo = S.vadd(yo, S.vmuls(v4, wo3, m32), m32)
                        yo = S.vadd(yo, S.vmuls(v5, wo4, m32), m32)
                        yo = S.vadd(yo, S.vmuls(v6, wo5, m32), m32)

                        ylo, yhi = S.vintlv(ye, yo)
                        S.vsts(y_ub[g * 128], ylo, m32, "NORM_B32")
                        S.vsts(y_ub[g * 128 + 64], yhi, m32, "NORM_B32")

                T.copy(y_ub, Y[n_idx, y0 : y0 + OUT_BT])

    return upsample1d_k12_s2
