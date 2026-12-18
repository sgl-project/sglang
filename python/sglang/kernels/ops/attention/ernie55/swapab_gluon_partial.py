# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
)

try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tensor_memory_descriptor_type,
    )
    from triton.runtime.jit import constexpr_function

    @constexpr_function
    def get_tmem_reg_layout(element_ty, shape, layout, num_warps):
        ty = tensor_memory_descriptor_type(element_ty, shape, layout, shape)
        return ty.get_reg_layout(num_warps=num_warps)


TMEM_LANES = gl.constexpr(128)


@gluon.jit
def _pdl_wait():
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1
    )


@gluon.jit
def _pdl_launch_dependents():
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _load_kv(
    CACHE,
    CACHE_BF16,
    ids,
    valid,
    PAGE: gl.constexpr,
    STRIDE: gl.constexpr,
    STRIDE_BF16: gl.constexpr,
    BT: gl.constexpr,
    D: gl.constexpr,
    ROPE: gl.constexpr,
    KV_ROW: gl.constexpr,
    KV_SROW: gl.constexpr,
    KV_TILE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
    U8_LAYOUT: gl.constexpr,
):
    NOPE: gl.constexpr = D - ROPE
    N_TILES: gl.constexpr = D // KV_TILE
    d_u8 = gl.arange(0, D, gl.SliceLayout(0, U8_LAYOUT))
    ids_u8 = gl.convert_layout(ids, gl.SliceLayout(1, U8_LAYOUT))
    val_u8 = gl.convert_layout(valid, gl.SliceLayout(1, U8_LAYOUT))
    base_u8 = (ids_u8 // PAGE).to(gl.int64)[:, None] * STRIDE
    slot_u8 = (ids_u8 % PAGE)[:, None]
    mask_u8 = val_u8[:, None] & (d_u8[None, :] < NOPE)
    bits = gl.load(CACHE + base_u8 + slot_u8 * KV_ROW + d_u8[None, :], mask_u8, 0)
    fp8 = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)

    fp8_3d = gl.reshape(fp8, [BT, N_TILES, KV_TILE])
    s_layout: gl.constexpr = gl.SliceLayout(2, fp8_3d.type.layout)
    t_idx = gl.arange(0, N_TILES, gl.SliceLayout(0, s_layout))
    ids_s = gl.convert_layout(ids, gl.SliceLayout(1, s_layout))
    val_s = gl.convert_layout(valid, gl.SliceLayout(1, s_layout))
    base_s = (ids_s // PAGE).to(gl.int64)[:, None] * STRIDE
    slot_s = (ids_s % PAGE)[:, None]
    s_mask = val_s[:, None] & (t_idx[None, :] < (NOPE // KV_TILE))
    exponent = gl.load(
        CACHE + base_s + PAGE * KV_ROW + slot_s * KV_SROW + t_idx[None, :],
        s_mask,
        0,
    ).to(gl.int32)
    scale = gl.where(exponent == 0, 0x00400000, exponent << 23).to(
        gl.float32, bitcast=True
    )
    kv_nope = gl.reshape((fp8_3d * scale[:, :, None]).to(gl.bfloat16), [BT, D])

    r = gl.arange(0, ROPE, gl.SliceLayout(0, KV_LAYOUT))
    base_r = (ids // PAGE).to(gl.int64)[:, None] * STRIDE_BF16
    slot_r = (ids % PAGE)[:, None]
    rope = gl.load(
        CACHE_BF16 + base_r + slot_r * (KV_ROW // 2) + (NOPE // 2) + r[None, :],
        valid[:, None],
        0,
    )
    return kv_nope, rope


@gluon.jit
def _load_mla(
    CACHE,
    ids,
    valid,
    KS: gl.constexpr,
    D: gl.constexpr,
    ROPE: gl.constexpr,
    KV_TILE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
):
    d = gl.arange(0, D, gl.SliceLayout(0, KV_LAYOUT))
    r = gl.arange(0, ROPE, gl.SliceLayout(0, KV_LAYOUT))
    base = ids.to(gl.int64)[:, None] * KS
    mask = valid[:, None] & (d[None, :] < D)
    bits = gl.load(CACHE + base + d[None, :], mask, 0)
    fp8 = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    scale_ptr = (CACHE + base + D + (d[None, :] // KV_TILE) * 4).to(
        gl.pointer_type(gl.float32)
    )
    scale = gl.load(scale_ptr, mask, 0)
    rope_ptr = (CACHE + base + D + (D // KV_TILE) * 4 + r[None, :] * 2).to(
        gl.pointer_type(gl.bfloat16)
    )
    rope = gl.load(rope_ptr, valid[:, None] & (r[None, :] < ROPE), 0)
    return (fp8 * scale).to(gl.bfloat16), rope


@gluon.jit
def _tile_ids(
    IDX, L, b, at, STRIDE: gl.constexpr, N: gl.constexpr, TOKENS: gl.constexpr
):
    length = gl.load(L + b)
    ids = gl.load(IDX + b * STRIDE + at, at < N, -1)
    valid = (at < N) & (at < length) & (ids >= 0) & (ids < TOKENS)
    return gl.maximum(ids, 0), valid


@gluon.jit
def _is_late(EL, POS, b, C_RATIO: gl.constexpr, TOKENS_PER_REQ: gl.constexpr):
    el = gl.load(EL + b)
    return gl.load(POS + b).to(gl.int32) + 1 - el * C_RATIO <= b % TOKENS_PER_REQ


@gluon.jit
def partial_gluon(
    Q,
    K,
    K_BF16,
    E,
    E_BF16,
    IDX,
    EI,
    L,
    EL,
    PART,
    MAX,
    SUM,
    FREQS,
    POS,
    SYNC,
    QR,
    QS: gl.constexpr,
    QH: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    KS: gl.constexpr,
    KS_BF16: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    NT: gl.constexpr,
    KT: gl.constexpr,
    BT: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    SCALE: gl.constexpr,
    KTOKENS: gl.constexpr,
    ROPE: gl.constexpr,
    KV_TILE: gl.constexpr,
    KP: gl.constexpr = 0,
    EP: gl.constexpr = 0,
    ES: gl.constexpr = 0,
    ES_BF16: gl.constexpr = 0,
    ETOKENS: gl.constexpr = 0,
    QEPS: gl.constexpr = 0.0,
    KV_ROW: gl.constexpr = 0,
    KV_SROW: gl.constexpr = 0,
    TILE_MODE: gl.constexpr = 0,
    C_RATIO: gl.constexpr = 0,
    TOKENS_PER_REQ: gl.constexpr = 1,
    DECOUPLE: gl.constexpr = False,
    QRS: gl.constexpr = 0,
    QRH: gl.constexpr = 0,
    MLA: gl.constexpr = False,
    SKIP_MASKED: gl.constexpr = 0,
    SWA_SPLIT: gl.constexpr = False,
    EPI_DIRECT: gl.constexpr = False,
):
    gl.static_assert(BT == 64 or BT == 128)
    gl.static_assert(TILE_MODE == 0 or C_RATIO > 0)
    if TILE_MODE != 2:
        _pdl_launch_dependents()
    b, t = gl.program_id(0), gl.program_id(1)
    if TILE_MODE != 0:
        late = _is_late(EL, POS, b, C_RATIO, TOKENS_PER_REQ)
        last = KT + (gl.maximum(gl.load(EL + b), 1) - 1) // BT
        if TILE_MODE == 1:
            if late and t == last:
                return
        else:
            if not late:
                return
            t = last
    if SKIP_MASKED != 0 and not MLA and TILE_MODE != 2:
        if t >= KT:
            el = gl.load(EL + b)
            if (t - KT) * BT >= el:
                if SKIP_MASKED == 2:
                    return
                _pdl_wait()
                empty_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
                he = gl.arange(0, H, empty_layout)
                zero = gl.zeros([H], gl.float32, empty_layout)
                gl.store(MAX + (b * NT + t) * H + he, zero)
                gl.store(SUM + (b * NT + t) * H + he, zero)
                return

    kv_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    u8_layout: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    NOPE: gl.constexpr = D - ROPE
    n = gl.arange(0, BT, gl.SliceLayout(1, kv_layout))
    load_after_wait: gl.constexpr = TILE_MODE == 2 or MLA
    swa_split: gl.constexpr = (not load_after_wait) and SWA_SPLIT
    if not load_after_wait:
        if t < KT:
            if swa_split:
                at = t * BT + n
                ids, valid = _tile_ids(IDX, L, b, at, IS, NK, KTOKENS)
                old_mask = valid & (at > b % TOKENS_PER_REQ)
                kv_nope, kv_rope = _load_kv(
                    K,
                    K_BF16,
                    ids,
                    old_mask,
                    KP,
                    KS,
                    KS_BF16,
                    BT,
                    D,
                    ROPE,
                    KV_ROW,
                    KV_SROW,
                    KV_TILE,
                    kv_layout,
                    u8_layout,
                )
            else:
                valid = n < 0
                kv_nope = gl.zeros([BT, D], gl.bfloat16, u8_layout)
                kv_rope = gl.zeros([BT, ROPE], gl.bfloat16, kv_layout)
        else:
            ids, valid = _tile_ids(EI, EL, b, (t - KT) * BT + n, EIS, NE, ETOKENS)
            kv_nope, kv_rope = _load_kv(
                E,
                E_BF16,
                ids,
                valid,
                EP,
                ES,
                ES_BF16,
                BT,
                D,
                ROPE,
                KV_ROW,
                KV_SROW,
                KV_TILE,
                kv_layout,
                u8_layout,
            )

    qh = gl.arange(0, H, gl.SliceLayout(1, kv_layout))
    qd = gl.arange(0, D, gl.SliceLayout(0, kv_layout))
    nvmma: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16
    )
    p_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=32, element_bitwidth=16
    )
    if not MLA:
        pos = gl.load(POS + b).to(gl.int64)
        j = qd - (D - ROPE)
        is_rope = j >= 0
        pair = j // 2
        cos_off = pos * ROPE + (2 * pair).to(gl.int64)
        cosf = gl.load(FREQS + cos_off, is_rope, 1.0)
        sinf = gl.load(FREQS + cos_off + 1, is_rope, 0.0)
        sign = gl.where(is_rope & ((j & 1) == 0), -1.0, 1.0)
    if load_after_wait:
        kv_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, D], nvmma)
    else:
        kv_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, D], nvmma, value=kv_nope)
        kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)
    if MLA:
        kr_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, ROPE], nvmma)
    score_tmem = allocate_tensor_memory(
        gl.float32, [BT, H], TensorMemoryLayout(block=(BT, H), col_stride=1)
    )
    out_tmem = allocate_tensor_memory(
        gl.float32, [D, H], TensorMemoryLayout(block=(TMEM_LANES, H), col_stride=1)
    )
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    _pdl_wait()
    if MLA:
        if t < KT:
            ids, valid = _tile_ids(IDX, L, b, t * BT + n, IS, NK, KTOKENS)
        else:
            ids, valid = _tile_ids(EI, EL, b, (t - KT) * BT + n, EIS, NE, KTOKENS)
        kv, kr = _load_mla(K, ids, valid, KS, D, ROPE, KV_TILE, kv_layout)
        kv_smem.store(kv)
        kr_smem.store(kr)
    elif TILE_MODE == 2:
        ids, valid = _tile_ids(EI, EL, b, (t - KT) * BT + n, EIS, NE, ETOKENS)
        kv_nope, kv_rope = _load_kv(
            E,
            E_BF16,
            ids,
            valid,
            EP,
            ES,
            ES_BF16,
            BT,
            D,
            ROPE,
            KV_ROW,
            KV_SROW,
            KV_TILE,
            kv_layout,
            u8_layout,
        )
        kv_smem.store(kv_nope)
        kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)
    elif t < KT:
        if swa_split:
            if t * BT <= b % TOKENS_PER_REQ:
                at = t * BT + n
                new_mask = valid & (at <= b % TOKENS_PER_REQ)
                kv_new_nope, kv_new_rope = _load_kv(
                    K,
                    K_BF16,
                    ids,
                    new_mask,
                    KP,
                    KS,
                    KS_BF16,
                    BT,
                    D,
                    ROPE,
                    KV_ROW,
                    KV_SROW,
                    KV_TILE,
                    kv_layout,
                    u8_layout,
                )
                gl.barrier()
                kv_old_nope = kv_smem.load(u8_layout)
                kv_old_rope = kv_smem.slice(NOPE, ROPE, dim=1).load(kv_layout)
                is_new = at <= b % TOKENS_PER_REQ
                is_new_u8 = gl.convert_layout(is_new, gl.SliceLayout(1, u8_layout))
                kv_smem.store(gl.where(is_new_u8[:, None], kv_new_nope, kv_old_nope))
                kv_smem.slice(NOPE, ROPE, dim=1).store(
                    gl.where(is_new[:, None], kv_new_rope, kv_old_rope)
                )
        else:
            ids, valid = _tile_ids(IDX, L, b, t * BT + n, IS, NK, KTOKENS)
            kv_nope, kv_rope = _load_kv(
                K,
                K_BF16,
                ids,
                valid,
                KP,
                KS,
                KS_BF16,
                BT,
                D,
                ROPE,
                KV_ROW,
                KV_SROW,
                KV_TILE,
                kv_layout,
                u8_layout,
            )
            kv_smem.store(kv_nope)
            kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)

    q = gl.load(Q + b * QS + qh[:, None] * QH + qd[None, :])
    if not MLA:
        qf = q.to(gl.float32)
        ss = gl.sum(qf * qf, axis=1)
        rinv = (1.0 / gl.sqrt(ss * (1.0 / D) + QEPS))[:, None]
        even, odd = gl.split(gl.reshape(qf, [H, D // 2, 2]))
        swapped = gl.convert_layout(
            gl.reshape(gl.join(odd, even), [H, D]), qf.type.layout
        )
        qp = gl.where(is_rope[None, :], swapped, qf)
        q = (
            (qf * rinv) * cosf[None, :] + sign[None, :] * (qp * rinv) * sinf[None, :]
        ).to(gl.bfloat16)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [H, D], nvmma, value=q)
    if MLA:
        qr_d = gl.arange(0, ROPE, gl.SliceLayout(0, kv_layout))
        qr = gl.load(QR + b * QRS + qh[:, None] * QRH + qr_d[None, :])
        qr_smem = gl.allocate_shared_memory(gl.bfloat16, [H, ROPE], nvmma, value=qr)
    fence_async_shared()
    tcgen05_mma(kv_smem, q_smem.permute((1, 0)), score_tmem, use_acc=False)
    if MLA:
        tcgen05_mma(kr_smem, qr_smem.permute((1, 0)), score_tmem, use_acc=True)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=0)
    score_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (BT, H), TensorMemoryLayout(block=(BT, H), col_stride=1), 4
    )
    scores = score_tmem.load(score_layout) * SCALE
    valid = gl.convert_layout(valid, gl.SliceLayout(1, score_layout))
    scores = gl.where(valid[:, None], scores, -float("inf"))
    mx = gl.max(scores, 0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    prob = gl.exp(scores - mx[None, :])
    denom = gl.sum(prob, 0)
    # Feed P as bf16 p_hi + p_lo so the PV MMA compensates P's bf16 rounding.
    p_hi = prob.to(gl.bfloat16)
    p_lo = (prob - p_hi.to(gl.float32)).to(gl.bfloat16)
    p_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, H], p_layout, value=p_hi)
    p_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, H], p_layout, value=p_lo)
    fence_async_shared()
    tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=False)
    tcgen05_mma(kv_smem.permute((1, 0)), p_lo_smem, out_tmem, use_acc=True)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=1)
    mbarrier.invalidate(bar)
    out_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32,
        (D, H),
        TensorMemoryLayout(block=(TMEM_LANES, H), col_stride=1),
        4,
    )
    value = out_tmem.load(out_layout)
    if EPI_DIRECT:
        dr = gl.arange(0, D, gl.SliceLayout(1, out_layout))
        hr = gl.arange(0, H, gl.SliceLayout(0, out_layout))
        gl.store(PART + ((b * NT + t) * H + hr[None, :]) * D + dr[:, None], value)
    else:
        hd_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
        value_hd = gl.convert_layout(value.permute((1, 0)), hd_layout)
        h = gl.arange(0, H, gl.SliceLayout(1, hd_layout))
        d = gl.arange(0, D, gl.SliceLayout(0, hd_layout))
        gl.store(PART + ((b * NT + t) * H + h[:, None]) * D + d[None, :], value_hd)
    stat_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    hs = gl.arange(0, H, stat_layout)
    gl.store(MAX + (b * NT + t) * H + hs, gl.convert_layout(mx, stat_layout))
    gl.store(SUM + (b * NT + t) * H + hs, gl.convert_layout(denom, stat_layout))
    if TILE_MODE == 2:
        _pdl_launch_dependents()
        if DECOUPLE:
            # Only late tokens get here: tell combine_push their last tile is written.
            gl.barrier()
            done = gl.load((SYNC + 2).to(gl.pointer_type(gl.int64)), volatile=True)
            seq = (done >> 20).to(gl.int32)
            gl.atomic_xchg(SYNC + 8 + b, seq + 1, sem="release", scope="gpu")


@gluon.jit
def _mla_tile_ids_cached(
    IDX,
    EI,
    b,
    t,
    n,
    t_len,
    w_len,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    KT: gl.constexpr,
    BT: gl.constexpr,
    KTOKENS: gl.constexpr,
):
    if t < KT:
        at = t * BT + n
        ids = gl.load(IDX + b * IS + at, at < NK, -1)
        valid = (at < NK) & (at < t_len) & (ids >= 0) & (ids < KTOKENS)
    else:
        at = (t - KT) * BT + n
        ids = gl.load(EI + b * EIS + at, at < NE, -1)
        valid = (at < NE) & (at < w_len) & (ids >= 0) & (ids < KTOKENS)
    return gl.maximum(ids, 0), valid


@gluon.jit
def _load_mla_vec(
    K_U8,
    K_F32,
    K_BF16,
    ids,
    valid,
    KS_U8: gl.constexpr,
    KS_F32: gl.constexpr,
    KS_BF16: gl.constexpr,
    BT: gl.constexpr,
    D: gl.constexpr,
    ROPE: gl.constexpr,
    KV_TILE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
    NW: gl.constexpr,
):
    N_SCALES: gl.constexpr = D // KV_TILE
    u8_layout: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0])
    d_u8 = gl.arange(0, D, gl.SliceLayout(0, u8_layout))
    ids_u8 = gl.convert_layout(ids, gl.SliceLayout(1, u8_layout))
    val_u8 = gl.convert_layout(valid, gl.SliceLayout(1, u8_layout))
    bits = gl.load(
        K_U8 + ids_u8.to(gl.int64)[:, None] * KS_U8 + d_u8[None, :],
        val_u8[:, None],
        0,
    )
    fp8 = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)

    fp8_3d = gl.reshape(fp8, [BT, N_SCALES, KV_TILE])
    s_layout: gl.constexpr = gl.SliceLayout(2, fp8_3d.type.layout)
    sc_idx = gl.arange(0, N_SCALES, gl.SliceLayout(0, s_layout))
    ids_s = gl.convert_layout(ids, gl.SliceLayout(1, s_layout))
    val_s = gl.convert_layout(valid, gl.SliceLayout(1, s_layout))
    s_off: gl.constexpr = D // 4
    sc = gl.load(
        K_F32 + ids_s.to(gl.int64)[:, None] * KS_F32 + (s_off + sc_idx[None, :]),
        val_s[:, None],
        0.0,
    )
    kv = gl.reshape((fp8_3d * sc[:, :, None]).to(gl.bfloat16), [BT, D])

    r = gl.arange(0, ROPE, gl.SliceLayout(0, KV_LAYOUT))
    r_off: gl.constexpr = (D + N_SCALES * 4) // 2
    rope = gl.load(
        K_BF16 + ids.to(gl.int64)[:, None] * KS_BF16 + (r_off + r[None, :]),
        valid[:, None],
        0,
    )
    return kv, rope


@gluon.jit
def partial_gluon_mla_split(
    Q,
    QR,
    K,
    K_F32,
    K_BF16,
    IDX,
    EI,
    L,
    EL,
    PART,
    MAX,
    SUM,
    QS: gl.constexpr,
    QH: gl.constexpr,
    QRS: gl.constexpr,
    QRH: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    KS: gl.constexpr,
    KS_F32: gl.constexpr,
    KS_BF16: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    NT: gl.constexpr,
    KT: gl.constexpr,
    NS: gl.constexpr,
    CT: gl.constexpr,
    BT: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    ROPE: gl.constexpr,
    SCALE: gl.constexpr,
    KTOKENS: gl.constexpr,
    KV_TILE: gl.constexpr,
    RESCALE_T: gl.constexpr,
    PV_FIRST: gl.constexpr = True,
    COMPENSATE: gl.constexpr = False,
    NW: gl.constexpr = 8,
):
    """Split-KV FP8 MLA partial for larger decode/verify token counts (T > 8).

    Grid ``(T, NS)``: CTA ``(b, s)`` walks ``CT`` consecutive 64-row tiles
    ``[s * CT, min((s + 1) * CT, NT))`` with double-buffered KV SMEM, lazy
    online-softmax rescaling, and optional ``PV_FIRST`` (PV(i) before score(i+1))
    so each CTA emits one partial ``[H, D]`` + max/sum for ``swapab_combine_local``.
    """
    gl.static_assert(BT == 64 and CT >= 2)
    b, s = gl.program_id(0), gl.program_id(1)
    kv_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    nvmma: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16
    )
    p_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=32, element_bitwidth=16
    )
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BT, D], nvmma)
    kr_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BT, ROPE], nvmma)
    p_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BT, H], p_layout)
    bar_s = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar_o = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar_s, count=1)
    mbarrier.init(bar_o, count=1)
    score_tl: gl.constexpr = TensorMemoryLayout(block=(BT, H), col_stride=1)
    out_tl: gl.constexpr = TensorMemoryLayout(block=(TMEM_LANES, H), col_stride=1)
    score_tmem = allocate_tensor_memory(gl.float32, [BT, H], score_tl)
    out_tmem = allocate_tensor_memory(gl.float32, [D, H], out_tl)
    score_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, H), score_tl, NW)
    out_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (D, H), out_tl, NW)

    _pdl_wait()
    t_len = gl.load(L + b)
    w_len = gl.load(EL + b)
    n = gl.arange(0, BT, gl.SliceLayout(1, kv_layout))
    qh = gl.arange(0, H, gl.SliceLayout(1, kv_layout))
    qd = gl.arange(0, D, gl.SliceLayout(0, kv_layout))
    qr_d = gl.arange(0, ROPE, gl.SliceLayout(0, kv_layout))
    q = gl.load(Q + b * QS + qh[:, None] * QH + qd[None, :])
    qr = gl.load(QR + b * QRS + qh[:, None] * QRH + qr_d[None, :])
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [H, D], nvmma, value=q)
    qr_smem = gl.allocate_shared_memory(gl.bfloat16, [H, ROPE], nvmma, value=qr)

    t0 = s * CT
    ids0, v_cur = _mla_tile_ids_cached(
        IDX, EI, b, t0, n, t_len, w_len, IS, EIS, NK, NE, KT, BT, KTOKENS
    )
    v_cur = v_cur & (t0 < NT)
    kv0, kr0 = _load_mla_vec(
        K,
        K_F32,
        K_BF16,
        ids0,
        v_cur,
        KS,
        KS_F32,
        KS_BF16,
        BT,
        D,
        ROPE,
        KV_TILE,
        kv_layout,
        NW,
    )
    kv_smem.index(0).store(kv0)
    kr_smem.index(0).store(kr0)

    fence_async_shared()
    gl.barrier()
    tcgen05_mma(kv_smem.index(0), q_smem.permute((1, 0)), score_tmem, use_acc=False)
    tcgen05_mma(kr_smem.index(0), qr_smem.permute((1, 0)), score_tmem, use_acc=True)
    tcgen05_commit(bar_s)

    t1 = t0 + 1
    ids1, v_n = _mla_tile_ids_cached(
        IDX, EI, b, t1, n, t_len, w_len, IS, EIS, NK, NE, KT, BT, KTOKENS
    )
    v_n = v_n & (t1 < NT)
    kv1, kr1 = _load_mla_vec(
        K,
        K_F32,
        K_BF16,
        ids1,
        v_n,
        KS,
        KS_F32,
        KS_BF16,
        BT,
        D,
        ROPE,
        KV_TILE,
        kv_layout,
        NW,
    )
    kv_smem.index(1).store(kv1)
    kr_smem.index(1).store(kr1)

    out_tmem.store(gl.zeros([D, H], gl.float32, out_layout))
    m_ref = gl.zeros([H], gl.float32, gl.SliceLayout(0, score_layout))
    l_run = gl.zeros([H], gl.float32, gl.SliceLayout(0, score_layout))
    ps = 0
    po = 0
    for i in range(CT):
        cur = i % 2
        nxt = 1 - cur
        mbarrier.wait(bar_s, phase=ps)
        ps ^= 1
        scores = score_tmem.load(score_layout) * SCALE
        if (not PV_FIRST) and (i + 1 < CT):
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(
                kv_smem.index(nxt), q_smem.permute((1, 0)), score_tmem, use_acc=False
            )
            tcgen05_mma(
                kr_smem.index(nxt), qr_smem.permute((1, 0)), score_tmem, use_acc=True
            )
            tcgen05_commit(bar_s)
        vs = gl.convert_layout(v_cur, gl.SliceLayout(1, score_layout))
        scores = gl.where(vs[:, None], scores, -float("inf"))
        tmax = gl.max(scores, 0)
        if i == 0:
            m_ref = gl.where(tmax == -float("inf"), 0.0, tmax)
        else:
            m_cand = gl.maximum(m_ref, tmax)
            if gl.max(m_cand - m_ref, 0) > RESCALE_T:
                alpha = gl.exp(m_ref - m_cand)
                l_run = l_run * alpha
                a_out = gl.convert_layout(alpha, gl.SliceLayout(0, out_layout))
                o = out_tmem.load(out_layout)
                out_tmem.store(o * a_out[None, :])
                m_ref = m_cand
        prob = gl.exp(scores - m_ref[None, :])
        l_run = l_run + gl.sum(prob, 0)
        p_hi = prob.to(gl.bfloat16)
        p_smem.index(0).store(p_hi)
        if COMPENSATE:
            p_lo = (prob - p_hi.to(gl.float32)).to(gl.bfloat16)
            p_smem.index(1).store(p_lo)
        fence_async_shared()
        gl.barrier()
        tcgen05_mma(
            kv_smem.index(cur).permute((1, 0)), p_smem.index(0), out_tmem, use_acc=True
        )
        if COMPENSATE:
            tcgen05_mma(
                kv_smem.index(cur).permute((1, 0)),
                p_smem.index(1),
                out_tmem,
                use_acc=True,
            )
        tcgen05_commit(bar_o)
        if PV_FIRST and (i + 1 < CT):
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(
                kv_smem.index(nxt), q_smem.permute((1, 0)), score_tmem, use_acc=False
            )
            tcgen05_mma(
                kr_smem.index(nxt), qr_smem.permute((1, 0)), score_tmem, use_acc=True
            )
            tcgen05_commit(bar_s)
        if i + 2 < CT:
            t_nn = t0 + i + 2
            ids_nn, v_nn = _mla_tile_ids_cached(
                IDX, EI, b, t_nn, n, t_len, w_len, IS, EIS, NK, NE, KT, BT, KTOKENS
            )
            v_nn = v_nn & (t_nn < NT)
            kv_nn, kr_nn = _load_mla_vec(
                K,
                K_F32,
                K_BF16,
                ids_nn,
                v_nn,
                KS,
                KS_F32,
                KS_BF16,
                BT,
                D,
                ROPE,
                KV_TILE,
                kv_layout,
                NW,
            )
            mbarrier.wait(bar_o, phase=po)
            po ^= 1
            kv_smem.index(cur).store(kv_nn)
            kr_smem.index(cur).store(kr_nn)
        else:
            mbarrier.wait(bar_o, phase=po)
            po ^= 1
            v_nn = v_n
        v_cur = v_n
        v_n = v_nn

    mbarrier.invalidate(bar_s)
    mbarrier.invalidate(bar_o)
    value = out_tmem.load(out_layout)
    hd_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    value_hd = gl.convert_layout(value.permute((1, 0)), hd_layout)
    h = gl.arange(0, H, gl.SliceLayout(1, hd_layout))
    d = gl.arange(0, D, gl.SliceLayout(0, hd_layout))
    gl.store(PART + ((b * NS + s) * H + h[:, None]) * D + d[None, :], value_hd)
    stat_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    hs = gl.arange(0, H, stat_layout)
    gl.store(MAX + (b * NS + s) * H + hs, gl.convert_layout(m_ref, stat_layout))
    gl.store(SUM + (b * NS + s) * H + hs, gl.convert_layout(l_run, stat_layout))
    _pdl_launch_dependents()


@gluon.jit
def partial_gluon_grouped(
    Q,
    K,
    K_BF16,
    E,
    E_BF16,
    IDX,
    EI,
    L,
    EL,
    PART,
    MAX,
    SUM,
    FREQS,
    POS,
    QS: gl.constexpr,
    QH: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    KS: gl.constexpr,
    KS_BF16: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    NT: gl.constexpr,
    KT: gl.constexpr,
    BT: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    SCALE: gl.constexpr,
    KTOKENS: gl.constexpr,
    ROPE: gl.constexpr,
    KV_TILE: gl.constexpr,
    KP: gl.constexpr,
    EP: gl.constexpr,
    ES: gl.constexpr,
    ES_BF16: gl.constexpr,
    ETOKENS: gl.constexpr,
    QEPS: gl.constexpr,
    KV_ROW: gl.constexpr,
    KV_SROW: gl.constexpr,
    TILE_MODE: gl.constexpr = 1,
    C_RATIO: gl.constexpr = 128,
    TOKENS_PER_REQ: gl.constexpr = 8,
    G: gl.constexpr = 2,
    NW: gl.constexpr = 4,
):
    """Grouped HCA partial: shares one c128 KV load/dequant across G tokens of a request.

    Grid ``(BS // G, (NT - KT) + KT * G)`` launches c128 tiles first so cold HBM
    compressed KV loads overlap with ``q_plan`` ahead of ``_pdl_wait()``, and
    keeps 2 CTAs/SM occupancy (98 KB SMEM, 256 TMEM cols at G=2, H=16, BT=64).
    """
    gl.static_assert(BT == 64 and G == 2)
    gl.static_assert(TILE_MODE == 0 or C_RATIO > 0)
    g, pid_t = gl.program_id(0), gl.program_id(1)
    b0 = g * G
    EXTRA_NT: gl.constexpr = NT - KT
    HG: gl.constexpr = H * G
    SWA_PRELOAD_START: gl.constexpr = (TOKENS_PER_REQ - 1) // BT + 1
    is_swa = pid_t >= EXTRA_NT
    swa_idx = pid_t - EXTRA_NT
    swa_tok = b0 + swa_idx % G

    kv_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    u8_layout: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0])
    NOPE: gl.constexpr = D - ROPE
    n = gl.arange(0, BT, gl.SliceLayout(1, kv_layout))
    nvmma: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16
    )
    p_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=32, element_bitwidth=16
    )

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, D], nvmma)
    if not is_swa:
        t = KT + pid_t
        any_active = False
        el_safe = 0
        for k in gl.static_range(G):
            bk = b0 + k
            elk = gl.load(EL + bk)
            in_range = (t - KT) * BT < elk
            late_k = (
                _is_late(EL, POS, bk, C_RATIO, TOKENS_PER_REQ)
                if TILE_MODE != 0
                else False
            )
            last_k = KT + (gl.maximum(elk, 1) - 1) // BT
            act_k = in_range and (not (late_k and t == last_k))
            any_active = any_active or act_k
            el_safe = gl.maximum(el_safe, gl.where(act_k, elk, 0))
        if not any_active:
            return
        at = (t - KT) * BT + n
        ids = gl.load(EI + (b0 + G - 1) * EIS + at, at < NE, -1)
        valid_load = (at < NE) & (at < el_safe) & (ids >= 0) & (ids < ETOKENS)
        kv_nope, kv_rope = _load_kv(
            E,
            E_BF16,
            gl.maximum(ids, 0),
            valid_load,
            EP,
            ES,
            ES_BF16,
            BT,
            D,
            ROPE,
            KV_ROW,
            KV_SROW,
            KV_TILE,
            kv_layout,
            u8_layout,
        )
        kv_smem.store(kv_nope)
        kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)
    else:
        t = swa_idx // G
        if t >= SWA_PRELOAD_START:
            ids, valid_load = _tile_ids(IDX, L, swa_tok, t * BT + n, IS, NK, KTOKENS)
            kv_nope, kv_rope = _load_kv(
                K,
                K_BF16,
                ids,
                valid_load,
                KP,
                KS,
                KS_BF16,
                BT,
                D,
                ROPE,
                KV_ROW,
                KV_SROW,
                KV_TILE,
                kv_layout,
                u8_layout,
            )
            kv_smem.store(kv_nope)
            kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)
        else:
            valid_load = n < 0

    score_tmem = allocate_tensor_memory(
        gl.float32, [BT, HG], TensorMemoryLayout(block=(BT, HG), col_stride=1)
    )
    out_tmem = allocate_tensor_memory(
        gl.float32, [D, HG], TensorMemoryLayout(block=(TMEM_LANES, HG), col_stride=1)
    )
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    qhg = gl.arange(0, HG, gl.SliceLayout(1, kv_layout))
    qd = gl.arange(0, D, gl.SliceLayout(0, kv_layout))
    j = qd - (D - ROPE)
    is_rope = j >= 0
    pair = j // 2
    sign = gl.where(is_rope & ((j & 1) == 0), -1.0, 1.0)
    tok_id = qhg // H
    h_in_tok = qhg % H
    b_vec = gl.where(is_swa, swa_tok, b0 + tok_id)
    pos_vec = gl.load(POS + b_vec).to(gl.int64)
    cos_off = pos_vec[:, None] * ROPE + (2 * pair)[None, :].to(gl.int64)
    cosf = gl.load(FREQS + cos_off, is_rope[None, :], 1.0)
    sinf = gl.load(FREQS + cos_off + 1, is_rope[None, :], 0.0)

    _pdl_wait()

    if is_swa and t < SWA_PRELOAD_START:
        ids, valid_load = _tile_ids(IDX, L, swa_tok, t * BT + n, IS, NK, KTOKENS)
        kv_nope, kv_rope = _load_kv(
            K,
            K_BF16,
            ids,
            valid_load,
            KP,
            KS,
            KS_BF16,
            BT,
            D,
            ROPE,
            KV_ROW,
            KV_SROW,
            KV_TILE,
            kv_layout,
            u8_layout,
        )
        kv_smem.store(kv_nope)
        kv_smem.slice(NOPE, ROPE, dim=1).store(kv_rope)

    q = gl.load(Q + b_vec[:, None] * QS + h_in_tok[:, None] * QH + qd[None, :])
    qf = q.to(gl.float32)
    ss = gl.sum(qf * qf, axis=1)
    rinv = (1.0 / gl.sqrt(ss * (1.0 / D) + QEPS))[:, None]
    even, odd = gl.split(gl.reshape(qf, [HG, D // 2, 2]))
    swapped = gl.convert_layout(gl.reshape(gl.join(odd, even), [HG, D]), qf.type.layout)
    qp = gl.where(is_rope[None, :], swapped, qf)
    q_rot = ((qf * rinv) * cosf + sign[None, :] * (qp * rinv) * sinf).to(gl.bfloat16)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [HG, D], nvmma, value=q_rot)
    fence_async_shared()
    tcgen05_mma(kv_smem, q_smem.permute((1, 0)), score_tmem, use_acc=False)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=0)

    score_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (BT, HG), TensorMemoryLayout(block=(BT, HG), col_stride=1), NW
    )
    scores = score_tmem.load(score_layout) * SCALE
    v_sc = gl.convert_layout(valid_load, gl.SliceLayout(1, score_layout))
    if not is_swa:
        n_sc = gl.arange(0, BT, gl.SliceLayout(1, score_layout))
        hg_sc = gl.arange(0, HG, gl.SliceLayout(0, score_layout))
        el_sc = gl.load(EL + b0 + hg_sc // H)
        mask_2d = v_sc[:, None] & (((t - KT) * BT + n_sc)[:, None] < el_sc[None, :])
        scores = gl.where(mask_2d, scores, -float("inf"))
    else:
        scores = gl.where(v_sc[:, None], scores, -float("inf"))

    mx = gl.max(scores, 0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    prob = gl.exp(scores - mx[None, :])
    denom = gl.sum(prob, 0)
    p_hi = prob.to(gl.bfloat16)
    p_lo = (prob - p_hi.to(gl.float32)).to(gl.bfloat16)
    p_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, HG], p_layout, value=p_hi)
    p_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [BT, HG], p_layout, value=p_lo)
    fence_async_shared()
    tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=False)
    tcgen05_mma(kv_smem.permute((1, 0)), p_lo_smem, out_tmem, use_acc=True)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=1)
    mbarrier.invalidate(bar)
    if pid_t == EXTRA_NT + KT * G - 1:
        _pdl_launch_dependents()

    out_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32,
        (D, HG),
        TensorMemoryLayout(block=(TMEM_LANES, HG), col_stride=1),
        NW,
    )
    value = out_tmem.load(out_layout)
    dr = gl.arange(0, D, gl.SliceLayout(1, out_layout))
    hr = gl.arange(0, HG, gl.SliceLayout(0, out_layout))
    stat_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    hs = gl.arange(0, HG, stat_layout)
    mx_s = gl.convert_layout(mx, stat_layout)
    den_s = gl.convert_layout(denom, stat_layout)

    if is_swa:
        m_out = hr < H
        gl.store(
            PART + ((swa_tok * NT + t) * H + hr[None, :]) * D + dr[:, None],
            value,
            mask=m_out[None, :],
        )
        m_st = hs < H
        gl.store(MAX + (swa_tok * NT + t) * H + hs, mx_s, mask=m_st)
        gl.store(SUM + (swa_tok * NT + t) * H + hs, den_s, mask=m_st)
    else:
        btok_r = b0 + hr // H
        h_r = hr % H
        el_r = gl.load(EL + btok_r)
        late_r = (
            _is_late(EL, POS, btok_r, C_RATIO, TOKENS_PER_REQ)
            if TILE_MODE != 0
            else (btok_r < 0)
        )
        last_r = KT + (gl.maximum(el_r, 1) - 1) // BT
        wmask_r = ((t - KT) * BT < el_r) & (~(late_r & (t == last_r)))
        gl.store(
            PART + ((btok_r[None, :] * NT + t) * H + h_r[None, :]) * D + dr[:, None],
            value,
            mask=wmask_r[None, :],
        )
        btok_s = b0 + hs // H
        h_s = hs % H
        el_s = gl.load(EL + btok_s)
        late_s = (
            _is_late(EL, POS, btok_s, C_RATIO, TOKENS_PER_REQ)
            if TILE_MODE != 0
            else (btok_s < 0)
        )
        last_s = KT + (gl.maximum(el_s, 1) - 1) // BT
        wmask_s = ((t - KT) * BT < el_s) & (~(late_s & (t == last_s)))
        gl.store(MAX + (btok_s * NT + t) * H + h_s, mx_s, mask=wmask_s)
        gl.store(SUM + (btok_s * NT + t) * H + h_s, den_s, mask=wmask_s)
