"""Native 16-head Blackwell (tcgen05) MMA layouts for paged V4-layout attention."""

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
    # Triton 3.7.1 API
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    # Triton 3.8 moved this onto the descriptor type (triton-lang/triton#9594)
    # TODO: once ROCm leaves triton 3.7 (swapab_gluon_hip imports _load_v4
    # from here), drop the try import above and call get_reg_layout directly.
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tensor_memory_descriptor_type,
    )
    from triton.runtime.jit import constexpr_function

    @constexpr_function
    def get_tmem_reg_layout(element_ty, shape, layout, num_warps):
        ty = tensor_memory_descriptor_type(element_ty, shape, layout, shape)
        return ty.get_reg_layout(num_warps=num_warps)


@gluon.jit
def _load_v4(
    CACHE,
    ids,
    valid,
    PAGE: gl.constexpr,
    STRIDE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
    DATA_BYTES: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    TILE: gl.constexpr,
):
    # V4 row: 448 fp8 nope + 64 bf16 rope = DATA_BYTES, plus one ue8m0 scale per
    # TILE values in the page's scale rows.
    d = gl.arange(0, 512, gl.SliceLayout(0, KV_LAYOUT))
    base = (ids // PAGE).to(gl.int64)[:, None] * STRIDE
    slot = (ids % PAGE)[:, None]
    mask = valid[:, None] & (d[None, :] < 448)
    bits = gl.load(CACHE + base + slot * DATA_BYTES + d[None, :], mask, 0)
    fp8 = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    exponent = gl.load(
        CACHE + base + PAGE * DATA_BYTES + slot * SCALE_BYTES + d[None, :] // TILE,
        mask,
        0,
    ).to(gl.int32)
    scale = gl.where(exponent == 0, 0x00400000, exponent << 23).to(
        gl.float32, bitcast=True
    )
    rope_ptr = (CACHE + base + slot * DATA_BYTES + 448 + (d[None, :] - 448) * 2).to(
        gl.pointer_type(gl.bfloat16)
    )
    rope = gl.load(rope_ptr, valid[:, None] & (d[None, :] >= 448), 0)
    return gl.where(d[None, :] < 448, fp8 * scale, rope.to(gl.float32)).to(gl.bfloat16)


@gluon.jit
def _load_v41(
    CACHE,
    ids,
    valid,
    PAGE: gl.constexpr,
    STRIDE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
    DATA_BYTES: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    TILE: gl.constexpr,
    IS_FP4: gl.constexpr,
    BT: gl.constexpr,
):
    # V4.1 quantizes all 512 values, so there is no bf16 rope tail to splice back
    # in. V41 is 512 e4m3 with ue8m0 scales; V41_FP4 is the same 512 values as
    # e2m1 two per byte, and its scale plane is e4m3 -- a different format, not a
    # wider ue8m0.
    d = gl.arange(0, 512, gl.SliceLayout(0, KV_LAYOUT))
    base = (ids // PAGE).to(gl.int64)[:, None] * STRIDE
    slot = (ids % PAGE)[:, None]
    scale_ptr = CACHE + base + PAGE * DATA_BYTES + slot * SCALE_BYTES
    if IS_FP4:
        # The packed row is half as wide as the widened one: two e2m1 values per
        # byte. Indexing the 512 lanes by d // 2 would make consecutive lanes
        # share an address, and the backend then cannot prove the pattern
        # contiguous, so it drops to one scalar byte load per lane.
        dp = gl.arange(0, DATA_BYTES, gl.SliceLayout(0, KV_LAYOUT))
        packed = gl.load(
            CACHE + base + slot * DATA_BYTES + dp[None, :], valid[:, None], 0
        )
        esc = gl.load(scale_ptr + dp[None, :] // (TILE // 2), valid[:, None], 0)
        scale = esc.to(gl.float8e4nv, bitcast=True).to(gl.float32)
        # One instruction widens both nibbles into the 512-wide row.
        vals = gl.fp4_to_fp(packed, gl.bfloat16, 1).to(gl.float32)
        # The two elements of a packed byte share one scale tile -- (2j) // TILE
        # equals (2j + 1) // TILE -- so duplicating each scale entry lines it up
        # with the widened row. Both sides then carry the upcast's layout, so the
        # product converts once instead of twice.
        sc = gl.reshape(gl.join(scale, scale), (BT, 512))
        return gl.convert_layout((vals * sc).to(gl.bfloat16), KV_LAYOUT)
    bits = gl.load(CACHE + base + slot * DATA_BYTES + d[None, :], valid[:, None], 0)
    value = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    exponent = gl.load(scale_ptr + d[None, :] // TILE, valid[:, None], 0).to(gl.int32)
    scale = gl.where(exponent == 0, 0x00400000, exponent << 23).to(
        gl.float32, bitcast=True
    )
    return (value * scale).to(gl.bfloat16)


@gluon.jit
def partial_gluon(
    Q,
    K,
    E,
    IDX,
    EI,
    L,
    EL,
    PART,
    MAX,
    SUM,
    QS: gl.constexpr,
    QH: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    KP: gl.constexpr,
    KS: gl.constexpr,
    EP: gl.constexpr,
    ES: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    NT: gl.constexpr,
    KT: gl.constexpr,
    BT: gl.constexpr,
    H: gl.constexpr,
    SCALE: gl.constexpr,
    KTOKENS: gl.constexpr,
    ETOKENS: gl.constexpr,
    COMPENSATE: gl.constexpr,
    SWAP_AB: gl.constexpr,
    DATA_BYTES: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    TILE: gl.constexpr,
    E_DATA_BYTES: gl.constexpr,
    E_SCALE_BYTES: gl.constexpr,
    E_TILE: gl.constexpr,
    IS_V41: gl.constexpr,
    IS_FP4: gl.constexpr,
    E_IS_V41: gl.constexpr,
    E_IS_FP4: gl.constexpr,
    HG: gl.constexpr = 1,
):
    gl.static_assert(SWAP_AB and H == 16 and (BT == 64 or BT == 128) and HG >= 1)
    # V4.1 pairs its fp4 compressed cache only with an fp8 main cache, so the
    # fp4 flag never applies to a V4 row.
    gl.static_assert(not IS_FP4 or IS_V41)
    gl.static_assert(not E_IS_FP4 or E_IS_V41)
    HT: gl.constexpr = H * HG
    b, t = gl.program_id(0), gl.program_id(1)
    h0 = gl.program_id(2) * H
    kv_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    n = gl.arange(0, BT, gl.SliceLayout(1, kv_layout))
    if t < KT:
        at = t * BT + n
        length = gl.load(L + b)
        ids = gl.load(IDX + b * IS + at, at < NK, -1)
        valid = (at < NK) & (at < length) & (ids >= 0) & (ids < KTOKENS)
        if IS_V41:
            kv = _load_v41(
                K,
                gl.maximum(ids, 0),
                valid,
                KP,
                KS,
                kv_layout,
                DATA_BYTES,
                SCALE_BYTES,
                TILE,
                IS_FP4,
                BT,
            )
        else:
            kv = _load_v4(
                K,
                gl.maximum(ids, 0),
                valid,
                KP,
                KS,
                kv_layout,
                DATA_BYTES,
                SCALE_BYTES,
                TILE,
            )
    else:
        at = (t - KT) * BT + n
        length = gl.load(EL + b)
        ids = gl.load(EI + b * EIS + at, at < NE, -1)
        valid = (at < NE) & (at < length) & (ids >= 0) & (ids < ETOKENS)
        if E_IS_V41:
            kv = _load_v41(
                E,
                gl.maximum(ids, 0),
                valid,
                EP,
                ES,
                kv_layout,
                E_DATA_BYTES,
                E_SCALE_BYTES,
                E_TILE,
                E_IS_FP4,
                BT,
            )
        else:
            kv = _load_v4(
                E,
                gl.maximum(ids, 0),
                valid,
                EP,
                ES,
                kv_layout,
                E_DATA_BYTES,
                E_SCALE_BYTES,
                E_TILE,
            )
    qh = gl.arange(0, H, gl.SliceLayout(1, kv_layout))
    qd = gl.arange(0, 512, gl.SliceLayout(0, kv_layout))
    q = gl.load(Q + b * QS + (h0 + qh[:, None]) * QH + qd[None, :])
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [H, 512],
        gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
        value=q,
    )
    kv_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, 512],
        gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
        value=kv,
    )
    score_tmem = allocate_tensor_memory(
        gl.float32, [BT, H], TensorMemoryLayout(block=(BT, H), col_stride=1)
    )
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    fence_async_shared()
    tcgen05_mma(kv_smem, q_smem.permute((1, 0)), score_tmem, use_acc=False)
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
    p_hi = prob.to(gl.bfloat16)
    p_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, H],
        gl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16),
        value=p_hi,
    )
    out_tmem = allocate_tensor_memory(
        gl.float32, [512, H], TensorMemoryLayout(block=(128, H), col_stride=1)
    )
    fence_async_shared()
    tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=False)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=1)
    if COMPENSATE:
        p_lo = (prob - p_hi.to(gl.float32)).to(gl.bfloat16)
        p_smem.store(p_lo)
        fence_async_shared()
        tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=True)
        tcgen05_commit(bar)
        mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)
    out_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (512, H), TensorMemoryLayout(block=(128, H), col_stride=1), 4
    )
    value = out_tmem.load(out_layout)
    hd_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    value_hd = gl.convert_layout(value.permute((1, 0)), hd_layout)
    h = gl.arange(0, H, gl.SliceLayout(1, hd_layout))
    d = gl.arange(0, 512, gl.SliceLayout(0, hd_layout))
    gl.store(PART + ((b * NT + t) * HT + h0 + h[:, None]) * 512 + d[None, :], value_hd)
    stat_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    hs = gl.arange(0, H, stat_layout)
    gl.store(MAX + (b * NT + t) * HT + h0 + hs, gl.convert_layout(mx, stat_layout))
    gl.store(SUM + (b * NT + t) * HT + h0 + hs, gl.convert_layout(denom, stat_layout))
