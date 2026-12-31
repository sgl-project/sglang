"""Gluon (gfx950) sparse MLA prefill: 64 heads over a raw fp8 KV cache with 576-byte rows
(512 latent + 64 RoPE), fp8 dots on the 32x32x64 matrix core for both QK and PV.

One program per query row. Its key ids are copied into LDS once; 64-key tiles are
gathered straight into LDS with async global->LDS copies through a 3-deep ring and read
there as K (QK) and V (PV). Each step runs PV of tile j next to QK of tile j + 1, so the
matrix core has independent work while the softmax of tile j + 1 runs on the VALU.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_BN, _D, _DR = 64, 512, 64
_STAGES = 3
BN = gl.constexpr(_BN)  # keys per tile
D = gl.constexpr(_D)  # latent width, also V's
DR = gl.constexpr(_DR)  # RoPE width
ROW = gl.constexpr(_D + _DR)
# Lazy rescale: a row's reference max only moves once the tile max outgrows it by 2^LAZY,
# so P <= 2^LAZY and alpha is exactly 1 on almost every tile.
LAZY = gl.constexpr(2.0)
LOG2_P_SCALE = gl.constexpr(
    6.807354922057604
)  # log2(448 / 2^LAZY): P lands in fp8 range
LN2 = gl.constexpr(0.6931471805599453)
_LOG2E = 1.4426950408889634
# Triton 3.9 renamed shared_memory_descriptor._reinterpret to reinterpret
# (triton-lang/triton#11131); 3.8 only has the private name.
HAS_REINTERPRET = gl.constexpr(hasattr(gl.shared_memory_descriptor, "reinterpret"))

# LDS image of a [64 keys, 512 dims] tile as (key, dim) bases per address bit: 16 B runs of
# dims, then keys 1..4, dims 32/64, dims 128/256, keys 16/8/32, with a 32 B pad after
# each 1 KB block, so K reads (ds_read_b128) and V^T reads (ds_read_b64_tr_b8) spread
# over the banks.
_KV_BASES = [
    [0, 1],
    [0, 2],
    [0, 4],
    [0, 8],
    [0, 16],
    [1, 0],
    [2, 0],
    [4, 0],
    [0, 32],
    [0, 64],
    [0, 128],
    [0, 256],
    [16, 0],
    [8, 0],
    [32, 0],
]
_ROPE_BASES = [
    [0, 1],
    [0, 2],
    [0, 4],
    [0, 8],
    [1, 0],
    [2, 0],
    [4, 0],
    [8, 0],
    [0, 16],
    [0, 32],
    [16, 0],
    [32, 0],
]


def _layouts():
    kv = _KV_BASES
    # a lane per 16 B of a 1 KB block: every gather instruction writes one LDS block
    block = sorted(kv[10:], key=lambda b: b[0] != 0)
    rb = _ROPE_BASES
    return dict(
        K_SH=gl.PaddedSharedLayout([[1024, 32]], kv, [], [_BN, _D]),
        GATHER_L=gl.DistributedLinearLayout(
            reg_bases=kv[:4] + block[:3],
            lane_bases=kv[4:10],
            warp_bases=block[3:],
            block_bases=[],
            shape=[_BN, _D],
        ),
        ROPE_SH=gl.PaddedSharedLayout([[1024, 16]], rb, [], [_BN, _DR]),
        GATHER_ROPE_L=gl.DistributedLinearLayout(
            reg_bases=rb[:4],
            lane_bases=rb[4:10],
            warp_bases=rb[10:],
            block_bases=[],
            shape=[_BN, _DR],
        ),
        QK=gl.amd.AMDMFMALayout(4, [32, 32, 64], True, [2, 2]),
        PV=gl.amd.AMDMFMALayout(4, [32, 32, 64], True, [1, 4], tiles_per_warp=[1, 4]),
        P_SH=gl.PaddedSharedLayout.with_identity_for([[64, 16]], [64, _BN], [1, 0]),
        # the row's key ids, 16 B per lane
        IDX_CP=gl.BlockedLayout([4], [64], [4], [0]),
        VEC_SH=gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )


@gluon.jit
def _gather(
    kv_dst,
    rope_dst,
    kv_ptr,
    ids_smem,
    fill,
    GATHER_L: gl.constexpr,
    GATHER_ROPE_L: gl.constexpr,
):
    """The tile whose key ids are ids_smem ([64] in LDS) into kv_dst / rope_dst, as one
    commit group. A -1 slot reads row fill."""
    slot = ids_smem.load(gl.SliceLayout(1, GATHER_L))
    rp = kv_ptr + gl.where(slot >= 0, slot, fill).to(gl.int64) * ROW
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, GATHER_L))
    gl.amd.cdna4.async_copy.global_load_to_shared(kv_dst, rp[:, None] + cols[None, :])
    slot_r = ids_smem.load(gl.SliceLayout(1, GATHER_ROPE_L))
    rp_r = kv_ptr + gl.where(slot_r >= 0, slot_r, fill).to(gl.int64) * ROW
    cols_r = gl.arange(0, DR, layout=gl.SliceLayout(0, GATHER_ROPE_L))
    gl.amd.cdna4.async_copy.global_load_to_shared(
        rope_dst, rp_r[:, None] + D + cols_r[None, :]
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _qk(kbuf, rbuf, q0, q1, q2, q3, qr, QK: gl.constexpr):
    k_op: gl.constexpr = gl.DotOperandLayout(1, QK, 16)
    S = gl.zeros([64, BN], gl.float32, QK)
    kt = kbuf.permute([1, 0])
    k0 = kt.slice(0, 128, dim=0).load(k_op)
    S = gl.amd.cdna4.mfma_scaled(q0, None, "e4m3", k0, None, "e4m3", S)
    k1 = kt.slice(128, 128, dim=0).load(k_op)
    S = gl.amd.cdna4.mfma_scaled(q1, None, "e4m3", k1, None, "e4m3", S)
    k2 = kt.slice(256, 128, dim=0).load(k_op)
    S = gl.amd.cdna4.mfma_scaled(q2, None, "e4m3", k2, None, "e4m3", S)
    k3 = kt.slice(384, 128, dim=0).load(k_op)
    S = gl.amd.cdna4.mfma_scaled(q3, None, "e4m3", k3, None, "e4m3", S)
    kr = rbuf.permute([1, 0]).load(k_op)
    S = gl.amd.cdna4.mfma_scaled(qr, None, "e4m3", kr, None, "e4m3", S)
    return S


@gluon.jit
def _softmax(
    S, ids_smem, m_i, l2, e2, qk_scale, STORE_LSE: gl.constexpr, QK: gl.constexpr
):
    """Online softmax of one tile's scores. l2 and e2 keep per-key-column partial sums
    (reduced once at the end), so only the row max crosses warps.

    l2 sums the fp8 P that PV multiplies, so dividing by it cancels a rounding error many
    keys share; e2 sums the unrounded P, for the LSE only."""
    slot = ids_smem.load(gl.SliceLayout(0, QK))
    bias = gl.where(slot >= 0, 0.0, float("-inf"))
    s = S * qk_scale + bias[None, :]
    m_t = gl.max(s, 1)
    m_new = gl.where(m_t > m_i + LAZY, m_t, m_i)
    alpha = gl.exp2(m_i - m_new)
    # P comes out pre-scaled into the fp8 range; l carries the same scale
    p = gl.exp2(s - (m_new - LOG2_P_SCALE)[:, None])
    if STORE_LSE:
        e2 = e2 * alpha[:, None] + p
    p8 = p.to(gl.float8e4nv)
    l2 = l2 * alpha[:, None] + p8.to(gl.float32)
    return p8, alpha, m_new, l2, e2


@gluon.jit
def _step(
    j,
    kbuf,
    rbuf,
    ids,
    fill,
    kv_ptr,
    p_cur,
    a_cur,
    p_nxt,
    a_nxt,
    q0,
    q1,
    q2,
    q3,
    qr,
    m_i,
    l2,
    e2,
    acc,
    qk_scale,
    TILES: gl.constexpr,
    STAGES: gl.constexpr,
    STORE_LSE: gl.constexpr,
    GATHER_L: gl.constexpr,
    GATHER_ROPE_L: gl.constexpr,
    QK: gl.constexpr,
    PV: gl.constexpr,
):
    """PV of tile j (P_j / alpha_j already in p_cur / a_cur) next to QK of tile j + 1, then
    tile j + 1's softmax into p_nxt / a_nxt. Needs j + 1 < TILES."""
    # tile j + 2 reuses the slot tile j - 1 left, whose last reads were before the
    # previous step's softmax barrier
    nxt = j + STAGES - 1
    if nxt < TILES:
        _gather(
            kbuf.index(nxt % STAGES),
            rbuf.index(nxt % STAGES),
            kv_ptr,
            ids.index(nxt),
            fill,
            GATHER_L,
            GATHER_ROPE_L,
        )
        gl.amd.cdna4.async_copy.wait_group(STAGES - 2)
    else:
        gl.amd.cdna4.async_copy.wait_group(0)
    # alpha is 1 for every row on most tiles: test it in a compact layout first
    flag_l: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    if gl.min(a_cur.load(flag_l), 0) < 1.0:
        acc = acc * a_cur.load(gl.SliceLayout(1, PV))[:, None]
    n1 = (j + 1) % STAGES
    S = _qk(kbuf.index(n1), rbuf.index(n1), q0, q1, q2, q3, qr, QK)
    pa = p_cur.load(gl.DotOperandLayout(0, PV, 16))
    v = kbuf.index(j % STAGES).load(gl.DotOperandLayout(1, PV, 16))
    acc = gl.amd.cdna4.mfma_scaled(pa, None, "e4m3", v, None, "e4m3", acc)
    p8, alpha, m_i, l2, e2 = _softmax(
        S, ids.index(j + 1), m_i, l2, e2, qk_scale, STORE_LSE, QK
    )
    p_nxt.store(p8)
    a_nxt.store(alpha)
    return m_i, l2, e2, acc


@gluon.jit
def _sparse_mla_prefill_kernel(
    qn_ptr,
    qr_ptr,
    kv_ptr,
    idx_ptr,
    out_ptr,
    lse_ptr,
    qk_scale,
    qn_s0,
    qn_s1,
    qr_s0,
    qr_s1,
    TILES: gl.constexpr,
    STAGES: gl.constexpr,
    STORE_LSE: gl.constexpr,
    K_SH: gl.constexpr,
    GATHER_L: gl.constexpr,
    ROPE_SH: gl.constexpr,
    GATHER_ROPE_L: gl.constexpr,
    QK: gl.constexpr,
    PV: gl.constexpr,
    P_SH: gl.constexpr,
    IDX_CP: gl.constexpr,
    VEC_SH: gl.constexpr,
):
    t = gl.program_id(0).to(gl.int64)
    fp8: gl.constexpr = gl.float8e4nv

    # the row's key ids into LDS: the gathers and masks read them there (lgkmcnt), so no
    # vmcnt wait on an id load stalls behind the gathers in flight
    ids_flat = gl.allocate_shared_memory(gl.int32, [TILES * BN], VEC_SH)
    ii = gl.arange(0, TILES * BN, layout=IDX_CP)
    gl.amd.cdna4.async_copy.global_load_to_shared(
        ids_flat, idx_ptr + t * (TILES * BN) + ii
    )
    gl.amd.cdna4.async_copy.commit_group()
    if HAS_REINTERPRET:
        ids = ids_flat.reinterpret(gl.int32, [TILES, BN], VEC_SH)
    else:
        ids = ids_flat._reinterpret(gl.int32, [TILES, BN], VEC_SH)

    kbuf = gl.allocate_shared_memory(fp8, [STAGES, BN, D], K_SH)
    rbuf = gl.allocate_shared_memory(fp8, [STAGES, BN, DR], ROPE_SH)
    # P / alpha ping-pong between two allocations so a tile's softmax can write its P
    # while PV of the previous tile still reads the other one
    p0 = gl.allocate_shared_memory(fp8, [64, BN], P_SH)
    p1 = gl.allocate_shared_memory(fp8, [64, BN], P_SH)
    a0 = gl.allocate_shared_memory(gl.float32, [64], VEC_SH)
    a1 = gl.allocate_shared_memory(gl.float32, [64], VEC_SH)

    # Q straight into the MFMA operand registers: no LDS kept for it
    q_op: gl.constexpr = gl.DotOperandLayout(0, QK, 16)
    h = gl.arange(0, 64, layout=gl.SliceLayout(1, q_op))
    dq = gl.arange(0, 128, layout=gl.SliceLayout(0, q_op))
    qp = qn_ptr + t * qn_s0 + h[:, None] * qn_s1 + dq[None, :]
    q0 = gl.load(qp).to(fp8)
    q1 = gl.load(qp + 128).to(fp8)
    q2 = gl.load(qp + 256).to(fp8)
    q3 = gl.load(qp + 384).to(fp8)
    dr = gl.arange(0, DR, layout=gl.SliceLayout(0, q_op))
    qr = gl.load(qr_ptr + t * qr_s0 + h[:, None] * qr_s1 + dr[None, :]).to(fp8)

    gl.amd.cdna4.async_copy.wait_group(0)
    # A -1 slot reads a key this row selected rather than some unrelated KV row: P = 0
    # does not hide a NaN there. Masking the gathers instead costs 25% at 8192 rows; the
    # search over the row, already in LDS, does not show in the kernel time.
    fill = gl.maximum(gl.max(ids_flat.load(IDX_CP), 0), 0)
    for s in gl.static_range(STAGES - 1):
        _gather(
            kbuf.index(s),
            rbuf.index(s),
            kv_ptr,
            ids.index(s),
            fill,
            GATHER_L,
            GATHER_ROPE_L,
        )
    gl.amd.cdna4.async_copy.wait_group(STAGES - 2)

    # finite, so an all-masked tile (row max -inf) leaves alpha at 1, not NaN
    m_i = gl.full([64], -1.0e30, gl.float32, gl.SliceLayout(1, QK))
    l2 = gl.zeros([64, BN], gl.float32, QK)
    e2 = gl.zeros([64, BN], gl.float32, QK)
    acc = gl.zeros([64, D], gl.float32, PV)
    S = _qk(kbuf.index(0), rbuf.index(0), q0, q1, q2, q3, qr, QK)
    p8, alpha, m_i, l2, e2 = _softmax(
        S, ids.index(0), m_i, l2, e2, qk_scale, STORE_LSE, QK
    )
    p0.store(p8)
    a0.store(alpha)

    for j in range(0, TILES - 2, 2):
        m_i, l2, e2, acc = _step(
            j,
            kbuf,
            rbuf,
            ids,
            fill,
            kv_ptr,
            p0,
            a0,
            p1,
            a1,
            q0,
            q1,
            q2,
            q3,
            qr,
            m_i,
            l2,
            e2,
            acc,
            qk_scale,
            TILES,
            STAGES,
            STORE_LSE,
            GATHER_L,
            GATHER_ROPE_L,
            QK,
            PV,
        )
        m_i, l2, e2, acc = _step(
            j + 1,
            kbuf,
            rbuf,
            ids,
            fill,
            kv_ptr,
            p1,
            a1,
            p0,
            a0,
            q0,
            q1,
            q2,
            q3,
            qr,
            m_i,
            l2,
            e2,
            acc,
            qk_scale,
            TILES,
            STAGES,
            STORE_LSE,
            GATHER_L,
            GATHER_ROPE_L,
            QK,
            PV,
        )
    m_i, l2, e2, acc = _step(
        TILES - 2,
        kbuf,
        rbuf,
        ids,
        fill,
        kv_ptr,
        p0,
        a0,
        p1,
        a1,
        q0,
        q1,
        q2,
        q3,
        qr,
        m_i,
        l2,
        e2,
        acc,
        qk_scale,
        TILES,
        STAGES,
        STORE_LSE,
        GATHER_L,
        GATHER_ROPE_L,
        QK,
        PV,
    )
    acc = acc * a1.load(gl.SliceLayout(1, PV))[:, None]
    pa = p1.load(gl.DotOperandLayout(0, PV, 16))
    v = kbuf.index((TILES - 1) % STAGES).load(gl.DotOperandLayout(1, PV, 16))
    acc = gl.amd.cdna4.mfma_scaled(pa, None, "e4m3", v, None, "e4m3", acc)

    l_i = gl.sum(l2, 1)
    has = l_i > 0.0
    l_safe = gl.where(has, l_i, 1.0)
    inv = gl.convert_layout(1.0 / l_safe, gl.SliceLayout(1, PV))
    # 16 B per lane stores: the MFMA layout only holds 4 adjacent columns per lane
    o_l: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
    # a row with no key had only row 0 to read, so select its zeros instead of scaling
    has_v = gl.convert_layout(has, gl.SliceLayout(1, PV))
    acc = gl.where(has_v[:, None], acc * inv[:, None], 0.0)
    o = gl.convert_layout(acc.to(gl.bfloat16), o_l)
    ho = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, o_l))
    gl.store(out_ptr + t * (64 * D) + ho[:, None] * D + do[None, :], o)
    if STORE_LSE:
        e_safe = gl.where(has, gl.sum(e2, 1), 1.0)
        lse = gl.where(has, (m_i + gl.log2(e_safe) - LOG2_P_SCALE) * LN2, float("-inf"))
        gl.store(lse_ptr + t * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, QK)), lse)


_LAYOUTS = None
_BUILT = set()  # the (top-k, query dtype, return_lse) variants that have compiled


class GluonPrefillBuildError(RuntimeError):
    """This Triton cannot compile the kernel; allocation and launch errors are not this."""


def gluon_prefill_layouts() -> dict:
    """Build the kernel's Gluon layouts once.

    Nothing above this point needs more than ``triton.experimental.gluon``, so this is
    where a Triton whose Gluon predates ``PaddedSharedLayout``,
    ``DistributedLinearLayout`` or ``AMDMFMALayout(tiles_per_warp=)`` raises. Callers
    probe with it so that such a Triton falls back instead of failing on the first
    prefill.
    """
    global _LAYOUTS
    if _LAYOUTS is None:
        _LAYOUTS = _layouts()
    return _LAYOUTS


def supports_gluon_sparse_mla_prefill(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor
) -> bool:
    """An OCP fp8 KV pool of contiguous 576-byte rows and a power-of-two topk of at
    least 1024 (the id copy fills all 256 lanes). triton_sparse_mla_fwd has already
    checked that q is 64 heads of 512 + 64 dims, as both h64 kernels need."""
    return (
        kv.dtype in (torch.float8_e4m3fn, torch.uint8)
        and q_nope.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and q_rope.dtype == q_nope.dtype
        and q_nope.stride(2) == 1
        and q_rope.stride(2) == 1
        and kv.shape[-1] == _D + _DR
        and kv.stride(0) == _D + _DR
        and kv.stride(-1) == 1
        and indices.shape[-1] in (1024, 2048, 4096)
    )


def gluon_sparse_mla_prefill(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    return_lse: bool,
    variant: tuple[int, torch.dtype, bool],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """q_nope [seq, 64, 512], q_rope [seq, 64, 64] (bf16 or fp8), kv [pool, 1, 576] fp8,
    indices [seq, (1,) topk] (-1 = masked). Returns [seq, 64, 512] bf16, and with
    return_lse its [seq, 64] fp32 natural-log LSE (-inf for rows with no key).
    variant is what the JIT specializes on: (topk, q dtype, return_lse).
    Raises GluonPrefillBuildError if the kernel does not compile."""
    layouts = gluon_prefill_layouts()
    if kv.dtype == torch.uint8:
        kv = kv.view(torch.float8_e4m3fn)
    seq, H, _ = q_nope.shape
    idx = indices.reshape(seq, -1)
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    idx = idx.contiguous()
    topk = idx.shape[1]
    out = torch.empty(seq, H, _D, device=q_nope.device, dtype=torch.bfloat16)
    lse = (
        torch.empty(seq, H, device=q_nope.device, dtype=torch.float32)
        if return_lse
        else out
    )
    args = (
        q_nope,
        q_rope,
        kv,
        idx,
        out,
        lse,
        float(sm_scale) * _LOG2E,
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
    )
    meta = dict(
        TILES=topk // _BN,
        STAGES=_STAGES,
        STORE_LSE=return_lse,
        **layouts,
        num_warps=4,
        waves_per_eu=1,
        # iterative-ILP machine scheduling: interleaves the LDS reads into the MFMA chains
        schedule_hint="memory-bound-attention",
    )
    if variant not in _BUILT:
        # warmup compiles without launching, so nothing but a build failure lands here
        try:
            _sparse_mla_prefill_kernel.warmup(*args, grid=(seq,), **meta)
        except Exception as e:
            raise GluonPrefillBuildError(f"{type(e).__name__}: {e}") from e
        _BUILT.add(variant)
    _sparse_mla_prefill_kernel[(seq,)](*args, **meta)
    return (out, lse) if return_lse else out
