"""SM103 (GB300) copy of qsa/pool_union_ws.py; its callers choose it on SM103 only, and every other device runs
pool_union_ws.py as it is. What differs: the ring stages are constexpr, chosen by the device's shared memory
(pool_union_ws.py's fixed 2 + 2 ring is 328 KB, over SM103's 227 KB), and past one wave of (request, kv head) CTAs
the split count minimizes the wave-quantized work per CTA.

Warp-specialized FP8 pool-union verify attention (Gluon, tcgen05): kernel 2 of
qsa/pool_union_decode.py as a pipeline of specialized warps.

Opt-in (``SGLANG_QSA_FP8_POOL_VERIFY_WS=1``, on top of ``SGLANG_QSA_FP8_POOL_VERIFY=1``): the union
verify chain keeps kernel 1 (new K/V write), kernel U (each request's token union) and kernel 3 (the
split merge) with their buffers, and replaces kernel 2 (_qsa_pool_union_splitk) with one kernel per
(request, kv head, split) that writes the same per-split partials (m, l, acc per q row) for the merge.

Each CTA streams its share of the request's token list in 128-token tiles through four partitions,
chained by mbarriers:

    load    (4 warps)  TMA gather4 of the tile's FP8 K and V pool rows into a 2-stage FP8 ring;
                       tokens no row attends read a row past the pool, which TMA fills with zeros
                       (the zeros kernel 2's masked loads give);
    convert (4 warps)  E4M3 -> BF16 (exact): K into tensor memory, V into a 2-stage shared ring;
    mma     (1 warp)   S^T = K Q^T (K from tensor memory, M = 128 tokens, N = 64 q rows), then
                       O^T += V^T P^T and the row sums L += 1 P^T, all tcgen05 into tensor memory;
    softmax (4 warps)  masks S^T by each token's row bits, exponentiates, writes P^T (BF16), and
                       after the last tile the split's partials.

Swapping A and B puts the 128 tokens on the MMA's M (the W x GQ = 48 q rows, padded to 64, are N), so
the tensor cores run at full M; the gather and the conversion run ahead of them, so a tile costs its
slowest stage instead of the sum of the stages (kernel 2's serial ~4.2 us per 128-token iteration).

Math is kernel 2's: the same token list and row masks, the same scale, E4M3 -> BF16 exact, P rounded to
BF16 before PV, FP32 accumulation, and the counted-but-invalid entries (score 0, V 0) folded into split
0. What differs is rounding: the running max is applied lazily (O and L are rescaled only when a q row's
max grows by more than 2^RESCALE_LOG2, FlashAttention-4's conditional rescaling, so P <= 2^RESCALE_LOG2),
and the row sum adds the BF16 P that multiplies V. Not bitwise to kernel 2.

Patterns borrowed: the partitions, TMEM operands and mbarrier rings of Triton's Gluon attention example
(triton-lang/triton python/examples/gluon/01-attention-forward.py, v3.9.0), TMA gather4 as in its
python/tutorials/gluon/09-tma-gather-scatter.py, the swap-AB TMEM core of this tree's
kernels/ops/attention/qsa_tcgen05_v1.py, and the rescale threshold of FlashAttention-4
(Dao-AILab/flash-attention, flash_attn/cute).
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import triton

from sglang.srt.layers.attention.qsa import pool_union_decode as union
from sglang.srt.layers.attention.qsa import verify_topk as _verify_topk
from sglang.srt.layers.attention.qsa.pool_decode import LAST_KERNEL, LOG2E, _num_sms, _qsa_write_new_kv
from sglang.srt.layers.attention.qsa.pool_decode import FUSED_FP8_KV_WRITE, write_new_kv_e4m3

logger = logging.getLogger(__name__)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_num(name: str, default, cast):
    value = os.environ.get(name, "").strip()
    return cast(value) if value else default


# Read once at import, like the backend's other QSA switches; off by default.
ENABLED = _env_flag("SGLANG_QSA_FP8_POOL_VERIFY_WS")
# None: choose_ws_splits; a number pins the split count (bench and tuning only).
SPLITS = _env_num("SGLANG_QSA_FP8_POOL_VERIFY_WS_SPLITS", None, int)
# PDL into this kernel (gdc_wait after its setup); off by default until measured in the engine.
PDL = _env_flag("SGLANG_QSA_FP8_POOL_VERIFY_WS_PDL")
# "nsk,nsv,nbv": FP8 K tiles, FP8 V 64-token slots, BF16 V 64-token slots; None: the first of (1, 3, 3), (1, 2, 3),
# (1, 2, 2) that fits the device's shared memory ((1, 3, 3) is 225 KB of SM103's 227 KB).
def _parse_stages(v):
    t = tuple(int(x) for x in v.split(","))
    return (t[0], t[0], t[1]) if len(t) == 2 else t


STAGES = _env_num("SGLANG_QSA_FP8_POOL_VERIFY_WS_STAGES", None, _parse_stages)
RESCALE_LOG2 = 8.0
_LOGGED_ROWS: set = set()

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_mma,
        tensor_memory_descriptor_type,
        tma,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _GLUON = True
except Exception:  # a Triton without Gluon's Blackwell API: kernel 2 serves
    _GLUON = False


def supported(q, k_cache, width) -> bool:
    """The shapes this kernel serves; anything else keeps kernel 2."""
    if not _GLUON or q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] != 10:
        return False
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    qh = q.numel() // q.shape[0] // dim
    return (
        k_cache.dtype == torch.float8_e4m3fn
        and q.dtype == torch.bfloat16
        and dim == 256
        and qh % kv_heads == 0
        and 32 < width * (qh // kv_heads) <= 64
        and k_cache.is_contiguous()
    )


def choose_ws_splits(requests, kv_heads, sms):
    """Splits of a request's token list: the most that keep the grid within one wave (one CTA per SM),
    at most 4. Measured fastest on VR200 (212 SMs) at 44-64 requests: 2 at 44-48, 1 at 57-64.
    Past one wave, the split count with the least wave-quantized work per CTA, each split charged 10%
    (choose_union_splits' cost): GB300 (152 SMs) 3 at 84 requests, 2 at 104, 1 at 128."""
    pairs = max(1, requests * kv_heads)
    if pairs <= sms:
        return max(1, min(4, sms // pairs))
    cost = lambda s: -(-pairs * s // sms) / s * (1.0 + 0.1 * s)
    return min(range(1, 5), key=lambda s: (cost(s), s))


def ws_smem_bytes(nsk, nsv, nbv, bn=128, dim=256, qp=64):
    """The kernel's shared memory: FP8 K tiles, FP8 and BF16 V 64-token slots, P^T, Q, alpha, barriers."""
    return nsk * bn * dim + nsv * (bn // 2) * dim + nbv * bn * dim + 2 * bn * qp + 2 * qp * dim + 4 * qp + 1024


@functools.lru_cache(maxsize=None)
def _max_smem(device_index):
    return triton.runtime.driver.active.utils.get_device_properties(device_index)["max_shared_mem"]


# devices whose auto ring did not compile within shared memory (compiler scratch on top of ws_smem_bytes)
_STAGES_REFUSED: dict = {}


def ws_stages(device):
    """(FP8 K tiles, FP8 V 64-token slots, BF16 V 64-token slots): BF16 V depth first, then FP8 V depth."""
    if STAGES is not None:
        return STAGES
    index = device.index or 0
    smem = _max_smem(index)
    refused = _STAGES_REFUSED.get(index, ())
    return next(
        (s for s in ((1, 3, 3), (1, 2, 3), (1, 2, 2)) if s not in refused and ws_smem_bytes(*s) <= smem), (1, 2, 2)
    )


def _log_engaged(rows: int, width: int, kv_heads: int, device, served: bool) -> None:
    """One line per verify row count, printed at graph capture (the runner's engagement check)."""
    if rows in _LOGGED_ROWS:
        return
    _LOGGED_ROWS.add(rows)
    requests = rows // width
    if served:
        logger.info(
            "SGLANG_QSA_FP8_POOL_VERIFY_WS engaged rows=%d width=%d requests=%d splits=%d pdl=%d stages=%s",
            rows,
            width,
            requests,
            SPLITS or choose_ws_splits(requests, kv_heads, _num_sms(device)),
            int(PDL),
            ws_stages(device),
        )
    else:
        logger.info(
            "SGLANG_QSA_FP8_POOL_VERIFY_WS fallback rows=%d width=%d: shape or Triton unsupported (gluon=%d), "
            "kernel 2 serves",
            rows,
            width,
            int(_GLUON),
        )


if _GLUON:

    @gluon.constexpr_function
    def _tmem_reg_layout(dtype, shape, tmem_layout, alloc_shape, num_warps):
        ty = tensor_memory_descriptor_type(dtype, shape, tmem_layout, alloc_shape)
        return ty.get_reg_layout(num_warps=num_warps)

    @gluon.jit
    def _ws_rows(TS, TM, base, t, end, oob):
        # pool row of each listed token; tokens no row attends (mask 0) and the tile's tail read row oob
        tin = t < end
        tm = gl.load(TM + base + t, mask=tin, other=0)
        slot = gl.load(TS + base + t, mask=tin, other=0)
        return gl.where(tin & (tm != 0), slot, oob)

    @gluon.jit
    def _ws_load(k_desc, v_desc, TS, TM, k8, v8, k8_ready, k8_empty, v8_ready, v8_empty, r, head, start, end, n_tiles,
                 NT: gl.constexpr, D: gl.constexpr, BN: gl.constexpr, NSK: gl.constexpr, NSV: gl.constexpr):
        flat: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        # gather4 takes each 4-row chunk of offsets whole in every lane of one warp
        rows_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
        HB: gl.constexpr = BN // 2
        oob = k_desc.shape[0]
        base = r.to(gl.int64) * NT
        col = head * D
        # the next tile's pool rows are loaded a tile ahead, off the gather's critical path
        t = start + gl.arange(0, HB, flat)
        ra = _ws_rows(TS, TM, base, t, end, oob)
        rb = _ws_rows(TS, TM, base, t + HB, end, oob)
        # K of tile i + 1 is issued before V of tile i: the converter takes K one tile ahead of V
        if n_tiles > 0:
            _ws_load_k(k_desc, k8, k8_ready, k8_empty, ra, rb, col, 0, BN, NSK, rows_layout)
        for i in range(n_tiles):
            cur_a = ra
            cur_b = rb
            t = start + (i + 1) * BN + gl.arange(0, HB, flat)
            ra = _ws_rows(TS, TM, base, t, end, oob)
            rb = _ws_rows(TS, TM, base, t + HB, end, oob)
            if i + 1 < n_tiles:
                _ws_load_k(k_desc, k8, k8_ready, k8_empty, ra, rb, col, i + 1, BN, NSK, rows_layout)
            rows_a = gl.convert_layout(cur_a, rows_layout)
            rows_b = gl.convert_layout(cur_b, rows_layout)
            # V in 64-token slots: each half of the tile takes the next slot of the V ring
            c0 = 2 * i
            sv0 = c0 % NSV
            mbarrier.wait(v8_empty.index(sv0), ((c0 // NSV) & 1) ^ 1)
            mbarrier.expect(v8_ready.index(sv0), HB * v_desc.block_type.nbytes)
            tma.async_gather(v_desc, rows_a, col, v8_ready.index(sv0), v8.index(sv0))
            c1 = 2 * i + 1
            sv1 = c1 % NSV
            mbarrier.wait(v8_empty.index(sv1), ((c1 // NSV) & 1) ^ 1)
            mbarrier.expect(v8_ready.index(sv1), HB * v_desc.block_type.nbytes)
            tma.async_gather(v_desc, rows_b, col, v8_ready.index(sv1), v8.index(sv1))

    @gluon.jit
    def _ws_load_k(k_desc, k8, k8_ready, k8_empty, ra, rb, col, i, BN: gl.constexpr,
                   NSK: gl.constexpr, rows_layout: gl.constexpr):
        HB: gl.constexpr = BN // 2
        sk = i % NSK
        mbarrier.wait(k8_empty.index(sk), ((i // NSK) & 1) ^ 1)
        kbar = k8_ready.index(sk)
        mbarrier.expect(kbar, BN * k_desc.block_type.nbytes)
        tma.async_gather(k_desc, gl.convert_layout(ra, rows_layout), col, kbar, k8.index(sk).slice(0, HB))
        tma.async_gather(k_desc, gl.convert_layout(rb, rows_layout), col, kbar, k8.index(sk).slice(HB, HB))

    @gluon.jit
    def _ws_convert(k8, v8, k_tmem, vb, k8_ready, k8_empty, v8_ready, v8_empty, k_ready, k_empty, v_ready, v_empty,
                    n_tiles, BN: gl.constexpr, D: gl.constexpr, NSK: gl.constexpr, NSV: gl.constexpr,
                    NBV: gl.constexpr, KC: gl.constexpr):
        # One token row per thread: the layout TMEM stores take, and conflict-free on the swizzled rows.
        k_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        row_reg: gl.constexpr = _tmem_reg_layout(gl.bfloat16, [BN, KC], k_tl, [BN, D], gl.num_warps())
        HB: gl.constexpr = BN // 2
        # a 64-token V slot: one token row per thread, two threads per row
        v_reg: gl.constexpr = gl.BlockedLayout([1, KC // 2], [32, 1], [2, 2], [1, 0])
        # K of tile i + 1 is converted before V of tile i, so QK(i + 1) does not wait on PV(i) freeing a V slot
        if n_tiles > 0:
            _ws_conv_k(k8, k_tmem, k8_ready, k8_empty, k_ready, k_empty, 0, D, NSK, KC, row_reg)
        for i in range(n_tiles):
            if i + 1 < n_tiles:
                _ws_conv_k(k8, k_tmem, k8_ready, k8_empty, k_ready, k_empty, i + 1, D, NSK, KC, row_reg)
            for h in gl.static_range(2):
                cv = 2 * i + h
                sv = cv % NSV
                bv = cv % NBV
                mbarrier.wait(v8_ready.index(sv), (cv // NSV) & 1)
                mbarrier.wait(v_empty.index(bv), ((cv // NBV) & 1) ^ 1)
                for c in gl.static_range(D // KC):
                    y = v8.index(sv).slice(c * KC, KC, dim=1).load(v_reg)
                    vb.index(bv).slice(c * KC, KC, dim=1).store(y.to(gl.bfloat16))
                # order the generic-proxy shared reads/writes with the TMA refill and the MMA reads
                fence_async_shared()
                mbarrier.arrive(v8_empty.index(sv))
                mbarrier.arrive(v_ready.index(bv))

    @gluon.jit
    def _ws_conv_k(k8, k_tmem, k8_ready, k8_empty, k_ready, k_empty, i, D: gl.constexpr,
                   NSK: gl.constexpr, KC: gl.constexpr, row_reg: gl.constexpr):
        sk = i % NSK
        mbarrier.wait(k8_ready.index(sk), (i // NSK) & 1)
        # one K buffer: tile i's K overwrites tile i - 1's once its QK completed
        mbarrier.wait(k_empty.index(0), (i & 1) ^ 1)
        for c in gl.static_range(D // KC):
            x = k8.index(sk).slice(c * KC, KC, dim=1).load(row_reg)
            k_tmem.slice(c * KC, KC).store(x.to(gl.bfloat16))
        mbarrier.arrive(k_ready.index(0))
        # order the generic-proxy reads of the K stage with its TMA refill
        fence_async_shared()
        mbarrier.arrive(k8_empty.index(sk))

    @gluon.jit
    def _ws_pv(vb, p_smem, ones_tmem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, j, NBV: gl.constexpr):
        mbarrier.wait(p_ready.index(0), j & 1)
        HB: gl.constexpr = 64
        # O^T [D, QP] += V_h^T [D, 64] @ P^T[64 h rows, QP], the tile's two 64-token halves in order
        c0 = 2 * j
        mbarrier.wait(v_ready.index(c0 % NBV), (c0 // NBV) & 1)
        tcgen05_mma(vb.index(c0 % NBV).permute((1, 0)), p_smem.slice(0, HB), o_tmem, use_acc=j > 0,
                    mbarriers=[v_empty.index(c0 % NBV)])
        c1 = 2 * j + 1
        mbarrier.wait(v_ready.index(c1 % NBV), (c1 // NBV) & 1)
        tcgen05_mma(vb.index(c1 % NBV).permute((1, 0)), p_smem.slice(HB, HB), o_tmem, use_acc=True,
                    mbarriers=[v_empty.index(c1 % NBV)])
        # row sums on the tensor core: every row of L [128, QP] += ones [128, BN] (tensor memory) @ P^T
        tcgen05_mma(ones_tmem, p_smem, l_tmem, use_acc=j > 0, mbarriers=[p_free.index(0)])

    @gluon.jit
    def _ws_mma(k_tmem, q_smem, vb, p_smem, ones_tmem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
                s_ready, p_ready, p_free, n_tiles, NBV: gl.constexpr):
        # QK of tile i is issued before PV of tile i - 1, so the softmax of tile i - 1 overlaps QK of tile i.
        # S buffer i % 2 last held tile i - 2, whose P this warp waited for before PV of tile i - 2.
        for i in range(n_tiles):
            b = i % 2
            mbarrier.wait(k_ready.index(0), i & 1)
            # S^T [BN, QP] = K [BN, D] (TMEM) @ Q^T [D, QP]
            tcgen05_mma(k_tmem, q_smem.permute((1, 0)), s_tmem.index(b), use_acc=False,
                        mbarriers=[s_ready.index(b), k_empty.index(0)])
            if i > 0:
                _ws_pv(vb, p_smem, ones_tmem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, i - 1, NBV)
        if n_tiles > 0:
            _ws_pv(vb, p_smem, ones_tmem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, n_tiles - 1, NBV)

    @gluon.jit
    def _ws_scale_o(o_tmem, a_smem, alpha, QP: gl.constexpr, OC: gl.constexpr, o_layout: gl.constexpr):
        # O^T columns times alpha, OC columns at a time (alpha goes through shared memory to each slice)
        a_smem.store(alpha)
        for c in gl.static_range(QP // OC):
            o_ref = o_tmem.slice(c * OC, OC)
            a_c = a_smem.slice(c * OC, OC).load(gl.SliceLayout(0, o_layout))
            o_ref.store(o_ref.load(o_layout) * a_c[None, :])

    @gluon.jit
    def _ws_softmax(s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM, NINV, M_OUT, L_OUT,
                    ACC_OUT, qk_scale, r, head, split, start, end, n_tiles, SPLITS,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr):
        # S^T: one token per TMEM lane, one q row (request row x head) per column
        s_tl: gl.constexpr = TensorMemoryLayout((BN, QP), col_stride=1)
        s_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [BN, QP], s_tl, [BN, QP], gl.num_warps())
        o_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [D, OC], s_tl, [D, QP], gl.num_warps())
        lc_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [LM, OC], TensorMemoryLayout((LM, QP), col_stride=1),
                                                   [LM, QP], gl.num_warps())
        l_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1),
                                                  [LM, QP], gl.num_warps())
        tok_l: gl.constexpr = gl.SliceLayout(1, s_layout)
        q_l: gl.constexpr = gl.SliceLayout(0, s_layout)
        g = gl.arange(0, QP, q_l)
        jq = g // GQ
        qv = jq < W
        m_i = gl.full([QP], float("-inf"), gl.float32, q_l)
        base = r.to(gl.int64) * NT
        lane = gl.arange(0, BN, tok_l)
        t = start + lane
        tm_next = gl.load(TM + base + t, mask=t < end, other=0)
        for i in range(n_tiles):
            b = i % 2
            # the next tile's row bits are loaded a tile ahead, off the softmax's critical path
            tm = tm_next
            t = start + (i + 1) * BN + lane
            tm_next = gl.load(TM + base + t, mask=t < end, other=0)
            mbarrier.wait(s_ready.index(b), (i // 2) & 1)
            s = s_tmem.index(b).load(s_layout)
            s = gl.where(((tm[:, None] >> jq[None, :]) & 1) != 0, s * qk_scale, float("-inf"))
            # The running max is stale by design: P = exp2(s - m) <= 2^RESCALE. Only a score above
            # m + RESCALE (or a q row's first finite score) takes the cross-lane max.
            over = s > (m_i + RESCALE)[None, :]
            if gl.max(gl.max(over.to(gl.int32), 1), 0) > 0:
                m_new = gl.maximum(m_i, gl.max(s, 0))
                grow = (m_new > m_i + RESCALE) & (m_i > float("-inf"))
                if gl.max(grow.to(gl.int32), 0) > 0:
                    mbarrier.wait(p_free.index(0), (i - 1) & 1)  # PV of tile i - 1 has landed in O and L
                    alpha = gl.where(grow, gl.exp2(m_i - m_new), 1.0)
                    _ws_scale_o(o_tmem, a_smem, alpha, QP, OC, o_layout)
                    # L in OC-column chunks (alpha is in a_smem from _ws_scale_o): keeps the softmax's registers low
                    for c in gl.static_range(QP // OC):
                        l_ref = l_tmem.slice(c * OC, OC)
                        a_c = a_smem.slice(c * OC, OC).load(gl.SliceLayout(0, lc_layout))
                        l_ref.store(l_ref.load(lc_layout) * a_c[None, :])
                m_i = gl.where(grow | (m_i == float("-inf")), m_new, m_i)
            m_safe = gl.where(m_i == float("-inf"), 0.0, m_i)
            p = gl.exp2(s - m_safe[None, :])
            # the single P^T buffer is free once PV of tile i - 1 completed
            mbarrier.wait(p_free.index(0), (i & 1) ^ 1)
            p_smem.store(p.to(gl.bfloat16))
            fence_async_shared()
            mbarrier.arrive(p_ready.index(0))

        if n_tiles > 0:
            mbarrier.wait(p_free.index(0), (n_tiles - 1) & 1)  # the last PV (and row sums) landed in TMEM
            # every row of L holds the same sums
            # every row of L holds the same sums: reduce each OC-column chunk over rows, gather the chunks in shared
            for c in gl.static_range(QP // OC):
                a_smem.slice(c * OC, OC).store(gl.max(l_tmem.slice(c * OC, OC).load(lc_layout), 0))
            l_i = a_smem.load(q_l)
        else:
            l_i = gl.zeros([QP], gl.float32, q_l)
        # split 0 folds in the counted-but-invalid entries: score q . 0 = 0, V 0 (kernel 2's epilogue)
        ninv = gl.load(NINV + r * W + jq, mask=qv & (split == 0), other=0).to(gl.float32)
        has = ninv > 0
        m_fin = gl.where(has, gl.maximum(m_i, 0.0), m_i)
        m_safe = gl.where(m_fin == float("-inf"), 0.0, m_fin)
        alpha = gl.exp2(m_i - m_safe)
        l_i = l_i * alpha + gl.where(has, ninv * gl.exp2(0.0 - m_safe), 0.0)
        m_i = m_fin

        part = (r * H + head) * SPLITS + split
        gl.store(M_OUT + part * QP + g, m_i, mask=qv)
        gl.store(L_OUT + part * QP + g, l_i, mask=qv)
        # rows the merge reads: valid q rows with a finite max (alpha -1 marks the others)
        a_smem.store(gl.where(qv & (m_i > float("-inf")), alpha, -1.0))
        acc_base = ACC_OUT + part.to(gl.int64) * (QP * D)
        do = gl.arange(0, D, gl.SliceLayout(1, o_layout))
        for c in gl.static_range(QP // OC):
            a_c = a_smem.slice(c * OC, OC).load(gl.SliceLayout(0, o_layout))
            go = c * OC + gl.arange(0, OC, gl.SliceLayout(0, o_layout))
            if n_tiles > 0:
                o = o_tmem.slice(c * OC, OC).load(o_layout) * a_c[None, :]
            else:
                o = gl.zeros([D, OC], gl.float32, o_layout)
            gl.store(acc_base + go[None, :] * D + do[:, None], o, mask=(a_c >= 0.0)[None, :])

    @gluon.jit
    def _qsa_pool_union_ws(
        Q,
        k_desc,
        v_desc,
        TS,
        TM,
        NTOK,
        NINV,
        M_OUT,
        L_OUT,
        ACC_OUT,
        qk_scale,
        Q_STRIDE,
        SPLITS,
        H: gl.constexpr,
        D: gl.constexpr,
        GQ: gl.constexpr,
        QP: gl.constexpr,
        W: gl.constexpr,
        NT: gl.constexpr,
        RESCALE: gl.constexpr,
        USE_PDL: gl.constexpr,
        NSK: gl.constexpr,  # FP8 K ring stages (32 KB each)
        NSV: gl.constexpr,  # FP8 V ring stages (32 KB each)
        NBV: gl.constexpr,  # BF16 V stages (64 KB each)
    ):
        BN: gl.constexpr = 128  # tokens per tile: the MMA's M
        LM: gl.constexpr = 128  # rows of the row-sum MMA (ones from tensor memory)
        KC: gl.constexpr = 128  # columns converted per step
        OC: gl.constexpr = 16  # O^T columns per TMEM load in the rescale and epilogue

        # Shared and tensor memory and barriers first: none of it reads the previous kernels' outputs.
        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NSK, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NSV, BN // 2, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN // 2, D],
                                       gl.NVMMASharedLayout.get_default_for([BN // 2, D], gl.bfloat16))
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, QP], gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16))
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))

        k8_ready = gl.allocate_shared_memory(gl.int64, [NSK, 1], mbarrier.MBarrierLayout())
        k8_empty = gl.allocate_shared_memory(gl.int64, [NSK, 1], mbarrier.MBarrierLayout())
        v8_ready = gl.allocate_shared_memory(gl.int64, [NSV, 1], mbarrier.MBarrierLayout())
        v8_empty = gl.allocate_shared_memory(gl.int64, [NSV, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NSK):
            mbarrier.init(k8_ready.index(i), count=1)
            mbarrier.init(k8_empty.index(i), count=1)
        for i in gl.static_range(NSV):
            mbarrier.init(v8_ready.index(i), count=1)
            mbarrier.init(v8_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        mbarrier.init(p_ready.index(0), count=1)
        mbarrier.init(p_free.index(0), count=1)
        for i in gl.static_range(2):
            mbarrier.init(s_ready.index(i), count=1)
        # TMEM columns: K 128 (BF16 packed), S^T 2 x 64, O^T 2 x 64, L 64
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        s_tmem = allocate_tensor_memory(gl.float32, [2, BN, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        o_tmem = allocate_tensor_memory(gl.float32, [D, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        l_tmem = allocate_tensor_memory(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1))
        ones_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        ones_tmem = allocate_tensor_memory(gl.bfloat16, [LM, BN], ones_tl)
        ones_tmem.store(gl.full([LM, BN], 1.0, gl.bfloat16,
                                _tmem_reg_layout(gl.bfloat16, [LM, BN], ones_tl, [LM, BN], gl.num_warps())))

        if USE_PDL:
            triton.language.extra.cuda.gdc_wait()
        r = gl.program_id(0)
        head = gl.program_id(1)
        split = gl.program_id(2)
        ntok = gl.load(NTOK + r)
        chunk = gl.cdiv(gl.cdiv(ntok, SPLITS), BN) * BN
        start = split * chunk
        end = gl.minimum(start + chunk, ntok)
        n_tiles = gl.where(end > start, (end - start + BN - 1) // BN, 0)

        # Q: the request's W rows x GQ heads of this kv head, padded to QP rows, loaded once
        q_ld: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
        gq_ = gl.arange(0, QP, gl.SliceLayout(1, q_ld))
        dq = gl.arange(0, D, gl.SliceLayout(0, q_ld))
        jq = gq_ // GQ
        qrow = r * W + jq
        q = gl.load(
            Q + qrow.to(gl.int64)[:, None] * Q_STRIDE + (head * GQ + gq_ % GQ)[:, None] * D + dq[None, :],
            mask=(jq < W)[:, None],
            other=0.0,
        )
        q_smem.store(q)
        fence_async_shared()

        gl.warp_specialize(
            [
                (_ws_softmax, (s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM, NINV, M_OUT,
                               L_OUT, ACC_OUT, qk_scale, r, head, split, start, end, n_tiles, SPLITS, H, D, GQ, QP, W,
                               NT, BN, OC, LM, RESCALE)),
                (_ws_convert, (k8, v8, k_tmem, vb, k8_ready, k8_empty, v8_ready, v8_empty, k_ready, k_empty, v_ready,
                               v_empty, n_tiles, BN, D, NSK, NSV, NBV, KC)),
                (_ws_load, (k_desc, v_desc, TS, TM, k8, v8, k8_ready, k8_empty, v8_ready, v8_empty, r, head, start,
                            end, n_tiles, NT, D, BN, NSK, NSV)),
                (_ws_mma, (k_tmem, q_smem, vb, p_smem, ones_tmem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                           v_empty, s_ready, p_ready, p_free, n_tiles, NBV)),
            ],
            [4, 4, 1],
            # registers per thread; the 4 softmax warps take what is left of 16 warps x 128
            [112, 56, 56],
        )


_DESC_CACHE: dict = {}
def _pool_desc(cache):
    """The pool as [slots, H * D] FP8 with gather4 rows of D bytes; built once per pool."""
    key = (cache.data_ptr(), tuple(cache.shape))
    desc = _DESC_CACHE.get(key)
    if desc is None:
        slots, kv_heads, dim = cache.shape
        layout = gl.NVMMASharedLayout.get_default_for([128, dim], gl.float8e4nv)
        desc = TensorDescriptor.from_tensor(cache.view(slots, kv_heads * dim), [1, dim], layout)
        _DESC_CACHE[key] = desc
    return desc


def union_ws_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
                    splits=None, pdl=False):
    """The warp-specialized kernel 2 and kernel 3 (merge) over kernel U's lists; writes out [rows, QH * D]."""
    rows = q3.shape[0]
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    qh = q3.shape[1]
    gq = qh // kv_heads
    qp = 64
    if splits is None:
        splits = choose_ws_splits(requests, kv_heads, _num_sms(q3.device))
    nparts = requests * kv_heads * splits
    dev = q3.device
    m_buf = torch.empty(nparts * qp, dtype=torch.float32, device=dev)
    l_buf = torch.empty(nparts * qp, dtype=torch.float32, device=dev)
    acc_buf = torch.empty(nparts * qp * dim, dtype=torch.float32, device=dev)
    stages = ws_stages(dev)
    try:
        LAST_KERNEL["union_ws"] = _launch_ws(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
                                             scale, splits, kv_heads, dim, gq, qp, width, nt, pdl, requests, stages)
    except triton.runtime.errors.OutOfResources:
        if STAGES is not None or stages == (1, 2, 2):
            raise
        # compile-time refusal (nothing launched): the auto ring overran shared memory with the compiler's scratch
        _STAGES_REFUSED.setdefault(dev.index or 0, set()).add(stages)
        logger.warning("SGLANG_QSA_FP8_POOL_VERIFY_WS: stages %s exceed shared memory; using %s", stages, ws_stages(dev))
        LAST_KERNEL["union_ws"] = _launch_ws(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
                                             scale, splits, kv_heads, dim, gq, qp, width, nt, pdl, requests,
                                             ws_stages(dev))
    sb = min(16, triton.next_power_of_2(splits))
    union._qsa_pool_union_merge[(rows * qh,)](
        m_buf, l_buf, acc_buf, out, out.stride(0), kv_heads, dim, gq, qp, width, splits, sb, True,
        num_warps=2, launch_pdl=True,
    )
    return out


def _launch_ws(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf, scale, splits, kv_heads,
               dim, gq, qp, width, nt, pdl, requests, stages):
    return _qsa_pool_union_ws[(requests, kv_heads, splits)](
        q3,
        _pool_desc(k_cache),
        _pool_desc(v_cache),
        tok_slots,
        tok_masks,
        ntok,
        ninv,
        m_buf,
        l_buf,
        acc_buf,
        float(scale) * LOG2E,
        q3.stride(0),
        splits,
        kv_heads,
        dim,
        gq,
        qp,
        width,
        nt,
        RESCALE_LOG2,
        bool(pdl),
        *stages,
        num_warps=4,
        maxnreg=128,
        **({"launch_pdl": True} if pdl else {}),
    )


# L38: SGLANG_Q38_QSA_TRT_VERIFY=1 serves the verify with TRT-LLM's grouped e4m3 kernel (qsa_paged_sparse_gqa_fp8_verify,
# vendored as l38_trtllm on PYTHONPATH): the token union built in shared memory from per-row bitmaps, so kernel U and
# the merge (one-wave plans) go away; kernel 1 (new K/V write) stays. Our pool is viewed as [pages, kv heads, page, dim].
_TRT_VERIFY = _env_flag("SGLANG_Q38_QSA_TRT_VERIFY")
_TRT_PAGE = _env_num("SGLANG_Q38_QSA_TRT_VERIFY_PAGE", 64, int)
# TRT's wide plan holds 4 rows' bitmaps only up to 262016 tokens a table row (its engine's max_seq_len); our
# req_to_token rows are wider (>= 262144), so the table is cut there: a request past it would lose its tail.
_TRT_MAX_TOKENS = _env_num("SGLANG_Q38_QSA_TRT_VERIFY_MAX_TOKENS", 262016, int)
_TRT_COLS: dict = {}
_TRT_LOGGED: set = set()
if _TRT_VERIFY:
    from sglang.kernels.ops.trtllm_cute import qsa_paged_sparse_gqa_fp8_verify as _trt_v
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices as _trt_expand


# L51: SGLANG_Q38_QSA_TRT_VERIFY_GLUE=1 builds the block table, request rows and column grid once per verify forward
# (they are the same for every QSA layer) instead of once per layer, drops the no-op .long() casts the Triton
# expand does not need, and returns TRT's output without the copy into a scratch `out` the caller did not pass.
# A forward is detected by the layer that built an entry seeing it again (layers run in a fixed order).
_L51_GLUE = _env_flag("SGLANG_Q38_QSA_TRT_VERIFY_GLUE")
_L51_TABLES: dict = {}
_L51_LOGGED: set = set()
_L51_KEEP: list = []  # tables built under capture: a graph reads them, so they are never freed
# SGLANG_Q38_QSA_BLOCK_TABLE_CACHE (default off): the verify block table + row index in one Triton launch (l44_btable.py),
# bitwise equal to the torch gather // page above; replaces ~7 small launches per verify forward.
_L44_BTABLE = _env_flag("SGLANG_Q38_QSA_BLOCK_TABLE_CACHE")
_L44_BTABLE_LOGGED: set = set()
if _L44_BTABLE:
    from sglang.srt.layers.attention.qsa.block_table_cache import btable as _l44_btable


def _trt_verify_tables(k_cache, req_to_token, row_requests, rows, width, page, device):
    key = (device, req_to_token.data_ptr(), req_to_token.shape[1], row_requests.data_ptr(), rows, width, page)
    ent = _L51_TABLES.get(key)
    kp = k_cache.data_ptr()
    if ent is None or ent[0] == kp:
        cols = _TRT_COLS.get((device, req_to_token.shape[1]))
        if cols is None:
            cols = _TRT_COLS[(device, req_to_token.shape[1])] = torch.arange(
                0, min(req_to_token.shape[1], _TRT_MAX_TOKENS), page, device=device)
        if _L44_BTABLE and req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1 \
                and row_requests.shape[0] == rows and rows % width == 0:
            table, ridx = _l44_btable(req_to_token, row_requests, rows, width, page, _TRT_MAX_TOKENS)
            if rows not in _L44_BTABLE_LOGGED:
                _L44_BTABLE_LOGGED.add(rows)
                logger.info("L44_BTABLE_ENGAGED rows=%d", rows)
        else:
            reqs = row_requests[::width].long()
            table = (req_to_token[reqs[:, None], cols[None, :]] // page).contiguous()
            ridx = torch.arange(rows // width, device=device, dtype=torch.int32).repeat_interleave(width)
        owner = kp if ent is None else ent[0]
        ent = _L51_TABLES[key] = (owner, table, ridx)
        if torch.cuda.is_current_stream_capturing():
            _L51_KEEP.append(ent)
    return ent[1], ent[2]


# QSAF3 (12-15): SGLANG_Q38_QSAF_TRT_BLKSEL (default 0) skips the token expansion launch: TRT's grouped kernel builds
# each request's union straight from the top-k's [rows, 512] block ids (same token sets, so the same union, tiles and
# output, bitwise). 1: the union after the PDL wait; 2: the first pass's union + resolve before it, only where the
# caller's new-K/V write is the launch in front (`kv_written`). Needs the L51 glue and int32 positions / lengths.
_BLKSEL = int(os.environ.get("SGLANG_Q38_QSAF_TRT_BLKSEL", "0") or 0)
_BLKSEL_LOGGED: set = set()


def _trt_verify(q3, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens, query_positions, width,
                scale, ratio, out, kv_written=False, gate=None):
    rows, (kv_heads, dim), page = q3.shape[0], k_cache.shape[1:], _TRT_PAGE
    npages = k_cache.shape[0] // page
    kc = k_cache[: npages * page].view(npages, page, kv_heads, dim).permute(0, 2, 1, 3)
    vc = v_cache[: npages * page].view(npages, page, kv_heads, dim).permute(0, 2, 1, 3)
    if (_BLKSEL and _L51_GLUE and ratio == 4 and block_indices.dtype == torch.int32 and block_indices.is_contiguous()
            and query_positions.dtype == sequence_lens.dtype == torch.int32
            and query_positions.is_contiguous() and sequence_lens.is_contiguous()):
        table, ridx = _trt_verify_tables(k_cache, req_to_token, row_requests, rows, width, page, q3.device)
        ib = block_indices.shape[1]
        if not _trt_v.takes_grouped(q3, kc, table, block_indices, page, width, width=ib * ratio + ratio - 1):
            return None
        pre = _BLKSEL >= 2 and kv_written
        bm = _verify_topk.bitmap_for(block_indices) if _verify_topk._QSAV6_BM else None
        if (rows, pre, bm is not None) not in _BLKSEL_LOGGED:
            _BLKSEL_LOGGED.add((rows, pre, bm is not None))
            logger.info("QSAF3 BLKSEL engaged rows=%d width=%d requests=%d pre_wait=%s qsav6_bm=%s", rows, width,
                        rows // width, pre, bm is not None)
        res = _trt_v.fp8_sparse_gqa_verify_grouped(q3, kc, vc, table, block_indices, ridx, page, scale, width,
                                                   output_gate=gate, block_positions=query_positions,
                                                   block_lengths=sequence_lens, block_ratio=ratio, pre_wait=pre,
                                                   block_bitmap=bm)
        if out is None:
            return res.view(rows, -1)
        out.copy_(res.view(rows, -1))
        return out
    if _L51_GLUE:
        table, ridx = _trt_verify_tables(k_cache, req_to_token, row_requests, rows, width, page, q3.device)
        sel = _trt_expand(block_indices, query_positions, sequence_lens, compress_ratio=ratio,
                          token_topk=block_indices.shape[1] * ratio)
        if rows not in _L51_LOGGED:
            _L51_LOGGED.add(rows)
            logger.info("L51 TRT glue engaged rows=%d width=%d", rows, width)
    else:
        key = (q3.device, req_to_token.shape[1])
        cols = _TRT_COLS.get(key)
        if cols is None:
            cols = _TRT_COLS[key] = torch.arange(0, min(req_to_token.shape[1], _TRT_MAX_TOKENS), page, device=q3.device)
        reqs = row_requests[::width].long()
        table = (req_to_token[reqs[:, None], cols[None, :]] // page).contiguous()
        ridx = torch.arange(rows // width, device=q3.device, dtype=torch.int32).repeat_interleave(width)
        sel = _trt_expand(block_indices, query_positions.long(), sequence_lens.long(), compress_ratio=ratio,
                          token_topk=block_indices.shape[1] * ratio).to(torch.int32).contiguous()
    if not _trt_v.takes_grouped(q3, kc, table, sel, page, width):
        return None
    if rows not in _TRT_LOGGED:
        _TRT_LOGGED.add(rows)
        logger.info("L38 TRT grouped verify engaged rows=%d width=%d requests=%d plan=%s", rows, width, rows // width,
                    _trt_v.plan_launch(rows // width, kv_heads, sel.shape[1], _num_sms(q3.device)))
    res = _trt_v.fp8_sparse_gqa_verify_grouped(q3, kc, vc, table, sel, ridx, page, scale, width, output_gate=gate)
    if out is None:
        return res.view(rows, -1)
    out.copy_(res.view(rows, -1))
    return out


def qsa_pool_union_decode_ws(
    q,
    k_cache,
    v_cache,
    k_new,
    v_new,
    loc,
    req_to_token,
    row_requests,
    block_indices,
    sequence_lens,
    query_positions,
    width,
    scale,
    ratio=4,
    out=None,
    pdl=True,
    write_new_kv=True,
    **launch,
):
    """union.qsa_pool_union_decode with kernel 2 warp-specialized; the same arguments and result.

    Shapes the kernel does not serve (see supported) take union.qsa_pool_union_decode unchanged, with
    ``launch`` (union.LAUNCH) as its launch config."""
    served = supported(q, k_cache, width)
    _log_engaged(block_indices.shape[0], width, k_cache.shape[1], q.device, served)
    if not served:
        return union.qsa_pool_union_decode(
            q, k_cache, v_cache, k_new, v_new, loc, req_to_token, row_requests, block_indices, sequence_lens,
            query_positions, width, scale, ratio=ratio, out=out, pdl=pdl, write_new_kv=write_new_kv, **launch,
        )
    rows, ib = block_indices.shape
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    q3 = q.view(rows, -1, dim)
    qh = q3.shape[1]
    assert rows % width == 0
    assert q3.stride(2) == 1 and q3.stride(1) == dim
    if write_new_kv:
        assert k_new.stride(-1) == 1 and k_new.shape[-1] * k_new.shape[-2] == kv_heads * dim
        assert k_new.dtype == v_new.dtype == k_cache.dtype == v_cache.dtype or (
            FUSED_FP8_KV_WRITE and k_new.dtype == v_new.dtype == torch.bfloat16 and k_cache.dtype == v_cache.dtype
        )
    out_given = out is not None
    if out is None:
        out = torch.empty(rows, qh * dim, dtype=q.dtype, device=q.device)
    if rows == 0:
        return out
    requests = rows // width
    nb, tb, nt = union.union_buffers(rows, width, ib, ratio)
    dev = q.device
    tok_slots = torch.empty(requests * nt, dtype=torch.int32, device=dev)
    tok_masks = torch.empty(requests * nt, dtype=torch.int32, device=dev)
    scratch = torch.empty(requests * nb, dtype=torch.int32, device=dev)
    ntok = torch.empty(requests, dtype=torch.int32, device=dev)
    ninv = torch.empty(rows, dtype=torch.int32, device=dev)
    pdl_kw = {"launch_pdl": True} if pdl else {}
    if write_new_kv:
        nk = k_new.reshape(rows, kv_heads * dim) if k_new.dim() == 3 else k_new
        nv = v_new.reshape(rows, kv_heads * dim) if v_new.dim() == 3 else v_new
        if nk.dtype != k_cache.dtype:  # SGLANG_QSA_FUSED_FP8_KV_WRITE: BF16 rows, cast in the write
            write_new_kv_e4m3(k_cache, v_cache, nk, nv, loc, rows, kv_heads, dim, pdl, pdl_kw)
        else:
            _qsa_write_new_kv[(rows, kv_heads)](
                k_cache, v_cache, nk, nv, loc, nk.stride(0), nv.stride(0), kv_heads, dim, pdl, num_warps=1, **pdl_kw
            )
    if _TRT_VERIFY:
        res = _trt_verify(q3, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens,
                          query_positions, width, scale, ratio, out if (out_given or not _L51_GLUE) else None)
        if res is not None:
            return res
    union._qsa_union_tokens[(requests,)](
        block_indices,
        block_indices.stride(0),
        sequence_lens,
        query_positions,
        loc,
        req_to_token,
        req_to_token.stride(0),
        row_requests,
        tok_slots,
        tok_masks,
        ntok,
        ninv,
        scratch,
        ib,
        width,
        ratio,
        nb,
        nt,
        tb,
        pdl,
        # kernel U's warps: union.UNION_WARPS where that knob exists (the H452 rider), else kernel U's 8
        num_warps=union.__dict__.get("UNION_WARPS", 8),
        **pdl_kw,
    )
    return union_ws_attend(
        q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
        splits=SPLITS, pdl=pdl and PDL,
    )
