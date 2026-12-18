"""Warp-specialized FP8 pool-union verify attention (Gluon, tcgen05): kernel 2 of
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

import logging
import os

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.qsa import pool_union_decode as union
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
# Conditional-rescale threshold (log2): O and L are rescaled only when a q row's max grows by more than this, so
# P <= 2^RESCALE_LOG2. 8 (FA4's) makes the rescale (wait for PV, TMEM round trip of O) frequent at realistic
# score spreads; P is BF16 and O, L accumulate in FP32, so up to ~100 cannot
# overflow (|P V| <= 2^T * 448 per token, <= 2^14 tokens). SGLANG_QSA_K21B_WS_RESCALE_LOG2 (64 suggested); the math is
# the same, P's rounding follows the stale max.
RESCALE_LOG2 = _env_num("SGLANG_QSA_K21B_WS_RESCALE_LOG2", 8.0, float)
# Split count by batch, "min_requests:splits,..." (tuned on VR200 with real verify top-k): the row with the
# largest min_requests <= requests applies; no row (or unset) keeps SPLITS / choose_ws_splits.
_SPLITS_BY_REQ = sorted(
    (int(a), int(b))
    for a, b in (kv.split(":") for kv in os.environ.get("SGLANG_QSA_K6_WS_SPLITS_BY_REQ", "").split(",") if kv)
)


def _splits_for(requests):
    pick = SPLITS
    for lo, sp in _SPLITS_BY_REQ:
        if requests >= lo:
            pick = sp
    return pick


# Kernel 2 as _qsa_pool_union_ws2 (softmax on the W x GQ valid q columns only, P^T in WS2_NP buffers);
# same partials bit for bit. Off by default.
WS2 = _env_flag("SGLANG_QSA_K6C_WS2")
WS2_NP = _env_num("SGLANG_QSA_K6C_WS2_NP", 2, int)
WS2_NBV = _env_num("SGLANG_QSA_K6C_WS2_NBV", 2, int)
# Kernel 2 as _qsa_pool_union_ws3 (K converted a tile ahead of V, K / V FP8 rings, Q loaded in the softmax
# partition); same partials bit for bit. Off by default; wins over WS2 when both are set.
WS3 = _env_flag("SGLANG_QSA_K6C_WS3")
WS3_NS = _env_num("SGLANG_QSA_K6C_WS3_NS", 2, int)
WS3_NBV = _env_num("SGLANG_QSA_K6C_WS3_NBV", 2, int)
# Kernel 2 as _qsa_pool_union_ws4 (one balanced wave: request r gets max(1, ceil(tiles_r / T)) CTAs per kv
# head, T the smallest cap that fits one CTA per SM; merge over each item's slots). Applies while kv_heads x requests
# <= SMs (the split grid serves larger batches). Off by default; wins over WS3 / WS2 when set.
WS4 = _env_flag("SGLANG_QSA_K6C_WS4")
WS4_PIPE = _env_num("SGLANG_QSA_K6C_WS4_PIPE", 1, int)  # 1: ws's load / convert, 3: ws3's
# Past one wave (kv_heads x requests > SMs, B > 106 on VR200) ws4 on a grid of WS4_WAVES x SMs balanced
# segments instead of the split grid (0: off). Merge order only, like ws4 itself.
WS4_WAVES = _env_num("SGLANG_QSA_K21_WS4_WAVES", 0, int)
# ws4's loader. 0: TMA gather4; 1: cp.async (16 bytes a thread) into the same swizzled FP8 staging,
# no TMA messages (a 256-byte row is two 512-byte gather4 messages under the 128-byte swizzle). Same bytes, same math.
WS4_LOADER = _env_num("SGLANG_QSA_K21B_WS4_LOADER", 0, int)
# ws4 -> ws5 (two P^T buffers, ws4's PIPE 1 load / convert); bit-identical to ws4.
WS5 = _env_flag("SGLANG_QSA_K21B_WS5")

_LOGGED_ROWS: set = set()

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_commit,
        tcgen05_mma,
        tensor_memory_descriptor_type,
        tma,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _GLUON = True
except Exception:  # a Triton without Gluon's Blackwell API: kernel 2 serves
    _GLUON = False
try:
    from triton.experimental.gluon.language.nvidia.ampere import async_copy as _ac
except Exception:  # no cp.async in this Gluon: ws4 keeps the TMA gather
    _ac = None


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
    at most 4. Measured fastest on VR200 (212 SMs) at 44-64 requests: 2 at 44-48, 1 at 57-64."""
    pairs = max(1, requests * kv_heads)
    return max(1, min(4, sms // pairs))


def _log_engaged(rows: int, width: int, kv_heads: int, device, served: bool) -> None:
    """One line per verify row count, printed at graph capture (the runner's engagement check)."""
    if rows in _LOGGED_ROWS:
        return
    _LOGGED_ROWS.add(rows)
    requests = rows // width
    if served:
        logger.info(
            "SGLANG_QSA_FP8_POOL_VERIFY_WS engaged rows=%d width=%d requests=%d splits=%d pdl=%d",
            rows,
            width,
            requests,
            _splits_for(requests) or choose_ws_splits(requests, kv_heads, _num_sms(device)),
            int(PDL),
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
    def _ws_load(k_desc, v_desc, TS, TM, k8, v8, f8_ready, f8_empty, r, head, start, end, n_tiles,
                 NT: gl.constexpr, D: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr):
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
        for i in range(n_tiles):
            s = i % NS
            cur_a = ra
            cur_b = rb
            t = start + (i + 1) * BN + gl.arange(0, HB, flat)
            ra = _ws_rows(TS, TM, base, t, end, oob)
            rb = _ws_rows(TS, TM, base, t + HB, end, oob)
            mbarrier.wait(f8_empty.index(s), ((i // NS) & 1) ^ 1)
            bar = f8_ready.index(s)
            mbarrier.expect(bar, 2 * BN * k_desc.block_type.nbytes)
            # half tiles keep the offsets, replicated in every lane, within the loader's registers
            rows = gl.convert_layout(cur_a, rows_layout)
            tma.async_gather(k_desc, rows, col, bar, k8.index(s).slice(0, HB))
            tma.async_gather(v_desc, rows, col, bar, v8.index(s).slice(0, HB))
            rows = gl.convert_layout(cur_b, rows_layout)
            tma.async_gather(k_desc, rows, col, bar, k8.index(s).slice(HB, HB))
            tma.async_gather(v_desc, rows, col, bar, v8.index(s).slice(HB, HB))

    @gluon.jit
    def _ca_rows(TS, TM, base, t, end):
        # pool row of each listed token and whether to copy it (tokens no row attends and the tail read zeros)
        tin = t < end
        tm = gl.load(TM + base + t, mask=tin, other=0)
        slot = gl.load(TS + base + t, mask=tin, other=0)
        return slot, tin & (tm != 0)

    @gluon.jit
    def _ca_load(KP, VP, TS, TM, k8, v8, f8_ready, f8_empty, r, head, start, end, n_tiles,
                 NT: gl.constexpr, D: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr, ROWB: gl.constexpr):
        # cp.async gather of the tile's FP8 K and V rows (16 bytes a thread, 16 threads a 256-byte row) into
        # the swizzled staging _ws_load's TMA writes; masked rows are zero-filled (src-size 0), as TMA's
        # out-of-bounds rows. Every loader thread arrives (noinc) on f8_ready once its copies have landed.
        HB: gl.constexpr = BN // 2
        lay: gl.constexpr = gl.BlockedLayout([1, 16], [2, 16], [gl.num_warps(), 1], [1, 0])
        rows = gl.arange(0, HB, gl.SliceLayout(1, lay))
        cols = gl.arange(0, D, gl.SliceLayout(0, lay))
        base = r.to(gl.int64) * NT
        hd = head * D
        for i in range(n_tiles):
            s = i % NS
            t0 = start + i * BN
            sa, ma = _ca_rows(TS, TM, base, t0 + rows, end)
            sb, mb = _ca_rows(TS, TM, base, t0 + HB + rows, end)
            oa = (sa.to(gl.int64) * ROWB + hd)[:, None] + cols[None, :]
            ob = (sb.to(gl.int64) * ROWB + hd)[:, None] + cols[None, :]
            fa = ma[:, None] & (cols[None, :] < D)
            fb = mb[:, None] & (cols[None, :] < D)
            mbarrier.wait(f8_empty.index(s), ((i // NS) & 1) ^ 1)
            _ac.async_copy_global_to_shared(k8.index(s).slice(0, HB), KP + oa, mask=fa)
            _ac.async_copy_global_to_shared(k8.index(s).slice(HB, HB), KP + ob, mask=fb)
            _ac.async_copy_global_to_shared(v8.index(s).slice(0, HB), VP + oa, mask=fa)
            _ac.async_copy_global_to_shared(v8.index(s).slice(HB, HB), VP + ob, mask=fb)
            _ac.mbarrier_arrive(f8_ready.index(s), increment_count=False)

    @gluon.jit
    def _ws_convert(k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                    BN: gl.constexpr, D: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr, KC: gl.constexpr):
        # One token row per thread: the layout TMEM stores take, and conflict-free on the swizzled rows.
        k_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        row_reg: gl.constexpr = _tmem_reg_layout(gl.bfloat16, [BN, KC], k_tl, [BN, D], gl.num_warps())
        for i in range(n_tiles):
            s = i % NS
            bv = i % NBV
            mbarrier.wait(f8_ready.index(s), (i // NS) & 1)
            # one K buffer: tile i's K overwrites tile i - 1's once its QK completed
            mbarrier.wait(k_empty.index(0), (i & 1) ^ 1)
            for c in gl.static_range(D // KC):
                x = k8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
                k_tmem.slice(c * KC, KC).store(x.to(gl.bfloat16))
            mbarrier.arrive(k_ready.index(0))
            mbarrier.wait(v_empty.index(bv), ((i // NBV) & 1) ^ 1)
            for c in gl.static_range(D // KC):
                y = v8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
                vb.index(bv).slice(c * KC, KC, dim=1).store(y.to(gl.bfloat16))
            # order the generic-proxy shared reads/writes with the TMA refill and the MMA reads
            fence_async_shared()
            mbarrier.arrive(f8_empty.index(s))
            mbarrier.arrive(v_ready.index(bv))

    @gluon.jit
    def _ws_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, j, NBV: gl.constexpr):
        bv = j % NBV
        mbarrier.wait(v_ready.index(bv), (j // NBV) & 1)
        mbarrier.wait(p_ready.index(0), j & 1)
        # O^T [D, QP] += V^T [D, BN] @ P^T [BN, QP]
        tcgen05_mma(vb.index(bv).permute((1, 0)), p_smem, o_tmem, use_acc=j > 0)
        # row sums on the tensor core: every row of L [LM, QP] += ones [LM, BN] @ P^T, P^T's column sums
        tcgen05_mma(ones_smem, p_smem, l_tmem, use_acc=j > 0, mbarriers=[p_free.index(0), v_empty.index(bv)])

    @gluon.jit
    def _ws_mma(k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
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
                _ws_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, i - 1, NBV)
        if n_tiles > 0:
            _ws_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, n_tiles - 1, NBV)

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
                    l_tmem.store(l_tmem.load(l_layout) * gl.convert_layout(alpha, gl.SliceLayout(0, l_layout))[None, :])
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
            l_i = gl.convert_layout(gl.max(l_tmem.load(l_layout), 0), q_l)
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
    ):
        BN: gl.constexpr = 128  # tokens per tile: the MMA's M
        NS: gl.constexpr = 2  # FP8 K+V ring stages (64 KB each)
        NBV: gl.constexpr = 2  # BF16 V stages (64 KB each)
        LM: gl.constexpr = 64  # rows of the row-sum MMA
        KC: gl.constexpr = 128  # columns converted per step
        OC: gl.constexpr = 16  # O^T columns per TMEM load in the rescale and epilogue

        # Shared and tensor memory and barriers first: none of it reads the previous kernels' outputs.
        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, QP], gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16))
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )

        f8_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        f8_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            mbarrier.init(f8_ready.index(i), count=1)
            mbarrier.init(f8_empty.index(i), count=1)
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
                (_ws_convert, (k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                               BN, D, NS, NBV, KC)),
                (_ws_load, (k_desc, v_desc, TS, TM, k8, v8, f8_ready, f8_empty, r, head, start, end, n_tiles, NT,
                            D, BN, NS)),
                (_ws_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                           v_empty, s_ready, p_ready, p_free, n_tiles, NBV)),
            ],
            [4, 4, 1],
            # registers per thread; the 4 softmax warps take what is left of 16 warps x 128
            [112, 56, 56],
        )

    # ---- ws2 = the union-ws kernel with the softmax on the W x GQ valid q columns only ----
    # S^T, P^T, Q, O^T and L are split into a QA = 32-column part A and a QB-column part B (QB = W x GQ - 32: 16 at
    # W 4 x GQ 12), so the softmax partition (the pipeline's slowest stage) loads, masks, exponentiates and stores
    # 48 columns instead of 64. P^T has NP buffers, so a tile's P store does not wait for the previous tile's PV.
    # Per-column math is _qsa_pool_union_ws's, so the partials (and the merged output) are bit-identical.

    @gluon.jit
    def _w2_pv(vb, pa_s, pb_s, ones_smem, oa_t, ob_t, la_t, lb_t, v_ready, v_empty, p_ready, p_free, j,
               NBV: gl.constexpr, NP: gl.constexpr):
        bv = j % NBV
        pb = j % NP
        mbarrier.wait(v_ready.index(bv), (j // NBV) & 1)
        mbarrier.wait(p_ready.index(pb), (j // NP) & 1)
        vt = vb.index(bv).permute((1, 0))
        tcgen05_mma(vt, pa_s.index(pb), oa_t, use_acc=j > 0)
        tcgen05_mma(vt, pb_s.index(pb), ob_t, use_acc=j > 0)
        tcgen05_mma(ones_smem, pa_s.index(pb), la_t, use_acc=j > 0)
        tcgen05_mma(ones_smem, pb_s.index(pb), lb_t, use_acc=j > 0, mbarriers=[p_free.index(pb), v_empty.index(bv)])

    @gluon.jit
    def _w2_mma(k_tmem, qa_s, qb_s, vb, pa_s, pb_s, ones_smem, sa_t, sb_t, oa_t, ob_t, la_t, lb_t, k_ready, k_empty,
                v_ready, v_empty, s_ready, p_ready, p_free, n_tiles, NBV: gl.constexpr, NP: gl.constexpr):
        # as _ws_mma: QK of tile i before PV of tile i - 1; S buffer i % 2 last held tile i - 2, whose P this warp
        # waited for before PV of tile i - 2
        for i in range(n_tiles):
            b = i % 2
            mbarrier.wait(k_ready.index(0), i & 1)
            tcgen05_mma(k_tmem, qa_s.permute((1, 0)), sa_t.index(b), use_acc=False)
            tcgen05_mma(k_tmem, qb_s.permute((1, 0)), sb_t.index(b), use_acc=False,
                        mbarriers=[s_ready.index(b), k_empty.index(0)])
            if i > 0:
                _w2_pv(vb, pa_s, pb_s, ones_smem, oa_t, ob_t, la_t, lb_t, v_ready, v_empty, p_ready, p_free, i - 1,
                       NBV, NP)
        if n_tiles > 0:
            _w2_pv(vb, pa_s, pb_s, ones_smem, oa_t, ob_t, la_t, lb_t, v_ready, v_empty, p_ready, p_free, n_tiles - 1,
                   NBV, NP)

    @gluon.jit
    def _w2_scale_o(o_t, a_smem, alpha, C0: gl.constexpr, QC: gl.constexpr, OC: gl.constexpr,
                    o_layout: gl.constexpr):
        a_smem.slice(C0, QC).store(alpha)
        for c in gl.static_range(QC // OC):
            o_ref = o_t.slice(c * OC, OC)
            a_c = a_smem.slice(C0 + c * OC, OC).load(gl.SliceLayout(0, o_layout))
            o_ref.store(o_ref.load(o_layout) * a_c[None, :])

    @gluon.jit
    def _w2_epi(o_t, a_smem, m_i, l_i, g, NINV, M_OUT, L_OUT, ACC_OUT, r, split, part, n_tiles,
                W: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, D: gl.constexpr, C0: gl.constexpr,
                QC: gl.constexpr, OC: gl.constexpr, o_layout: gl.constexpr):
        # _ws_softmax's epilogue on columns C0 .. C0 + QC
        jq = g // GQ
        qv = jq < W
        ninv = gl.load(NINV + r * W + jq, mask=qv & (split == 0), other=0).to(gl.float32)
        has = ninv > 0
        m_fin = gl.where(has, gl.maximum(m_i, 0.0), m_i)
        m_safe = gl.where(m_fin == float("-inf"), 0.0, m_fin)
        alpha = gl.exp2(m_i - m_safe)
        l_i = l_i * alpha + gl.where(has, ninv * gl.exp2(0.0 - m_safe), 0.0)
        m_i = m_fin
        gl.store(M_OUT + part * QP + g, m_i, mask=qv)
        gl.store(L_OUT + part * QP + g, l_i, mask=qv)
        a_smem.slice(C0, QC).store(gl.where(qv & (m_i > float("-inf")), alpha, -1.0))
        acc_base = ACC_OUT + part.to(gl.int64) * (QP * D)
        do = gl.arange(0, D, gl.SliceLayout(1, o_layout))
        for c in gl.static_range(QC // OC):
            a_c = a_smem.slice(C0 + c * OC, OC).load(gl.SliceLayout(0, o_layout))
            go = C0 + c * OC + gl.arange(0, OC, gl.SliceLayout(0, o_layout))
            if n_tiles > 0:
                o = o_t.slice(c * OC, OC).load(o_layout) * a_c[None, :]
            else:
                o = gl.zeros([D, OC], gl.float32, o_layout)
            gl.store(acc_base + go[None, :] * D + do[:, None], o, mask=(a_c >= 0.0)[None, :])

    @gluon.jit
    def _w2_softmax(sa_t, sb_t, oa_t, ob_t, la_t, lb_t, pa_s, pb_s, a_smem, s_ready, p_ready, p_free, TM, NINV,
                    M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, split, start, end, n_tiles, SPLITS,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr,
                    QA: gl.constexpr, QB: gl.constexpr, NP: gl.constexpr):
        nw: gl.constexpr = gl.num_warps()
        ta: gl.constexpr = TensorMemoryLayout((BN, QA), col_stride=1)
        tb: gl.constexpr = TensorMemoryLayout((BN, QB), col_stride=1)
        sa_l: gl.constexpr = _tmem_reg_layout(gl.float32, [BN, QA], ta, [BN, QA], nw)
        sb_l: gl.constexpr = _tmem_reg_layout(gl.float32, [BN, QB], tb, [BN, QB], nw)
        oa_l: gl.constexpr = _tmem_reg_layout(gl.float32, [D, OC], ta, [D, QA], nw)
        ob_l: gl.constexpr = _tmem_reg_layout(gl.float32, [D, OC], tb, [D, QB], nw)
        la_l: gl.constexpr = _tmem_reg_layout(gl.float32, [LM, QA], TensorMemoryLayout((LM, QA), col_stride=1),
                                              [LM, QA], nw)
        lb_l: gl.constexpr = _tmem_reg_layout(gl.float32, [LM, QB], TensorMemoryLayout((LM, QB), col_stride=1),
                                              [LM, QB], nw)
        tok_a: gl.constexpr = gl.SliceLayout(1, sa_l)
        tok_b: gl.constexpr = gl.SliceLayout(1, sb_l)
        qa_l: gl.constexpr = gl.SliceLayout(0, sa_l)
        qb_l: gl.constexpr = gl.SliceLayout(0, sb_l)
        ga = gl.arange(0, QA, qa_l)
        gb = QA + gl.arange(0, QB, qb_l)
        ja = ga // GQ
        jb = gb // GQ
        ma = gl.full([QA], float("-inf"), gl.float32, qa_l)
        mb = gl.full([QB], float("-inf"), gl.float32, qb_l)
        base = r.to(gl.int64) * NT
        lane = gl.arange(0, BN, tok_a)
        t = start + lane
        tm_next = gl.load(TM + base + t, mask=t < end, other=0)
        for i in range(n_tiles):
            b = i % 2
            tm = tm_next
            t = start + (i + 1) * BN + lane
            tm_next = gl.load(TM + base + t, mask=t < end, other=0)
            mbarrier.wait(s_ready.index(b), (i // 2) & 1)
            sa = sa_t.index(b).load(sa_l)
            sb = sb_t.index(b).load(sb_l)
            tmb = gl.convert_layout(tm, tok_b)
            sa = gl.where(((tm[:, None] >> ja[None, :]) & 1) != 0, sa * qk_scale, float("-inf"))
            sb = gl.where(((tmb[:, None] >> jb[None, :]) & 1) != 0, sb * qk_scale, float("-inf"))
            # stale running max as _ws_softmax: only a score above m + RESCALE takes the cross-lane max
            ova = gl.max((sa > (ma + RESCALE)[None, :]).to(gl.int32), 1)
            ovb = gl.max((sb > (mb + RESCALE)[None, :]).to(gl.int32), 1)
            if gl.max(ova + gl.convert_layout(ovb, tok_a), 0) > 0:
                mna = gl.maximum(ma, gl.max(sa, 0))
                mnb = gl.maximum(mb, gl.max(sb, 0))
                gra = (mna > ma + RESCALE) & (ma > float("-inf"))
                grb = (mnb > mb + RESCALE) & (mb > float("-inf"))
                if gl.max(gra.to(gl.int32), 0) + gl.max(grb.to(gl.int32), 0) > 0:
                    jp = i - 1
                    mbarrier.wait(p_free.index(jp % NP), (jp // NP) & 1)  # PV of tile i - 1 landed in O and L
                    al_a = gl.where(gra, gl.exp2(ma - mna), 1.0)
                    al_b = gl.where(grb, gl.exp2(mb - mnb), 1.0)
                    _w2_scale_o(oa_t, a_smem, al_a, 0, QA, OC, oa_l)
                    _w2_scale_o(ob_t, a_smem, al_b, QA, QB, OC, ob_l)
                    la_t.store(la_t.load(la_l) * gl.convert_layout(al_a, gl.SliceLayout(0, la_l))[None, :])
                    lb_t.store(lb_t.load(lb_l) * gl.convert_layout(al_b, gl.SliceLayout(0, lb_l))[None, :])
                ma = gl.where(gra | (ma == float("-inf")), mna, ma)
                mb = gl.where(grb | (mb == float("-inf")), mnb, mb)
            msa = gl.where(ma == float("-inf"), 0.0, ma)
            msb = gl.where(mb == float("-inf"), 0.0, mb)
            pa = gl.exp2(sa - msa[None, :])
            pb = gl.exp2(sb - msb[None, :])
            pbf = i % NP
            # P buffer i % NP is free once PV of tile i - NP completed
            mbarrier.wait(p_free.index(pbf), ((i // NP) & 1) ^ 1)
            pa_s.index(pbf).store(pa.to(gl.bfloat16))
            pb_s.index(pbf).store(pb.to(gl.bfloat16))
            fence_async_shared()
            mbarrier.arrive(p_ready.index(pbf))

        if n_tiles > 0:
            jl = n_tiles - 1
            mbarrier.wait(p_free.index(jl % NP), (jl // NP) & 1)  # the last PV (and row sums) landed in TMEM
            l_a = gl.convert_layout(gl.max(la_t.load(la_l), 0), qa_l)
            l_b = gl.convert_layout(gl.max(lb_t.load(lb_l), 0), qb_l)
        else:
            l_a = gl.zeros([QA], gl.float32, qa_l)
            l_b = gl.zeros([QB], gl.float32, qb_l)
        part = (r * H + head) * SPLITS + split
        _w2_epi(oa_t, a_smem, ma, l_a, ga, NINV, M_OUT, L_OUT, ACC_OUT, r, split, part, n_tiles, W, GQ, QP, D, 0, QA,
                OC, oa_l)
        _w2_epi(ob_t, a_smem, mb, l_b, gb, NINV, M_OUT, L_OUT, ACC_OUT, r, split, part, n_tiles, W, GQ, QP, D, QA, QB,
                OC, ob_l)

    @gluon.jit
    def _w2_load_q(Q, Q_STRIDE, qs, r, head, C0: gl.constexpr, QC: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr,
                   W: gl.constexpr):
        q_ld: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
        g = C0 + gl.arange(0, QC, gl.SliceLayout(1, q_ld))
        dq = gl.arange(0, D, gl.SliceLayout(0, q_ld))
        jq = g // GQ
        x = gl.load(
            Q + (r * W + jq).to(gl.int64)[:, None] * Q_STRIDE + (head * GQ + g % GQ)[:, None] * D + dq[None, :],
            mask=(jq < W)[:, None],
            other=0.0,
        )
        qs.store(x)

    @gluon.jit
    def _qsa_pool_union_ws2(
        Q, k_desc, v_desc, TS, TM, NTOK, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, Q_STRIDE, SPLITS,
        H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr, NT: gl.constexpr,
        RESCALE: gl.constexpr, USE_PDL: gl.constexpr, QA: gl.constexpr, QB: gl.constexpr, NP: gl.constexpr,
        NBV: gl.constexpr,
    ):
        BN: gl.constexpr = 128
        NS: gl.constexpr = 2
        LM: gl.constexpr = 64
        KC: gl.constexpr = 128
        OC: gl.constexpr = 16

        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        pa_s = gl.allocate_shared_memory(gl.bfloat16, [NP, BN, QA], gl.NVMMASharedLayout.get_default_for([BN, QA], gl.bfloat16))
        pb_s = gl.allocate_shared_memory(gl.bfloat16, [NP, BN, QB], gl.NVMMASharedLayout.get_default_for([BN, QB], gl.bfloat16))
        qa_s = gl.allocate_shared_memory(gl.bfloat16, [QA, D], gl.NVMMASharedLayout.get_default_for([QA, D], gl.bfloat16))
        qb_s = gl.allocate_shared_memory(gl.bfloat16, [QB, D], gl.NVMMASharedLayout.get_default_for([QB, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )
        f8_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        f8_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [NP, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [NP, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            mbarrier.init(f8_ready.index(i), count=1)
            mbarrier.init(f8_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        for i in gl.static_range(NP):
            mbarrier.init(p_ready.index(i), count=1)
            mbarrier.init(p_free.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        for i in gl.static_range(2):
            mbarrier.init(s_ready.index(i), count=1)
        # TMEM columns: K 128, S^T 2 x (32 + 16), O^T 2 x (32 + 16), L 32 + 16
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        sa_t = allocate_tensor_memory(gl.float32, [2, BN, QA], TensorMemoryLayout((BN, QA), col_stride=1))
        sb_t = allocate_tensor_memory(gl.float32, [2, BN, QB], TensorMemoryLayout((BN, QB), col_stride=1))
        oa_t = allocate_tensor_memory(gl.float32, [D, QA], TensorMemoryLayout((BN, QA), col_stride=1))
        ob_t = allocate_tensor_memory(gl.float32, [D, QB], TensorMemoryLayout((BN, QB), col_stride=1))
        la_t = allocate_tensor_memory(gl.float32, [LM, QA], TensorMemoryLayout((LM, QA), col_stride=1))
        lb_t = allocate_tensor_memory(gl.float32, [LM, QB], TensorMemoryLayout((LM, QB), col_stride=1))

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

        _w2_load_q(Q, Q_STRIDE, qa_s, r, head, 0, QA, D, GQ, W)
        _w2_load_q(Q, Q_STRIDE, qb_s, r, head, QA, QB, D, GQ, W)
        fence_async_shared()

        gl.warp_specialize(
            [
                (_w2_softmax, (sa_t, sb_t, oa_t, ob_t, la_t, lb_t, pa_s, pb_s, a_smem, s_ready, p_ready, p_free, TM,
                               NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, split, start, end, n_tiles, SPLITS, H, D,
                               GQ, QP, W, NT, BN, OC, LM, RESCALE, QA, QB, NP)),
                (_ws_convert, (k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                               BN, D, NS, NBV, KC)),
                (_ws_load, (k_desc, v_desc, TS, TM, k8, v8, f8_ready, f8_empty, r, head, start, end, n_tiles, NT,
                            D, BN, NS)),
                (_w2_mma, (k_tmem, qa_s, qb_s, vb, pa_s, pb_s, ones_smem, sa_t, sb_t, oa_t, ob_t, la_t, lb_t, k_ready,
                           k_empty, v_ready, v_empty, s_ready, p_ready, p_free, n_tiles, NBV, NP)),
            ],
            [4, 4, 1],
            [112, 56, 56],
        )

    # ---- ws3 = the union-ws kernel with the converter's K one tile ahead of its V ----
    # ncu: the softmax partition waits on S most of the time; the converter, the stage that gates
    # it, converted K of tile i + 1 only after V of tile i, and V of tile i waits for PV of tile i - 2, so every
    # QK sat behind the previous tiles' softmax + PV; the shared K + V FP8 stage also held K's refill back until V
    # was converted, and the Q load ran before the partitions started. ws3 gives K and V their own FP8 rings
    # (K's refill starts once K is converted), converts K of tile i + 1 before V of tile i, and loads Q in the
    # softmax partition (the MMA waits for it on q_ready) while the first gathers are in flight. Same math as
    # _qsa_pool_union_ws, so the partials are bit-identical.

    @gluon.jit
    def _w3_load(k_desc, v_desc, TS, TM, k8, v8, kf_ready, kf_empty, vf_ready, vf_empty, r, head, start, end,
                 n_tiles, NT: gl.constexpr, D: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr):
        flat: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        rows_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
        HB: gl.constexpr = BN // 2
        oob = k_desc.shape[0]
        base = r.to(gl.int64) * NT
        col = head * D
        ar = gl.arange(0, HB, flat)
        ka = _ws_rows(TS, TM, base, start + ar, end, oob)
        kb = _ws_rows(TS, TM, base, start + ar + HB, end, oob)
        if n_tiles > 0:
            mbarrier.expect(kf_ready.index(0), BN * k_desc.block_type.nbytes)
            tma.async_gather(k_desc, gl.convert_layout(ka, rows_layout), col, kf_ready.index(0), k8.index(0).slice(0, HB))
            tma.async_gather(k_desc, gl.convert_layout(kb, rows_layout), col, kf_ready.index(0), k8.index(0).slice(HB, HB))
        for i in range(n_tiles):
            va = ka
            vb_ = kb
            t = start + (i + 1) * BN + ar
            ka = _ws_rows(TS, TM, base, t, end, oob)
            kb = _ws_rows(TS, TM, base, t + HB, end, oob)
            if i + 1 < n_tiles:
                s1 = (i + 1) % NS
                mbarrier.wait(kf_empty.index(s1), (((i + 1) // NS) & 1) ^ 1)
                bar = kf_ready.index(s1)
                mbarrier.expect(bar, BN * k_desc.block_type.nbytes)
                tma.async_gather(k_desc, gl.convert_layout(ka, rows_layout), col, bar, k8.index(s1).slice(0, HB))
                tma.async_gather(k_desc, gl.convert_layout(kb, rows_layout), col, bar, k8.index(s1).slice(HB, HB))
            s = i % NS
            mbarrier.wait(vf_empty.index(s), ((i // NS) & 1) ^ 1)
            bar = vf_ready.index(s)
            mbarrier.expect(bar, BN * v_desc.block_type.nbytes)
            tma.async_gather(v_desc, gl.convert_layout(va, rows_layout), col, bar, v8.index(s).slice(0, HB))
            tma.async_gather(v_desc, gl.convert_layout(vb_, rows_layout), col, bar, v8.index(s).slice(HB, HB))

    @gluon.jit
    def _w3_cvt_k(k8, k_tmem, kf_ready, kf_empty, k_ready, k_empty, i, BN: gl.constexpr, D: gl.constexpr,
                  NS: gl.constexpr, KC: gl.constexpr):
        k_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        row_reg: gl.constexpr = _tmem_reg_layout(gl.bfloat16, [BN, KC], k_tl, [BN, D], gl.num_warps())
        s = i % NS
        mbarrier.wait(kf_ready.index(s), (i // NS) & 1)
        # one K buffer: tile i's K overwrites tile i - 1's once its QK completed
        mbarrier.wait(k_empty.index(0), (i & 1) ^ 1)
        for c in gl.static_range(D // KC):
            x = k8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
            k_tmem.slice(c * KC, KC).store(x.to(gl.bfloat16))
        fence_async_shared()
        mbarrier.arrive(kf_empty.index(s))
        mbarrier.arrive(k_ready.index(0))

    @gluon.jit
    def _w3_convert(k8, v8, k_tmem, vb, kf_ready, kf_empty, vf_ready, vf_empty, k_ready, k_empty, v_ready, v_empty,
                    n_tiles, BN: gl.constexpr, D: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr,
                    KC: gl.constexpr):
        k_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        row_reg: gl.constexpr = _tmem_reg_layout(gl.bfloat16, [BN, KC], k_tl, [BN, D], gl.num_warps())
        if n_tiles > 0:
            _w3_cvt_k(k8, k_tmem, kf_ready, kf_empty, k_ready, k_empty, 0, BN, D, NS, KC)
        for i in range(n_tiles):
            # K of tile i + 1 first: QK of tile i + 1 needs only QK of tile i, not this tile's softmax and PV
            if i + 1 < n_tiles:
                _w3_cvt_k(k8, k_tmem, kf_ready, kf_empty, k_ready, k_empty, i + 1, BN, D, NS, KC)
            s = i % NS
            bv = i % NBV
            mbarrier.wait(vf_ready.index(s), (i // NS) & 1)
            mbarrier.wait(v_empty.index(bv), ((i // NBV) & 1) ^ 1)
            for c in gl.static_range(D // KC):
                y = v8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
                vb.index(bv).slice(c * KC, KC, dim=1).store(y.to(gl.bfloat16))
            fence_async_shared()
            mbarrier.arrive(vf_empty.index(s))
            mbarrier.arrive(v_ready.index(bv))

    @gluon.jit
    def _w3_mma(k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
                s_ready, p_ready, p_free, q_ready, n_tiles, NBV: gl.constexpr):
        mbarrier.wait(q_ready.index(0), 0)
        _ws_mma(k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
                s_ready, p_ready, p_free, n_tiles, NBV)

    @gluon.jit
    def _w3_softmax(Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM,
                    NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, split, start, end, n_tiles, SPLITS,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr):
        # Q (the request's W rows x GQ heads of this kv head, padded to QP rows) while the first gathers fly
        QC: gl.constexpr = 16
        for c in gl.static_range(QP // QC):
            _w2_load_q(Q, Q_STRIDE, q_smem.slice(c * QC, QC), r, head, c * QC, QC, D, GQ, W)
        fence_async_shared()
        mbarrier.arrive(q_ready.index(0))
        _ws_softmax(s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT,
                    qk_scale, r, head, split, start, end, n_tiles, SPLITS, H, D, GQ, QP, W, NT, BN, OC, LM, RESCALE)

    @gluon.jit
    def _qsa_pool_union_ws3(
        Q, k_desc, v_desc, TS, TM, NTOK, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, Q_STRIDE, SPLITS,
        H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr, NT: gl.constexpr,
        RESCALE: gl.constexpr, USE_PDL: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr,
    ):
        BN: gl.constexpr = 128
        LM: gl.constexpr = 64
        KC: gl.constexpr = 128
        OC: gl.constexpr = 16

        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, QP], gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16))
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )
        kf_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        kf_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        vf_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        vf_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        q_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            mbarrier.init(kf_ready.index(i), count=1)
            mbarrier.init(kf_empty.index(i), count=1)
            mbarrier.init(vf_ready.index(i), count=1)
            mbarrier.init(vf_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        mbarrier.init(p_ready.index(0), count=1)
        mbarrier.init(p_free.index(0), count=1)
        mbarrier.init(q_ready.index(0), count=1)
        for i in gl.static_range(2):
            mbarrier.init(s_ready.index(i), count=1)
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        s_tmem = allocate_tensor_memory(gl.float32, [2, BN, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        o_tmem = allocate_tensor_memory(gl.float32, [D, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        l_tmem = allocate_tensor_memory(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1))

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

        gl.warp_specialize(
            [
                (_w3_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready,
                               p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, split, start, end, n_tiles,
                               SPLITS, H, D, GQ, QP, W, NT, BN, OC, LM, RESCALE)),
                (_w3_convert, (k8, v8, k_tmem, vb, kf_ready, kf_empty, vf_ready, vf_empty, k_ready, k_empty, v_ready,
                               v_empty, n_tiles, BN, D, NS, NBV, KC)),
                (_w3_load, (k_desc, v_desc, TS, TM, k8, v8, kf_ready, kf_empty, vf_ready, vf_empty, r, head, start, end,
                            n_tiles, NT, D, BN, NS)),
                (_w3_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                           v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
            ],
            [4, 4, 1],
            [112, 56, 56],
        )

    # ---- ws4 = ws3's pipeline on a balanced one-wave grid ----
    # The split grid pays a per-CTA fill and drain (pool-row lookup, first gather, first tile's cross-lane max,
    # epilogue) that is large next to one 128-token tile, once per wave, and a split grid that runs a fractional
    # number of waves pays it again. ws4 launches one CTA per SM (or one per (request, kv head) when
    # there are more of those) and gives request r max(1, ceil(tiles_r / T)) CTAs per kv head, T the smallest
    # tile cap that fits the grid, so every CTA runs at most T tiles of one (request, kv head) in one wave. Each
    # CTA writes its partial at slot = CTA; the merge reads each (request, kv head)'s slots SEG0 .. SEG0 + SEGN.

    @gluon.jit
    def _w4_assign(NTOK, R, G, pid, H: gl.constexpr, BN: gl.constexpr, RP: gl.constexpr):
        lay: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        rr = gl.arange(0, RP, lay)
        real = rr < R
        e = gl.load(NTOK + rr, mask=real, other=0)
        nt = gl.cdiv(e, BN)
        cap = gl.maximum(gl.cdiv(H * gl.sum(nt, 0), G), 1)
        cnt = H * gl.sum(gl.where(real, gl.maximum(gl.cdiv(nt, cap), 1), 0), 0)
        while cnt > G:
            cap = cap + 1
            cnt = H * gl.sum(gl.where(real, gl.maximum(gl.cdiv(nt, cap), 1), 0), 0)
        s = gl.where(real, gl.maximum(gl.cdiv(nt, cap), 1), 0)
        cs = gl.cumsum(s, 0)
        r0 = gl.sum((H * cs <= pid).to(gl.int32), 0)
        live = r0 < R
        r0 = gl.minimum(r0, R - 1)
        sel = rr == r0
        sr = gl.maximum(gl.sum(gl.where(sel, s, 0), 0), 1)
        base = H * gl.sum(gl.where(sel, cs - s, 0), 0)
        ntr = gl.sum(gl.where(sel, nt, 0), 0)
        er = gl.sum(gl.where(sel, e, 0), 0)
        off = pid - base
        head = gl.minimum(off // sr, H - 1)
        k = off % sr
        chunk = gl.cdiv(ntr, sr) * BN
        start = k * chunk
        end = gl.minimum(start + chunk, er)
        n_tiles = gl.where(live & (end > start), (end - start + BN - 1) // BN, 0)
        return r0, head, k, sr, base, start, end, n_tiles, live

    @gluon.jit
    def _w4_softmax(Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM,
                    NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, phead, split, start, end, n_tiles,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr):
        QC: gl.constexpr = 16
        for c in gl.static_range(QP // QC):
            _w2_load_q(Q, Q_STRIDE, q_smem.slice(c * QC, QC), r, head, c * QC, QC, D, GQ, W)
        fence_async_shared()
        mbarrier.arrive(q_ready.index(0))
        # SPLITS 1 and kv head phead = slot - r * H - split: _ws_softmax writes its partial at slot
        _ws_softmax(s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT,
                    qk_scale, r, phead, split, start, end, n_tiles, 1, H, D, GQ, QP, W, NT, BN, OC, LM, RESCALE)

    # ---- ws5 = ws4 with two P^T buffers ----
    # ws4's single P^T buffer makes the softmax of tile i wait for PV of tile i - 1 before it stores P; with two,
    # it waits for PV of tile i - 2, so PV and the next softmax overlap. A rescale still waits for PV of tile i - 1
    # (O must hold every earlier tile). Same per-tile math and order of accumulation as ws4: bit-identical.

    @gluon.jit
    def _w5_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, j, NBV: gl.constexpr):
        bv = j % NBV
        pb = j % 2
        mbarrier.wait(v_ready.index(bv), (j // NBV) & 1)
        mbarrier.wait(p_ready.index(pb), (j // 2) & 1)
        tcgen05_mma(vb.index(bv).permute((1, 0)), p_smem.index(pb), o_tmem, use_acc=j > 0)
        tcgen05_mma(ones_smem, p_smem.index(pb), l_tmem, use_acc=j > 0, mbarriers=[p_free.index(pb), v_empty.index(bv)])

    @gluon.jit
    def _w5_mma(k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
                s_ready, p_ready, p_free, q_ready, n_tiles, NBV: gl.constexpr):
        mbarrier.wait(q_ready.index(0), 0)
        # as _ws_mma: QK of tile i before PV of tile i - 1; S buffer i % 2 last held tile i - 2, whose P this warp
        # waited for before PV of tile i - 2
        for i in range(n_tiles):
            b = i % 2
            mbarrier.wait(k_ready.index(0), i & 1)
            tcgen05_mma(k_tmem, q_smem.permute((1, 0)), s_tmem.index(b), use_acc=False,
                        mbarriers=[s_ready.index(b), k_empty.index(0)])
            if i > 0:
                _w5_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, i - 1, NBV)
        if n_tiles > 0:
            _w5_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, n_tiles - 1, NBV)

    @gluon.jit
    def _w5_softmax(Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free,
                    TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, phead, split, start, end, n_tiles,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr):
        QC: gl.constexpr = 16
        for c in gl.static_range(QP // QC):
            _w2_load_q(Q, Q_STRIDE, q_smem.slice(c * QC, QC), r, head, c * QC, QC, D, GQ, W)
        fence_async_shared()
        mbarrier.arrive(q_ready.index(0))
        # _ws_softmax with SPLITS 1, P^T in buffer i % 2
        s_tl: gl.constexpr = TensorMemoryLayout((BN, QP), col_stride=1)
        s_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [BN, QP], s_tl, [BN, QP], gl.num_warps())
        o_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [D, OC], s_tl, [D, QP], gl.num_warps())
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
            tm = tm_next
            t = start + (i + 1) * BN + lane
            tm_next = gl.load(TM + base + t, mask=t < end, other=0)
            mbarrier.wait(s_ready.index(b), (i // 2) & 1)
            s = s_tmem.index(b).load(s_layout)
            s = gl.where(((tm[:, None] >> jq[None, :]) & 1) != 0, s * qk_scale, float("-inf"))
            over = s > (m_i + RESCALE)[None, :]
            if gl.max(gl.max(over.to(gl.int32), 1), 0) > 0:
                m_new = gl.maximum(m_i, gl.max(s, 0))
                grow = (m_new > m_i + RESCALE) & (m_i > float("-inf"))
                if gl.max(grow.to(gl.int32), 0) > 0:
                    # PV of tile i - 1 has landed in O and L
                    mbarrier.wait(p_free.index((i - 1) % 2), ((i - 1) // 2) & 1)
                    alpha = gl.where(grow, gl.exp2(m_i - m_new), 1.0)
                    _ws_scale_o(o_tmem, a_smem, alpha, QP, OC, o_layout)
                    l_tmem.store(l_tmem.load(l_layout) * gl.convert_layout(alpha, gl.SliceLayout(0, l_layout))[None, :])
                m_i = gl.where(grow | (m_i == float("-inf")), m_new, m_i)
            m_safe = gl.where(m_i == float("-inf"), 0.0, m_i)
            p = gl.exp2(s - m_safe[None, :])
            # P^T buffer b is free once PV of tile i - 2 completed
            mbarrier.wait(p_free.index(b), ((i // 2) & 1) ^ 1)
            p_smem.index(b).store(p.to(gl.bfloat16))
            fence_async_shared()
            mbarrier.arrive(p_ready.index(b))

        if n_tiles > 0:
            # the last PV (and row sums) landed in TMEM
            mbarrier.wait(p_free.index((n_tiles - 1) % 2), ((n_tiles - 1) // 2) & 1)
            l_i = gl.convert_layout(gl.max(l_tmem.load(l_layout), 0), q_l)
        else:
            l_i = gl.zeros([QP], gl.float32, q_l)
        ninv = gl.load(NINV + r * W + jq, mask=qv & (split == 0), other=0).to(gl.float32)
        has = ninv > 0
        m_fin = gl.where(has, gl.maximum(m_i, 0.0), m_i)
        m_safe = gl.where(m_fin == float("-inf"), 0.0, m_fin)
        alpha = gl.exp2(m_i - m_safe)
        l_i = l_i * alpha + gl.where(has, ninv * gl.exp2(0.0 - m_safe), 0.0)
        m_i = m_fin
        part = (r * H + phead) * 1 + split
        gl.store(M_OUT + part * QP + g, m_i, mask=qv)
        gl.store(L_OUT + part * QP + g, l_i, mask=qv)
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
    def _qsa_pool_union_ws5(
        Q, k_desc, v_desc, TS, TM, NTOK, NINV, M_OUT, L_OUT, ACC_OUT, SEG0, SEGN, qk_scale, Q_STRIDE, R, G,
        H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr, NT: gl.constexpr,
        RESCALE: gl.constexpr, USE_PDL: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr, RP: gl.constexpr,
        KP=None, VP=None, LOADER: gl.constexpr = 0,
    ):
        BN: gl.constexpr = 128
        LM: gl.constexpr = 64
        KC: gl.constexpr = 128
        OC: gl.constexpr = 16

        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, QP], gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16))
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )
        f_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        f_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        q_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            mbarrier.init(f_ready.index(i), count=128 if LOADER == 1 else 1)
            mbarrier.init(f_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        mbarrier.init(q_ready.index(0), count=1)
        for i in gl.static_range(2):
            mbarrier.init(p_ready.index(i), count=1)
            mbarrier.init(p_free.index(i), count=1)
            mbarrier.init(s_ready.index(i), count=1)
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        s_tmem = allocate_tensor_memory(gl.float32, [2, BN, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        o_tmem = allocate_tensor_memory(gl.float32, [D, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        l_tmem = allocate_tensor_memory(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1))

        if USE_PDL:
            triton.language.extra.cuda.gdc_wait()
        pid = gl.program_id(0)
        r, head, split, sr, base, start, end, n_tiles, live = _w4_assign(NTOK, R, G, pid, H, BN, RP)
        if live & (split == 0):
            gl.store(SEG0 + r * H + head, base + head * sr)
            gl.store(SEGN + r * H + head, sr)
        if LOADER == 1:
            gl.warp_specialize(
                [
                    (_w5_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready,
                                   p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head,
                                   pid - r * H - split, split, start, end, n_tiles, H, D, GQ, QP, W, NT, BN, OC, LM,
                                   RESCALE)),
                    (_ws_convert, (k8, v8, k_tmem, vb, f_ready, f_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                                   BN, D, NS, NBV, KC)),
                    (_ca_load, (KP, VP, TS, TM, k8, v8, f_ready, f_empty, r, head, start, end, n_tiles, NT, D, BN,
                                NS, H * D)),
                    (_w5_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty,
                               v_ready, v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )
        else:
            gl.warp_specialize(
                [
                    (_w5_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready,
                                   p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head,
                                   pid - r * H - split, split, start, end, n_tiles, H, D, GQ, QP, W, NT, BN, OC, LM,
                                   RESCALE)),
                    (_ws_convert, (k8, v8, k_tmem, vb, f_ready, f_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                                   BN, D, NS, NBV, KC)),
                    (_ws_load, (k_desc, v_desc, TS, TM, k8, v8, f_ready, f_empty, r, head, start, end, n_tiles, NT,
                                D, BN, NS)),
                    (_w5_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty,
                               v_ready, v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )

    @gluon.jit
    def _qsa_pool_union_ws4(
        Q, k_desc, v_desc, TS, TM, NTOK, NINV, M_OUT, L_OUT, ACC_OUT, SEG0, SEGN, qk_scale, Q_STRIDE, R, G,
        H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr, NT: gl.constexpr,
        RESCALE: gl.constexpr, USE_PDL: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr, RP: gl.constexpr,
        PIPE: gl.constexpr = 3, KP=None, VP=None, LOADER: gl.constexpr = 0,
    ):
        BN: gl.constexpr = 128
        LM: gl.constexpr = 64
        KC: gl.constexpr = 128
        OC: gl.constexpr = 16

        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, QP], gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16))
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )
        kf_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        kf_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        vf_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        vf_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        q_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            # cp.async loader (LOADER 1): each of its 4 x 32 threads arrives once per stage
            mbarrier.init(kf_ready.index(i), count=128 if LOADER == 1 else 1)
            mbarrier.init(kf_empty.index(i), count=1)
            mbarrier.init(vf_ready.index(i), count=1)
            mbarrier.init(vf_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        mbarrier.init(p_ready.index(0), count=1)
        mbarrier.init(p_free.index(0), count=1)
        mbarrier.init(q_ready.index(0), count=1)
        for i in gl.static_range(2):
            mbarrier.init(s_ready.index(i), count=1)
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        s_tmem = allocate_tensor_memory(gl.float32, [2, BN, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        o_tmem = allocate_tensor_memory(gl.float32, [D, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        l_tmem = allocate_tensor_memory(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1))

        if USE_PDL:
            triton.language.extra.cuda.gdc_wait()
        pid = gl.program_id(0)
        r, head, split, sr, base, start, end, n_tiles, live = _w4_assign(NTOK, R, G, pid, H, BN, RP)
        if live & (split == 0):
            gl.store(SEG0 + r * H + head, base + head * sr)
            gl.store(SEGN + r * H + head, sr)

        if (PIPE == 1) & (LOADER == 1):  # PIPE 1 with the cp.async loader
            gl.warp_specialize(
                [
                    (_w4_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready,
                                   p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head,
                                   pid - r * H - split, split, start, end, n_tiles, H, D, GQ, QP, W, NT, BN, OC, LM,
                                   RESCALE)),
                    (_ws_convert, (k8, v8, k_tmem, vb, kf_ready, kf_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                                   BN, D, NS, NBV, KC)),
                    (_ca_load, (KP, VP, TS, TM, k8, v8, kf_ready, kf_empty, r, head, start, end, n_tiles, NT, D, BN,
                                NS, H * D)),
                    (_w3_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty,
                               v_ready, v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )
        elif PIPE == 1:  # _qsa_pool_union_ws's load and convert (one K + V FP8 ring, K and V in tile order)
            gl.warp_specialize(
                [
                    (_w4_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready,
                                   p_ready, p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head,
                                   pid - r * H - split, split, start, end, n_tiles, H, D, GQ, QP, W, NT, BN, OC, LM,
                                   RESCALE)),
                    (_ws_convert, (k8, v8, k_tmem, vb, kf_ready, kf_empty, k_ready, k_empty, v_ready, v_empty, n_tiles,
                                   BN, D, NS, NBV, KC)),
                    (_ws_load, (k_desc, v_desc, TS, TM, k8, v8, kf_ready, kf_empty, r, head, start, end, n_tiles, NT,
                                D, BN, NS)),
                    (_w3_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty,
                               v_ready, v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )
        else:
            gl.warp_specialize(
                [
                    (_w4_softmax, (Q, Q_STRIDE, q_smem, q_ready, s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready,
                                   p_free, TM, NINV, M_OUT, L_OUT, ACC_OUT, qk_scale, r, head, pid - r * H - split, split,
                                   start, end, n_tiles, H, D, GQ, QP, W, NT, BN, OC, LM, RESCALE)),
                    (_w3_convert, (k8, v8, k_tmem, vb, kf_ready, kf_empty, vf_ready, vf_empty, k_ready, k_empty, v_ready,
                                   v_empty, n_tiles, BN, D, NS, NBV, KC)),
                    (_w3_load, (k_desc, v_desc, TS, TM, k8, v8, kf_ready, kf_empty, vf_ready, vf_empty, r, head, start, end,
                                n_tiles, NT, D, BN, NS)),
                    (_w3_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                               v_empty, s_ready, p_ready, p_free, q_ready, n_tiles, NBV)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )

    @gluon.jit
    def _ps_convert(k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, n_tiles, DBG, pid,
                    BN: gl.constexpr, D: gl.constexpr, NS: gl.constexpr, NBV: gl.constexpr, KC: gl.constexpr,
                    MODE: gl.constexpr):
        # One token row per thread: the layout TMEM stores take, and conflict-free on the swizzled rows.
        k_tl: gl.constexpr = TensorMemoryLayout((BN, KC), col_stride=1)
        row_reg: gl.constexpr = _tmem_reg_layout(gl.bfloat16, [BN, KC], k_tl, [BN, D], gl.num_warps())
        for i in range(n_tiles):
            s = i % NS
            bv = i % NBV
            mbarrier.wait(f8_ready.index(s), (i // NS) & 1)
            _ps_stamp(DBG, pid, 1, i, MODE)
            # one K buffer: tile i's K overwrites tile i - 1's once its QK completed
            mbarrier.wait(k_empty.index(0), (i & 1) ^ 1)
            for c in gl.static_range(D // KC):
                x = k8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
                k_tmem.slice(c * KC, KC).store(x.to(gl.bfloat16))
            mbarrier.arrive(k_ready.index(0))
            _ps_stamp(DBG, pid, 2, i, MODE)
            mbarrier.wait(v_empty.index(bv), ((i // NBV) & 1) ^ 1)
            for c in gl.static_range(D // KC):
                y = v8.index(s).slice(c * KC, KC, dim=1).load(row_reg)
                vb.index(bv).slice(c * KC, KC, dim=1).store(y.to(gl.bfloat16))
            # order the generic-proxy shared reads/writes with the TMA refill and the MMA reads
            fence_async_shared()
            mbarrier.arrive(f8_empty.index(s))
            mbarrier.arrive(v_ready.index(bv))
            _ps_stamp(DBG, pid, 3, i, MODE)

    # ---- Persistent stream-K variant (SGLANG_QSA_K6B_PERSIST=1) ----
    # One CTA per SM walks an even share of all (request, kv head) tiles in one global order, so the grid is one
    # wave whatever the batch and the per-request union sizes. A CTA's range is cut into segments at item
    # boundaries; each segment writes its own partial (slot = CTA + item, unique and consecutive per item) for the
    # merge, and the pipelines (FP8 ring, K/V/S/P buffers, barrier phases) run on across segments.

    @gluon.jit
    def _ps_stamp(DBG, pid, ev: gl.constexpr, k, MODE: gl.constexpr):
        # bench only (MODE 3): the SM clock at event ev of tile k, for the first 8 CTAs
        if MODE == 3:
            c = gl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l", [], dtype=gl.int64, is_pure=False, pack=1)
            gl.store(DBG + 65536 + (pid * 16 + ev) * 64 + k, c, mask=(pid < 8) & (k < 64))

    @gluon.jit
    def _ps_tiles(NTOK, r, R, BN: gl.constexpr):
        return gl.cdiv(gl.load(NTOK + r, mask=r < R, other=0), BN)

    @gluon.jit
    def _ps_next(NTOK, r, h, t, n, e, R, H: gl.constexpr, BN: gl.constexpr):
        # the tile after (r, h, t) of an item with n tiles and e listed tokens; items with no tiles are skipped.
        # NTOK is read only when the walk enters a new request, never on a tile's critical path.
        t = t + 1
        if t >= n:
            t = 0
            h = h + 1
            if h >= H:
                h = 0
                r = r + 1
                e = gl.load(NTOK + r, mask=r < R, other=0)
                while (e == 0) & (r < R):
                    r = r + 1
                    e = gl.load(NTOK + r, mask=r < R, other=0)
                n = gl.cdiv(e, BN)
        return r, h, t, n, e

    @gluon.jit
    def _ps_start(NTOK, R, pid, nprog, H: gl.constexpr, BN: gl.constexpr, RP: gl.constexpr, MODE: gl.constexpr):
        lay: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        rr = gl.arange(0, RP, lay)
        nt = gl.cdiv(gl.load(NTOK + rr, mask=rr < R, other=0), BN)
        cum = gl.cumsum(nt, 0)
        total = H * gl.sum(nt, 0)
        if MODE == 1:  # debug: one CTA per item (the split-1 grid)
            ri = pid // H
            nti = gl.sum(gl.where(rr == ri, nt, 0), 0)
            lo = H * gl.sum(gl.where(rr == ri, cum - nt, 0), 0) + (pid % H) * nti
            hi = lo + nti
        else:
            lo = (pid * total) // nprog
            hi = ((pid + 1) * total) // nprog
        r0 = gl.sum((H * cum <= lo).to(gl.int32), 0)
        sel = rr == r0
        n0 = gl.sum(gl.where(sel, nt, 0), 0)
        off = lo - H * gl.sum(gl.where(sel, cum - nt, 0), 0)
        ns = gl.maximum(n0, 1)
        return hi - lo, r0, off // ns, off % ns, n0

    @gluon.jit
    def _ps_load_q(Q, Q_STRIDE, qs, r, h, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr):
        # the item's W rows x GQ heads, padded to QP rows with zeros, 8 rows at a time
        ql: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [gl.num_warps(), 1], [1, 0])
        CH: gl.constexpr = 8
        dq = gl.arange(0, D, gl.SliceLayout(0, ql))
        for c in gl.static_range(QP // CH):
            g = c * CH + gl.arange(0, CH, gl.SliceLayout(1, ql))
            jq = g // GQ
            x = gl.load(
                Q + (r * W + jq).to(gl.int64)[:, None] * Q_STRIDE + (h * GQ + g % GQ)[:, None] * D + dq[None, :],
                mask=(jq < W)[:, None],
                other=0.0,
            )
            qs.slice(c * CH, CH).store(x)

    @gluon.jit
    def _ps_load(k_desc, v_desc, Q, Q_STRIDE, TS, TM, NTOK, R, k8, v8, q_smem, f8_ready, f8_empty, q_ready, q_empty,
                 nk, r0, h0, t0, n0, DBG, pid, H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr,
                 W: gl.constexpr, NT: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr, NQ: gl.constexpr,
                 MODE: gl.constexpr):
        flat: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        rows_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
        HB: gl.constexpr = BN // 2
        oob = k_desc.shape[0]
        r = r0
        h = h0
        t = t0
        n = n0
        end = gl.load(NTOK + r, mask=r < R, other=0)
        tt = t * BN + gl.arange(0, HB, flat)
        ra = _ws_rows(TS, TM, r.to(gl.int64) * NT, tt, end, oob)
        rb = _ws_rows(TS, TM, r.to(gl.int64) * NT, tt + HB, end, oob)
        seg = 0
        for k in range(nk):
            s = k % NS
            cur_a = ra
            cur_b = rb
            cr = r
            col = h * D
            first = (k == 0) | (t == 0)
            seg = seg + ((k > 0) & first).to(gl.int32)
            r, h, t, n, end = _ps_next(NTOK, r, h, t, n, end, R, H, BN)
            # the next tile's pool rows are loaded a tile ahead, off the gather's critical path
            tt = t * BN + gl.arange(0, HB, flat)
            ra = _ws_rows(TS, TM, r.to(gl.int64) * NT, tt, end, oob)
            rb = _ws_rows(TS, TM, r.to(gl.int64) * NT, tt + HB, end, oob)
            mbarrier.wait(f8_empty.index(s), ((k // NS) & 1) ^ 1)
            _ps_stamp(DBG, pid, 0, k, MODE)
            bar = f8_ready.index(s)
            mbarrier.expect(bar, 2 * BN * k_desc.block_type.nbytes)
            rows = gl.convert_layout(cur_a, rows_layout)
            tma.async_gather(k_desc, rows, col, bar, k8.index(s).slice(0, HB))
            tma.async_gather(v_desc, rows, col, bar, v8.index(s).slice(0, HB))
            rows = gl.convert_layout(cur_b, rows_layout)
            tma.async_gather(k_desc, rows, col, bar, k8.index(s).slice(HB, HB))
            tma.async_gather(v_desc, rows, col, bar, v8.index(s).slice(HB, HB))
            if first:
                qb = seg % NQ
                mbarrier.wait(q_empty.index(qb), ((seg // NQ) & 1) ^ 1)
                _ps_load_q(Q, Q_STRIDE, q_smem.index(qb), cr, col // D, D, GQ, QP, W)
                fence_async_shared()
                mbarrier.arrive(q_ready.index(qb))
                _ps_stamp(DBG, pid, 8, k, MODE)

    @gluon.jit
    def _ps_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, o_free, j, first, seg,
               NBV: gl.constexpr):
        bv = j % NBV
        if (first != 0) & (seg > 0):
            # the segment's first PV overwrites O and L: the previous segment's epilogue must have read them
            mbarrier.wait(o_free.index(0), (seg - 1) & 1)
        mbarrier.wait(v_ready.index(bv), (j // NBV) & 1)
        mbarrier.wait(p_ready.index(0), j & 1)
        tcgen05_mma(vb.index(bv).permute((1, 0)), p_smem, o_tmem, use_acc=first == 0)
        tcgen05_mma(ones_smem, p_smem, l_tmem, use_acc=first == 0, mbarriers=[p_free.index(0), v_empty.index(bv)])

    @gluon.jit
    def _ps_mma(k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready, v_empty,
                s_ready, p_ready, p_free, q_ready, q_empty, o_free, NTOK, R, nk, r0, h0, t0, n0, DBG, pid,
                H: gl.constexpr, BN: gl.constexpr, NBV: gl.constexpr, NQ: gl.constexpr, MODE: gl.constexpr):
        r = r0
        h = h0
        t = t0
        n = n0
        e = gl.load(NTOK + r, mask=r < R, other=0)
        seg = 0
        pfirst = 0
        pseg = 0
        for k in range(nk):
            b = k % 2
            first = ((k == 0) | (t == 0)).to(gl.int32)
            seg = seg + ((k > 0) & (first != 0)).to(gl.int32)
            qb = seg % NQ
            last = (k + 1 == nk) | (t + 1 == n)
            if first != 0:
                mbarrier.wait(q_ready.index(qb), (seg // NQ) & 1)
            mbarrier.wait(k_ready.index(0), k & 1)
            _ps_stamp(DBG, pid, 4, k, MODE)
            tcgen05_mma(k_tmem, q_smem.index(qb).permute((1, 0)), s_tmem.index(b), use_acc=False,
                        mbarriers=[s_ready.index(b), k_empty.index(0)])
            if last:
                tcgen05_commit(q_empty.index(qb))
            if k > 0:
                _ps_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, o_free, k - 1, pfirst,
                       pseg, NBV)
                _ps_stamp(DBG, pid, 5, k - 1, MODE)
            pfirst = first
            pseg = seg
            r, h, t, n, e = _ps_next(NTOK, r, h, t, n, e, R, H, BN)
        if nk > 0:
            _ps_pv(vb, p_smem, ones_smem, o_tmem, l_tmem, v_ready, v_empty, p_ready, p_free, o_free, nk - 1, pfirst,
                   pseg, NBV)

    @gluon.jit
    def _ps_softmax(s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, o_free, TM, NTOK, NINV, M_OUT,
                    L_OUT, ACC_OUT, SEG0, SEGL, qk_scale, R, pid, nk, r0, h0, t0, n0, DBG,
                    H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr,
                    NT: gl.constexpr, BN: gl.constexpr, OC: gl.constexpr, LM: gl.constexpr, RESCALE: gl.constexpr,
                    MODE: gl.constexpr, C0: gl.constexpr, QS: gl.constexpr):
        # this partition owns q columns C0 .. C0 + QS of S^T, P^T, O^T and L (all of them unless the softmax is split)
        s_tl: gl.constexpr = TensorMemoryLayout((BN, QP), col_stride=1)
        s_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [BN, QS], s_tl, [BN, QP], gl.num_warps())
        o_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [D, OC], s_tl, [D, QP], gl.num_warps())
        l_layout: gl.constexpr = _tmem_reg_layout(gl.float32, [LM, QS], TensorMemoryLayout((LM, QP), col_stride=1),
                                                  [LM, QP], gl.num_warps())
        tok_l: gl.constexpr = gl.SliceLayout(1, s_layout)
        q_l: gl.constexpr = gl.SliceLayout(0, s_layout)
        g = C0 + gl.arange(0, QS, q_l)
        jq = g // GQ
        qv = jq < W
        lane = gl.arange(0, BN, tok_l)
        r = r0
        h = h0
        t = t0
        n = n0
        end = gl.load(NTOK + r, mask=r < R, other=0)
        tok = t * BN + lane
        tm_next = gl.load(TM + r.to(gl.int64) * NT + tok, mask=(tok < end) & (nk > 0), other=0)
        m_i = gl.full([QS], float("-inf"), gl.float32, q_l)
        seg_t0 = t0
        for k in range(nk):
            b = k % 2
            first = (k == 0) | (t == 0)
            # a new segment: fresh running max (branch-free; an if-assignment here did not take)
            m_i = gl.where(first, gl.full([QS], float("-inf"), gl.float32, q_l), m_i)
            seg_t0 = gl.where(first, t, seg_t0)
            tm = tm_next
            cr = r
            ch = h
            last = (k + 1 == nk) | (t + 1 == n)
            r, h, t, n, end = _ps_next(NTOK, r, h, t, n, end, R, H, BN)
            # the next tile's row bits are loaded a tile ahead, off the softmax's critical path
            tok = t * BN + lane
            tm_next = gl.load(TM + r.to(gl.int64) * NT + tok, mask=(tok < end) & (k + 1 < nk), other=0)
            mbarrier.wait(s_ready.index(b), (k // 2) & 1)
            _ps_stamp(DBG, pid, 6, k, MODE)
            s = s_tmem.index(b).slice(C0, QS).load(s_layout)
            if MODE == 3:
                _ps_stamp(DBG, pid, 11, k + (gl.max(gl.max(s, 1), 0) > 1e30).to(gl.int32) * 100, MODE)
            s = gl.where(((tm[:, None] >> jq[None, :]) & 1) != 0, s * qk_scale, float("-inf"))
            over = s > (m_i + RESCALE)[None, :]
            anyover = gl.max(gl.max(over.to(gl.int32), 1), 0)
            _ps_stamp(DBG, pid, 12, k + (anyover > 5).to(gl.int32) * 100, MODE)
            if anyover > 0:
                m_new = gl.maximum(m_i, gl.max(s, 0))
                grow = (m_new > m_i + RESCALE) & (m_i > float("-inf"))
                if gl.max(grow.to(gl.int32), 0) > 0:
                    mbarrier.wait(p_free.index(0), (k - 1) & 1)  # PV of tile k - 1 (this segment) has landed
                    alpha = gl.where(grow, gl.exp2(m_i - m_new), 1.0)
                    a_smem.slice(C0, QS).store(alpha)
                    for c in gl.static_range(QS // OC):
                        o_ref = o_tmem.slice(C0 + c * OC, OC)
                        a_c = a_smem.slice(C0 + c * OC, OC).load(gl.SliceLayout(0, o_layout))
                        o_ref.store(o_ref.load(o_layout) * a_c[None, :])
                    l_ref = l_tmem.slice(C0, QS)
                    l_ref.store(l_ref.load(l_layout) * gl.convert_layout(alpha, gl.SliceLayout(0, l_layout))[None, :])
                m_i = gl.where(grow | (m_i == float("-inf")), m_new, m_i)
            m_safe = gl.where(m_i == float("-inf"), 0.0, m_i)
            p = gl.exp2(s - m_safe[None, :])
            mbarrier.wait(p_free.index(0), (k & 1) ^ 1)
            _ps_stamp(DBG, pid, 9, k, MODE)
            p_smem.slice(C0, QS, dim=1).store(p.to(gl.bfloat16))
            fence_async_shared()
            mbarrier.arrive(p_ready.index(0))
            _ps_stamp(DBG, pid, 7, k, MODE)
            if last:
                # segment epilogue: its partial (m, l, acc), as kernel 2's, at slot pid + item
                item = cr * H + ch
                slot = pid + item
                has_t0 = seg_t0 == 0
                mbarrier.wait(p_free.index(0), k & 1)  # the segment's last PV (and row sums) landed
                _ps_stamp(DBG, pid, 13, k, MODE)
                l_i = gl.convert_layout(gl.max(l_tmem.slice(C0, QS).load(l_layout), 0), q_l)
                ninv = gl.load(NINV + cr * W + jq, mask=qv & has_t0, other=0).to(gl.float32)
                _ps_stamp(DBG, pid, 14, k + (gl.max(ninv + l_i, 0) < -1.0).to(gl.int32) * 100, MODE)
                hasv = ninv > 0
                m_fin = gl.where(hasv, gl.maximum(m_i, 0.0), m_i)
                m_sf = gl.where(m_fin == float("-inf"), 0.0, m_fin)
                alpha = gl.exp2(m_i - m_sf)
                l_i = l_i * alpha + gl.where(hasv, ninv * gl.exp2(0.0 - m_sf), 0.0)
                gl.store(M_OUT + slot * QP + g, m_fin, mask=qv)
                gl.store(L_OUT + slot * QP + g, l_i, mask=qv)
                a_smem.slice(C0, QS).store(gl.where(qv & (m_fin > float("-inf")), alpha, -1.0))
                acc_base = ACC_OUT + slot.to(gl.int64) * (QP * D)
                do = gl.arange(0, D, gl.SliceLayout(1, o_layout))
                for c in gl.static_range(QS // OC):
                    a_c = a_smem.slice(C0 + c * OC, OC).load(gl.SliceLayout(0, o_layout))
                    go = C0 + c * OC + gl.arange(0, OC, gl.SliceLayout(0, o_layout))
                    o = o_tmem.slice(C0 + c * OC, OC).load(o_layout) * a_c[None, :]
                    gl.store(acc_base + go[None, :] * D + do[:, None], o, mask=(a_c >= 0.0)[None, :])
                gl.store(SEG0 + item, slot, mask=has_t0 & (C0 == 0))
                if (MODE >= 1) & (C0 == 0):
                    dbase = DBG + 8 * 4096 + slot * 8
                    gl.store(dbase + 0, pid)
                    gl.store(dbase + 1, item)
                    gl.store(dbase + 2, seg_t0)
                    gl.store(dbase + 3, k)
                    gl.store(dbase + 4, t)
                    gl.store(dbase + 5, cr)
                    gl.store(dbase + 6, ch)
                    gl.store(dbase + 7, 1)
                gl.store(SEGL + item, slot, mask=(t == 0) & (C0 == 0))  # this tile ended the item (the walk moved on)
                mbarrier.arrive(o_free.index(0))
                _ps_stamp(DBG, pid, 10, k, MODE)

    @gluon.jit
    def _qsa_pool_union_ps(
        Q, k_desc, v_desc, TS, TM, NTOK, NINV, M_OUT, L_OUT, ACC_OUT, SEG0, SEGL, qk_scale, Q_STRIDE, R, DBG,
        H: gl.constexpr, D: gl.constexpr, GQ: gl.constexpr, QP: gl.constexpr, W: gl.constexpr, NT: gl.constexpr,
        RP: gl.constexpr, NQ: gl.constexpr, RESCALE: gl.constexpr, USE_PDL: gl.constexpr, MODE: gl.constexpr = 0,
        SPLIT: gl.constexpr = 1, WS_REGS0: gl.constexpr = 120, WS_REGS1: gl.constexpr = 104,
        WS_REGS2: gl.constexpr = 56, WS_REGS3: gl.constexpr = 56,
    ):
        BN: gl.constexpr = 128
        NS: gl.constexpr = 2
        NBV: gl.constexpr = 2
        LM: gl.constexpr = 64
        KC: gl.constexpr = 128
        OC: gl.constexpr = 16

        k8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        v8 = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, D], k_desc.layout)
        vb = gl.allocate_shared_memory(gl.bfloat16, [NBV, BN, D], gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16))
        if SPLIT == 2:  # 64-byte swizzle: each softmax half writes whole swizzle columns of P^T
            p_layout: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2)
        else:
            p_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, QP], gl.bfloat16)
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, QP], p_layout)
        q_smem = gl.allocate_shared_memory(gl.bfloat16, [NQ, QP, D], gl.NVMMASharedLayout.get_default_for([QP, D], gl.bfloat16))
        a_smem = gl.allocate_shared_memory(gl.float32, [QP], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        ones_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [LM, BN],
            gl.NVMMASharedLayout.get_default_for([LM, BN], gl.bfloat16),
            gl.full([LM, BN], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])),
        )
        f8_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        f8_empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
        v_ready = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        v_empty = gl.allocate_shared_memory(gl.int64, [NBV, 1], mbarrier.MBarrierLayout())
        k_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        k_empty = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_ready = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        p_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        o_free = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
        s_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        q_ready = gl.allocate_shared_memory(gl.int64, [NQ, 1], mbarrier.MBarrierLayout())
        q_empty = gl.allocate_shared_memory(gl.int64, [NQ, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(NS):
            mbarrier.init(f8_ready.index(i), count=1)
            mbarrier.init(f8_empty.index(i), count=1)
        for i in gl.static_range(NBV):
            mbarrier.init(v_ready.index(i), count=1)
            mbarrier.init(v_empty.index(i), count=1)
        for i in gl.static_range(NQ):
            mbarrier.init(q_ready.index(i), count=1)
            mbarrier.init(q_empty.index(i), count=1)
        mbarrier.init(k_ready.index(0), count=1)
        mbarrier.init(k_empty.index(0), count=1)
        mbarrier.init(p_ready.index(0), count=SPLIT)
        mbarrier.init(p_free.index(0), count=1)
        mbarrier.init(o_free.index(0), count=SPLIT)
        for i in gl.static_range(2):
            mbarrier.init(s_ready.index(i), count=1)
        k_tmem = allocate_tensor_memory(gl.bfloat16, [BN, D], TensorMemoryLayout((BN, KC), col_stride=1))
        s_tmem = allocate_tensor_memory(gl.float32, [2, BN, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        o_tmem = allocate_tensor_memory(gl.float32, [D, QP], TensorMemoryLayout((BN, QP), col_stride=1))
        l_tmem = allocate_tensor_memory(gl.float32, [LM, QP], TensorMemoryLayout((LM, QP), col_stride=1))

        if USE_PDL:
            triton.language.extra.cuda.gdc_wait()
        pid = gl.program_id(0)
        nk, r0, h0, t0, n0 = _ps_start(NTOK, R, pid, gl.num_programs(0), H, BN, RP, MODE)
        if MODE >= 1:
            gl.store(DBG + pid * 8 + 0, nk)
            gl.store(DBG + pid * 8 + 1, r0)
            gl.store(DBG + pid * 8 + 2, h0)
            gl.store(DBG + pid * 8 + 3, t0)
            gl.store(DBG + pid * 8 + 4, n0)

        if SPLIT == 2:
            gl.warp_specialize(
                [
                    (_ps_softmax, (s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, o_free, TM, NTOK, NINV,
                                   M_OUT, L_OUT, ACC_OUT, SEG0, SEGL, qk_scale, R, pid, nk, r0, h0, t0, n0, DBG, H, D, GQ,
                                   QP, W, NT, BN, OC, LM, RESCALE, MODE, 0, QP // 2)),
                    (_ps_softmax, (s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, o_free, TM, NTOK, NINV,
                                   M_OUT, L_OUT, ACC_OUT, SEG0, SEGL, qk_scale, R, pid, nk, r0, h0, t0, n0, DBG, H, D, GQ,
                                   QP, W, NT, BN, OC, LM, RESCALE, MODE, QP // 2, QP // 2)),
                    (_ps_convert, (k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, nk, DBG, pid,
                                   BN, D, NS, NBV, KC, MODE)),
                    (_ps_load, (k_desc, v_desc, Q, Q_STRIDE, TS, TM, NTOK, R, k8, v8, q_smem, f8_ready, f8_empty, q_ready,
                                q_empty, nk, r0, h0, t0, n0, DBG, pid, H, D, GQ, QP, W, NT, BN, NS, NQ, MODE)),
                    (_ps_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                               v_empty, s_ready, p_ready, p_free, q_ready, q_empty, o_free, NTOK, R, nk, r0, h0, t0, n0,
                               DBG, pid, H, BN, NBV, NQ, MODE)),
                ],
                [4, 4, 4, 1],
                [WS_REGS0, WS_REGS1, WS_REGS2, WS_REGS3],
            )
        else:
            gl.warp_specialize(
                [
                    (_ps_softmax, (s_tmem, o_tmem, l_tmem, p_smem, a_smem, s_ready, p_ready, p_free, o_free, TM, NTOK, NINV,
                                   M_OUT, L_OUT, ACC_OUT, SEG0, SEGL, qk_scale, R, pid, nk, r0, h0, t0, n0, DBG, H, D, GQ,
                                   QP, W, NT, BN, OC, LM, RESCALE, MODE, 0, QP)),
                    (_ps_convert, (k8, v8, k_tmem, vb, f8_ready, f8_empty, k_ready, k_empty, v_ready, v_empty, nk, DBG, pid,
                                   BN, D, NS, NBV, KC, MODE)),
                    (_ps_load, (k_desc, v_desc, Q, Q_STRIDE, TS, TM, NTOK, R, k8, v8, q_smem, f8_ready, f8_empty, q_ready,
                                q_empty, nk, r0, h0, t0, n0, DBG, pid, H, D, GQ, QP, W, NT, BN, NS, NQ, MODE)),
                    (_ps_mma, (k_tmem, q_smem, vb, p_smem, ones_smem, s_tmem, o_tmem, l_tmem, k_ready, k_empty, v_ready,
                               v_empty, s_ready, p_ready, p_free, q_ready, q_empty, o_free, NTOK, R, nk, r0, h0, t0, n0,
                               DBG, pid, H, BN, NBV, NQ, MODE)),
                ],
                [4, 4, 1],
                [112, 56, 56],
            )


@triton.jit
def _qsa_pool_union_merge_ps(M_IN, L_IN, ACC_IN, NTOK, SEG0, SEGL, O, O_STRIDE, H: tl.constexpr, D: tl.constexpr,
                             GQ: tl.constexpr, QP: tl.constexpr, W: tl.constexpr, SB: tl.constexpr,
                             USE_PDL: tl.constexpr):
    """kernel 3 (merge) over the stream-K segments of each (request, kv head): slots SEG0 .. SEGL in order."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    qh_all = H * GQ
    row = pid // qh_all
    qh = pid % qh_all
    head = qh // GQ
    g = (row % W) * GQ + qh % GQ
    item = row // W * H + head
    live_item = tl.load(NTOK + row // W) > 0
    lo = tl.load(SEG0 + item)
    nseg = tl.where(live_item, tl.load(SEGL + item) - lo + 1, 0)
    s_all = tl.arange(0, SB)
    d = tl.arange(0, D)
    mx = tl.full([SB], float("-inf"), tl.float32)
    for s0 in range(0, nseg, SB):
        s = s0 + s_all
        m = tl.load(M_IN + (lo + s) * QP + g, mask=s < nseg, other=float("-inf"))
        mx = tl.maximum(mx, m)
    M = tl.max(mx, 0)
    M = tl.where(M == float("-inf"), 0.0, M)
    L = tl.zeros([SB], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for s0 in range(0, nseg, SB):
        s = s0 + s_all
        m = tl.load(M_IN + (lo + s) * QP + g, mask=s < nseg, other=float("-inf"))
        l = tl.load(L_IN + (lo + s) * QP + g, mask=s < nseg, other=0.0)
        w = tl.math.exp2(m - M)
        L += w * l
        live = (s < nseg) & (m > float("-inf"))
        a = tl.load(ACC_IN + ((lo + s).to(tl.int64) * QP + g)[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        acc += tl.sum(a * w[:, None], 0)
    Ls = tl.sum(L, 0)
    out = tl.where(Ls > 0, acc / Ls, 0.0)
    tl.store(O + row.to(tl.int64) * O_STRIDE + qh * D + d, out.to(O.dtype.element_ty))


@triton.jit
def _qsa_pool_union_merge_w4(M_IN, L_IN, ACC_IN, SEG0, SEGN, O, O_STRIDE, H: tl.constexpr, D: tl.constexpr,
                             GQ: tl.constexpr, QP: tl.constexpr, W: tl.constexpr, SB: tl.constexpr,
                             USE_PDL: tl.constexpr):
    """kernel 3 (merge) for ws4: each (request, kv head)'s partials at slots SEG0 .. SEG0 + SEGN, in order."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    qh_all = H * GQ
    row = pid // qh_all
    qh = pid % qh_all
    head = qh // GQ
    g = (row % W) * GQ + qh % GQ
    item = row // W * H + head
    lo = tl.load(SEG0 + item)
    nseg = tl.load(SEGN + item)
    s_all = tl.arange(0, SB)
    d = tl.arange(0, D)
    mx = tl.full([SB], float("-inf"), tl.float32)
    for s0 in range(0, nseg, SB):
        s = s0 + s_all
        m = tl.load(M_IN + (lo + s) * QP + g, mask=s < nseg, other=float("-inf"))
        mx = tl.maximum(mx, m)
    M = tl.max(mx, 0)
    M = tl.where(M == float("-inf"), 0.0, M)
    L = tl.zeros([SB], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for s0 in range(0, nseg, SB):
        s = s0 + s_all
        m = tl.load(M_IN + (lo + s) * QP + g, mask=s < nseg, other=float("-inf"))
        l = tl.load(L_IN + (lo + s) * QP + g, mask=s < nseg, other=0.0)
        w = tl.math.exp2(m - M)
        L += w * l
        live = (s < nseg) & (m > float("-inf"))
        a = tl.load(ACC_IN + ((lo + s).to(tl.int64) * QP + g)[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        acc += tl.sum(a * w[:, None], 0)
    Ls = tl.sum(L, 0)
    out = tl.where(Ls > 0, acc / Ls, 0.0)
    tl.store(O + row.to(tl.int64) * O_STRIDE + qh * D + d, out.to(O.dtype.element_ty))


@triton.jit
def _qsa_union_tokens_bm(
    IDX, IDX_STRIDE, LENGTH, QPOS, LOC, MAP, MAP_STRIDE, REQ, TS, TM, NTOK, NINV, NIB, PFX, NWMAX,
    IB: tl.constexpr, W: tl.constexpr, RATIO: tl.constexpr, NB: tl.constexpr, NT: tl.constexpr, TB: tl.constexpr,
    WCH: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Kernel U (pool_union_decode._qsa_union_tokens) with a bitmap in place of the sort: the same TS / TM / NTOK /
    NINV. Each row's blocks are OR-ed into a nibble map (8 blocks per word, row j's bit at 4 * (block % 8) + j) that
    stays zero between calls (every word is cleared after use); a block's rank is the count of present blocks below it
    (an exclusive scan of per-word counts), so the list is in ascending block order as kernel U's sort gives."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0)
    i = tl.arange(0, NB)
    j = i // IB
    c = i % IB
    in_rows = j < W
    row = r * W + j
    length = tl.load(LENGTH + row, mask=in_rows, other=0)
    active = tl.load(LOC + row, mask=in_rows, other=0) != 0
    take = in_rows & (c < tl.minimum(length // RATIO, IB))
    blk = tl.load(IDX + row.to(tl.int64) * IDX_STRIDE + c, mask=take, other=-1)
    use = take & active & (blk >= 0)
    inv = tl.where(
        take,
        tl.where(blk < 0, RATIO, tl.minimum(RATIO, tl.maximum(0, blk * RATIO + RATIO - length))),
        0,
    )
    b = tl.where(use, blk, 0)
    wd = b >> 3
    sh = (b & 7) * 4
    nib = NIB + r.to(tl.int64) * NWMAX
    tl.atomic_or(nib + wd, (1 << (sh + j)).to(tl.int32), mask=use, sem="relaxed")
    nw = (tl.max(tl.where(use, b, -1), 0) + 8) // 8
    tl.debug_barrier()
    pfx = PFX + r.to(tl.int64) * NWMAX
    carry = 0
    for w0 in range(0, nw, WCH):
        w = w0 + tl.arange(0, WCH)
        x = tl.load(nib + w, mask=w < nw, other=0, cache_modifier=".cg")
        y = (x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x11111111
        cnt = tl.extra.cuda.libdevice.popc(y)
        tl.store(pfx + w, carry + tl.cumsum(cnt, 0) - cnt, mask=w < nw)
        carry += tl.sum(cnt, 0)
    ucnt = carry
    tl.debug_barrier()
    x = tl.load(nib + wd, mask=use, other=0, cache_modifier=".cg")
    y = (x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x11111111
    rank = tl.load(pfx + wd, mask=use, other=0) + tl.extra.cuda.libdevice.popc(y & ((1 << sh) - 1))
    mask = (x >> sh) & 15
    owner = use & ((mask & ((1 << j) - 1)) == 0)  # the lowest row holding the block writes it

    req = tl.load(REQ + r * W).to(tl.int64)
    map_base = MAP + req * MAP_STRIDE
    ts_base = TS + r.to(tl.int64) * NT
    tm_base = TM + r.to(tl.int64) * NT
    for t in tl.static_range(RATIO):
        pos = b * RATIO + t
        below = tl.zeros([NB], tl.int32)
        for jj in tl.static_range(W):
            below = below | tl.where(pos < tl.load(LENGTH + r * W + jj), 1 << jj, 0)
        tok_slot = tl.load(map_base + pos, mask=owner, other=0)
        tl.store(ts_base + rank * RATIO + t, tok_slot, mask=owner)
        tl.store(tm_base + rank * RATIO + t, mask & below, mask=owner)
    tl.debug_barrier()
    tl.store(nib + wd, 0, mask=owner)  # leave the map zero for the next call

    # uncompressed tails, as kernel U
    tbase = 1073741824
    for jj in tl.static_range(W):
        q_j = tl.load(QPOS + r * W + jj)
        act_j = tl.load(LOC + r * W + jj) != 0
        tbase = tl.minimum(tbase, tl.where(act_j, (q_j + 1) // RATIO * RATIO, 1073741824))
    tp = tbase + tl.arange(0, TB)
    tmask = tl.zeros([TB], tl.int32)
    for jj in tl.static_range(W):
        q_j = tl.load(QPOS + r * W + jj)
        len_j = tl.load(LENGTH + r * W + jj)
        act_j = tl.load(LOC + r * W + jj) != 0
        ts_j = (q_j + 1) // RATIO * RATIO
        te_j = tl.minimum(tl.minimum(q_j + 1, len_j), ts_j + RATIO - 1)
        tmask = tmask | tl.where(act_j & (tp >= ts_j) & (tp < te_j), 1 << jj, 0)
    keep = tmask != 0
    tidx = tl.cumsum(keep.to(tl.int32), 0) - 1
    tslot = tl.load(map_base + tp, mask=keep, other=0)
    tl.store(ts_base + ucnt * RATIO + tidx, tslot, mask=keep)
    tl.store(tm_base + ucnt * RATIO + tidx, tmask, mask=keep)
    tl.store(NTOK + r, ucnt * RATIO + tl.sum(keep.to(tl.int32), 0))

    jr = tl.arange(0, NB // IB)
    rrow = r * W + jr
    rin = jr < W
    rlen = tl.load(LENGTH + rrow, mask=rin, other=0)
    rq = tl.load(QPOS + rrow, mask=rin, other=0)
    ract = tl.load(LOC + rrow, mask=rin, other=0) != 0
    n = tl.minimum(rlen // RATIO, IB) * RATIO
    tail_start = (rq + 1) // RATIO * RATIO
    tail_count = tl.maximum(0, tl.minimum(rq + 1, rlen) - tail_start)
    inv_rows = tl.sum(tl.reshape(inv, (NB // IB, IB)), 1)
    tl.store(NINV + rrow, tl.where(ract, inv_rows, n + tail_count), mask=rin)


@triton.jit
def _qsa_union_tokens_bm2(
    IDX, IDX_STRIDE, LENGTH, QPOS, LOC, MAP, MAP_STRIDE, REQ, TS, TM, NTOK, NINV, NIB, NWMAX,
    IB: tl.constexpr, W: tl.constexpr, RATIO: tl.constexpr, NB: tl.constexpr, NT: tl.constexpr, TB: tl.constexpr,
    WCH: tl.constexpr, NCH: tl.constexpr, USE_PDL: tl.constexpr,
):
    """_qsa_union_tokens_bm with three dependent memory round trips instead of about seven: every independent load
    first; the map OR, the block's token slots and the tails' slots together; then one scan of the map, with each
    block's word count prefix taken on chip (tl.gather) instead of through memory. Same outputs as kernel U."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0)
    i = tl.arange(0, NB)
    j = i // IB
    c = i % IB
    in_rows = j < W
    row = r * W + j
    # round trip 1: everything that depends on nothing
    length = tl.load(LENGTH + row, mask=in_rows, other=0)
    active = tl.load(LOC + row, mask=in_rows, other=0) != 0
    blk_raw = tl.load(IDX + row.to(tl.int64) * IDX_STRIDE + c, mask=in_rows, other=-1)
    req = tl.load(REQ + r * W).to(tl.int64)
    jr = tl.arange(0, NB // IB)
    rrow = r * W + jr
    rin = jr < W
    rlen = tl.load(LENGTH + rrow, mask=rin, other=0)
    rq = tl.load(QPOS + rrow, mask=rin, other=0)
    ract = tl.load(LOC + rrow, mask=rin, other=0) != 0
    take = in_rows & (c < tl.minimum(length // RATIO, IB))
    blk = tl.where(take, blk_raw, -1)
    use = take & active & (blk >= 0)
    inv = tl.where(
        take,
        tl.where(blk < 0, RATIO, tl.minimum(RATIO, tl.maximum(0, blk * RATIO + RATIO - length))),
        0,
    )
    b = tl.where(use, blk, 0)
    wd = b >> 3
    sh = (b & 7) * 4
    nib = NIB + r.to(tl.int64) * NWMAX
    map_base = MAP + req * MAP_STRIDE
    # round trip 2: the map OR, the block's RATIO token slots, the tails' slots
    tl.atomic_or(nib + wd, (1 << (sh + j)).to(tl.int32), mask=use, sem="relaxed")
    tt = tl.arange(0, RATIO)
    pos = b[:, None] * RATIO + tt[None, :]
    tok_slot = tl.load(map_base + pos, mask=use[:, None], other=0)
    below = tl.zeros([NB, RATIO], tl.int32)
    for jj in tl.static_range(W):
        len_jj = tl.sum(tl.where(jr == jj, rlen, 0), 0)
        below = below | tl.where(pos < len_jj, 1 << jj, 0)
    tbase = tl.min(tl.where(ract, (rq + 1) // RATIO * RATIO, 1073741824), 0)
    tp = tbase + tl.arange(0, TB)
    tmask = tl.zeros([TB], tl.int32)
    for jj in tl.static_range(W):
        q_j = tl.sum(tl.where(jr == jj, rq, 0), 0)
        len_j = tl.sum(tl.where(jr == jj, rlen, 0), 0)
        act_j = tl.sum(tl.where((jr == jj) & ract, 1, 0), 0) != 0
        ts_j = (q_j + 1) // RATIO * RATIO
        te_j = tl.minimum(tl.minimum(q_j + 1, len_j), ts_j + RATIO - 1)
        tmask = tmask | tl.where(act_j & (tp >= ts_j) & (tp < te_j), 1 << jj, 0)
    keep = tmask != 0
    tslot = tl.load(map_base + tp, mask=keep, other=0)
    n_rows = tl.minimum(rlen // RATIO, IB) * RATIO
    tail_start = (rq + 1) // RATIO * RATIO
    tail_count = tl.maximum(0, tl.minimum(rq + 1, rlen) - tail_start)
    inv_rows = tl.sum(tl.reshape(inv, (NB // IB, IB)), 1)
    tl.store(NINV + rrow, tl.where(ract, inv_rows, n_rows + tail_count), mask=rin)
    nw = (tl.max(tl.where(use, b, -1), 0) + 8) // 8
    tl.debug_barrier()
    # round trip 3: the map; each block's rank = present blocks in lower words + in its word below it
    ucnt = 0
    pw = tl.zeros([NB], tl.int32)
    xw = tl.zeros([NB], tl.int32)
    for ch in tl.static_range(NCH):
        w = ch * WCH + tl.arange(0, WCH)
        x = tl.load(nib + w, mask=w < nw, other=0, cache_modifier=".cg")
        y = (x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x11111111
        cnt = tl.extra.cuda.libdevice.popc(y)
        pre = ucnt + tl.cumsum(cnt, 0) - cnt
        here = (wd >= ch * WCH) & (wd < (ch + 1) * WCH)
        loc_w = tl.where(here, wd - ch * WCH, 0)
        pw = tl.where(here, tl.gather(pre, loc_w, 0), pw)
        xw = tl.where(here, tl.gather(x, loc_w, 0), xw)
        ucnt += tl.sum(cnt, 0)
    yw = (xw | (xw >> 1) | (xw >> 2) | (xw >> 3)) & 0x11111111
    rank = pw + tl.extra.cuda.libdevice.popc(yw & ((1 << sh) - 1))
    mask = (xw >> sh) & 15
    owner = use & ((mask & ((1 << j) - 1)) == 0)  # the lowest row holding the block writes it
    dst = r.to(tl.int64) * NT + rank[:, None] * RATIO + tt[None, :]
    tl.store(TS + dst, tok_slot, mask=owner[:, None])
    tl.store(TM + dst, mask[:, None] & below, mask=owner[:, None])
    tidx = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(TS + r.to(tl.int64) * NT + ucnt * RATIO + tidx, tslot, mask=keep)
    tl.store(TM + r.to(tl.int64) * NT + ucnt * RATIO + tidx, tmask, mask=keep)
    tl.store(NTOK + r, ucnt * RATIO + tl.sum(keep.to(tl.int32), 0))
    tl.debug_barrier()
    tl.store(nib + wd, 0, mask=owner)  # leave the map zero for the next call


# Kernel U with a bitmap instead of the sort (default off); the same lists, so attention is unchanged bit for bit
UNION_BM = _env_flag("SGLANG_QSA_K6B_UNION_BM")
UNION_BM_WARPS = _env_num("SGLANG_QSA_K6B_UNION_BM_WARPS", 16, int)
UNION_BM_V = _env_num("SGLANG_QSA_K6B_UNION_BM_V", 2, int)
_NIB_CACHE: dict = {}


def union_tokens_bm(block_indices, sequence_lens, query_positions, loc, req_to_token, row_requests, tok_slots,
                    tok_masks, ntok, ninv, requests, width, ratio, nb, nt, tb, pdl):
    """Launch the bitmap kernel U. The nibble map is a per-device buffer kept zero by the kernel itself (allocated
    zeroed on first use, which the graph runner's eager warmup reaches before capture)."""
    nwmax = triton.cdiv(req_to_token.shape[1], ratio * 8)
    dev = block_indices.device
    key = (dev, nwmax)
    buf = _NIB_CACHE.get(key)
    if buf is None or buf[0].numel() < requests * nwmax:
        cap = max(requests, 160) * nwmax
        buf = (torch.zeros(cap, dtype=torch.int32, device=dev), torch.empty(cap, dtype=torch.int32, device=dev))
        _NIB_CACHE[key] = buf
    if UNION_BM_V == 2:
        _qsa_union_tokens_bm2[(requests,)](
            block_indices, block_indices.stride(0), sequence_lens, query_positions, loc, req_to_token,
            req_to_token.stride(0), row_requests, tok_slots, tok_masks, ntok, ninv, buf[0], nwmax,
            block_indices.shape[1], width, ratio, nb, nt, tb, 4096, triton.cdiv(nwmax, 4096), pdl,
            num_warps=UNION_BM_WARPS, **({"launch_pdl": True} if pdl else {}),
        )
        return
    _qsa_union_tokens_bm[(requests,)](
        block_indices, block_indices.stride(0), sequence_lens, query_positions, loc, req_to_token,
        req_to_token.stride(0), row_requests, tok_slots, tok_masks, ntok, ninv, buf[0], buf[1], nwmax,
        block_indices.shape[1], width, ratio, nb, nt, tb, 4096, pdl,
        num_warps=UNION_BM_WARPS, **({"launch_pdl": True} if pdl else {}),
    )


# Persistent stream-K attention in place of the split grid (default off)
PERSIST = _env_flag("SGLANG_QSA_K6B_PERSIST")
# Q buffers of the persistent kernel (2 lets the next segment's Q load ahead when shared memory allows)
PERSIST_NQ = _env_num("SGLANG_QSA_K6B_PERSIST_NQ", 1, int)
PS_MODE = 0  # bench only: 1 = one CTA per item
# softmax warpgroups of the persistent kernel: 2 splits the q columns between two 4-warp partitions
PS_SPLIT = _env_num("SGLANG_QSA_K6B_PERSIST_SPLIT", 1, int)
PS_MAXNREG = _env_num("SGLANG_QSA_K6B_PERSIST_MAXNREG", 96, int)
PS_REGS = tuple(int(x) for x in os.environ.get("SGLANG_QSA_K6B_PERSIST_REGS", "120:104:48:48").replace(",", ":").split(":"))
PS_DEBUG = None  # bench only: a dict receives the partial buffers


def union_ps_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt, pdl=False):
    """The persistent stream-K kernel 2 and its merge over kernel U's lists; writes out [rows, QH * D]."""
    rows = q3.shape[0]
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    qh = q3.shape[1]
    gq = qh // kv_heads
    qp = 64
    dev = q3.device
    grid = _num_sms(dev) if PS_MODE != 1 else requests * kv_heads
    nslots = grid + requests * kv_heads
    m_buf = torch.empty(nslots * qp, dtype=torch.float32, device=dev)
    l_buf = torch.empty(nslots * qp, dtype=torch.float32, device=dev)
    acc_buf = torch.empty(nslots * qp * dim, dtype=torch.float32, device=dev)
    seg = torch.empty(2 * requests * kv_heads, dtype=torch.int32, device=dev)
    seg0, segl = seg[: requests * kv_heads], seg[requests * kv_heads:]
    dbg = torch.zeros(65536 + 8 * 16 * 64, dtype=torch.int64, device=dev) if PS_DEBUG is not None else seg
    LAST_KERNEL["union_ps"] = _qsa_pool_union_ps[(grid,)](
        q3, _pool_desc(k_cache), _pool_desc(v_cache), tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
        seg0, segl, float(scale) * LOG2E, q3.stride(0), requests, dbg,
        kv_heads, dim, gq, qp, width, nt, max(128, triton.next_power_of_2(requests)), PERSIST_NQ, RESCALE_LOG2,
        bool(pdl), PS_MODE, PS_SPLIT, *PS_REGS,
        num_warps=4,
        maxnreg=128 if PS_SPLIT == 1 else PS_MAXNREG,
        **({"launch_pdl": True} if pdl else {}),
    )
    if PS_DEBUG is not None:
        PS_DEBUG.update(m=m_buf, l=l_buf, acc=acc_buf, seg0=seg0, segl=segl, grid=grid, dbg=dbg)
        if PS_DEBUG.get("stop"):
            return out
    _qsa_pool_union_merge_ps[(rows * qh,)](
        m_buf, l_buf, acc_buf, ntok, seg0, segl, out, out.stride(0), kv_heads, dim, gq, qp, width, 8, True,
        num_warps=2, launch_pdl=True,
    )
    return out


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


def union_ws4_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
                     pdl=False, grid=None):
    """ws4 (balanced one-wave grid) and its merge over kernel U's lists; writes out [rows, QH * D]."""
    rows = q3.shape[0]
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    qh = q3.shape[1]
    gq = qh // kv_heads
    qp = 64
    dev = q3.device
    grid = max(_num_sms(dev) if grid is None else grid, kv_heads * requests)
    m_buf = torch.empty(grid * qp, dtype=torch.float32, device=dev)
    l_buf = torch.empty(grid * qp, dtype=torch.float32, device=dev)
    acc_buf = torch.empty(grid * qp * dim, dtype=torch.float32, device=dev)
    seg = torch.empty(2 * requests * kv_heads, dtype=torch.int32, device=dev)
    seg0, segn = seg[: requests * kv_heads], seg[requests * kv_heads:]
    loader = int(WS4_LOADER == 1 and _ac is not None)
    if WS5:
        LAST_KERNEL["union_ws5"] = _qsa_pool_union_ws5[(grid,)](
            q3, _pool_desc(k_cache), _pool_desc(v_cache), tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
            seg0, segn, float(scale) * LOG2E, q3.stride(0), requests, grid, kv_heads, dim, gq, qp, width, nt,
            RESCALE_LOG2, bool(pdl), WS3_NS, WS3_NBV, max(128, triton.next_power_of_2(requests)), k_cache, v_cache,
            loader,
            num_warps=4,
            maxnreg=128,
            **({"launch_pdl": True} if pdl else {}),
        )
        _qsa_pool_union_merge_w4[(rows * qh,)](
            m_buf, l_buf, acc_buf, seg0, segn, out, out.stride(0), kv_heads, dim, gq, qp, width, 4, True,
            num_warps=2, launch_pdl=True,
        )
        return out
    LAST_KERNEL["union_ws4"] = _qsa_pool_union_ws4[(grid,)](
        q3, _pool_desc(k_cache), _pool_desc(v_cache), tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf, seg0,
        segn, float(scale) * LOG2E, q3.stride(0), requests, grid, kv_heads, dim, gq, qp, width, nt, RESCALE_LOG2,
        bool(pdl), WS3_NS, WS3_NBV, max(128, triton.next_power_of_2(requests)), WS4_PIPE,
        k_cache, v_cache, int(WS4_LOADER == 1 and _ac is not None and WS4_PIPE == 1),
        num_warps=4,
        maxnreg=128,
        **({"launch_pdl": True} if pdl else {}),
    )
    _qsa_pool_union_merge_w4[(rows * qh,)](
        m_buf, l_buf, acc_buf, seg0, segn, out, out.stride(0), kv_heads, dim, gq, qp, width, 4, True,
        num_warps=2, launch_pdl=True,
    )
    return out


def union_ws_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
                    splits=None, pdl=False, ws2=None, ws3=None, ws4=None):
    """The warp-specialized kernel 2 and kernel 3 (merge) over kernel U's lists; writes out [rows, QH * D]."""
    # ws4 only where one wave holds every (request, kv head): past that it is the split-1 grid with extra setup
    if (WS4 if ws4 is None else ws4) and k_cache.shape[1] * requests <= _num_sms(q3.device):
        return union_ws4_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale,
                                nt, pdl=pdl)
    if (WS4 if ws4 is None else ws4) and WS4_WAVES > 0:
        sms = _num_sms(q3.device)
        waves = max(WS4_WAVES, -(-k_cache.shape[1] * requests // sms))
        return union_ws4_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale,
                                nt, pdl=pdl, grid=waves * sms)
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
    qb = width * gq - 32
    if WS3 if ws3 is None else ws3:
        LAST_KERNEL["union_ws3"] = _qsa_pool_union_ws3[(requests, kv_heads, splits)](
            q3, _pool_desc(k_cache), _pool_desc(v_cache), tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
            float(scale) * LOG2E, q3.stride(0), splits, kv_heads, dim, gq, qp, width, nt, RESCALE_LOG2, bool(pdl),
            WS3_NS, WS3_NBV,
            num_warps=4,
            maxnreg=128,
            **({"launch_pdl": True} if pdl else {}),
        )
    elif (WS2 if ws2 is None else ws2) and qb in (16, 32):
        LAST_KERNEL["union_ws2"] = _qsa_pool_union_ws2[(requests, kv_heads, splits)](
            q3, _pool_desc(k_cache), _pool_desc(v_cache), tok_slots, tok_masks, ntok, ninv, m_buf, l_buf, acc_buf,
            float(scale) * LOG2E, q3.stride(0), splits, kv_heads, dim, gq, qp, width, nt, RESCALE_LOG2, bool(pdl),
            32, qb, WS2_NP, WS2_NBV,
            num_warps=4,
            maxnreg=128,
            **({"launch_pdl": True} if pdl else {}),
        )
    else:
        LAST_KERNEL["union_ws"] = _qsa_pool_union_ws[(requests, kv_heads, splits)](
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
            num_warps=4,
            maxnreg=128,
            **({"launch_pdl": True} if pdl else {}),
        )
    sb = min(16, triton.next_power_of_2(splits))
    union._qsa_pool_union_merge[(rows * qh,)](
        m_buf, l_buf, acc_buf, out, out.stride(0), kv_heads, dim, gq, qp, width, splits, sb, True,
        num_warps=2, launch_pdl=True,
    )
    return out


# QSAF2 (12-15): SGLANG_Q38_QSA_TRT_VERIFY=1 off sm_103 too: TRT-LLM's grouped e4m3 verify (pool_union_ws_sm103's
# _trt_verify) in front of ws4, with the sm_103-only "qsa_fp8_verify" gate opened for this GPU. Q2 vs ws4.
_TRT_VERIFY = _env_flag("SGLANG_Q38_QSA_TRT_VERIFY")


def _trt_verify_any(q3, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens, query_positions,
                    width, scale, ratio, out, kv_written=False, gate=None):
    from sglang.kernels.ops.gemm.mid_rows import archs
    from sglang.srt.layers.attention.qsa import pool_union_ws_sm103 as ws103

    cap = tuple(torch.cuda.get_device_capability(q3.device))
    if cap not in archs.FAST_PATHS["qsa_fp8_verify"]:
        archs.FAST_PATHS["qsa_fp8_verify"] = frozenset(archs.FAST_PATHS["qsa_fp8_verify"] | {cap})
    return ws103._trt_verify(q3, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens,
                             query_positions, width, scale, ratio, out, kv_written=kv_written, gate=gate)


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
    gate=None,
    **launch,
):
    """union.qsa_pool_union_decode with kernel 2 warp-specialized; the same arguments and result.

    ``gate`` (bf16 [rows, heads * dim], QSAD1 Q3): the TRT grouped verify applies the output gate and the call
    returns (out, True); every other path returns (out, False) and leaves the gate to the caller.

    Shapes the kernel does not serve (see supported) take union.qsa_pool_union_decode unchanged, with
    ``launch`` (union.LAUNCH) as its launch config."""
    served = supported(q, k_cache, width)
    _log_engaged(block_indices.shape[0], width, k_cache.shape[1], q.device, served)
    if not served:
        res = union.qsa_pool_union_decode(
            q, k_cache, v_cache, k_new, v_new, loc, req_to_token, row_requests, block_indices, sequence_lens,
            query_positions, width, scale, ratio=ratio, out=out, pdl=pdl, write_new_kv=write_new_kv, **launch,
        )
        return res if gate is None else (res, False)
    rows, ib = block_indices.shape
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    q3 = q.view(rows, -1, dim)
    qh = q3.shape[1]
    assert rows % width == 0
    assert q3.stride(2) == 1 and q3.stride(1) == dim
    assert k_new.stride(-1) == 1 and k_new.shape[-1] * k_new.shape[-2] == kv_heads * dim
    assert k_new.dtype == v_new.dtype == k_cache.dtype == v_cache.dtype or (
        FUSED_FP8_KV_WRITE and k_new.dtype == v_new.dtype == torch.bfloat16 and k_cache.dtype == v_cache.dtype
    )
    out_given = out is not None
    if out is None:
        out = torch.empty(rows, qh * dim, dtype=q.dtype, device=q.device)
    if rows == 0:
        return out if gate is None else (out, False)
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
        from sglang.srt.layers.attention.qsa import pool_union_ws_sm103 as ws103

        res = _trt_verify_any(q3, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens,
                              query_positions, width, scale, ratio,
                              out if (out_given or not ws103._L51_GLUE) else None, kv_written=write_new_kv,
                              gate=gate)
        if res is not None:
            return res if gate is None else (res, True)
    if UNION_BM and width <= 4:  # the nibble map holds 4 rows per block
        union_tokens_bm(block_indices, sequence_lens, query_positions, loc, req_to_token, row_requests, tok_slots,
                        tok_masks, ntok, ninv, requests, width, ratio, nb, nt, tb, pdl)
    else:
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
    if PERSIST:
        res = union_ps_attend(q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
                              pdl=pdl and PDL)
    else:
        res = union_ws_attend(
            q3, k_cache, v_cache, tok_slots, tok_masks, ntok, ninv, out, requests, width, scale, nt,
            splits=_splits_for(requests), pdl=pdl and PDL,
        )
    return res if gate is None else (res, False)
