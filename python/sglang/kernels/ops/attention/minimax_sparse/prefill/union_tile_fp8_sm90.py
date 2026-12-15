"""Fused MiniMax-M3.1 sparse prefill over FP8 (e4m3) KV and index-K caches for SM90.

Indexer + top-k + sparse attention of one prefill call for bf16 Q / index Q, float8_e4m3fn main K / V and index K with
unit per-tensor scales (the stored value is the value), 8 Q heads sharing 1 KV
head, 1 index head, head dims 128, page = sparse block = 128 tokens, top-16 blocks
with the query's own block forced (init 0, local 1), max block score, no sinks, no
index V, block_size_q 1. Verified on H200 for extends up to 8192 tokens per
request and contexts up to 140000 tokens (``MAX_CONTEXT_TOKENS`` is the coverage
bound; the caller falls back above it). Index K widens to bf16 exactly (bf16 x bf16
MMA, fp32 accumulation, as the generic indexer); K / V widen to fp16 exactly and P
is rounded to fp16 before P.V. Selection differs from the bitonic top-k only on
exact score ties at the rank-15/16 boundary (lower block id kept); NaN scores rank
like the bitonic kernel's (-1e30).

Launch chain (every dispatch choice comes from the batch metadata):
  1. ``_score_kernel``: exact block-max index scores into [T, nblk] fp32 (rows padded
     to 16 entries), only the entries the selection reads. K-stationary: a program owns 2 key blocks of one
     request, widens their index K once and streams the idx_q tiles that read them
     (by TMA when the idx_q view is TMA-aligned).
  2. ``_select_row_kernel``: exact top-15 non-local blocks per row + forced local
     block, one 1-warp program per extend token (2 warps from 1024 blocks), bitwise
     threshold search on order-preserving int32 keys. Each row ORs its bit into its
     tile's bitmap in a persistent all-zero workspace; the tile's last row compacts it
     into the tile's union list + 8-bit membership masks and re-zeroes it (rows of
     >= 1024 blocks use a separate ``_union_kernel`` pass). On the dense path each
     program also widens a slice of K / V into the dense fp16 buffers.
  1 + 2 are skipped when every row has <= 16 blocks (trivial selection).
  3. Attention, one of
       dense      (enough tiles, bounded widening): ``_attn_tma_kernel`` over the
                  dense position-indexed fp16 K / V (TMA tiles), or for a trivial
                  selection after ``_widen_kernel``;
       in-register ``_attn_kernel`` (e4m3 -> fp16 by bit moves), with the trivial
                  selection folded in, and split over the union walk with
                  ``_merge_kernel`` when there are fewer tiles than SMs.
Attention tiles (G tokens of one request) are numbered ragged: request b owns tile ids
[off_b, off_b + cdiv(extend_b, G)) with off_b the tiles of the requests before it, so
the tile buffers and the tile grids (one program per tile id) scale with the batch's
total extend tokens, never requests x the longest extend: a reservation of
``max_tokens`` tiles holds every batch of at most ``max_tokens`` tokens. Every
launch after the first uses programmatic dependent launch where the architecture
supports it. Scratch (``UnionTileFp8Scratch``: scores, unions,
dense K / V, split partials, the all-zero select bitmaps) is caller-owned
and passed as fixed views, so a call slices nothing; ``union_tile_fp8_plan`` gives
each call's sizes, ``union_tile_fp8_capacity`` a reservation's. The zero
buffer must start all-zero and every call restores it. Launches go through a
compiled-kernel cache (``_launch``) that skips Triton's per-call argument binding
(~17 -> ~5 us per launch): short extends are host-bound. The kernels specialize only
on constexprs and per-server constants (the score rows are padded to 16 entries),
so ``union_tile_fp8_precompile`` compiles every variant a reservation can reach
before serving.
"""

from __future__ import annotations

import inspect
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import NamedTuple, Optional

import torch
import triton
from triton.runtime import driver
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.minimax_sparse.prefill._union_tile_fp8_sm90_kernels import (
    _attn_kernel,
    _attn_tma_kernel,
    _merge_kernel,
    _score_kernel,
    _select_row_kernel,
    _union_kernel,
    _widen_kernel,
)

try:
    from triton import knobs
    from triton.knobs import HookChain
except ImportError:  # vendor Triton builds without the launch-hook API
    knobs = None

BLOCK = 128  # sparse block = page
TOPK = 16
NUM_Q_HEADS = 8  # heads per attention tile
SUPPORTED_Q_HEADS = (8, 16)  # per KV head: attention TP8, and TP4 as two groups of 8
HEAD_DIM = 128
G = 8  # tokens per attention tile (G * 8 heads = 64 MMA rows, one warpgroup)
UCAP = G * TOPK  # union capacity per tile
LOG2E = 1.4426950408889634
# Coverage bound of the select's lanes (2048 blocks); verified up to 140000 tokens.
MAX_CONTEXT_TOKENS = 2048 * BLOCK
# Launch configs (tuned on H200 on MiniMax-M3.1 TP8 FP8-KV prefill shapes).
SCORE_CFG = {"BQ": 64, "KS": 2, "NUM_STAGES": 3, "num_warps": 4, "TARGET_PROGS": 528}
# per-row select: 1 warp, 2 from 1024 blocks (then a separate union pass); on the
# dense path each program widens >= min_widen_rows K / V rows
SEL_ROW_CFG = {
    "num_warps": 1,
    "num_warps_long": 2,
    "long_nb": 1024,
    "union_warps": 4,
    "min_widen_rows": 16,
}
ATTN_CFG = {"SUBK": 128, "NUM_STAGES": 2, "num_warps": 4}
ATTN_SPLIT = {"TARGET_PROGS": 264, "MAX_SPLIT": 8}  # split walks below one tile per SM
DENSE_CFG = {"BT": 64, "widen_warps": 4, "SUBK": 64, "NUM_STAGES": 3, "num_warps": 4}
SCORE_WAVE_FILL = 0.9  # one request: fewest query groups filling >= 90% of a wave
DENSE_MIN_WAVES = 0.5  # dense when >= half a wave of tiles at one CTA per SM
DENSE_MAX_ROWS_PER_TILE = 256  # ... and <= this many widened K / V rows per tile
DENSE_WIDEN_PER_TOKEN = 4  # ... or (short prefix) <= 4 widened rows per extend token
DENSE_MAX_TOKENS = 1 << 18  # B * max_seqlen_k bound of the dense fp16 K / V buffers
_PART_ROW = G * NUM_Q_HEADS * (HEAD_DIM + 2)  # fp32 (acc, m, l) partial of one tile
SCRATCH_DTYPES = (
    torch.float32,  # score: [T, nblk rounded up to 16] index block scores
    torch.int32,  # uid: [tiles, UCAP] union block ids
    torch.int32,  # umem: [tiles, UCAP] union 8-bit token membership
    torch.int32,  # ucnt: [tiles] union sizes
    torch.int32,  # select_zero: [tiles, NB + 1] all-zero select bitmaps + counters
    torch.float16,  # dense_k: [B * nblk * 128, 128] dense widened K
    torch.float16,  # dense_v
    torch.float32,  # part: split (acc, m, l) partials
    torch.int32,  # tile_map: [tiles, 2] (request, tile in request) of the dense path
)


class UnionTileFp8Scratch(NamedTuple):
    """Caller-owned scratch, field order and dtypes as ``SCRATCH_DTYPES``."""

    score: torch.Tensor
    uid: torch.Tensor
    umem: torch.Tensor
    ucnt: torch.Tensor
    select_zero: torch.Tensor
    dense_k: torch.Tensor
    dense_v: torch.Tensor
    part: torch.Tensor
    tile_map: torch.Tensor
    caps: tuple  # element counts of the nine buffers


# ---------------------------------------------------------------- host launch path

_LCACHE: dict = {}
# set by union_tile_fp8_precompile: _launch compiles the launch's variant, never runs it
_COMPILE_ONLY = False


def _spec(a):
    """A specialisation key at least as fine as Triton's for one launch argument."""
    t = type(a)
    if t is int:  # == 1, divisible by 16, fits int32, fits int64
        return (
            (a == 1)
            + 2 * (a % 16 == 0)
            + 4 * (-2147483648 <= a <= 2147483647)
            + 8 * (a < (1 << 63))
        )
    if t is torch.Tensor:
        return (a.dtype, a.data_ptr() % 16 == 0)
    if t is float:
        return 0.0
    if t is TensorDescriptor:  # everything but the base address value
        return (
            a.base.dtype,
            a.base.data_ptr() % 16 == 0,
            tuple(a.shape),
            tuple(a.strides),
            tuple(a.block_shape),
            a.padding,
            a.round_f32_to_tf32,
        )
    raise TypeError  # anything else goes through the JIT call


def _launch_hooked() -> bool:
    """A profiler hooking Triton launches needs the regular runner."""
    if knobs is None:
        return True
    return any(
        hook is not None and not (isinstance(hook, HookChain) and not hook.calls)
        for hook in (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook)
    )


def _launch(fn, grid, *args, **kw):
    """``fn[grid](*args, **kw)`` without Triton's per-call binding once compiled.

    The cache key holds the kernel, device, constexpr / launch options and a
    per-argument specialisation at least as fine as Triton's; a miss, an argument
    type it does not key, or a launch hook goes through the normal JIT call.
    """
    if _COMPILE_ONLY:
        fn.warmup(*args, grid=grid, **kw)
        return None
    dev = driver.active.get_current_device()
    try:
        key = (id(fn), dev, tuple(kw.items()), tuple([_spec(a) for a in args]))
    except TypeError:
        return fn[grid](*args, **kw)
    hit = _LCACHE.get(key)
    if hit is None or _launch_hooked():
        compiled = fn[grid](*args, **kw)
        if hit is None:
            params = list(inspect.signature(fn.fn).parameters.values())[len(args) :]
            tail = tuple(kw[p.name] if p.name in kw else p.default for p in params)
            _LCACHE[key] = (compiled, tail)
        return compiled
    compiled, tail = hit
    g = tuple(grid) + (1, 1)
    stream = driver.active.get_current_stream(dev)
    compiled.run(
        g[0],
        g[1],
        g[2],
        stream,
        compiled.function,
        compiled.packed_metadata,
        None,
        None,
        None,
        *args,
        *tail,
    )
    return compiled


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _pow2(n: int) -> int:  # smallest power of two >= n
    return 1 << max(0, n - 1).bit_length()


def _score_stride(nblk: int) -> int:
    # score row stride: a multiple of 16 for any block count (aligned row loads, and
    # one specialisation of the stride argument)
    return _cdiv(nblk, 16) * 16


_NUM_SMS: dict = {}


def _num_sms(dev: torch.device) -> int:
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _NUM_SMS:
        _NUM_SMS[key] = torch.cuda.get_device_properties(key).multi_processor_count
    return _NUM_SMS[key]


# ---------------------------------------------------------------- planning


class UnionTileFp8Plan(NamedTuple):
    """Dispatch of one call (host math on the batch metadata) and its scratch."""

    path: str  # trivial_dense / dense / trivial_inreg / inreg / split
    trivial: bool
    dense: bool
    nsplit: int
    nblk: int
    # ragged tile ids the tile grids cover: >= the batch's sum of cdiv(extend_i, G)
    n_tiles: int
    widen_rows: int  # dense K / V rows widened per select program (0: not dense)
    numels: tuple  # element counts per UnionTileFp8Scratch buffer


def _plan_numels(*, T, B, nblk, n_tiles, trivial, dense, nsplit, groups):
    unions = n_tiles if dense or not trivial else 0
    dense_n = B * nblk * BLOCK * HEAD_DIM if dense else 0
    # split partials: one set per group of 8 heads
    part = groups * n_tiles * nsplit * _PART_ROW if nsplit > 1 else 0
    return (
        0 if trivial else T * _score_stride(nblk),
        unions * UCAP,
        unions * UCAP,
        unions,
        0 if trivial else n_tiles * (max(_pow2(nblk), 16) + 1),
        dense_n,
        dense_n,
        part,
        2 * n_tiles if dense else 0,
    )


def _widen_rows(*, T: int, dense_tokens: int) -> int:
    """Dense K / V rows per select program (one per extend token): at least
    ``min_widen_rows``, a multiple of the chunk width WB (16, or 32 above 16 rows) so
    a chunk never straddles two requests' rows."""
    rows = max(SEL_ROW_CFG["min_widen_rows"], _cdiv(dense_tokens, T))
    wb = 16 if rows <= 16 else 32
    return _cdiv(rows, wb) * wb


def union_tile_fp8_plan(
    *,
    num_tokens: int,
    batch: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_sms: int,
    num_q_heads: int = NUM_Q_HEADS,
) -> UnionTileFp8Plan:
    T, B = num_tokens, batch
    nblk = _cdiv(max_seqlen_k, BLOCK)
    # sum of cdiv(extend_i, G) <= both bounds; equal to cdiv(T, G) for one request
    n_tiles = min(B * _cdiv(max_seqlen_q, G), (T + B * (G - 1)) // G)
    trivial = nblk <= TOPK
    dense_tokens = B * nblk * BLOCK
    dense = dense_tokens <= DENSE_MAX_TOKENS and (
        (
            T >= DENSE_MIN_WAVES * num_sms * G
            and dense_tokens * G <= DENSE_MAX_ROWS_PER_TILE * T
        )
        or dense_tokens <= DENSE_WIDEN_PER_TOKEN * T
    )
    widen_rows = _widen_rows(T=T, dense_tokens=dense_tokens) if dense else 0
    nsplit = 1
    if not dense and n_tiles < num_sms:
        nsplit = min(
            ATTN_SPLIT["MAX_SPLIT"], _cdiv(ATTN_SPLIT["TARGET_PROGS"], n_tiles)
        )
    if dense:
        path = "trivial_dense" if trivial else "dense"
    elif nsplit > 1:
        path = "split"
    else:
        path = "trivial_inreg" if trivial else "inreg"
    numels = _plan_numels(
        T=T,
        B=B,
        nblk=nblk,
        n_tiles=n_tiles,
        trivial=trivial,
        dense=dense,
        nsplit=nsplit,
        groups=num_q_heads // NUM_Q_HEADS,
    )
    return UnionTileFp8Plan(
        path,
        trivial,
        dense,
        nsplit,
        nblk,
        n_tiles,
        widen_rows,
        numels,
    )


def union_tile_fp8_capacity(
    *, max_tokens: int, max_seqlen_k: int, num_sms: int, num_q_heads: int = NUM_Q_HEADS
) -> tuple:
    """Element counts per scratch buffer covering every plan with T <= max_tokens
    and max_seqlen_k up to the given bound (a ragged tile holds >= 1 token, so
    ``max_tokens`` tiles)."""
    nblk = _cdiv(max_seqlen_k, BLOCK)
    max_tiles = max_tokens
    dense_n = DENSE_MAX_TOKENS * HEAD_DIM
    groups = num_q_heads // NUM_Q_HEADS
    return (
        max_tokens * _score_stride(nblk),
        max_tiles * UCAP,
        max_tiles * UCAP,
        max_tiles,
        max_tiles * (max(_pow2(nblk), 16) + 1),
        dense_n,
        dense_n,
        groups * (num_sms - 1) * ATTN_SPLIT["MAX_SPLIT"] * _PART_ROW,
        2 * max_tiles,
    )


def _check_inputs(q, idx_q, k_cache, v_cache, idx_k_cache, cu_seqlens):
    if q.dtype != torch.bfloat16 or idx_q.dtype != torch.bfloat16:
        raise ValueError(f"q / idx_q must be bf16, got {q.dtype} / {idx_q.dtype}")
    qs = q.shape[1:]
    # the 8-head check first: a torch.Size membership test costs ~0.6 us per eager call
    if (
        qs != (NUM_Q_HEADS, HEAD_DIM) and qs != (2 * NUM_Q_HEADS, HEAD_DIM)
    ) or idx_q.shape[1:] != (1, HEAD_DIM):
        raise ValueError(
            f"q {tuple(q.shape)} / idx_q {tuple(idx_q.shape)}: expected "
            f"[T, 8 or 16, {HEAD_DIM}] / [T, 1, {HEAD_DIM}]"
        )
    if q.stride(2) != 1 or idx_q.stride(2) != 1 or idx_q.shape[0] != q.shape[0]:
        raise ValueError("q / idx_q need unit last stride and equal token counts")
    for t in (k_cache, v_cache, idx_k_cache):
        if t.dtype != torch.float8_e4m3fn or t.shape[1:] != (1, HEAD_DIM):
            raise ValueError(
                f"expected float8_e4m3fn [S, 1, {HEAD_DIM}] caches, "
                f"got {t.dtype} {tuple(t.shape)}"
            )
        if t.stride(2) != 1:
            raise ValueError("caches need a unit last stride")
    if cu_seqlens.dtype != torch.int32:
        raise ValueError(f"cu_seqlens must be int32, got {cu_seqlens.dtype}")


def _score_groups(*, T, B, max_q, n_kp, num_sms):
    """Query-tile groups per key-block program of the score kernel."""
    sbq = SCORE_CFG["BQ"]
    nqg = max(
        1, min(_cdiv(max_q, sbq), _cdiv(SCORE_CFG["TARGET_PROGS"] * max_q, n_kp * T))
    )
    if B == 1:
        # fewer, longer programs when that fills the last wave (2 CTAs per SM) at
        # least as well
        slots = 2 * num_sms
        for c in range(1, nqg + 1):
            if (n_kp * c / slots) / _cdiv(n_kp * c, slots) >= SCORE_WAVE_FILL:
                return c
    return nqg


# ---------------------------------------------------------------- entry point


def flash_prefill_union_tile_fp8_sm90(
    q: torch.Tensor,  # [T, 8 or 16, 128] bf16
    idx_q: torch.Tensor,  # [T, 1, 128] bf16
    k_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn, paged by 128-token pages
    v_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn
    idx_k_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn
    req_to_token: torch.Tensor,  # [max_reqs, max_kv_len] int32
    slot_ids: torch.Tensor,  # [B] int64
    cu_seqlens: torch.Tensor,  # [B + 1] int32, extend tokens
    seq_lens: torch.Tensor,  # [B] int32, prefix + extend
    prefix_lens: torch.Tensor,  # [B] int32
    max_seqlen_q: int,
    max_seqlen_k: int,
    sm_scale: float,
    scratch: UnionTileFp8Scratch,
    # a plan the caller already fitted to this scratch (else planned and checked here)
    plan: Optional[UnionTileFp8Plan] = None,
) -> tuple:
    """Sparse prefill attention and its block selection over FP8 caches.

    Returns ``o`` [T, H, 128] bf16 and ``topk_idx`` [1, T, 16] int32 (selected
    block ids ascending, -1 tail), the layout ``flash_prefill_with_topk_index``
    returns for one index head with block_size_q 1.
    """
    _check_inputs(q, idx_q, k_cache, v_cache, idx_k_cache, cu_seqlens)
    T, H, D = q.shape
    dev = q.device
    topk_idx = torch.empty((1, T, TOPK), dtype=torch.int32, device=dev)
    o = torch.empty((T, H, D), dtype=q.dtype, device=dev)
    if T == 0:
        return o, topk_idx
    if max_seqlen_k > MAX_CONTEXT_TOKENS:
        raise ValueError(f"max_seqlen_k {max_seqlen_k} > {MAX_CONTEXT_TOKENS}")
    num_sms = _num_sms(dev)
    if plan is None:
        plan = union_tile_fp8_plan(
            num_tokens=T,
            batch=cu_seqlens.shape[0] - 1,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_sms=num_sms,
            num_q_heads=H,
        )
        if any(n > cap for n, cap in zip(plan.numels, scratch.caps)):
            raise ValueError(f"scratch too small for plan {plan}")
    pdl = is_arch_support_pdl()
    if plan.dense and plan.trivial:
        _widen_trivial(
            plan=plan,
            k_cache=k_cache,
            v_cache=v_cache,
            r2t=req_to_token,
            cu=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            slot_ids=slot_ids,
            topk_idx=topk_idx,
            scratch=scratch,
        )
    if not plan.trivial:
        _score_select(
            plan=plan,
            idx_q=idx_q,
            idx_k_cache=idx_k_cache,
            k_cache=k_cache,
            v_cache=v_cache,
            r2t=req_to_token,
            cu=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            slot_ids=slot_ids,
            topk_idx=topk_idx,
            scratch=scratch,
            max_seqlen_q=max_seqlen_q,
            num_sms=num_sms,
            pdl=pdl,
        )
    qk_scale = sm_scale * LOG2E
    # attention TP4 serves 16 heads per KV head: the attention kernels take the group of
    # 8 heads as a grid axis (GROUPS), over the same unions and dense K / V; with 8 heads
    # they compile and launch as without the axis
    if plan.dense:
        _dense_attention(
            plan=plan,
            q=q,
            o=o,
            cu=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            qk_scale=qk_scale,
            scratch=scratch,
        )
    else:
        _inreg_attention(
            plan=plan,
            q=q,
            o=o,
            k_cache=k_cache,
            v_cache=v_cache,
            r2t=req_to_token,
            cu=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            slot_ids=slot_ids,
            topk_idx=topk_idx,
            qk_scale=qk_scale,
            scratch=scratch,
            pdl=pdl,
        )
    return o, topk_idx


def _widen_trivial(
    *,
    plan,
    k_cache,
    v_cache,
    r2t,
    cu,
    seq_lens,
    prefix_lens,
    slot_ids,
    topk_idx,
    scratch,
):
    """Dense path, trivial selection: widen K / V, write topk_idx and the unions."""
    B = cu.shape[0] - 1
    kstride = plan.nblk * BLOCK  # per-request rows of the dense K / V, whole blocks
    bt = DENSE_CFG["BT"]
    _launch(
        _widen_kernel,
        (_cdiv(kstride, bt), B),
        k_cache,
        v_cache,
        scratch.dense_k,
        scratch.dense_v,
        r2t,
        seq_lens,
        slot_ids,
        k_cache.stride(0),
        v_cache.stride(0),
        r2t.stride(0),
        kstride,
        k_cache.shape[0],
        topk_idx,
        scratch.uid,
        scratch.umem,
        scratch.ucnt,
        cu,
        prefix_lens,
        B,
        scratch.tile_map,
        plan.n_tiles,
        BT=bt,
        D=HEAD_DIM,
        BLK=BLOCK,
        TRIVIAL=True,
        G_=G,
        TOPK_=TOPK,
        UCAP_=UCAP,
        num_warps=DENSE_CFG["widen_warps"],
    )


def _score_select(
    *,
    plan,
    idx_q,
    idx_k_cache,
    k_cache,
    v_cache,
    r2t,
    cu,
    seq_lens,
    prefix_lens,
    slot_ids,
    topk_idx,
    scratch,
    max_seqlen_q,
    num_sms,
    pdl,
    q_tma=None,  # precompile: force the idx_q load variant
):
    """Score + per-row select (+ union) launches of a non-trivial selection."""
    T = idx_q.shape[0]
    B = cu.shape[0] - 1
    nblk, n_tiles = plan.nblk, plan.n_tiles
    max_slots = k_cache.shape[0]
    stride_sn = _score_stride(nblk)
    sbq, sks = SCORE_CFG["BQ"], SCORE_CFG["KS"]
    n_kp = _cdiv(nblk, sks)
    nqg = _score_groups(T=T, B=B, max_q=max_seqlen_q, n_kp=n_kp, num_sms=num_sms)
    if q_tma is None:
        # idx_q tiles by TMA when the view meets TMA's alignment and programs stream
        # several tiles (a one-tile chain only pays the descriptor fetch)
        q_tma = (
            _cdiv(max_seqlen_q, sbq) >= 2 * nqg
            and idx_q.data_ptr() % 16 == 0
            and (idx_q.stride(0) * idx_q.element_size()) % 16 == 0
        )
    q_desc = (
        TensorDescriptor(idx_q, [T, HEAD_DIM], [idx_q.stride(0), 1], [sbq, HEAD_DIM])
        if q_tma
        else 0
    )
    _launch(
        _score_kernel,
        (nqg, n_kp, B),
        idx_q,
        idx_k_cache,
        scratch.score,
        r2t,
        cu,
        seq_lens,
        prefix_lens,
        slot_ids,
        idx_q.stride(0),
        idx_k_cache.stride(0),
        stride_sn,
        r2t.stride(0),
        nqg,
        q_desc,
        max_slots,
        BQ=sbq,
        KS=sks,
        D=HEAD_DIM,
        BLK=BLOCK,
        NUM_STAGES=SCORE_CFG["NUM_STAGES"],
        TOPK_=TOPK,
        QTMA=q_tma,
        num_warps=SCORE_CFG["num_warps"],
    )
    nb = max(_pow2(nblk), 16)
    long_rows = nb >= SEL_ROW_CFG["long_nb"]
    kstride = nblk * BLOCK
    w_rows = plan.widen_rows
    na = nb // 2  # largest power of two < nblk (head), the rest in a short tail
    nt = max(16, _pow2(max(1, nblk - na)))
    _launch(
        _select_row_kernel,
        (T,),
        scratch.score,
        topk_idx,
        scratch.select_zero,
        n_tiles * nb,
        scratch.uid,
        scratch.umem,
        scratch.ucnt,
        cu,
        prefix_lens,
        stride_sn,
        B,
        k_cache,
        v_cache,
        scratch.dense_k,
        scratch.dense_v,
        r2t,
        seq_lens,
        slot_ids,
        k_cache.stride(0),
        v_cache.stride(0),
        r2t.stride(0),
        kstride if plan.dense else 0,
        w_rows,
        max_slots,
        scratch.tile_map,
        n_tiles,
        NA=na,
        NT=nt,
        NBM=nb,
        K_NONLOCAL=TOPK - 1,
        TOPK_=TOPK,
        BLK=BLOCK,
        G_TILE=G,
        UCAP_=UCAP,
        FUSE_UNION=not long_rows,
        WIDEN=plan.dense,
        WB=16 if w_rows <= 16 else 32,
        PREFIX=na >= 16,
        num_warps=SEL_ROW_CFG["num_warps_long" if long_rows else "num_warps"],
        launch_pdl=pdl,
    )
    if long_rows:
        _launch(
            _union_kernel,
            (n_tiles,),
            scratch.select_zero,
            scratch.uid,
            scratch.umem,
            scratch.ucnt,
            cu,
            B,
            G_=G,
            NB=nb,
            NA=na,
            NT=nt,
            UCAP_=UCAP,
            num_warps=SEL_ROW_CFG["union_warps"],
            launch_pdl=pdl,
        )


def _dense_attention(*, plan, q, o, cu, seq_lens, prefix_lens, qk_scale, scratch):
    """TMA union-tile attention over the dense fp16 K / V, one program per tile."""
    B = cu.shape[0] - 1
    _, HQ, D = q.shape
    H, groups = NUM_Q_HEADS, HQ // NUM_Q_HEADS
    n_tiles = plan.n_tiles
    kstride = plan.nblk * BLOCK
    subk = DENSE_CFG["SUBK"]
    rows = B * kstride
    kw_desc = TensorDescriptor(scratch.dense_k, [rows, D], [D, 1], [subk, D])
    vw_desc = TensorDescriptor(scratch.dense_v, [rows, D], [D, 1], [subk, D])
    _launch(
        _attn_tma_kernel,
        (n_tiles,) if groups == 1 else (n_tiles, groups),
        q,
        kw_desc,
        vw_desc,
        o,
        scratch.uid,
        scratch.umem,
        scratch.ucnt,
        cu,
        seq_lens,
        prefix_lens,
        q.stride(0),
        q.stride(1),
        o.stride(0),
        o.stride(1),
        kstride,
        B,
        qk_scale,
        scratch.tile_map,
        G_=G,
        H=H,
        D=D,
        BLK=BLOCK,
        UCAP_=UCAP,
        SUBK=subk,
        NUM_STAGES=DENSE_CFG["NUM_STAGES"],
        GROUPS=groups,
        num_warps=DENSE_CFG["num_warps"],
    )


def _inreg_attention(
    *,
    plan,
    q,
    o,
    k_cache,
    v_cache,
    r2t,
    cu,
    seq_lens,
    prefix_lens,
    slot_ids,
    topk_idx,
    qk_scale,
    scratch,
    pdl,
):
    """In-register attention over the paged fp8 K / V (split + merge below one tile
    per SM); a trivial selection is folded in and writes topk_idx."""
    B = cu.shape[0] - 1
    _, HQ, D = q.shape
    H, groups = NUM_Q_HEADS, HQ // NUM_Q_HEADS
    n_tiles = plan.n_tiles
    split = plan.nsplit > 1
    if plan.trivial:  # unions unused: every token selects its blocks 0 .. own
        uid = umem = ucnt = topk_idx
    else:
        uid, umem, ucnt = scratch.uid, scratch.umem, scratch.ucnt
    # the kernel widens K / V to value * 2^-8 (exact bit moves): the 2^8 goes into
    # the softmax scale and the final normalisation
    _launch(
        _attn_kernel,
        (n_tiles, plan.nsplit) if groups == 1 else (n_tiles, plan.nsplit, groups),
        q,
        k_cache,
        v_cache,
        o,
        r2t,
        uid,
        umem,
        ucnt,
        topk_idx,
        cu,
        seq_lens,
        prefix_lens,
        slot_ids,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        v_cache.stride(0),
        o.stride(0),
        o.stride(1),
        r2t.stride(0),
        k_cache.shape[0],
        B,
        qk_scale * 256.0,
        scratch.part if split else o,
        plan.nsplit,
        G_=G,
        H=H,
        D=D,
        BLK=BLOCK,
        UCAP_=UCAP,
        SUBK=ATTN_CFG["SUBK"],
        NUM_STAGES=ATTN_CFG["NUM_STAGES"],
        TRIVIAL=plan.trivial,
        TOPK_=TOPK,
        SPLIT=split,
        GROUPS=groups,
        num_warps=ATTN_CFG["num_warps"],
        launch_pdl=pdl and not plan.trivial,
    )
    if split:
        mr = 8
        _launch(
            _merge_kernel,
            (n_tiles, G * H // mr) if groups == 1 else (n_tiles, G * H // mr, groups),
            scratch.part,
            o,
            cu,
            o.stride(0),
            o.stride(1),
            B,
            plan.nsplit,
            G_=G,
            H=H,
            D=D,
            MR=mr,
            V_SCALE=1.0 / 256.0,
            MAX_SPLIT=ATTN_SPLIT["MAX_SPLIT"],
            GROUPS=groups,
            num_warps=4,
            launch_pdl=pdl,
        )


# ---------------------------------------------------------------- precompile


def _precompile_plan(*, nblk, trivial=False, dense=False, nsplit=1, tiles=1, widen=0):
    """A plan carrying only the fields the launch helpers read (no batch behind it)."""
    return UnionTileFp8Plan(
        "precompile", trivial, dense, nsplit, nblk, tiles, widen, ()
    )


def _precompile_launches(*, max_tokens: int, max_seqlen_k: int, num_sms: int) -> list:
    """(launch helper, plan, max_seqlen_q, forced q_tma) per kernel variant a call with
    at most ``max_tokens`` tokens and contexts up to ``max_seqlen_k`` can reach.

    Batch-dependent scalars are not specialized, so a variant is its constexprs:
      * score: QTMA (both);
      * per-row select (+ union pass from 1024 blocks): the block bucket
        NBM = pow2(nblk) from 32 to pow2(max blocks), its tail NT (powers of two up to
        nblk - NBM / 2), and WIDEN / WB: no widening (in-register paths), or dense
        widening in chunks of 32 rows (< 8 extend tokens per context block) or 16
        (>= 8); dense needs >= 4 extend tokens per block, so those are skipped where
        no batch within max_tokens has them;
      * attention: in-register trivial x split (all four), trivial-dense widening
        and dense TMA.
    """
    max_nblk = _cdiv(min(max_seqlen_k, MAX_CONTEXT_TOKENS), BLOCK)
    out = [
        (_widen_trivial, _precompile_plan(nblk=1, trivial=True, dense=True), 1, None),
        (_dense_attention, _precompile_plan(nblk=1, trivial=True, dense=True), 1, None),
    ]
    for trivial in (True, False):
        for nsplit in (1, 2):
            plan = _precompile_plan(
                nblk=1 if trivial else TOPK + 1, trivial=trivial, nsplit=nsplit
            )
            out.append((_inreg_attention, plan, 1, None))
    nb = 2 * TOPK
    while max_nblk > TOPK and nb <= _pow2(max_nblk):
        na, hi = nb // 2, min(nb, max_nblk)
        nt = 16
        while True:
            # the bucket's smallest block count with this tail: nblk - na in
            # (nt / 2, nt], or [1, 16] for nt = 16
            nblk = na + (nt // 2 if nt > 16 else 0) + 1
            if nblk > hi:
                break
            out.append((_score_select, _precompile_plan(nblk=nblk), 1, False))
            if 4 * nblk <= max_tokens:
                for widen in (32, 16) if 8 * nblk <= max_tokens else (32,):
                    dense = _precompile_plan(nblk=nblk, dense=True, widen=widen)
                    out.append((_score_select, dense, 1, False))
            nt *= 2
        nb *= 2
    if max_nblk > TOPK:
        out.append((_score_select, _precompile_plan(nblk=TOPK + 1), 1, True))
    return out


def union_tile_fp8_precompile(
    *,
    req_to_token: torch.Tensor,
    scratch: UnionTileFp8Scratch,
    max_tokens: int,
    max_seqlen_k: int,
    num_q_heads: int = NUM_Q_HEADS,
) -> int:
    """Compile every kernel variant that calls within a scratch reservation can launch
    (extends of at most ``max_tokens`` tokens, contexts up to ``max_seqlen_k``), so
    serving never compiles; returns the number of launches prepared. The attention
    variants are those of ``num_q_heads`` query heads per KV head (8 or 16).

    Call once per device before serving, with the server's ``req_to_token`` (its row
    stride is specialized) and the scratch the calls will use. Nothing runs on the
    GPU: each launch helper is called on metadata-only inputs (the cache layout,
    dtypes and alignment of the contract) and compiles its variant; compilations run
    in parallel where Triton supports it, and a warm Triton cache only loads them.
    """
    dev = req_to_token.device
    launches = _precompile_launches(
        max_tokens=max_tokens, max_seqlen_k=max_seqlen_k, num_sms=_num_sms(dev)
    )
    bf16 = dict(dtype=torch.bfloat16, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    cache = torch.zeros((BLOCK, 1, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
    q = torch.zeros((1, num_q_heads, HEAD_DIM), **bf16)
    idx_q = torch.zeros((1, 1, HEAD_DIM), **bf16)
    num_sms = _num_sms(dev)
    meta = dict(
        r2t=req_to_token,
        cu=torch.zeros(2, **i32),
        seq_lens=torch.zeros(1, **i32),
        prefix_lens=torch.zeros(1, **i32),
        slot_ids=torch.zeros(1, dtype=torch.int64, device=dev),
        topk_idx=torch.zeros((1, 1, TOPK), **i32),
        scratch=scratch,
    )
    kv = dict(k_cache=cache, v_cache=cache)
    pdl = is_arch_support_pdl()
    global _COMPILE_ONLY
    async_compile = getattr(triton, "AsyncCompileMode", None)
    with torch.cuda.device(dev), ThreadPoolExecutor(min(len(launches), 16)) as pool:
        _COMPILE_ONLY = True
        try:
            with async_compile(pool) if async_compile else nullcontext():
                for helper, plan, max_q, q_tma in launches:
                    if helper is _widen_trivial:
                        helper(plan=plan, **kv, **meta)
                    elif helper is _score_select:
                        helper(
                            plan=plan,
                            idx_q=idx_q,
                            idx_k_cache=cache,
                            **kv,
                            **meta,
                            max_seqlen_q=max_q,
                            num_sms=num_sms,
                            pdl=pdl,
                            q_tma=q_tma,
                        )
                    elif helper is _dense_attention:
                        helper(
                            plan=plan,
                            q=q,
                            o=q,  # same dtype and layout as the output
                            cu=meta["cu"],
                            seq_lens=meta["seq_lens"],
                            prefix_lens=meta["prefix_lens"],
                            qk_scale=1.0,
                            scratch=scratch,
                        )
                    else:
                        helper(plan=plan, q=q, o=q, **kv, **meta, qk_scale=1.0, pdl=pdl)
        finally:
            _COMPILE_ONLY = False
    return len(launches)
