"""MiniMax-M3.1 sparse prefill block selection over an FP8 (e4m3) index-K cache for SM90.

Indexer + top-k of one prefill call for bf16 index Q and a float8_e4m3fn index K at
unit scale (the stored value is the value), 1 index head, head dim 128, page = sparse
block = 128 tokens, top-16 blocks with the query's own block forced (init 0, local
1), max block score, block_size_q 1, contexts up to 140000 tokens
(``MAX_CONTEXT_TOKENS`` is the coverage bound). Index K widens to bf16 exactly (bf16
x bf16 MMA, fp32 accumulation, as the generic indexer). Selection differs from the
bitonic top-k only on exact score ties at the rank-15/16 boundary (lower block id
kept); NaN scores rank like the bitonic kernel's (-1e30).

Launch chain of a call with more than 16 blocks (``_score_select``):
  1. ``_score_kernel``: exact block-max index scores into [T, nblk] fp32 (rows padded
     to 16 entries), only the entries the selection reads. K-stationary: a program owns 2 key blocks of one
     request, widens their index K once and streams the idx_q tiles that read them
     (by TMA when the idx_q view is TMA-aligned).
  2. ``_select_row_kernel``: exact top-15 non-local blocks per row + forced local
     block, one 1-warp program per extend token (2 warps from 1024 blocks), bitwise
     threshold search on order-preserving int32 keys. Each row ORs its bit into its
     tile's bitmap in a persistent all-zero workspace; the tile's last row compacts it
     into the tile's union list + 8-bit membership masks and re-zeroes it (rows of
     >= 1024 blocks use a separate ``_union_kernel`` pass).
The unions are what the union-tile attention reads: a tile (G = 8 tokens of one
request) reads each union block's K / V once for its 8 rows. Tiles are numbered
ragged: request b owns tile ids [off_b, off_b + cdiv(extend_b, G)) with off_b the
tiles of the requests before it, so the tile buffers scale with the batch's total
extend tokens: a reservation of ``max_tokens`` tiles holds every batch of at most
``max_tokens`` tokens. The select launch uses programmatic dependent launch where
the architecture supports it. Scratch (``UnionTileFp8Scratch``: scores, unions, the
all-zero select bitmaps) is caller-owned and passed as fixed views;
``union_tile_fp8_plan`` gives each call's sizes, ``union_tile_fp8_capacity`` a
reservation's. The zero buffer must start all-zero and every call restores it.
Launches go through a compiled-kernel cache (``_launch``) that skips Triton's
per-call argument binding (~17 -> ~5 us per launch). The kernels specialize only on
constexprs and per-server constants, so ``union_tile_fp8_precompile`` compiles every
variant a reservation can reach before serving.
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
    _score_kernel,
    _select_row_kernel,
    _union_kernel,
)

try:
    from triton import knobs
    from triton.knobs import HookChain
except ImportError:  # vendor Triton builds without the launch-hook API
    knobs = None

BLOCK = 128  # sparse block = page
TOPK = 16
HEAD_DIM = 128
G = 8  # tokens per union tile (G * 8 heads = 64 MMA rows of the attention)
UCAP = G * TOPK  # union capacity per tile
# Coverage bound of the select's lanes (2048 blocks); verified up to 140000 tokens.
MAX_CONTEXT_TOKENS = 2048 * BLOCK
# Launch configs (tuned on H200 on MiniMax-M3.1 TP8 FP8-KV prefill shapes).
SCORE_CFG = {"BQ": 64, "KS": 2, "NUM_STAGES": 3, "num_warps": 4, "TARGET_PROGS": 528}
# per-row select: 1 warp, 2 from 1024 blocks (then a separate union pass)
SEL_ROW_CFG = {
    "num_warps": 1,
    "num_warps_long": 2,
    "long_nb": 1024,
    "union_warps": 4,
}
SCORE_WAVE_FILL = 0.9  # one request: fewest query groups filling >= 90% of a wave
SCRATCH_DTYPES = (
    torch.float32,  # score: [T, nblk rounded up to 16] index block scores
    torch.int32,  # uid: [tiles, UCAP] union block ids
    torch.int32,  # umem: [tiles, UCAP] union 8-bit token membership
    torch.int32,  # ucnt: [tiles] union sizes
    torch.int32,  # select_zero: [tiles, NB + 1] all-zero select bitmaps + counters
)


class UnionTileFp8Scratch(NamedTuple):
    """Caller-owned scratch, field order and dtypes as ``SCRATCH_DTYPES``."""

    score: torch.Tensor
    uid: torch.Tensor
    umem: torch.Tensor
    ucnt: torch.Tensor
    select_zero: torch.Tensor
    caps: tuple  # element counts of the five buffers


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
    """Selection of one call (host math on the batch metadata) and its scratch."""

    nblk: int
    # ragged tile ids the tile grids cover: >= the batch's sum of cdiv(extend_i, G)
    n_tiles: int
    numels: tuple  # element counts per UnionTileFp8Scratch buffer


def _plan_numels(*, T, nblk, n_tiles):
    return (
        T * _score_stride(nblk),
        n_tiles * UCAP,
        n_tiles * UCAP,
        n_tiles,
        n_tiles * (max(_pow2(nblk), 16) + 1),
    )


def union_tile_fp8_plan(
    *, num_tokens: int, batch: int, max_seqlen_q: int, max_seqlen_k: int
) -> Optional[UnionTileFp8Plan]:
    """None when every row has <= 16 blocks (nothing to select)."""
    T, B = num_tokens, batch
    nblk = _cdiv(max_seqlen_k, BLOCK)
    if nblk <= TOPK:
        return None
    # sum of cdiv(extend_i, G) <= both bounds; equal to cdiv(T, G) for one request
    n_tiles = min(B * _cdiv(max_seqlen_q, G), (T + B * (G - 1)) // G)
    return UnionTileFp8Plan(
        nblk, n_tiles, _plan_numels(T=T, nblk=nblk, n_tiles=n_tiles)
    )


def union_tile_fp8_capacity(*, max_tokens: int, max_seqlen_k: int) -> tuple:
    """Element counts per scratch buffer covering every plan with T <= max_tokens
    and max_seqlen_k up to the given bound (a ragged tile holds >= 1 token, so
    ``max_tokens`` tiles)."""
    nblk = _cdiv(max_seqlen_k, BLOCK)
    max_tiles = max_tokens
    return (
        max_tokens * _score_stride(nblk),
        max_tiles * UCAP,
        max_tiles * UCAP,
        max_tiles,
        max_tiles * (max(_pow2(nblk), 16) + 1),
    )


def _check_inputs(idx_q, idx_k_cache, cu_seqlens):
    if idx_q.dtype != torch.bfloat16 or idx_q.shape[1:] != (1, HEAD_DIM):
        raise ValueError(
            f"idx_q: expected bf16 [T, 1, {HEAD_DIM}], got {idx_q.dtype} {tuple(idx_q.shape)}"
        )
    if idx_q.stride(2) != 1 or idx_k_cache.stride(2) != 1:
        raise ValueError("idx_q / idx_k_cache need a unit last stride")
    if idx_k_cache.dtype != torch.float8_e4m3fn or idx_k_cache.shape[1:] != (
        1,
        HEAD_DIM,
    ):
        raise ValueError(
            f"expected a float8_e4m3fn [S, 1, {HEAD_DIM}] index-K cache, "
            f"got {idx_k_cache.dtype} {tuple(idx_k_cache.shape)}"
        )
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


# ---------------------------------------------------------------- selection


def _score_select(
    *,
    plan,
    idx_q,
    idx_k_cache,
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
    """Score + per-row select (+ union) launches: ``topk_idx`` [1, T, 16] (selected
    block ids ascending), the tile unions in ``scratch``."""
    _check_inputs(idx_q, idx_k_cache, cu)
    T = idx_q.shape[0]
    B = cu.shape[0] - 1
    nblk, n_tiles = plan.nblk, plan.n_tiles
    max_slots = idx_k_cache.shape[0]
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
        NA=na,
        NT=nt,
        NBM=nb,
        K_NONLOCAL=TOPK - 1,
        TOPK_=TOPK,
        BLK=BLOCK,
        G_TILE=G,
        UCAP_=UCAP,
        FUSE_UNION=not long_rows,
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


# ---------------------------------------------------------------- precompile


def _precompile_plan(*, nblk):
    """A plan carrying only the fields the launch helper reads (no batch behind it)."""
    return UnionTileFp8Plan(nblk, 1, ())


def _precompile_launches(*, max_seqlen_k: int) -> list:
    """(plan, forced q_tma) per variant a call with contexts up to ``max_seqlen_k`` can
    reach. Batch-dependent scalars are not specialized, so a variant is its constexprs:
      * score: QTMA (both);
      * per-row select (+ union pass from 1024 blocks): the block bucket
        NBM = pow2(nblk) from 32 to pow2(max blocks) and its tail NT (powers of two up
        to nblk - NBM / 2).
    """
    max_nblk = _cdiv(min(max_seqlen_k, MAX_CONTEXT_TOKENS), BLOCK)
    out = []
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
            out.append((_precompile_plan(nblk=nblk), False))
            nt *= 2
        nb *= 2
    if max_nblk > TOPK:
        out.append((_precompile_plan(nblk=TOPK + 1), True))
    return out


def union_tile_fp8_precompile(
    *,
    req_to_token: torch.Tensor,
    scratch: UnionTileFp8Scratch,
    max_seqlen_k: int,
) -> int:
    """Compile every selection variant that calls with contexts up to ``max_seqlen_k``
    can launch, so serving never compiles; returns the number of launches prepared.

    Call once per device before serving, with the server's ``req_to_token`` (its row
    stride is specialized) and the scratch the calls will use. Nothing runs on the
    GPU: ``_score_select`` is called on metadata-only inputs (the cache layout, dtypes
    and alignment of the contract) and compiles its variant; compilations run in
    parallel where Triton supports it, and a warm Triton cache only loads them.
    """
    dev = req_to_token.device
    launches = _precompile_launches(max_seqlen_k=max_seqlen_k)
    if not launches:
        return 0
    i32 = dict(dtype=torch.int32, device=dev)
    cache = torch.zeros((BLOCK, 1, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
    idx_q = torch.zeros((1, 1, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    num_sms = _num_sms(dev)
    pdl = is_arch_support_pdl()
    global _COMPILE_ONLY
    async_compile = getattr(triton, "AsyncCompileMode", None)
    with torch.cuda.device(dev), ThreadPoolExecutor(min(len(launches), 16)) as pool:
        _COMPILE_ONLY = True
        try:
            with async_compile(pool) if async_compile else nullcontext():
                for plan, q_tma in launches:
                    _score_select(
                        plan=plan,
                        idx_q=idx_q,
                        idx_k_cache=cache,
                        r2t=req_to_token,
                        cu=torch.zeros(2, **i32),
                        seq_lens=torch.zeros(1, **i32),
                        prefix_lens=torch.zeros(1, **i32),
                        slot_ids=torch.zeros(1, dtype=torch.int64, device=dev),
                        topk_idx=torch.zeros((1, 1, TOPK), **i32),
                        scratch=scratch,
                        max_seqlen_q=1,
                        num_sms=num_sms,
                        pdl=pdl,
                        q_tma=q_tma,
                    )
        finally:
            _COMPILE_ONLY = False
    return len(launches)
