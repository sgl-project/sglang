"""QSA sparse GQA prefill for SM90: attention over 8-row tile unions of 4-token blocks.

Contract (the only configuration served; ``tile_union_plan`` rejects anything else):
16 q heads / 2 KV heads, head_dim 256, bf16 q / K / V, int32 indices [T, 2051] of
request-relative positions (Qwen4-35B-A3B QSA: 512 selected 4-token blocks + a 0-3
token causal tail; -1 padding). Every row attends to its own selected positions,
like ``sparse_attn._sparse_gqa_prefill`` / ``_sparse_gqa_chunk_prefill``. Entries past
the row's position are ignored and duplicate entries within a row are not supported
(the QSA indexer emits neither). A tile whose rows select nothing writes 0 rows; on
the per-row path such a row is NaN, like the Triton kernels. Verified on H200 for
contexts up to ``MAX_CONTEXT_TOKENS``. Two K / V modes: packed rows (the extend's own
K / V when no request has a prefix) or KV-pool slots read in place through
req_to_token (no packing copy).

A tile is G = 8 consecutive rows of one request; with the 8 q heads of a KV head it
is a 64-row MMA tile. Tiles are numbered ragged (request b owns
[off_b, off_b + cdiv(extend_b, G))). Launch chain, no host sync:
  0. counter memset + _wide_kernel: counts tiles whose neighbouring rows share almost
     no blocks; with at least half the tiles like that (independent selections) the
     call is a per-row call: steps 1-3 exit at once and _row_kernel computes every row,
     otherwise _row_kernel only redoes rows the union left non-finite (step 4).
  1. _scatter_kernel: ORs every entry into its tile's row of the persistent all-zero
     bitmap [tiles, NB] (bit row * 4 + pos % 4 of word pos // 4).
  2. _compact_kernel: per tile, the ascending union of blocks + 32-bit membership
     words; re-zeroes the bitmap row.
  3. union attention: the CuTe kernel (_tile_union_sm90_cute) for calls with at least
     two tiles per SM, else _attn_kernel (split over the union walk + _merge_kernel
     when there are few tiles).
  4. _row_kernel after 3 (calls of SIDE_STREAM_MIN_ROWS rows also run it on a side stream,
     overlapping 1-3, for a per-row call).
Tiny extends over short contexts run _row_kernel alone.

Scratch (``TileUnionScratch``) is caller-owned and fixed; ``tile_union_plan`` says
whether a call fits it. Every kernel specializes only on constexprs and per-server
constants, so ``tile_union_sm90_precompile`` compiles every variant before serving.
"""

from __future__ import annotations

import inspect
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Optional

import msgspec
import torch
import triton

from sglang.kernels.ops.attention.qsa_prefill import _tile_union_sm90_triton as tk

try:
    from triton import knobs
    from triton.knobs import HookChain
except ImportError:
    knobs = None

logger = logging.getLogger(__name__)

HQ = 16
HKV = 2
GROUP = HQ // HKV
D = 256
TOPK = 2051  # 512 blocks x 4 tokens + 3-token causal tail
G = 8  # rows per tile
BLK = 4  # tokens per union block
LOG2E = 1.4426950408889634
# Coverage bound: the bitmap reservation grows with it (verified to this length).
MAX_CONTEXT_TOKENS = 262144

SCAT_CH = 512  # index entries per scatter program
COMPACT_CFG = {"CH": 1024, "num_warps": 4}
COMPACT_CFG_FEW = {
    "CH": 4096,
    "num_warps": 8,
}  # few tiles: shorter serial scan per tile
ATTN_CFG = {"BLOCK_N": 32, "num_warps": 4, "num_stages": 2}
ROW_CFG = {"BLOCK_N": 16, "num_warps": 1, "num_stages": 2}
# Union-size sentinel of a per-row call (above any real union).
WIDE_BLOCKS = 2**30
# Sampled adjacent-row overlap below 1/7 marks a tile wide. Measured share of wide
# tiles: independent random selections 98%, real 128k chunk 2.8%, real 1-32k chunks <1%.
WIDE_OVERLAP_INV = 7
# Tiny extends over short contexts skip the union (launch overhead dominates).
DIRECT_MAX_ROWS = 512
DIRECT_MAX_KEYS = 256
# Large calls run the per-row kernel's no-op on a side stream; small ones are host-bound.
SIDE_STREAM_MIN_ROWS = 2048
MAX_SPLIT = 64
# _sparse_gqa_chunk_prefill's _L20_CONFIGS (BLOCK_N, warps, stages) by total rows
_DIRECT_CFGS = (
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
)


class TileUnionScratch(msgspec.Struct, frozen=True):
    """Fixed buffers of one device; ``bitmap`` and ``counter`` stay all-zero between calls."""

    bitmap: torch.Tensor  # int32 [bitmap_words]: [tiles, NB] block bitmap
    uid: torch.Tensor  # int32 [union_words]: [tiles, UCAP] union block first tokens
    umask: torch.Tensor  # int32 [union_words]: membership words
    ucnt: torch.Tensor  # int32 [max_tiles]
    tinfo: torch.Tensor  # int32 [2 * max_tiles]: (request, first row) per tile
    order: torch.Tensor  # int32 [max_tiles]
    part: torch.Tensor  # fp32: split partials (acc, m, l) per (tile, KV head, split)
    counter: torch.Tensor  # int32 [1]: wide tiles of the current call
    side_stream: torch.cuda.Stream
    max_tokens: int
    max_tiles: int
    max_context_tokens: int
    num_sms: int

    def nbytes(self) -> int:
        bufs = (
            self.bitmap,
            self.uid,
            self.umask,
            self.ucnt,
            self.tinfo,
            self.order,
            self.part,
            self.counter,
        )
        return sum(b.numel() * b.element_size() for b in bufs)


class TileUnionPlan(msgspec.Struct, frozen=True):
    """Host decisions of one call; ``fallback`` names the first unmet condition ("" = runs)."""

    fallback: str
    slots: bool = False
    direct: bool = False
    attn: str = ""  # "cute" | "triton" | "triton_split"
    num_tokens: int = 0
    num_requests: int = 0
    n_tiles: int = 0
    nb: int = 0
    ucap: int = 0
    nsplit: int = 1
    clamp: bool = False
    max_seqlen_k: int = 0


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _split_target(num_sms: int) -> int:
    return 2 * num_sms  # two attention programs per SM


def _cute_min_tiles(num_sms: int) -> int:
    return 2 * num_sms  # below one full wave of two tiles per SM the split path wins


def _nsplit(n_tiles: int, num_sms: int) -> int:
    nsplit = 1
    while n_tiles * HKV * nsplit * 2 <= _split_target(num_sms) and nsplit < MAX_SPLIT:
        nsplit *= 2
    return nsplit


def _part_numel(num_sms: int) -> int:
    # _nsplit keeps n_tiles * nsplit <= split target / 2 whenever nsplit > 1
    return (_split_target(num_sms) // 2) * HKV * G * GROUP * (D + 2)


def tile_union_scratch(
    *, max_tokens: int, max_requests: int, max_context_tokens: int, device: torch.device
) -> TileUnionScratch:
    """Allocates the scratch for calls of up to ``max_tokens`` extend tokens over
    ``max_requests`` requests and contexts up to ``max_context_tokens``."""
    device = torch.device(device)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    max_context_tokens = min(max_context_tokens, MAX_CONTEXT_TOKENS)
    # each request adds at most one partial tile
    max_tiles = _cdiv(max_tokens, G) + min(max_requests, max_tokens)
    nb = _cdiv(max_context_tokens, BLK)
    i32 = dict(dtype=torch.int32, device=device)
    return TileUnionScratch(
        bitmap=torch.zeros(_cdiv(max_tokens, G) * nb, **i32),
        uid=torch.empty(max_tiles * min(nb, G * TOPK), **i32),
        umask=torch.empty(max_tiles * min(nb, G * TOPK), **i32),
        ucnt=torch.empty(max_tiles, **i32),
        tinfo=torch.empty(2 * max_tiles, **i32),
        order=torch.empty(max_tiles, **i32),
        part=torch.empty(_part_numel(num_sms), dtype=torch.float32, device=device),
        counter=torch.zeros(1, **i32),
        side_stream=torch.cuda.Stream(device=device),
        max_tokens=max_tokens,
        max_tiles=max_tiles,
        max_context_tokens=max_context_tokens,
        num_sms=num_sms,
    )


def _aligned(*tensors: torch.Tensor) -> bool:
    return all(t.data_ptr() % 16 == 0 for t in tensors)


def _kv_ok(t: torch.Tensor) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 3
        and tuple(t.shape[1:]) == (HKV, D)
        and t.is_contiguous()
    )


def _check_tensors(
    q,
    k,
    v,
    indices,
    cu_seqlens_q,
    cu_seqlens_k,
    kv_lens,
    req_to_token,
    req_pool_indices,
) -> str:
    slots = req_to_token is not None
    conditions = [
        (
            "q_bf16_16x256",
            q.dtype == torch.bfloat16
            and q.dim() == 3
            and tuple(q.shape[1:]) == (HQ, D),
        ),
        ("q_contiguous", q.is_contiguous()),
        (
            "kv_bf16_2x256_contiguous",
            _kv_ok(k) and _kv_ok(v) and k.shape[0] == v.shape[0],
        ),
        (
            "indices_int32_2051",
            indices.dtype == torch.int32
            and indices.dim() == 2
            and indices.shape[1] == TOPK,
        ),
        ("indices_rows", indices.shape[0] == q.shape[0] and indices.is_contiguous()),
        (
            "cu_seqlens_int64",
            cu_seqlens_q.dtype == torch.int64 and cu_seqlens_k.dtype == torch.int64,
        ),
        ("kv_lens_int32", kv_lens.dtype == torch.int32),
    ]
    if slots:
        conditions += [
            (
                "req_to_token_int32",
                req_to_token.dtype == torch.int32 and req_to_token.dim() == 2,
            ),
            ("req_to_token_contiguous", req_to_token.is_contiguous()),
            (
                "req_pool_indices_int64",
                req_pool_indices is not None and req_pool_indices.dtype == torch.int64,
            ),
        ]
    tensors = [q, k, v, indices, cu_seqlens_q, cu_seqlens_k, kv_lens]
    if slots:
        tensors += [req_to_token, req_pool_indices]
    conditions.append(("aligned_16B", _aligned(*tensors)))
    return next((name for name, ok in conditions if not ok), "")


def tile_union_plan(
    *,
    q_lens: list[int],
    kv_lens_cpu: list[int],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    kv_lens: torch.Tensor,
    scratch: TileUnionScratch,
    cute_ready: bool,
    req_to_token: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
) -> TileUnionPlan:
    """Decides one call; a non-empty ``fallback`` means the caller must take the generic
    path (the call is outside the contract or the scratch). The tensor checks and the
    batch plan are also exposed separately: every layer of a forward shares the plan."""
    bad = tile_union_check_tensors(
        q=q, k=k, v=v, indices=indices, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        kv_lens=kv_lens, req_to_token=req_to_token, req_pool_indices=req_pool_indices,
    )  # fmt: skip
    if bad:
        return TileUnionPlan(fallback=bad)
    return tile_union_batch_plan(
        q_lens=q_lens, kv_lens_cpu=kv_lens_cpu, num_tokens=q.shape[0], kv_rows=k.shape[0],
        r2t_width=None if req_to_token is None else req_to_token.shape[1], scratch=scratch,
        cute_ready=cute_ready,
    )  # fmt: skip


def tile_union_check_tensors(
    *,
    q,
    k,
    v,
    indices,
    cu_seqlens_q,
    cu_seqlens_k,
    kv_lens,
    req_to_token,
    req_pool_indices,
) -> str:
    """Name of the first violated tensor condition of the contract, "" when it holds."""
    return _check_tensors(
        q,
        k,
        v,
        indices,
        cu_seqlens_q,
        cu_seqlens_k,
        kv_lens,
        req_to_token,
        req_pool_indices,
    )


def tile_union_batch_plan(
    *,
    q_lens: list[int],
    kv_lens_cpu: list[int],
    num_tokens: int,
    kv_rows: int,
    r2t_width: Optional[int],
    scratch: TileUnionScratch,
    cute_ready: bool,
) -> TileUnionPlan:
    """The plan of a batch whose tensors passed ``tile_union_check_tensors``;
    ``r2t_width`` is None in packed mode (``kv_rows`` packed K / V rows)."""
    T = num_tokens
    B = len(q_lens)
    max_k = max(kv_lens_cpu, default=0)
    slots = r2t_width is not None
    if (
        T == 0
        or B == 0
        or sum(q_lens) != T
        or any(ql > kl for ql, kl in zip(q_lens, kv_lens_cpu))
    ):
        return TileUnionPlan(fallback="batch_shape")
    if T > scratch.max_tokens:
        return TileUnionPlan(fallback="tokens_over_reservation")
    if max_k > scratch.max_context_tokens:
        return TileUnionPlan(fallback="context_over_reservation")
    if slots and r2t_width < max_k:
        return TileUnionPlan(fallback="req_to_token_width")
    if not slots and kv_rows < sum(kv_lens_cpu):
        return TileUnionPlan(fallback="packed_kv_rows")
    if kv_rows * HKV * D >= 2**31:  # the Triton kernels use int32 K / V element offsets
        return TileUnionPlan(fallback="kv_rows_over_int32_offsets")
    if T <= DIRECT_MAX_ROWS and min(TOPK, max_k) <= DIRECT_MAX_KEYS:
        return TileUnionPlan(
            fallback="",
            slots=slots,
            direct=True,
            num_tokens=T,
            num_requests=B,
            max_seqlen_k=max_k,
        )
    n_tiles = sum(_cdiv(ql, G) for ql in q_lens)
    nb = _cdiv(max_k, BLK)
    ucap = min(nb, G * TOPK)
    if (
        n_tiles > scratch.max_tiles
        or n_tiles * nb > scratch.bitmap.numel()
        or n_tiles * ucap > scratch.uid.numel()
    ):
        return TileUnionPlan(fallback="tiles_over_reservation")
    if cute_ready and n_tiles >= _cute_min_tiles(scratch.num_sms):
        attn, nsplit = "cute", 1
    else:
        nsplit = _nsplit(n_tiles, scratch.num_sms)
        attn = "triton_split" if nsplit > 1 else "triton"
    return TileUnionPlan(
        fallback="", slots=slots, attn=attn, num_tokens=T, num_requests=B, n_tiles=n_tiles, nb=nb,
        ucap=ucap, nsplit=nsplit, clamp=min(kv_lens_cpu) < BLK, max_seqlen_k=max_k,
    )  # fmt: skip


# ---------------------------------------------------------------- launch cache
# Short calls are host-bound (up to seven launches): after the first JIT call of a
# variant, launches skip Triton's per-call argument binding. Every runtime integer is
# do_not_specialize and the plan fixes every tensor argument's dtype and 16-byte
# alignment, so a kernel's variant is its constexprs: they alone key the cache.

_LCACHE: dict = {}
_FAST_LAUNCH = [True]  # cleared (with a warning) if Triton's launcher rejects the call
_COMPILE_ONLY = [False]  # set by tile_union_sm90_precompile: compile, never run


class _LaunchCtx(msgspec.Struct, frozen=True):
    """Per-call launch state: device index, raw stream handle, Triton launch hooks set."""

    device: int
    stream: int
    hooked: bool


def _launch_hooked() -> bool:
    """A profiler hooking Triton launches needs the regular runner."""
    if knobs is None:
        return True
    return any(
        hook is not None and not (isinstance(hook, HookChain) and not hook.calls)
        for hook in (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook)
    )


def _launch_ctx(stream: torch.cuda.Stream) -> _LaunchCtx:
    return _LaunchCtx(
        device=stream.device_index, stream=stream.cuda_stream, hooked=_launch_hooked()
    )


def _launch(fn, grid, ctx: Optional[_LaunchCtx], *args, **kw):
    """``fn[grid](*args, **kw)`` on ``ctx.stream``, through a compiled-kernel cache.

    A JIT launch (first use of a variant, a launch hook) runs on the current stream,
    so the caller makes ``ctx.stream`` current around side-stream launches."""
    if _COMPILE_ONLY[0]:
        fn.warmup(*args, grid=grid, **kw)
        return
    key = (id(fn), ctx.device, tuple(kw.items()))
    hit = _LCACHE.get(key)
    if hit is None or ctx.hooked or not _FAST_LAUNCH[0]:
        compiled = fn[grid](*args, **kw)
        if hit is None:
            params = list(inspect.signature(fn.fn).parameters.values())[len(args) :]
            tail = tuple(kw[p.name] if p.name in kw else p.default for p in params)
            _LCACHE[key] = (compiled, tail)
        return
    compiled, tail = hit
    g = tuple(grid) + (1, 1)
    try:
        # same argument order as JITFunction.run's kernel.run call
        compiled.run(
            g[0], g[1], g[2], ctx.stream, compiled.function, compiled.packed_metadata,
            None, None, None, *args, *tail,
        )  # fmt: skip
    except TypeError:
        logger.warning(
            "QSA tile-union: Triton launcher API changed; using the JIT launch path",
            exc_info=True,
        )
        _FAST_LAUNCH[0] = False
        fn[grid](*args, **kw)


# ---------------------------------------------------------------- CuTe kernel

_CUTE: dict = {}


def tile_union_cute_ready(device: torch.device) -> bool:
    """Compiles both CuTe modes once; False (with one warning) if CuTe DSL is unusable."""
    if "ready" not in _CUTE:
        try:
            from sglang.kernels.ops.attention.qsa_prefill import (
                _tile_union_sm90_cute as ck,
            )

            for slots in (False, True):
                _CUTE[slots] = ck.compile_tile_union_attn(slots=slots, device=device)
            _CUTE["ready"] = True
        except Exception:
            logger.warning(
                "QSA tile-union prefill: the CuTe DSL union attention is unavailable; "
                "calls of many tiles use the Triton union attention instead",
                exc_info=True,
            )
            _CUTE["ready"] = False
    return _CUTE["ready"]


# ---------------------------------------------------------------- entry point


def qsa_tile_union_prefill_sm90(
    *,
    plan: TileUnionPlan,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    scratch: TileUnionScratch,
    req_to_token: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse GQA prefill of one call admitted by ``tile_union_plan``; returns [T, 16, 256] bf16.

    q [T, 16, 256]; k / v [rows, 2, 256] (packed: token p of request b is row
    cu_seqlens_k[b] + p; slots: req_to_token[req_pool_indices[b], p]); indices int32
    [T, 2051] request-relative positions; cu_seqlens_* int64 [B + 1]; kv_lens int32 [B]
    (request length after this extend; row j sits at kv_lens[b] - q_len_b + j).
    """
    if plan.fallback:
        raise ValueError(f"call outside the tile-union contract: {plan.fallback}")
    if plan.slots != (req_to_token is not None):
        raise ValueError("plan and call disagree on the K / V mode")
    a = _CallArgs(
        q=q, k=k, v=v, o=torch.empty_like(q), idx=indices, cu_q=cu_seqlens_q, cu_k=cu_seqlens_k,
        kv_lens=kv_lens, r2t=req_to_token if plan.slots else cu_seqlens_k,
        r2t_stride=req_to_token.stride(0) if plan.slots else 0,
        req_idx=req_pool_indices if plan.slots else cu_seqlens_k, scale=scale,
    )  # fmt: skip
    main = torch.cuda.current_stream()
    ctx = None if _COMPILE_ONLY[0] else _launch_ctx(main)
    if plan.direct:
        _direct(plan, a, ctx)
    else:
        _union_call(plan, a, scratch, ctx, main)
    return a.o


class _CallArgs(msgspec.Struct, frozen=True):
    """The tensors of one call; r2t / req_idx are cu_k placeholders in packed mode."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    idx: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    kv_lens: torch.Tensor
    r2t: torch.Tensor
    r2t_stride: int
    req_idx: torch.Tensor
    scale: float


def _direct_cfg(total_q: int) -> tuple:
    return next(cfg for limit, cfg in _DIRECT_CFGS if total_q <= limit)


def _direct(plan: TileUnionPlan, a: _CallArgs, ctx: Optional[_LaunchCtx]) -> None:
    bn, warps, stages = _direct_cfg(plan.num_tokens)
    _launch(
        tk._row_kernel, (plan.num_tokens, HKV), ctx,
        a.q, a.k, a.v, a.o, a.idx, a.cu_q, a.cu_q, a.cu_k, a.kv_lens, a.r2t, a.r2t_stride, a.req_idx,
        plan.num_requests, 0, a.scale,
        G_=G, H=GROUP, HD=D, NKV=HKV, TOPK=TOPK, BLOCK_N=bn, SLOTS=plan.slots, MODE=0,
        num_warps=warps, num_stages=stages,
    )  # fmt: skip


def _union_call(
    plan: TileUnionPlan,
    a: _CallArgs,
    s: TileUnionScratch,
    ctx: Optional[_LaunchCtx],
    main: torch.cuda.Stream,
) -> None:
    T, n_tiles, n_req = plan.num_tokens, plan.n_tiles, plan.num_requests
    use_side = T >= SIDE_STREAM_MIN_ROWS
    # in-stream reset, so CUDA graph replays and eager calls see the same counter
    s.counter.zero_()
    _launch(
        tk._wide_kernel, (n_tiles,), ctx, a.idx, a.cu_q, s.counter, n_req,
        TOPK=TOPK, G_=G, S=16, CH=256, MIN_OVERLAP_INV=WIDE_OVERLAP_INV, num_warps=4,
    )  # fmt: skip
    if use_side:
        s.side_stream.wait_stream(main)
    n_ch = _cdiv(TOPK, SCAT_CH)
    nch = n_ch if use_side else 1  # few rows: one program per chunk for latency
    _launch(
        tk._scatter_kernel, (T, _cdiv(n_ch, nch)), ctx,
        a.idx, a.cu_q, a.kv_lens, s.bitmap, s.counter, n_req, n_tiles, plan.nb,
        TOPK=TOPK, CH=SCAT_CH, NCH=nch, G_=G, num_warps=4,
    )  # fmt: skip
    row_args = (
        a.q, a.k, a.v, a.o, a.idx, s.counter, a.cu_q, a.cu_k, a.kv_lens, a.r2t, a.r2t_stride,
        a.req_idx, n_req, n_tiles, a.scale,
    )  # fmt: skip
    row_kw = dict(
        G_=G, H=GROUP, HD=D, NKV=HKV, TOPK=TOPK, BLOCK_N=ROW_CFG["BLOCK_N"], SLOTS=plan.slots,
        num_warps=ROW_CFG["num_warps"], num_stages=ROW_CFG["num_stages"],
    )  # fmt: skip
    if use_side:
        # after the scatter: its no-op programs (union call) overlap the scatter, not the compaction
        side_ctx = (
            None
            if ctx is None
            else msgspec.structs.replace(ctx, stream=s.side_stream.cuda_stream)
        )
        with torch.cuda.stream(s.side_stream):
            _launch(tk._row_kernel, (T, HKV), side_ctx, *row_args, **row_kw, MODE=1)
    ccfg = COMPACT_CFG if n_tiles >= s.num_sms else COMPACT_CFG_FEW
    _launch(
        tk._compact_kernel, (n_tiles,), ctx,
        s.bitmap, s.uid, s.umask, s.ucnt, s.tinfo, s.counter, a.o, a.cu_q, a.kv_lens, n_req,
        n_tiles, plan.nb, plan.ucap,
        G_=G, ROW_ELEMS=HQ * D, CH=ccfg["CH"], WIDE=WIDE_BLOCKS + 1, num_warps=ccfg["num_warps"],
    )  # fmt: skip
    if plan.attn == "cute":
        _launch(
            tk._order_kernel,
            (n_tiles,),
            ctx,
            s.ucnt,
            s.order,
            n_tiles,
            CH=1024,
            num_warps=4,
        )
        _cute_attention(plan, a, s)
    else:
        _triton_attention(plan, a, s, ctx)
    if not use_side:  # a per-row call, or rows the union made non-finite
        _launch(tk._row_kernel, (T, HKV), ctx, *row_args, **row_kw, MODE=2)
        return
    main.wait_stream(s.side_stream)
    _launch(
        tk._row_kernel, (T, HKV), ctx, *row_args, **row_kw, MODE=3
    )  # non-finite rows


def _cute_attention(plan: TileUnionPlan, a: _CallArgs, s: TileUnionScratch) -> None:
    if _COMPILE_ONLY[0]:
        return
    _CUTE[plan.slots](
        a.q, a.k, a.v, a.o, s.uid, s.umask, s.ucnt, s.tinfo, s.order, a.cu_q, a.cu_k, a.kv_lens,
        a.r2t.view(-1) if plan.slots else s.ucnt, a.req_idx, a.r2t_stride, plan.ucap,
        plan.n_tiles, WIDE_BLOCKS, a.scale * LOG2E,
    )  # fmt: skip


def _triton_attention(
    plan: TileUnionPlan, a: _CallArgs, s: TileUnionScratch, ctx: Optional[_LaunchCtx]
) -> None:
    qk_scale = a.scale * LOG2E
    part = s.part if plan.nsplit > 1 else a.o
    _launch(
        tk._attn_kernel, (plan.n_tiles, HKV, plan.nsplit), ctx,
        a.q, a.k, a.v, a.o, s.uid, s.umask, s.ucnt, s.tinfo, a.cu_q, a.cu_k, a.kv_lens, a.r2t,
        a.r2t_stride, a.req_idx, part, plan.n_tiles, plan.ucap, qk_scale, WIDE_BLOCKS,
        G_=G, H=GROUP, HD=D, NKV=HKV, BLOCK_N=ATTN_CFG["BLOCK_N"], SLOTS=plan.slots, OFF32=True,
        NUM_STAGES=ATTN_CFG["num_stages"], LAZY=8.0, NSPLIT=plan.nsplit, CLAMP=plan.clamp,
        num_warps=ATTN_CFG["num_warps"],
    )  # fmt: skip
    if plan.nsplit > 1:
        _launch(
            tk._merge_kernel, (plan.n_tiles, HKV), ctx,
            a.o, s.part, s.ucnt, s.tinfo, a.cu_q, plan.n_tiles, qk_scale, WIDE_BLOCKS,
            G_=G, H=GROUP, HD=D, NKV=HKV, NSPLIT=plan.nsplit, num_warps=8,
        )  # fmt: skip


# ---------------------------------------------------------------- precompile


def _precompile_plans(*, slots: bool, num_sms: int) -> list:
    base = dict(
        fallback="",
        slots=slots,
        num_tokens=1,
        num_requests=1,
        n_tiles=1,
        nb=1,
        ucap=1,
        max_seqlen_k=1,
    )
    plans = [
        TileUnionPlan(**{**base, "direct": True, "num_tokens": limit})
        for limit, _ in _DIRECT_CFGS
    ]
    for tokens in (1, SIDE_STREAM_MIN_ROWS):  # scatter NCH / side stream variants
        for n_tiles in (1, num_sms):  # compaction configs
            for clamp in (False, True):
                nsplit = 1
                while nsplit <= MAX_SPLIT:
                    attn = "triton_split" if nsplit > 1 else "triton"
                    plans.append(
                        TileUnionPlan(
                            **{
                                **base,
                                "num_tokens": tokens,
                                "n_tiles": n_tiles,
                                "attn": attn,
                                "nsplit": nsplit,
                                "clamp": clamp,
                            }
                        )
                    )
                    nsplit *= 2
    plans.append(TileUnionPlan(**{**base, "attn": "cute"}))
    return plans


def tile_union_sm90_precompile(*, scratch: TileUnionScratch) -> int:
    """Compiles every kernel variant a call can launch (Triton in compile-only mode, in
    parallel; both CuTe modes), so serving never compiles; returns the variants prepared."""
    dev = scratch.bitmap.device
    cute_ready = tile_union_cute_ready(dev)
    bf16 = dict(dtype=torch.bfloat16, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    i64 = dict(dtype=torch.int64, device=dev)
    q = torch.zeros((1, HQ, D), **bf16)
    kv = torch.zeros((1, HKV, D), **bf16)
    cu = torch.zeros(2, **i64)
    idx = torch.zeros((1, TOPK), **i32)
    kv_lens = torch.zeros(1, **i32)
    r2t = torch.zeros((1, 1), **i32)
    n = 0
    async_compile = getattr(triton, "AsyncCompileMode", None)
    with torch.cuda.device(dev), ThreadPoolExecutor(16) as pool:
        _COMPILE_ONLY[0] = True
        try:
            with async_compile(pool) if async_compile else nullcontext():
                for slots in (False, True):
                    a = _CallArgs(
                        q=q, k=kv, v=kv, o=q, idx=idx, cu_q=cu, cu_k=cu, kv_lens=kv_lens,
                        r2t=r2t if slots else cu, r2t_stride=0, req_idx=cu, scale=1.0,
                    )  # fmt: skip
                    for plan in _precompile_plans(slots=slots, num_sms=scratch.num_sms):
                        if plan.attn == "cute" and not cute_ready:
                            continue
                        if plan.direct:
                            _direct(plan, a, None)
                        else:
                            _union_call(
                                plan, a, scratch, None, torch.cuda.current_stream()
                            )
                        n += 1
        finally:
            _COMPILE_ONLY[0] = False
    return n
