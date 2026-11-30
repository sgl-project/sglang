"""Token-sharded DSA prefill, stage 2: symmetric-memory exchanges.

With ``SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2=1`` (on top of
``SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL=1``) a token-sharded extend moves its
per-layer data over the attention-TP group's symmetric memory instead of NCCL:

* DCP KV / index-K gather: every rank multicast-stores (``multimem.st``) its
  local cache rows straight into their position-ordered slot of one
  symmetric buffer, so the gathered ragged layout needs no pad / transpose /
  per-request concatenation afterwards. Index-K scale words (4 B a row) go
  out as unicast peer stores in the same kernel.
* query heads -> tokens and output tokens -> heads all-to-alls: SM peer
  stores (``st.relaxed.sys``) straight into the receiver's final layout
  ([rows, tp*h, D] for the query, [T, h, Dv] for the output), so no
  transpose copy on either side.
* top-k rows from the indexer plan's owner to the MLA plan's owner when the
  two row splits differ.

Every move is a 16 B (or 4 B) byte copy: the FP8 KV / index-K / query bytes
and the BF16 output arrive bit-identical to the NCCL path. Each kernel opens
with a relaxed group barrier (every peer has finished reading the previous
contents of the receive region, which are stream-ordered before its own
launch) and closes with an acquire-release barrier (every store into this
rank is visible). The buffers are persistent per (group, purpose) and grow
collectively; every decision here comes from batch metadata identical on all
ranks, so all ranks take the same route.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ACTIVE_TAG = "DSA token-shard stage2 active"
INACTIVE_TAG = "DSA token-shard stage2 inactive"

_BLOCK = 1024
# Grid sizes (CTAs of 1024 threads). The barrier uses one signal slot per
# (block, peer), so every rank must launch the same grid.
_A2A_BLOCKS = 64
_GATHER_BLOCKS = 32
_MAX_BLOCKS = 128
# Arena growth: round the need up to this granularity, with some slack.
_ARENA_GRANULE = 64 << 20
_ARENA_SLACK = 1.25


def stage2_requested() -> bool:
    return envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2.get()


# ------------------------------------------------------------------------------
# Triton kernels
# ------------------------------------------------------------------------------

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (  # noqa: E402
    _blockwise_barrier,
    _local_ld_128,
    _multimem_st_128,
    _sync_threads,
)


@triton.jit
def _peer_st_128(ptr, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """{
            .reg .pred p;
            setp.ne.s32 p, $6, 0;
            @p st.relaxed.sys.global.v4.b32 [$1], {$2, $3, $4, $5};
        }""",
        "=r,l,r,r,r,r,r",
        [ptr, x, y, z, w, mask.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _peer_st_32(ptr, x, mask):
    return tl.inline_asm_elementwise(
        """{
            .reg .pred p;
            setp.ne.s32 p, $3, 0;
            @p st.relaxed.sys.global.b32 [$1], $2;
        }""",
        "=r,l,r,r",
        [ptr, x, mask.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _rows_to_owners_kernel(
    src,
    peer_ptrs,
    signal_pads,
    bounds,
    n_rows,
    row_lo,
    dst_off_words,
    SRC_PITCH: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    DST_SLOTS: tl.constexpr,
    SLOT: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Source row r (global row t = row_lo + r) of ROW_WORDS 4-byte words goes
    to its owner p (bounds[p] <= t < bounds[p+1]) at destination row
    (t - bounds[p]) * DST_SLOTS + SLOT of p's receive region."""
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="relaxed")
    _sync_threads()
    VECS: tl.constexpr = ROW_WORDS // 4
    total = n_rows * VECS
    step = tl.num_programs(0) * BLOCK
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for start in range(0, tl.cdiv(total, step)):
        idx = offs + start * step
        valid = idx < total
        r = idx // VECS
        v = idx % VECS
        t = row_lo + r
        p = tl.zeros_like(t)
        for k in tl.static_range(1, WORLD):
            p += (t >= tl.load(bounds + k)).to(tl.int32)
        b_p = tl.load(bounds + p, mask=valid, other=0)
        dst_row = (t - b_p).to(tl.int64) * DST_SLOTS + SLOT
        base = tl.load(peer_ptrs + p, mask=valid, other=0).to(
            tl.pointer_type(tl.int32)
        )
        x, y, z, w = _local_ld_128(src + r.to(tl.int64) * SRC_PITCH + v * 4, valid)
        _peer_st_128(
            base + dst_off_words + dst_row * ROW_WORDS + v * 4, x, y, z, w, valid
        )
    _sync_threads()
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="acq_rel")


@triton.jit
def _heads_back_kernel(
    src,
    peer_ptrs,
    signal_pads,
    n_rows,
    row_lo,
    dst_off_words,
    CHUNK_WORDS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Local row r of [n_rows, WORLD, CHUNK_WORDS] words: chunk s goes to rank
    s at row (row_lo + r) of its [T, CHUNK_WORDS] receive region."""
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="relaxed")
    _sync_threads()
    VECS: tl.constexpr = CHUNK_WORDS // 4
    total = n_rows * (WORLD * VECS)
    step = tl.num_programs(0) * BLOCK
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for start in range(0, tl.cdiv(total, step)):
        idx = offs + start * step
        valid = idx < total
        v = idx % VECS
        s = (idx // VECS) % WORLD
        r = idx // (VECS * WORLD)
        base = tl.load(peer_ptrs + s, mask=valid, other=0).to(
            tl.pointer_type(tl.int32)
        )
        x, y, z, w = _local_ld_128(
            src + (r.to(tl.int64) * WORLD + s) * CHUNK_WORDS + v * 4, valid
        )
        dst = base + dst_off_words + (row_lo + r).to(tl.int64) * CHUNK_WORDS + v * 4
        _peer_st_128(dst, x, y, z, w, valid)
    _sync_threads()
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="acq_rel")


@triton.jit
def _mc_gather_rows_kernel(
    src,
    src_idx,
    dst_idx,
    mc_ptr,
    side_src,
    peer_ptrs,
    signal_pads,
    n,
    dst_off_words,
    side_off_words,
    SRC_PITCH: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    HAS_IDX: tl.constexpr,
    HAS_SIDE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Local row k (source row src_idx[k], or k) of ROW_WORDS words is
    multicast-stored to row dst_idx[k] of every rank's region; its one side
    word (HAS_SIDE) is peer-stored to word dst_idx[k] of every side region."""
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="relaxed")
    _sync_threads()
    VECS: tl.constexpr = ROW_WORDS // 4
    step = tl.num_programs(0) * BLOCK
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dst_base = mc_ptr.to(tl.int64).to(tl.pointer_type(tl.int32)) + dst_off_words
    total = n * VECS
    for start in range(0, tl.cdiv(total, step)):
        idx = offs + start * step
        valid = idx < total
        k = idx // VECS
        v = idx % VECS
        if HAS_IDX:
            srow = tl.load(src_idx + k, mask=valid, other=0).to(tl.int64)
        else:
            srow = k.to(tl.int64)
        drow = tl.load(dst_idx + k, mask=valid, other=0).to(tl.int64)
        x, y, z, w = _local_ld_128(src + srow * SRC_PITCH + v * 4, valid)
        _multimem_st_128(dst_base + drow * ROW_WORDS + v * 4, x, y, z, w, valid)
    if HAS_SIDE:
        total2 = n * WORLD
        for start in range(0, tl.cdiv(total2, step)):
            idx = offs + start * step
            valid = idx < total2
            k = idx // WORLD
            p = idx % WORLD
            val = tl.load(side_src + k, mask=valid, other=0)
            drow = tl.load(dst_idx + k, mask=valid, other=0).to(tl.int64)
            base = tl.load(peer_ptrs + p, mask=valid, other=0).to(
                tl.pointer_type(tl.int32)
            )
            _peer_st_32(base + side_off_words + drow, val, valid)
    _sync_threads()
    _blockwise_barrier(signal_pads, RANK, WORLD, sem="acq_rel")


# ------------------------------------------------------------------------------
# Persistent symmetric arenas
# ------------------------------------------------------------------------------


class _Arena:
    """One symmetric uint8 buffer over a group, rendezvoused once."""

    def __init__(self, group, nbytes: int, device: torch.device, buf=None):
        import torch.distributed._symmetric_memory as symm_mem

        world = group.world_size
        symm_mem.set_signal_pad_size(
            max(symm_mem.get_signal_pad_size(), _MAX_BLOCKS * world * 4)
        )
        if buf is None:
            with torch.inference_mode(False):
                buf = symm_mem.empty((nbytes,), dtype=torch.uint8, device=device)
        self.buf = buf
        self.handle = symm_mem.rendezvous(self.buf, group.device_group.group_name)
        assert self.handle.rank == group.rank_in_group, (
            self.handle.rank,
            group.rank_in_group,
        )
        self.peer_ptrs = torch.tensor(
            list(self.handle.buffer_ptrs), dtype=torch.int64, device=device
        )
        self.mc_ptr = int(self.handle.multicast_ptr)
        self.nbytes = nbytes
        self.rank = group.rank_in_group
        self.world = world

    def view(self, offset: int, shape: Sequence[int], dtype: torch.dtype):
        n = 1
        for s in shape:
            n *= int(s)
        nbytes = n * torch.empty((), dtype=dtype).element_size()
        assert offset % 16 == 0 and offset + nbytes <= self.nbytes
        return self.buf[offset : offset + nbytes].view(dtype).view(*shape)


_ARENAS: Dict[Tuple[str, str], _Arena] = {}
# Caps come from SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_{GATHER,A2A}_CAP_MB (default
# 2 GiB each, as before); an exchange above its cap takes NCCL.
_ARENA_CAP: Dict[str, int] = {}


def _cap(name: str) -> int:
    cap = _ARENA_CAP.get(name)
    if cap is None:
        mb = (
            envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_GATHER_CAP_MB.get()
            if name == "gather"
            else envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_A2A_CAP_MB.get()
        )
        cap = max(_ARENA_GRANULE, (int(mb) << 20) // _ARENA_GRANULE * _ARENA_GRANULE)
        _ARENA_CAP[name] = cap
    return cap


def _map_symmetric(group, nbytes: int, device: torch.device):
    """This rank's ``nbytes`` symmetric buffer, or None on every rank if
    any rank could not map it. Symmetric memory is mapped with cuMemCreate
    outside PyTorch's caching allocator, so an arena growth inside a long
    (32k-token, long-context) prefill pass can find the device full of cached
    but free blocks: return them to the driver first. The ranks agree on the
    outcome (CPU-group MIN) before the collective rendezvous, so one rank's
    OOM never strands the others in it."""
    import torch.distributed._symmetric_memory as symm_mem

    torch.cuda.empty_cache()
    buf = None
    try:
        with torch.inference_mode(False):
            buf = symm_mem.empty((nbytes,), dtype=torch.uint8, device=device)
    except (RuntimeError, torch.OutOfMemoryError) as error:
        if "out of memory" not in str(error).lower():
            raise
        buf = None
    ok = torch.tensor([1 if buf is not None else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if int(ok.item()) == 1:
        return buf
    del buf
    torch.cuda.empty_cache()
    return None


_PRESIZE_FAILED: set = set()


def _arena(group, name: str, need: int) -> Optional[_Arena]:
    """The group's ``name`` arena with at least ``need`` bytes, grown
    collectively when needed; None (on every rank alike) when ``need`` exceeds
    the cap. Must be called outside graph capture."""
    if need > _cap(name):
        return None
    key = (name, group.device_group.group_name)
    arena = _ARENAS.get(key)
    if arena is not None and arena.nbytes >= need:
        return arena
    nbytes = int(need * _ARENA_SLACK)
    nbytes = min(
        _cap(name), (nbytes + _ARENA_GRANULE - 1) // _ARENA_GRANULE * _ARENA_GRANULE
    )
    presized = (
        arena is None
        and key not in _PRESIZE_FAILED
        and envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_PRESIZE.get()
    )
    if presized:
        # Map the arena once at its cap: no later growth, so no
        # symmetric buffer is ever unmapped / re-rendezvoused while serving, and
        # no cuMemCreate runs once the caching allocator has filled the device.
        nbytes = _cap(name)
    device = torch.device("cuda", torch.cuda.current_device())
    if arena is not None:
        # Every rank's kernels that touch the old arena -- on any stream (the
        # indexer / LN-SP side streams included) -- are done before any rank
        # unmaps it.
        torch.cuda.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        del _ARENAS[key]
        del arena
    buf = _map_symmetric(group, nbytes, device)
    if buf is None and presized:
        # The pre-size did not fit on some rank: fall back to
        # need-sized growth for this arena (all ranks agree via the MIN above).
        _PRESIZE_FAILED.add(key)
        note_inactive(f"arena {name!r} pre-size to {nbytes >> 20} MB hit CUDA OOM on a rank; growing on demand")
        nbytes = min(_cap(name), (int(need * _ARENA_SLACK) + _ARENA_GRANULE - 1) // _ARENA_GRANULE * _ARENA_GRANULE)
        buf = _map_symmetric(group, nbytes, device)
    if buf is None:
        # Some rank could not map the new size: every rank caps this arena
        # below the request (smaller requests re-create it) and the caller
        # takes its NCCL path.
        _ARENA_CAP[name] = max(_ARENA_GRANULE, need - 1)
        note_inactive(
            f"arena {name!r} growth to {nbytes >> 20} MB hit CUDA OOM on a rank; "
            f"capped at {_ARENA_CAP[name] >> 20} MB, larger exchanges on NCCL"
        )
        return None
    arena = _Arena(group, nbytes, device, buf=buf)
    _ARENAS[key] = arena
    logger.info(
        "DSA token-shard stage2 arena %r: %.1f MB (tp_rank=%d/%d, multicast=%s)",
        name,
        nbytes / (1 << 20),
        arena.rank,
        arena.world,
        bool(arena.mc_ptr),
    )
    return arena


# ------------------------------------------------------------------------------
# Activation bookkeeping
# ------------------------------------------------------------------------------

_logged: set = set()
_logged_reasons: set = set()
_stats = {"symm": 0, "nccl": 0}
_SUMMARY_EVERY = 20000


def note_inactive(reason: str) -> None:
    if reason not in _logged_reasons:
        _logged_reasons.add(reason)
        logger.info("%s: %s", INACTIVE_TAG, reason)


def _note(kind: str, layer_id: Optional[int], rank: int, world: int, detail: str):
    _stats["symm"] += 1
    if _stats["symm"] % _SUMMARY_EVERY == 0:
        logger.info(
            "DSA token-shard stage2 stats: symm=%d nccl=%d",
            _stats["symm"],
            _stats["nccl"],
        )
    key = (kind, layer_id)
    if key in _logged:
        return
    _logged.add(key)
    logger.info(
        "%s: kind=%s layer=%s tp_rank=%d/%d %s",
        ACTIVE_TAG,
        kind,
        -1 if layer_id is None else layer_id,
        rank,
        world,
        detail,
    )


def note_nccl(kind: str, reason: str) -> None:
    _stats["nccl"] += 1
    note_inactive(f"{kind} on NCCL: {reason}")


def _blocks() -> int:
    return max(1, min(_MAX_BLOCKS, envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_BLOCKS.get()))


def _words(t: torch.Tensor) -> torch.Tensor:
    """Contiguous tensor -> flat int32 word view (byte-exact)."""
    return t.view(torch.uint8).view(-1).view(torch.int32)


def _aligned(t: torch.Tensor) -> bool:
    return t.is_contiguous() and t.data_ptr() % 16 == 0


# ------------------------------------------------------------------------------
# All-to-alls (query heads -> tokens, output tokens -> heads, top-k rows)
# ------------------------------------------------------------------------------


def heads_to_tokens(
    group, bounds: Sequence[int], q: torch.Tensor, layer_id: Optional[int] = None
) -> Optional[torch.Tensor]:
    """[T, h, D] (this rank's heads, every row) -> [rows, tp*h, D] (every head,
    this rank's rows bounds[rank]:bounds[rank+1]); a view of the a2a arena,
    valid until the next stage-2 exchange. None: use NCCL."""
    world, rank = group.world_size, group.rank_in_group
    num_rows, h, d = q.shape
    row_bytes = h * d * q.element_size()
    rows_per_rank = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    rows = rows_per_rank[rank]
    if row_bytes % 16 or not _aligned(q) or num_rows != bounds[-1]:
        note_nccl("q_a2a", "query rows are not 16-byte vectors")
        return None
    need = max(rows_per_rank) * world * row_bytes
    arena = _arena(group, "a2a", _a2a_need(group, need))
    if arena is None:
        note_nccl("q_a2a", f"needs {need} bytes")
        return None
    bounds_dev = _bounds_tensor(bounds, q.device)
    _rows_to_owners_kernel[(_blocks(),)](
        _words(q),
        arena.peer_ptrs,
        arena.handle.signal_pad_ptrs_dev,
        bounds_dev,
        num_rows,
        0,
        0,
        SRC_PITCH=row_bytes // 4,
        ROW_WORDS=row_bytes // 4,
        DST_SLOTS=world,
        SLOT=rank,
        RANK=rank,
        WORLD=world,
        BLOCK=_BLOCK,
        num_warps=32,
    )
    _note("q_a2a", layer_id, rank, world, f"rows={rows} T={num_rows} bytes_per_row={row_bytes}")
    return arena.view(0, (rows, world * h, d), q.dtype)


def tokens_to_heads(
    group,
    bounds: Sequence[int],
    out: torch.Tensor,
    layer_id: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Inverse of ``heads_to_tokens`` for the attention output:
    [rows, tp*h, Dv] -> [T, h, Dv]; a view of the a2a arena, valid until the
    next stage-2 exchange. None: use NCCL."""
    world, rank = group.world_size, group.rank_in_group
    rows, heads, dv = out.shape
    num_rows = bounds[-1]
    lo = bounds[rank]
    assert rows == bounds[rank + 1] - lo and heads % world == 0, (out.shape, bounds)
    h = heads // world
    chunk_bytes = h * dv * out.element_size()
    if chunk_bytes % 16 or not _aligned(out):
        note_nccl("out_a2a", "output chunks are not 16-byte vectors")
        return None
    need = num_rows * chunk_bytes
    arena = _arena(group, "a2a", _a2a_need(group, need))
    if arena is None:
        note_nccl("out_a2a", f"needs {need} bytes")
        return None
    _heads_back_kernel[(_blocks(),)](
        _words(out),
        arena.peer_ptrs,
        arena.handle.signal_pad_ptrs_dev,
        rows,
        lo,
        0,
        CHUNK_WORDS=chunk_bytes // 4,
        RANK=rank,
        WORLD=world,
        BLOCK=_BLOCK,
        num_warps=32,
    )
    _note("out_a2a", layer_id, rank, world, f"rows={rows} T={num_rows} bytes_per_chunk={chunk_bytes}")
    return arena.view(0, (num_rows, h, dv), out.dtype)


# The a2a arena holds the query / output region at offset 0 (the output
# exchange starts after every rank has finished the attention that reads the
# query) and the moved top-k rows after it (live together with the query).
_A2A_TOPK_RESERVE: Dict[str, int] = {}


def _a2a_need(group, region_bytes: int) -> int:
    key = group.device_group.group_name
    return _align(region_bytes) + _A2A_TOPK_RESERVE.get(key, 0)


def _align(n: int, a: int = 4096) -> int:
    return (n + a - 1) // a * a


def move_topk(
    group,
    idx_bounds: Sequence[int],
    mla_bounds: Sequence[int],
    local_topk: torch.Tensor,
    qo_region_bytes: int,
    layer_id: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Top-k rows computed on the indexer split -> the MLA split's owners:
    [idx rows, K] int32 -> [mla rows, K] int32 (a view of the a2a arena after
    the query / output region of ``qo_region_bytes``). None: use NCCL."""
    world, rank = group.world_size, group.rank_in_group
    rows_in, k = local_topk.shape
    lo = idx_bounds[rank]
    assert rows_in == idx_bounds[rank + 1] - lo, (local_topk.shape, idx_bounds)
    row_bytes = k * local_topk.element_size()
    if row_bytes % 16 or not _aligned(local_topk) or local_topk.dtype != torch.int32:
        note_nccl("topk_move", "top-k rows are not 16-byte int32 vectors")
        return None
    mla_rows = [b - a for a, b in zip(mla_bounds[:-1], mla_bounds[1:])]
    key = group.device_group.group_name
    reserve = _align(max(mla_rows) * row_bytes)
    if _A2A_TOPK_RESERVE.get(key, 0) < reserve:
        _A2A_TOPK_RESERVE[key] = reserve
    off = _align(qo_region_bytes)
    # The same size the query exchange asks for, so it cannot grow (and free)
    # the arena between this move and the attention that reads the rows.
    arena = _arena(group, "a2a", _a2a_need(group, qo_region_bytes))
    if arena is None:
        note_nccl("topk_move", "a2a arena cap")
        return None
    bounds_dev = _bounds_tensor(mla_bounds, local_topk.device)
    _rows_to_owners_kernel[(_blocks(),)](
        _words(local_topk),
        arena.peer_ptrs,
        arena.handle.signal_pad_ptrs_dev,
        bounds_dev,
        rows_in,
        lo,
        off // 4,
        SRC_PITCH=row_bytes // 4,
        ROW_WORDS=row_bytes // 4,
        DST_SLOTS=1,
        SLOT=0,
        RANK=rank,
        WORLD=world,
        BLOCK=_BLOCK,
        num_warps=32,
    )
    _note("topk_move", layer_id, rank, world, f"idx_rows={rows_in} mla_rows={mla_rows[rank]}")
    return arena.view(off, (mla_rows[rank], k), torch.int32)


_BOUNDS_CACHE: Dict[Tuple[int, ...], torch.Tensor] = {}


def _bounds_tensor(bounds: Sequence[int], device) -> torch.Tensor:
    key = tuple(int(b) for b in bounds)
    t = _BOUNDS_CACHE.get(key)
    if t is None:
        if len(_BOUNDS_CACHE) > 64:
            _BOUNDS_CACHE.clear()
        t = torch.tensor(key, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        _BOUNDS_CACHE[key] = t
    return t


# ------------------------------------------------------------------------------
# DCP KV / index-K gather
# ------------------------------------------------------------------------------


def dcp_dst_rows(seq_lens: Sequence[int], world: int, rank: int) -> torch.Tensor:
    """CPU int32: for each of this rank's local rows (request by request, local
    position order; position p lives on rank p % world at local p // world),
    its row in the gathered request-after-request, position-ordered layout."""
    lens = torch.as_tensor(list(seq_lens), dtype=torch.int64)
    local = torch.clamp((lens - rank + world - 1) // world, min=0)
    n = int(local.sum())
    if n == 0:
        return torch.empty(0, dtype=torch.int32)
    out_off = torch.cumsum(lens, 0) - lens
    local_off = torch.cumsum(local, 0) - local
    req = torch.repeat_interleave(torch.arange(len(lens)), local)
    j = torch.arange(n, dtype=torch.int64) - local_off[req]
    return (out_off[req] + j * world + rank).to(torch.int32)


_DST_CACHE: Dict[Tuple, torch.Tensor] = {}


def _dst_rows_dev(seq_lens: Sequence[int], world: int, rank: int, device):
    key = (tuple(int(x) for x in seq_lens), world, rank)
    t = _DST_CACHE.get(key)
    if t is None:
        if len(_DST_CACHE) > 8:
            _DST_CACHE.clear()
        t = dcp_dst_rows(key[0], world, rank).pin_memory().to(device, non_blocking=True)
        _DST_CACHE[key] = t
    return t


def gather_rows(
    group,
    src_rows: torch.Tensor,
    src_idx: Optional[torch.Tensor],
    seq_lens: Sequence[int],
    *,
    pad_to: int = 1,
    side: Optional[torch.Tensor] = None,
    kind: str = "kv_gather",
    layer_id: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Prefill DCP gather (the layout of ``dcp_gather_request_rows``):
    ``src_rows`` [N, W] uint8 (W % 16 == 0) holds this rank's cache rows,
    selected by ``src_idx`` [n_local] (or the first n_local rows, in order);
    returns [sum(seq_lens) padded to ``pad_to`` rows, W] uint8 (pad rows
    zero) and, with ``side`` [n_local] 4-byte words, their [rows] gather.
    Views of the gather arena, valid until the next stage-2 gather. None: use
    NCCL."""
    world, rank = group.world_size, group.rank_in_group
    width = src_rows.shape[1]
    total = int(sum(int(x) for x in seq_lens))
    rows = total + (-total % pad_to)
    if width % 16 or src_rows.dtype != torch.uint8 or src_rows.stride(1) != 1:
        note_nccl(kind, f"row width {width} is not 16-byte vectors")
        return None
    if src_rows.data_ptr() % 16 or src_rows.stride(0) % 16:
        note_nccl(kind, "rows are not 16-byte aligned")
        return None
    main_bytes = _align(rows * width)
    side_bytes = _align(rows * 4) if side is not None else 0
    arena = _arena(group, "gather", main_bytes + side_bytes)
    if arena is None:
        note_nccl(kind, f"needs {main_bytes + side_bytes} bytes")
        return None
    if not arena.mc_ptr:
        note_nccl(kind, "no multicast mapping")
        return None
    device = src_rows.device
    dst = _dst_rows_dev(seq_lens, world, rank, device)
    n = dst.shape[0]
    if src_idx is not None:
        if src_idx.shape[0] != n:
            raise RuntimeError(f"{kind}: {src_idx.shape[0]} local row ids != {n}")
    elif src_rows.shape[0] < n:
        raise RuntimeError(f"{kind}: {src_rows.shape[0]} local rows < {n}")
    if side is not None:
        assert side.shape[0] == n and side.element_size() == 4 and side.is_contiguous()
    src_words = src_rows.view(torch.int32) if src_rows.is_contiguous() else None
    if src_words is None:
        # a strided row view: address rows by their byte stride
        src_words = torch.as_strided(
            src_rows, (src_rows.shape[0], src_rows.stride(0)), (src_rows.stride(0), 1)
        ).view(torch.int32)
    _mc_gather_rows_kernel[(_GATHER_BLOCKS,)](
        src_words,
        src_idx if src_idx is not None else dst,
        dst,
        arena.mc_ptr,
        side.view(torch.int32) if side is not None else dst,
        arena.peer_ptrs,
        arena.handle.signal_pad_ptrs_dev,
        n,
        0,
        main_bytes // 4,
        SRC_PITCH=src_rows.stride(0) // 4,
        ROW_WORDS=width // 4,
        HAS_IDX=src_idx is not None,
        HAS_SIDE=side is not None,
        RANK=rank,
        WORLD=world,
        BLOCK=_BLOCK,
        num_warps=32,
    )
    main = arena.view(0, (rows, width), torch.uint8)
    if rows > total:
        main[total:].zero_()
    side_out = arena.view(main_bytes, (rows,), torch.int32)[:total] if side is not None else None
    _note(kind, layer_id, rank, world, f"rows={total} local={n} width={width}")
    return main, side_out


# ------------------------------------------------------------------------------
# Two row groups, copy-engine exchanges overlapped with
# the other group's attention (SGLANG_OPT_DSA_TOKEN_SHARD_TWO_GROUP)
# ------------------------------------------------------------------------------
#
# The stage-2 query and output all-to-alls run as SM peer-store kernels with the
# sparse MLA in between, serialized: on a T5 32k@102k pass q 665 us + attention
# 816 us + output 627 us per MLA layer, ~50 ms of exposed exchange per pass.
# Here every owner's MLA rows split into two halves (A, B), each keeping every
# head (the attention runs the same 96-head plans on half the rows). The copy
# engines push A's query rows to their owners; A's attention runs while the
# copy engines push B's query; B's attention runs while they push A's output
# back; B's output goes back with the SM peer-store kernel (nothing left to
# overlap, and it out-runs the copy engines). Only A's query push and B's
# output push stay exposed. Copy engines take no SMs, so they overlap the
# persistent attention kernel. Every move is a byte copy: the result is
# bit-identical to the serial path (8-GPU check, maxdiff 0).
#
# Layout in the a2a arena (no overlap with the moved top-k rows the attention
# reads): [qA | qB] where the query region was, the top-k rows after it as
# before, then the output region. Each copy-engine exchange closes with a torch
# symmetric-memory barrier on its copy stream (channels from _TG_CHANNEL up,
# above every Triton grid block's signal slots). No opening barriers: every
# region's previous readers on every rank finished before a barrier that each
# writer passes before writing it again. Query regions are read by both
# attentions, which precede, on every rank's main stream, the closing barrier
# of that layer's last output kernel; every writer passes that barrier before
# its next query push. The output region is read on the rank's main stream
# before that rank reaches the next layer's query-close barrier, which every
# writer passes before its next output push. The serial-path kernels keep
# their opening barriers, so a pass that falls back reuses the arena safely.

_TG_CHANNEL = 100
_TG_STATE: Dict[str, dict] = {}
_TG_LOGGED: set = set()


def _tg_state(arena) -> dict:
    key = id(arena)
    st = _TG_STATE.get(key)
    if st is None:
        import cuda.bindings.runtime as cudart

        st = dict(
            cudart=cudart,
            kind=cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
            ok=cudart.cudaError_t.cudaSuccess,
            ptrs=[int(p) for p in arena.handle.buffer_ptrs],
            c1=torch.cuda.Stream(),
            c2=torch.cuda.Stream(),
        )
        _TG_STATE[key] = st
    return st


def _push2d(st, dst, dpitch, src, spitch, width, height, stream) -> None:
    if height <= 0:
        return
    err = st["cudart"].cudaMemcpy2DAsync(
        dst, dpitch, src, spitch, width, height, st["kind"], stream.cuda_stream
    )
    if err[0] != st["ok"]:
        raise RuntimeError(f"cudaMemcpy2DAsync failed: {err}")


def two_group_requested() -> bool:
    return envs.SGLANG_OPT_DSA_TOKEN_SHARD_TWO_GROUP.get()


def two_row_group_attention(
    group,
    bounds: Sequence[int],
    q: torch.Tensor,
    attend,
    out_dv: int,
    layer_id: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """[T, h, D] query (this rank's heads, every row) -> [T, h, out_dv] BF16
    attention output (this rank's heads, every row), as heads_to_tokens ->
    attend -> tokens_to_heads computes it, in two row groups whose exchanges
    overlap the other group's attention. ``attend(q_tok, lo, hi)`` maps this
    rank's rows [lo, hi) ([hi-lo, tp*h, D]) to [hi-lo, tp*h, out_dv]. None:
    nothing ran; use the serial path (same decision on every rank)."""
    world, rank = group.world_size, group.rank_in_group
    num_rows, h, d = q.shape
    if num_rows != bounds[-1] or not _aligned(q) or _blocks() > _TG_CHANNEL:
        return None
    esz = q.element_size()
    qrow = h * d * esz
    orow = h * out_dv * 2
    if qrow % 16 or orow % 16:
        return None
    rows_per_rank = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    # Half-row attention loses below ~1.5k rows per half (a 16k pass over
    # TP8 measured slower than the serial path); identical on every rank.
    if min(rows_per_rank) < max(2, envs.SGLANG_OPT_DSA_TOKEN_SHARD_TWO_GROUP_MIN_ROWS.get()):
        return None
    half = [r // 2 for r in rows_per_rank]
    rows = rows_per_rank[rank]
    lo = bounds[rank]
    max_rows = max(rows_per_rank)
    qa_bytes = max(half) * world * qrow
    q_region = max_rows * world * qrow  # == the serial query region
    topk_off = _align(q_region)
    out_off = _align(topk_off + _A2A_TOPK_RESERVE.get(group.device_group.group_name, 0))
    need = out_off + _align(num_rows * orow)
    arena = _ARENAS.get(("a2a", group.device_group.group_name))
    if arena is None or arena.nbytes < need or qa_bytes + max(r - m for r, m in zip(rows_per_rank, half)) * world * qrow > topk_off:
        if "cap" not in _TG_LOGGED:
            _TG_LOGGED.add("cap")
            note_inactive(
                f"two-row-group exchange needs {need >> 20} MB of the a2a arena "
                f"(have {(arena.nbytes >> 20) if arena is not None else 0} MB); serial path"
            )
        return None
    st = _tg_state(arena)
    ptrs = st["ptrs"]
    main = torch.cuda.current_stream()
    c1, c2 = st["c1"], st["c2"]
    qp = q.data_ptr()
    ev_q = main.record_event()
    c1.wait_event(ev_q)
    q.record_stream(c1)
    ev_qg = []
    for g in range(2):
        with torch.cuda.stream(c1):
            for step in range(world):
                p = (rank + step) % world
                r0 = bounds[p] + (0 if g == 0 else half[p])
                n = half[p] if g == 0 else rows_per_rank[p] - half[p]
                _push2d(
                    st,
                    ptrs[p] + g * qa_bytes + rank * qrow,
                    world * qrow,
                    qp + r0 * qrow,
                    qrow,
                    qrow,
                    n,
                    c1,
                )
            arena.handle.barrier(channel=_TG_CHANNEL + g)
            ev_qg.append(c1.record_event())
    ev_out = []
    for g in range(2):
        r_lo = 0 if g == 0 else half[rank]
        r_hi = half[rank] if g == 0 else rows
        main.wait_event(ev_qg[g])
        q_tok = arena.view(g * qa_bytes, (r_hi - r_lo, world * h, d), q.dtype)
        out_tok = attend(q_tok, r_lo, r_hi)
        if out_tok.shape != (r_hi - r_lo, world * h, out_dv) or out_tok.dtype != torch.bfloat16:
            raise RuntimeError(
                f"two-row-group attention returned {tuple(out_tok.shape)} {out_tok.dtype}, "
                f"expected {(r_hi - r_lo, world * h, out_dv)} bfloat16"
            )
        out_tok = out_tok.contiguous()
        if g == 1:
            # The last output push has nothing left to overlap: the SM
            # peer-store kernel (whole-SM bandwidth) beats the copy engines
            # here; it closes with its own all-rank barrier.
            _heads_back_kernel[(_blocks(),)](
                _words(out_tok),
                arena.peer_ptrs,
                arena.handle.signal_pad_ptrs_dev,
                r_hi - r_lo,
                lo + r_lo,
                out_off // 4,
                CHUNK_WORDS=orow // 4,
                RANK=rank,
                WORLD=world,
                BLOCK=_BLOCK,
                num_warps=32,
            )
            break
        ev_a = main.record_event()
        c2.wait_event(ev_a)
        out_tok.record_stream(c2)
        op = out_tok.data_ptr()
        with torch.cuda.stream(c2):
            for step in range(world):
                s_ = (rank + step) % world
                _push2d(
                    st,
                    ptrs[s_] + out_off + (lo + r_lo) * orow,
                    orow,
                    op + s_ * orow,
                    world * orow,
                    orow,
                    r_hi - r_lo,
                    c2,
                )
            arena.handle.barrier(channel=_TG_CHANNEL + 2 + g)
            ev_out.append(c2.record_event())
    main.wait_event(ev_out[0])
    if layer_id is not None and "active-rows" not in _TG_LOGGED:
        _TG_LOGGED.add("active-rows")
        logger.info(
            "DSA token-shard two-row-group exchange active: layer=%s tp_rank=%d/%d "
            "rows=%d+%d T=%d heads=%d q_row=%d out_row=%d arena_need=%.1f MB",
            layer_id, rank, world, half[rank], rows - half[rank], num_rows, world * h, qrow, orow,
            need / (1 << 20),
        )
    _stats["symm"] += 1
    return arena.view(out_off, (num_rows, h, out_dv), torch.bfloat16)
