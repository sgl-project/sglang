"""NVLink symmetric-memory collectives of the DeepSeek-V4.1 interleave CP prefill.

Under prefill context parallelism each of the W CP ranks holds ``rows`` rows of a
chunk. ``CpPrefillSymm`` replaces the NCCL all-gathers of those rows (the MoE
input, the SWA KV, the compressor projections) and the MoE reduce-scatter:

* ``start_gather``: a rank stores its rows into its own symmetric buffer, a
  device barrier publishes them, and a side stream pulls the peers' shards, one
  event each. The default uses copy engines; opt-in CP8 multi-plane gathers use
  one kernel per peer. The caller can compute on each shard as it lands; an
  opt-in two-phase planar pull lands the planes it computes on from every peer
  before the other planes.
* ``reduce_scatter``: the caller writes its partial sums of rank p's rows into
  rank p's slot, then after a barrier each rank adds its W slots in fp32 in rank
  order and rounds once (NCCL's ring rounds to bf16 on every hop instead).

``CpOwnerScatter`` serves a sharded lookup (the vocab-parallel input embedding,
the engram table): each row's owner writes it into the buffer of the CP rank that
holds its token, in place of a zero-filled all-reduce or reduce-scatter.

Each symmetric slot is reused only after an intervening group collective (e.g.
the MoE reduce-scatter) follows the previous reads.
"""

import logging
from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence, Tuple, Union

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.cp_prefill_symm import sum_slots
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.layers.communication.dp_moe_scatter_mhc import MoeScatteredSlots
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.runtime_context import (
    get_parallel,
    get_resources,
    max_prefill_buffer_tokens,
)

logger = logging.getLogger(__name__)

_GATHER_CHANNEL = 0
_REDUCE_CHANNEL = 1
_SCATTER_CHANNEL = 0
# H20-3e CP8, 2048 rows per rank: the shared expert on a block of 2 landed shards
# outlasts pulling the next 2; one block of all later shards left ranks waiting
# ~190 us, which the reduce barrier then paid (layer 2372 -> 2057 us).
_RUN_SHARDS = 2
# fp32 columns travel as bf16 pairs and fp8 ones (an even number) as bf16 halves;
# the transfer only moves bytes.
_GATHER_DTYPES = (torch.bfloat16, torch.float32, torch.float8_e4m3fn)
# Arbitrary bound on cached gather layouts per buffer set; a prefill sees a few
# (rows, widths) shapes per user, ragged last chunks included.
_VIEW_CACHE_ENTRIES = 64

GatherInput = Union[torch.Tensor, Sequence[torch.Tensor]]


class CpMoeScatteredSlots(MoeScatteredSlots, frozen=True):
    """Published CP slots, including the physical stride of a padded rank."""

    live_rows: int = 0

    def complete(self) -> torch.Tensor:
        self.check_current()
        return sum_slots(self.slots)[: self.live_rows]


def _allocate(nbytes: int, *, device: torch.device, cpu_group):
    # Imported on first use: custom_all_reduce_v2 needs tvm_ffi, which XPU lacks.
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        _allocate_symmetric_memory,
    )

    return _allocate_symmetric_memory(nbytes, device=device, group=cpu_group)


def _bf16_view(part: torch.Tensor) -> torch.Tensor:
    return part if part.dtype == torch.bfloat16 else part.view(torch.bfloat16)


def _as_dtype(bf16: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return bf16 if dtype == torch.bfloat16 else bf16.view(dtype)


def cp_coalesced_shared_expert_enabled() -> bool:
    """Whether ``SGLANG_OPT_DSV41_CP_COALESCED_SHARED_EXPERT=1`` is set (default OFF)."""
    return envs.SGLANG_OPT_DSV41_CP_COALESCED_SHARED_EXPERT.get()


def cp_prefill_intra_overlap_enabled() -> bool:
    """Whether ``SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP=1`` is set (default OFF).

    Reads the registered field so this module and the MoE transport that forks
    the side stream can never disagree within one forward."""
    return envs.SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP.get()


def cp_pipelined_gather_enabled() -> bool:
    """Whether ``SGLANG_OPT_DSV41_CP_PIPELINED_GATHER=1`` is set (default OFF)."""
    return envs.SGLANG_OPT_DSV41_CP_PIPELINED_GATHER.get()


def plan_gather_runs(
    rank: int,
    world_size: int,
    *,
    coalesce_peers: bool = False,
    pipelined_coalesce: bool = False,
) -> List[Tuple[int, int]]:
    """Shard ranges ``[lo, hi)`` covering every shard in landing order: this
    rank's shard first, then later ranks ``[rank + 1, world_size)`` and earlier
    ranks ``[0, rank)``.

    When ``pipelined_coalesce`` is True, the first peer segment is split to at
    most ``_RUN_SHARDS`` (2) shards so it lands inside this rank's own
    shared-expert shard, and any peer segment of length ``>= 5`` is split into
    ``(_RUN_SHARDS, len - _RUN_SHARDS)`` so later peers hide behind earlier
    shared-expert runs (keeping landing order, contiguous slices, and at most 5
    shards per peer run on CP8).

    Otherwise, when ``coalesce_peers`` is False (default), each peer segment is
    split into blocks of at most ``_RUN_SHARDS`` (2) shards. When True, each
    contiguous peer segment is emitted as a single zero-copy range (2 chunks on
    ranks 0 and ``world_size - 1``; 3 chunks on interior ranks to preserve
    memory contiguity across ring wrap-around without extra buffer copies).
    """
    assert 0 <= rank < world_size
    runs: List[Tuple[int, int]] = [(rank, rank + 1)]
    if pipelined_coalesce:
        first_peer = True
        for lo, hi in ((rank + 1, world_size), (0, rank)):
            if lo < hi:
                seg_len = hi - lo
                if (first_peer and seg_len > _RUN_SHARDS) or seg_len >= 5:
                    split = lo + _RUN_SHARDS
                    runs.append((lo, split))
                    runs.append((split, hi))
                else:
                    runs.append((lo, hi))
                first_peer = False
        return runs
    if coalesce_peers:
        for lo, hi in ((rank + 1, world_size), (0, rank)):
            if lo < hi:
                runs.append((lo, hi))
        return runs
    for lo, hi in ((rank + 1, world_size), (0, rank)):
        runs += [
            (start, min(start + _RUN_SHARDS, hi))
            for start in range(lo, hi, _RUN_SHARDS)
        ]
    return runs


class _RowsViews(msgspec.Struct, frozen=True):
    """bf16 views of one gather layout: ``planes`` are this rank's [W * rows, w]
    destinations (one for start_gather, one per part for start_gather_planar),
    ``own`` the slots this rank writes, ``pulls`` per peer in pull order its
    (rank, ((destination, source), ...))."""

    planes: Tuple[torch.Tensor, ...]
    own: Tuple[torch.Tensor, ...]
    pulls: Tuple[Tuple[int, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]], ...]


class CpPendingGather:
    """A gather in flight. Shard p is rows ``[p * rows, (p + 1) * rows)`` of
    ``gathered``; shards land in the order own, later ranks, earlier ranks.
    Finish the final gather before ending stream capture to join its release."""

    def __init__(
        self,
        *,
        gathered: torch.Tensor,
        rows: int,
        rank: int,
        events: List[torch.cuda.Event],
        stream: torch.cuda.Stream,
        part_dtypes: List[torch.dtype],
        part_widths: List[int],
        side_gathered: Optional[torch.Tensor],
        planes: Optional[Sequence[torch.Tensor]] = None,
        coalesce_waits: bool = False,
        coalesce_runs: bool = False,
        pipelined_coalesce: bool = False,
        early_events: Optional[List[torch.cuda.Event]] = None,
        early_parts: Tuple[int, ...] = (),
        early_side: bool = False,
    ) -> None:
        self.gathered = gathered
        self.rows = rows
        self.rank = rank
        self._events = events
        self._stream = stream
        self._coalesce_waits = coalesce_waits
        self._coalesce_runs = coalesce_runs
        self._pipelined_coalesce = pipelined_coalesce
        self._part_dtypes = part_dtypes
        self._part_widths = part_widths
        self._side_gathered = side_gathered
        # start_gather_planar: one [W * rows, width] bf16 plane per part.
        self._planes = planes
        # Two-phase pull: the early_parts planes of peer p are valid from
        # early_events[p], every plane and the side payload only from events[p].
        self._early_events = early_events
        self._early_parts = early_parts
        # The side payload rode the first phase too, so finish_side_early() does
        # not wait for the planes left to the second phase.
        self.early_side = early_side and early_events is not None

    @property
    def world_size(self) -> int:
        return len(self._events)

    def runs(self) -> List[Tuple[int, int]]:
        """Shard ranges ``[lo, hi)`` covering every shard in landing order: this
        rank's shard, then the later and the earlier ranks' in blocks of at most
        ``_RUN_SHARDS`` (or coalesced / pipelined-coalesced peer segments when
        enabled)."""
        return plan_gather_runs(
            self.rank,
            self.world_size,
            coalesce_peers=self._coalesce_runs,
            pipelined_coalesce=self._pipelined_coalesce,
        )

    def _wait_shards(self, lo: int, hi: int) -> None:
        self._wait_events(self._events, lo, hi)

    def _wait_events(self, events: List[torch.cuda.Event], lo: int, hi: int) -> None:
        stream = torch.cuda.current_stream()
        if self._coalesce_waits:
            # Each phase pulls rank+1..W-1, then 0..rank-1 on one stream.
            # If the range includes an earlier rank, that segment lands last.
            last = (min(hi, self.rank) if lo < self.rank else hi) - 1
            if last >= lo and last != self.rank:
                stream.wait_event(events[last])
            return
        for p in range(lo, hi):
            if p != self.rank:
                stream.wait_event(events[p])

    def rows_of(self, lo: int, hi: int) -> torch.Tensor:
        """The rows of shards ``[lo, hi)``, valid on the current stream from here on."""
        self._wait_shards(lo, hi)
        return self.gathered[lo * self.rows : hi * self.rows]

    def planes_of(
        self, lo: int, hi: int, parts: Optional[Sequence[int]] = None
    ) -> Tuple[torch.Tensor, ...]:
        """start_gather_planar: the rows of shards ``[lo, hi)`` of every part (of
        ``parts``, in that order, when given) in its dtype, valid on the current
        stream from here on. Under a two-phase pull, ``parts`` that all landed in
        the first phase wait for that phase only; the other planes and the side
        payload are not valid yet."""
        early = (
            self._early_events is not None
            and parts is not None
            and all(i in self._early_parts for i in parts)
        )
        self._wait_events(self._early_events if early else self._events, lo, hi)
        rows = slice(lo * self.rows, hi * self.rows)
        return tuple(
            _as_dtype(self._planes[i][rows], self._part_dtypes[i])
            for i in (range(len(self._planes)) if parts is None else parts)
        )

    def finish(self) -> torch.Tensor:
        """All ``W * rows`` rows, valid on the current stream from here on."""
        torch.cuda.current_stream().wait_stream(self._stream)
        return self.gathered

    def finish_parts(self) -> Tuple[torch.Tensor, ...]:
        """finish(), split back into the gathered parts' columns and dtypes."""
        gathered = self.finish()
        if self._planes is not None:
            return tuple(
                _as_dtype(plane, dtype)
                for plane, dtype in zip(self._planes, self._part_dtypes)
            )
        parts, col = [], 0
        for dtype, width in zip(self._part_dtypes, self._part_widths):
            part = gathered[:, col : col + width]
            parts.append(part if dtype == torch.bfloat16 else part.view(dtype))
            col += width
        return tuple(parts)

    def finish_side(self) -> torch.Tensor:
        """The gathered side payload, rank-major like an all-gather, valid on the
        current stream from here on."""
        assert self._side_gathered is not None
        torch.cuda.current_stream().wait_stream(self._stream)
        return self._side_gathered

    def finish_side_early(self) -> torch.Tensor:
        """finish_side() of an ``early_side`` gather, waiting on every peer's first
        phase only: the planes of the second phase (the humming rows) are not valid
        on the caller's stream, so a consumer of the top-k alone can run beside
        them. Bitwise the same bytes finish_side() returns."""
        assert self._side_gathered is not None and self.early_side
        stream = torch.cuda.current_stream()
        for p in range(self.world_size):
            if p != self.rank:
                stream.wait_event(self._early_events[p])
        return self._side_gathered


class CpPrefillSymm:
    """Symmetric gather (and optionally reduce) buffers of one CP group for one
    user: room for ``max_rows`` gathered rows of ``max(gather_cols, width)`` bf16
    columns, reduce slots of ``width`` columns, and ``side_cols`` int32 columns of
    a side payload per row."""

    # Bumped per reduce_scatter; a deferred slot reader checks it before reading.
    # A class attribute so a bare instance (object.__new__) still reduces.
    generation = 0

    def __init__(
        self,
        *,
        cpu_group,
        rank: int,
        world_size: int,
        width: int,
        max_rows: int,
        with_reduce: bool,
        side_cols: int = 0,
        gather_cols: int = 0,
    ) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.dtype = torch.bfloat16
        self.rank = rank
        self.world_size = world_size
        self.width = width
        self.max_rows = max_rows
        self.side_cols = side_cols
        self.gather_cols = max(gather_cols, width)
        # Pull order: later ranks first, spread over the NVLink ports.
        self._peers = tuple((rank + i) % world_size for i in range(1, world_size))
        # Views of the fixed buffers below by layout key; valid for the object's
        # lifetime, since the buffers are never reallocated.
        self._views: dict = {}
        self._coalesced_shared_expert = cp_coalesced_shared_expert_enabled()
        self._intra_overlap = cp_prefill_intra_overlap_enabled()
        self._pipelined_gather = cp_pipelined_gather_enabled()
        gather_region = max_rows * self.gather_cols
        reduce_region = max_rows * width if with_reduce else 0
        assert (gather_region + reduce_region) % 2 == 0, (
            f"bf16 regions must align int32 side payload: "
            f"gather_region={gather_region}, reduce_region={reduce_region}"
        )
        # [gather | reduce slots] bf16, then the side payload's int32 columns.
        self._symm_tensor, self._handle = _allocate(
            (gather_region + reduce_region) * 2 + max_rows * side_cols * 4,
            device=device,
            cpu_group=cpu_group,
        )
        self._gather_flat = [
            self._handle.get_buffer(r, [gather_region], torch.bfloat16, 0)
            for r in range(world_size)
        ]
        self._reduce_bufs = (
            [
                self._handle.get_buffer(
                    r, [max_rows, width], torch.bfloat16, gather_region
                )
                for r in range(world_size)
            ]
            if with_reduce
            else None
        )
        self.reduce_peer_bases = None
        if (
            with_reduce
            and world_size == 8
            and width == 5120
            and envs.SGLANG_OPT_DSV41_CP_VEC_MOE_SCATTER.get()
            and torch.cuda.get_device_capability(device) == (9, 0)
        ):
            # Rank p's entire reduction region. Its sender slots are packed with
            # the current row count, which can change across prefill chunks.
            bases = [buf.data_ptr() for buf in self._reduce_bufs]
            if all(base % 16 == 0 for base in bases):
                self.reduce_peer_bases = torch.tensor(
                    bases, dtype=torch.int64, device=device
                )
        self._side_flat = (
            [
                # storage_offset counts int32 elements.
                self._handle.get_buffer(
                    r,
                    [max_rows * side_cols],
                    torch.int32,
                    (gather_region + reduce_region) // 2,
                )
                for r in range(world_size)
            ]
            if side_cols
            else None
        )
        self._stream = (
            torch.cuda.Stream(device=device, priority=-1)
            if self._pipelined_gather
            else torch.cuda.Stream(device=device)
        )
        self._events = [torch.cuda.Event() for _ in range(world_size)]
        self._async_gather_barrier = envs.SGLANG_OPT_DSV41_CP_ASYNC_GATHER_BARRIER.get()
        self._two_phase_pull = envs.SGLANG_OPT_DSV41_CP_TWO_PHASE_MOE_PULL.get()
        if self._intra_overlap and not self._two_phase_pull:
            logger.warning(
                "SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP needs "
                "SGLANG_OPT_DSV41_CP_TWO_PHASE_MOE_PULL=1 for its Stage 2 "
                "intra-layer overlap (the early side payload rides phase 1 of the "
                "two-phase pull); without it only Stage 1 runs."
            )
        # First-phase landing events of a two-phase pull, one per peer.
        self._early_events = (
            [torch.cuda.Event() for _ in range(world_size)]
            if self._two_phase_pull
            else None
        )
        flags = (
            self._async_gather_barrier,
            self._two_phase_pull,
            self._coalesced_shared_expert,
            self._intra_overlap,
            self._pipelined_gather,
            envs.SGLANG_OPT_DSV41_CP_DUAL_FP8_QUANT.get(),
            envs.SGLANG_OPT_DSV41_CP_FUSED_SUM_SLOTS_MHC.get(),
            envs.SGLANG_OPT_DSV41_CP_RAGGED_DUAL_QUANT.get(),
            # Read here too: they pick the post/collapse kernel and the router
            # GEMM algorithm, which decide a rank's slot layout and row count.
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get(),
            envs.SGLANG_OPT_USE_FLASHINFER_MHC.get(),
            envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get(),
        )
        peer_flags = [None] * world_size
        dist.all_gather_object(peer_flags, flags, group=cpu_group)
        if any(p != flags for p in peer_flags):
            raise ValueError("CP gather settings must match across all CP ranks")
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

    def fits(self, x: GatherInput, rows: Optional[int] = None) -> bool:
        """Whether start_gather(x, rows) fits. Depends on shapes and dtypes only, so
        rank-uniform inputs give every rank the same answer."""
        parts = [x] if isinstance(x, torch.Tensor) else list(x)
        if not parts or any(
            p.dim() != 2
            or p.dtype not in _GATHER_DTYPES
            or p.stride(-1) != 1
            or (p.element_size() == 1 and p.shape[1] % 2)
            for p in parts
        ):
            return False
        rows = parts[0].shape[0] if rows is None else rows
        width = sum(p.shape[1] * p.element_size() // 2 for p in parts)
        # The reduce slots and the side payload hold max_rows rows.
        return (
            all(p.shape[0] <= rows for p in parts)
            and rows * self.world_size <= self.max_rows
            and 0 < rows * self.world_size * width <= self.max_rows * self.gather_cols
        )

    def fits_rows(
        self, rows: int, width: int, dtype: torch.dtype = torch.bfloat16
    ) -> bool:
        """Whether ``start_gather_direct(rows=rows, width=width, dtype=dtype, ...)``
        fits. Depends only on rank-uniform scalar dimensions."""
        if (
            dtype not in _GATHER_DTYPES
            or rows <= 0
            or width <= 0
            or (dtype.itemsize == 1 and width % 2 != 0)
        ):
            return False
        bf16_width = width * dtype.itemsize // 2
        return (
            rows * self.world_size <= self.max_rows
            and 0
            < rows * self.world_size * bf16_width
            <= self.max_rows * self.gather_cols
        )

    def fits_side(self, side: torch.Tensor, rows: int) -> bool:
        """Whether ``side`` ([rows, c] int32, c <= side_cols) can ride a gather."""
        return (
            self._side_flat is not None
            and side.dim() == 2
            and side.dtype == torch.int32
            and side.shape[0] == rows
            and side.shape[1] <= self.side_cols
            and rows * self.world_size <= self.max_rows
        )

    def fits_planar(
        self,
        rows: int,
        part_specs: Sequence[Tuple[int, torch.dtype]],
    ) -> bool:
        """Whether ``start_gather_planar_direct`` for ``(width, dtype)`` parts
        fits. Depends only on rank-uniform scalar dimensions."""
        if rows <= 0 or not part_specs or rows * self.world_size > self.max_rows:
            return False
        total_bf16_width = 0
        for width, dtype in part_specs:
            if (
                dtype not in _GATHER_DTYPES
                or width <= 0
                or (dtype.itemsize == 1 and width % 2 != 0)
            ):
                return False
            plane_bf16 = width * dtype.itemsize // 2
            if (
                dtype.itemsize == 4
                and (rows * self.world_size * total_bf16_width) % 2 != 0
            ):
                return False
            total_bf16_width += plane_bf16
        return (
            0
            < rows * self.world_size * total_bf16_width
            <= self.max_rows * self.gather_cols
        )

    def fits_side_shape(self, rows: int, side_cols: int) -> bool:
        """Whether a ``[rows, side_cols]`` int32 side payload fits."""
        return (
            self._side_flat is not None
            and rows > 0
            and 0 < side_cols <= self.side_cols
            and rows * self.world_size <= self.max_rows
        )

    def _wait_for_gather_reuse(self) -> None:
        current = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            # Enroll the side stream before recording the event used by the join.
            self._stream.wait_stream(current)
        current.wait_stream(self._stream)

    @contextmanager
    def _gather_pulls(self):
        if not self._async_gather_barrier:
            self._handle.barrier(channel=_GATHER_CHANNEL)
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            if self._async_gather_barrier:
                self._handle.barrier(channel=_GATHER_CHANNEL)
            yield

    def _cached_views(self, key: tuple, build: Callable[[], _RowsViews]) -> _RowsViews:
        views = self._views.get(key)
        if views is None:
            if len(self._views) >= _VIEW_CACHE_ENTRIES:
                del self._views[next(iter(self._views))]
            views = self._views[key] = build()
        return views

    def _rows_views(
        self, flats: List[torch.Tensor], rows: int, widths: Sequence[int], planar: bool
    ) -> _RowsViews:
        """``planar``: one [W * rows, w] plane per width, back to back; otherwise a
        single [W * rows, sum(widths)] plane whose ``own`` are the widths' columns."""
        world, rank = self.world_size, self.rank
        mine = []
        peer_pairs = [[] for _ in self._peers]
        off = 0
        for w in widths if planar else [sum(widths)]:
            shard_elems = rows * w
            end = off + world * shard_elems
            plane = flats[rank][off:end].view(world * rows, w)
            mine.append(plane)
            for p, pairs in zip(self._peers, peer_pairs):
                # Each peer supplies only its own shard of this plane.
                start = off + p * shard_elems
                src = flats[p][start : start + shard_elems].view(rows, w)
                pairs.append((plane[p * rows : (p + 1) * rows], src))
            off = end
        assert off <= flats[rank].numel()
        own = slice(rank * rows, (rank + 1) * rows)
        if planar:
            own_views = tuple(plane[own] for plane in mine)
        else:
            cols = [0]
            for w in widths:
                cols.append(cols[-1] + w)
            own_views = tuple(
                mine[0][own, lo:hi] for lo, hi in zip(cols[:-1], cols[1:])
            )
        pulls = tuple((p, tuple(pairs)) for p, pairs in zip(self._peers, peer_pairs))
        return _RowsViews(planes=tuple(mine), own=own_views, pulls=pulls)

    def _gather_views(
        self, rows: int, widths: Tuple[int, ...], planar: bool
    ) -> _RowsViews:
        return self._cached_views(
            ("planar" if planar else "flat", rows, widths),
            lambda: self._rows_views(self._gather_flat, rows, widths, planar),
        )

    def _side_views(self, rows: int, side_cols: int) -> _RowsViews:
        return self._cached_views(
            ("side", rows, side_cols),
            lambda: self._rows_views(self._side_flat, rows, (side_cols,), False),
        )

    def _copy_pairs(self, pairs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]) -> None:
        for dst, src in pairs:
            dst.copy_(src)

    def _pull_peers(self, views: _RowsViews, side: Optional[_RowsViews]) -> None:
        """Queue every peer's slots of ``views`` (and ``side``) on the side stream,
        recording each peer's event after its copies."""
        with self._gather_pulls():
            for i, (p, pairs) in enumerate(views.pulls):
                if side is not None:
                    pairs = side.pulls[i][1] + pairs
                self._copy_pairs(pairs)
                self._events[p].record()

    def _pull_peers_two_phase(
        self,
        views: _RowsViews,
        side: Optional[_RowsViews],
        early_parts: Tuple[int, ...],
        early_side: bool = False,
    ) -> None:
        """_pull_peers as two passes over the peers on the side stream: every peer's
        ``early_parts`` planes, each recording its early event, then every peer's
        other planes and ``side``, each recording its event. Each slot is copied
        once, and both passes sit between the publish and the release barrier.

        ``early_side`` moves ``side`` into the first phase instead, leaving the
        other planes alone for the second: a consumer of the top-k then starts one
        phase earlier (``finish_side_early``) and the gathered bytes are the same."""
        with self._gather_pulls():
            for i, (p, pairs) in enumerate(views.pulls):
                early = tuple(pairs[j] for j in early_parts)
                if early_side and side is not None:
                    early = side.pulls[i][1] + early
                self._copy_pairs(early)
                self._early_events[p].record()
            for i, (p, pairs) in enumerate(views.pulls):
                late = tuple(
                    pair for part, pair in enumerate(pairs) if part not in early_parts
                )
                if side is not None and not early_side:
                    late = side.pulls[i][1] + late
                self._copy_pairs(late)
                self._events[p].record()

    def start_gather(
        self,
        x: GatherInput,
        rows: Optional[int] = None,
        side: Optional[torch.Tensor] = None,
    ) -> CpPendingGather:
        """Gather every rank's ``x``, one tensor or column parts side by side in a
        row, into ``rows``-row slots (rank-uniform, default the first part's rows);
        rows past a part's own are zero. ``side`` (see fits_side) rides the same
        barrier, gathered as an all-gather would."""
        dtypes = [x.dtype] if isinstance(x, torch.Tensor) else [p.dtype for p in x]
        parts = [_bf16_view(p) for p in ([x] if isinstance(x, torch.Tensor) else x)]
        rows = parts[0].shape[0] if rows is None else rows
        widths = tuple(p.shape[1] for p in parts)
        views = self._gather_views(rows, widths, planar=False)
        self._wait_for_gather_reuse()
        for part, own in zip(parts, views.own):
            n = part.shape[0]
            if n == rows:
                own.copy_(part)
            else:
                own[:n].copy_(part)
                own[n:].zero_()
        side_views = None
        if side is not None:
            side_views = self._side_views(rows, side.shape[1])
            side_views.own[0].copy_(side)
        self._pull_peers(views, side_views)
        coalesced = self._coalesced_shared_expert
        return CpPendingGather(
            gathered=views.planes[0],
            rows=rows,
            rank=self.rank,
            events=self._events,
            stream=self._stream,
            part_dtypes=dtypes,
            part_widths=list(widths),
            side_gathered=side_views.planes[0] if side_views is not None else None,
            coalesce_waits=coalesced,
            coalesce_runs=coalesced,
            pipelined_coalesce=coalesced and self._pipelined_gather,
        )

    def start_gather_direct(
        self,
        *,
        rows: int,
        width: int,
        dtype: torch.dtype = torch.bfloat16,
        write_own: Callable[[torch.Tensor], None],
    ) -> CpPendingGather:
        """Start a gather of ``[rows, width]`` ``dtype`` per rank where ``write_own``
        populates this rank's symmetric slot directly on the current stream (avoiding
        an intermediate allocation and copy)."""
        assert self.fits_rows(rows, width, dtype)
        bf16_width = width * dtype.itemsize // 2
        views = self._gather_views(rows, (bf16_width,), planar=False)
        self._wait_for_gather_reuse()
        write_own(_as_dtype(views.own[0], dtype))
        self._pull_peers(views, None)
        coalesced = self._coalesced_shared_expert
        return CpPendingGather(
            gathered=views.planes[0],
            rows=rows,
            rank=self.rank,
            events=self._events,
            stream=self._stream,
            part_dtypes=[dtype],
            part_widths=[bf16_width],
            side_gathered=None,
            coalesce_waits=coalesced,
            coalesce_runs=coalesced,
            pipelined_coalesce=coalesced and self._pipelined_gather,
        )

    def start_gather_planar(
        self,
        parts: Sequence[torch.Tensor],
        side: Optional[torch.Tensor] = None,
        early_parts: Sequence[int] = (),
    ) -> CpPendingGather:
        """start_gather of column parts with the same rows, each gathered into its
        own contiguous [W * rows, width] plane so that an fp8 part stays a dense
        row-major matrix (``planes_of`` / ``finish_parts``). All parts share the
        publish barrier and each peer's landing event.

        ``early_parts`` names the parts a consumer reads shard by shard. With
        SGLANG_OPT_DSV41_CP_TWO_PHASE_MOE_PULL every peer's planes of those parts
        are pulled before any other plane or ``side`` (``planes_of(parts=...)``);
        the gathered bytes are the same. SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP
        pulls ``side`` in that first phase as well (``finish_side_early``)."""
        bf16 = [_bf16_view(p) for p in parts]
        rows = bf16[0].shape[0]
        assert all(p.shape[0] == rows for p in bf16)
        widths = tuple(p.shape[1] for p in bf16)
        early = tuple(sorted(early_parts)) if self._two_phase_pull else ()
        assert len(set(early)) == len(early) and all(0 <= i < len(bf16) for i in early)
        early_side = bool(early) and side is not None and self._intra_overlap
        if len(early) == len(bf16) and (side is None or early_side):
            # Nothing would be left for a second phase.
            early, early_side = (), False
        views = self._gather_views(rows, widths, planar=True)
        self._wait_for_gather_reuse()
        for own, part in zip(views.own, bf16):
            own.copy_(part)
        side_views = None
        if side is not None:
            side_views = self._side_views(rows, side.shape[1])
            side_views.own[0].copy_(side)
        if early:
            self._pull_peers_two_phase(views, side_views, early, early_side)
        else:
            self._pull_peers(views, side_views)
        coalesced = self._coalesced_shared_expert
        return CpPendingGather(
            gathered=views.planes[0],
            rows=rows,
            rank=self.rank,
            events=self._events,
            stream=self._stream,
            part_dtypes=[p.dtype for p in parts],
            part_widths=list(widths),
            side_gathered=side_views.planes[0] if side_views is not None else None,
            planes=views.planes,
            coalesce_waits=coalesced,
            coalesce_runs=coalesced,
            pipelined_coalesce=coalesced and self._pipelined_gather,
            early_events=self._early_events if early else None,
            early_parts=early,
            early_side=early_side,
        )

    def start_gather_planar_direct(
        self,
        *,
        rows: int,
        part_specs: Sequence[Tuple[int, torch.dtype]],
        side_cols: int = 0,
        early_parts: Sequence[int] = (),
        write_own: Callable[[Tuple[torch.Tensor, ...], Optional[torch.Tensor]], bool],
    ) -> Optional[CpPendingGather]:
        """Zero-copy planar gather where ``write_own(own_parts, own_side)``
        populates this rank's symmetric slots directly on the current stream.

        ``write_own`` returns True when slots were written and should publish;
        returning False aborts before any cross-rank barrier or peer pull is
        issued (every CP rank must agree on the boolean return)."""
        assert self.fits_planar(rows, part_specs)
        if side_cols:
            assert self.fits_side_shape(rows, side_cols)
        dtypes = [dtype for _, dtype in part_specs]
        widths = tuple(width * dtype.itemsize // 2 for width, dtype in part_specs)
        early = tuple(sorted(early_parts)) if self._two_phase_pull else ()
        assert len(set(early)) == len(early) and all(
            0 <= i < len(widths) for i in early
        )
        early_side = bool(early) and side_cols > 0 and self._intra_overlap
        if len(early) == len(widths) and (side_cols == 0 or early_side):
            early, early_side = (), False
        views = self._gather_views(rows, widths, planar=True)
        side_views = self._side_views(rows, side_cols) if side_cols else None
        self._wait_for_gather_reuse()
        own_parts = tuple(
            _as_dtype(own, dtype) for own, dtype in zip(views.own, dtypes)
        )
        own_side = side_views.own[0] if side_views is not None else None
        if not write_own(own_parts, own_side):
            return None
        if early:
            self._pull_peers_two_phase(views, side_views, early, early_side)
        else:
            self._pull_peers(views, side_views)
        coalesced = self._coalesced_shared_expert
        return CpPendingGather(
            gathered=views.planes[0],
            rows=rows,
            rank=self.rank,
            events=self._events,
            stream=self._stream,
            part_dtypes=dtypes,
            part_widths=list(widths),
            side_gathered=side_views.planes[0] if side_views is not None else None,
            planes=views.planes,
            coalesce_waits=coalesced,
            coalesce_runs=coalesced,
            pipelined_coalesce=coalesced and self._pipelined_gather,
            early_events=self._early_events if early else None,
            early_parts=early,
            early_side=early_side,
        )

    @property
    def coalesced_shared_expert_enabled(self) -> bool:
        return self._coalesced_shared_expert

    @property
    def pipelined_gather_enabled(self) -> bool:
        return self._pipelined_gather

    def reduce_scatter(
        self,
        rows: int,
        write_rows: Optional[Callable[[int, torch.Tensor], None]] = None,
        *,
        write_all: Optional[Callable[[List[torch.Tensor]], None]] = None,
        defer_sum_rows: Optional[int] = None,
    ) -> Union[torch.Tensor, CpMoeScatteredSlots]:
        """The sum over ranks of their partials of this rank's ``rows`` rows.

        ``write_rows(p, out)`` writes this rank's partial sums of rank p's rows into
        ``out`` ([rows, width], contiguous, in rank p's memory); ``write_all(outs)``
        instead writes rank p's into ``outs[p]`` for every p at once."""
        assert self._reduce_bufs is not None
        assert (write_rows is None) != (write_all is None)
        world, rank = self.world_size, self.rank
        self.generation += 1
        own = slice(rank * rows, (rank + 1) * rows)
        if write_all is not None:
            write_all([self._reduce_bufs[p][own] for p in range(world)])
        else:
            # Own slot last: the peers' rows go out first, spread over the NVLink ports.
            for i in range(1, world + 1):
                p = (rank + i) % world
                write_rows(p, self._reduce_bufs[p][own])
        self._handle.barrier(channel=_REDUCE_CHANNEL)
        slots = self._reduce_bufs[rank][: world * rows].view(world, rows, self.width)
        if defer_sum_rows is not None:
            assert world == 8 and 0 <= defer_sum_rows <= rows
            if defer_sum_rows == 0:
                return slots.new_empty((0, self.width))
            return CpMoeScatteredSlots(
                slots, self, self.generation, live_rows=defer_sum_rows
            )
        return sum_slots(slots)


class CpOwnerScatter:
    """Per-rank symmetric buffers of ``max_rows`` x ``width`` bf16 that the owners
    of a sharded lookup write into (``dst_table``), one CP rank's rows each."""

    def __init__(self, *, group, width: int, max_rows: int) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        self.world_size = group.world_size
        self.rank = group.rank_in_group
        self.width = width
        self.max_rows = max_rows
        self._symm, self._handle = _allocate(
            max_rows * width * 2, device=device, cpu_group=group.cpu_group
        )
        self._bufs = [
            self._handle.get_buffer(r, [max_rows, width], torch.bfloat16, 0)
            for r in range(self.world_size)
        ]
        # [W] int64: every rank's buffer address, for the kernels that write peers.
        self.dst_table = torch.tensor(
            [b.data_ptr() for b in self._bufs], dtype=torch.int64, device=device
        )
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)

    def finish(self, rows: int, *, padded_rows: Optional[int] = None) -> torch.Tensor:
        """After this rank's owner-write kernel: barrier, then a copy of this rank's
        first ``rows`` rows (zero-padded to ``padded_rows`` when given and larger).
        Peers write the buffer again in the next scatter."""
        self._handle.barrier(channel=_SCATTER_CHANNEL)
        if padded_rows is None or padded_rows == rows:
            return self._bufs[self.rank][:rows].clone()
        assert padded_rows > rows >= 0
        out = self._bufs[self.rank].new_empty((padded_rows, self.width))
        if rows > 0:
            out[:rows].copy_(self._bufs[self.rank][:rows])
        out[rows:].zero_()
        return out


class CpSymmStaging:
    """Double-buffered per-rank symmetric P2P staging buffers of ``[max_rows, cols]``
    ``dtype`` exposing an ``int64`` device table of all peers' buffer pointers."""

    def __init__(
        self,
        *,
        cpu_group,
        rank: int,
        world_size: int,
        cols: int,
        max_rows: int,
        dtype: torch.dtype = torch.float32,
        num_slots: int = 2,
    ) -> None:
        assert num_slots >= 1
        device = torch.device("cuda", torch.cuda.current_device())
        self.rank = rank
        self.world_size = world_size
        self.cols = cols
        self.max_rows = max_rows
        self.dtype = dtype
        self.num_slots = num_slots
        self._slot = 0
        slot_elems = max_rows * cols
        self._symm, self._handle = _allocate(
            num_slots * slot_elems * dtype.itemsize,
            device=device,
            cpu_group=cpu_group,
        )
        self._bufs = [
            [
                self._handle.get_buffer(r, [max_rows, cols], dtype, slot * slot_elems)
                for r in range(world_size)
            ]
            for slot in range(num_slots)
        ]
        self._peer_ptrs = [
            torch.tensor(
                [b.data_ptr() for b in slot_bufs], dtype=torch.int64, device=device
            )
            for slot_bufs in self._bufs
        ]
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

    def fits(self, slot_rows: int, cols: int) -> bool:
        """Rank-uniform capacity check."""
        return 0 < slot_rows <= self.max_rows and cols == self.cols

    def publish(self, x: torch.Tensor, *, send_rows: int) -> torch.Tensor:
        """Copy this rank's ``x[:send_rows]`` into its local symmetric buffer (zero
        NVSwitch traffic), issue a symmetric barrier on the current stream, and
        return the ``[world_size]`` int64 device tensor of peer pointers."""
        assert x.dim() == 2 and x.dtype == self.dtype and x.shape[1] == self.cols
        assert 0 <= send_rows <= self.max_rows and send_rows <= x.shape[0]
        slot = self._slot
        self._slot = (slot + 1) % self.num_slots
        if send_rows > 0:
            self._bufs[slot][self.rank][:send_rows].copy_(x[:send_rows])
        self._handle.barrier(channel=_SCATTER_CHANNEL)
        return self._peer_ptrs[slot]


def cp_group_is_tp_group() -> bool:
    """Whether the CP group and the TP group hold the same ranks in the same
    order, so the owner of a TP-sharded row can write it to a CP rank."""
    parallel = get_parallel()
    return (
        parallel.attn_tp_size == 1
        and parallel.attn_dp_size == 1
        and parallel.tp_size == parallel.attn_cp_size
        and parallel.tp_rank == parallel.attn_cp_rank
    )


def cp_symm_ragged_enabled() -> bool:
    # Unset (or empty) follows the SM90 "cp" subsystem, not the field's default.
    if envs.SGLANG_OPT_DSV41_CP_SYMM_RAGGED.is_set():
        return envs.SGLANG_OPT_DSV41_CP_SYMM_RAGGED.get()
    return dsv41_sm90_on("cp")


def _symm_max_rows_per_rank(prefill_tokens: int, world: int) -> int:
    base = -(-prefill_tokens // world)
    if not cp_symm_ragged_enabled():
        return base
    # Multi-request CP8 interleave batches can have unequal per-rank row counts
    # (e.g. 2064..2304 on a 16,384-token chunk vs 16384 // 8 = 2048). Allocate
    # +25% headroom (2048 -> 2560), 4-row aligned for FP8 block32 TMA scales.
    padded = (base * 5 + 3) // 4
    return ((padded + 3) // 4) * 4


def _usable(group) -> bool:
    return (
        group.world_size in (2, 4, 8)
        and max_prefill_buffer_tokens() > 0
        and all(in_the_same_node_as(group.cpu_group, source_rank=0))
    )


# Cap per-rank DP prefill symmetric slots at 8192 rows (~1.29 GiB/GPU at world=8,
# hidden=5120) to keep workspace footprint bounded on 96GB H20 nodes.
DP_PREFILL_SYMM_MAX_SLOT_ROWS = 8192


def align4(rows: int) -> int:
    return ((rows + 3) // 4) * 4


def get_cp_prefill_symm(
    group,
    *,
    user: str,
    width: int,
    with_reduce: bool = False,
    side_cols: int = 0,
    gather_cols: int = 0,
    per_rank_budget: bool = False,
) -> Optional[CpPrefillSymm]:
    """``user``'s buffers on ``group``, built on first use; None means the NCCL
    path. Building is collective and allocates, so a call under CUDA-graph
    capture returns None and a later eager call builds them."""
    # Separate cache key so DP per-rank-budget allocations never alias CP sharded buffers.
    budget_suffix = ":dp" if per_rank_budget else ""
    name = (
        f"cp_prefill_symm:{group.unique_name}:{user}:{width}:"
        f"{side_cols}:{gather_cols}{budget_suffix}"
    )
    buffers = get_resources().buffers
    if name not in buffers:
        if torch.cuda.is_current_stream_capturing():
            return None
        world = group.world_size
        per_rank = (
            min(align4(max_prefill_buffer_tokens()), DP_PREFILL_SYMM_MAX_SLOT_ROWS)
            if per_rank_budget
            else _symm_max_rows_per_rank(max_prefill_buffer_tokens(), world)
        )
        buffers[name] = (
            CpPrefillSymm(
                cpu_group=group.cpu_group,
                rank=group.rank_in_group,
                world_size=world,
                width=width,
                max_rows=per_rank * world,
                with_reduce=with_reduce,
                side_cols=side_cols,
                gather_cols=gather_cols,
            )
            if _usable(group)
            else None
        )
    return buffers[name]


def get_cp_owner_scatter(group, *, user: str, width: int) -> Optional[CpOwnerScatter]:
    """``user``'s owner-scatter buffers on ``group`` (rows of ``width`` bf16), built
    on first eager use like get_cp_prefill_symm; None means the collective path."""
    name = f"cp_owner_scatter:{group.unique_name}:{user}:{width}"
    buffers = get_resources().buffers
    if name not in buffers:
        if torch.cuda.is_current_stream_capturing():
            return None
        buffers[name] = (
            CpOwnerScatter(
                group=group,
                width=width,
                max_rows=_symm_max_rows_per_rank(
                    max_prefill_buffer_tokens(), group.world_size
                ),
            )
            if _usable(group)
            else None
        )
    return buffers[name]


def get_cp_symm_staging(
    group,
    *,
    user: str,
    cols: int,
    dtype: torch.dtype = torch.float32,
) -> Optional[CpSymmStaging]:
    """``user``'s symmetric P2P staging buffers on ``group``, built on first eager
    use outside CUDA-graph capture; None falls back to the standard gather path."""
    name = f"cp_symm_staging:{group.unique_name}:{user}:{cols}:{dtype}"
    buffers = get_resources().buffers
    if name not in buffers:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )

        if torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
            return None
        world = group.world_size
        buffers[name] = (
            CpSymmStaging(
                cpu_group=group.cpu_group,
                rank=group.rank_in_group,
                world_size=world,
                cols=cols,
                max_rows=_symm_max_rows_per_rank(max_prefill_buffer_tokens(), world),
                dtype=dtype,
            )
            if _usable(group)
            else None
        )
    return buffers[name]
