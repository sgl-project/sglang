"""Bounded, inference-only Ascend graphs for recurring V4.1 patch shapes."""

import os
from collections import OrderedDict
from contextlib import contextmanager
from enum import IntEnum
from functools import cache

import msgspec
import torch

_Grids = tuple[tuple[int, int], ...]

# Avoid capturing one-off image shapes. Bound the warmup history even if
# every request introduces new grids before the graph cache fills.
_WARMUP_RUNS = 2
# On 910C a TP8 capture costs about 90 ms above replay, while a medium
# grid saves about 15 ms per replay. Require that much reuse before
# committing a shared slot to a collective graph.
_SHARD_WARMUP_RUNS_910C = 6
_WARMUP_KEYS_PER_SLOT = 8
# Allow for the all-to-all fallback on 910C (about 1 s to capture at TP8,
# 8 ms saved per replay). Even with native AllGather, large images can
# take many replays to recover the cost of evicting an existing graph.
_SHARD_REPLACEMENT_USES = 128
# Small grids shard only with native head exchange. A TP4 capture costs
# ~70 ms over eager and saves ~5 ms per replay on 910C. Budget for two
# captures (including a possible return to the evicted grid).
_HEAD_REPLACEMENT_USES = 32
# Equal-length landscape and portrait grids can share a capture.
_GRIDS_PER_GRAPH = 2
# Without capture, match the host grid LRU and bound V4.1 RoPE tables
# to 4 MiB for fused QKV or 8 MiB for full-width FP32 RotaryMul.
_EAGER_GRID_LIMIT = 8
_EAGER_PATCH_LIMIT = 16_384
# Limit static buffers for local graphs. Larger images run eagerly or shard.
MAX_GRAPH_PATCHES_910C = 3072
MAX_GRAPH_PATCHES_950 = 4096
_CAPTURE_UNSUPPORTED_QUEUE_MODE = 2


@cache
def _capture_stream(device):
    # Stream() cycles through a finite pool. Repeated captures can wrap
    # around and fail the cross-stream HCCL join at capture_end.
    return torch.npu.Stream(device=device)


@contextmanager
def _capture_graph(device, current):
    graph = torch.npu.NPUGraph()
    stream = _capture_stream(device)
    stream.wait_stream(current)
    with torch.npu.graph(graph, stream=stream):
        yield graph
    current.wait_stream(stream)


def _can_capture() -> bool:
    # torch-npu rejects capture_begin in task queue mode 2. Keep eager grid
    # reuse without changing the queue mode of the entire serving process.
    get_mode = getattr(torch.npu, "get_task_queue_enable", None)
    if get_mode is not None:
        return get_mode() != _CAPTURE_UNSUPPORTED_QUEUE_MODE
    return os.getenv("TASK_QUEUE_ENABLE") != str(_CAPTURE_UNSUPPORTED_QUEUE_MODE)


class _Capture(msgspec.Struct):
    graph: object
    patches: torch.Tensor
    grids: _Grids
    cos: torch.Tensor
    sin: torch.Tensor
    metadata: object
    output: torch.Tensor
    tables: dict[_Grids, tuple[torch.Tensor, torch.Tensor]]


class GraphAction(IntEnum):
    """Ordered by readiness. The least ready rank determines the group action."""

    EAGER = 0
    CAPTURE = 1
    REPLAY = 2


class _ShardCapture(msgspec.Struct):
    graph: object
    hidden: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    output: torch.Tensor
    grids: _Grids
    last_use: int = 0


class _ShardPlan(msgspec.Struct):
    """Propose a collective graph action for the existing CPU plan exchange."""

    cache: "DSV41VisionGraphCache"
    key: tuple
    action: GraphAction
    victim: tuple | None = None

    def run(self, shard, x, grids: _Grids, *, shard_warmup=True):
        tower = shard.tower
        self.cache._shard_calls += 1
        if self.action == GraphAction.EAGER:
            if self.key not in self.cache.shard_graphs:
                self.cache._record_warmup(self.key)
            inputs = self.cache.eager_inputs(tower, grids, x.device)
            return tower.fused_blocks(
                tower, x, *inputs, shard=shard if shard_warmup else None
            )

        if self.action == GraphAction.CAPTURE:
            entry = self._capture(shard, x, grids)
            self.cache.shard_graphs[self.key] = entry
            self.cache.seen.pop(self.key, None)
        else:
            entry = self.cache.shard_graphs[self.key]
            entry.hidden.copy_(x)
            # Equal query lengths can represent different 2D orientations.
            # Only the grid changes RoPE. Pixels always change the hidden input.
            if entry.grids != grids:
                cos, sin, _ = self.cache.eager_inputs(tower, grids, x.device)
                entry.cos.copy_(cos)
                entry.sin.copy_(sin)
                entry.grids = grids

        entry.last_use = self.cache._shard_calls
        entry.graph.replay()
        return entry.output.clone()

    def _capture(self, shard, x, grids):
        # A peer can downgrade our replay to capture. Drain the outstanding
        # replay before replacing its buffers, just as for a cold eviction.
        retire = self.key if self.victim is None else self.victim
        if retire in self.cache.shard_graphs:
            torch.npu.synchronize(x.device)
            del self.cache.shard_graphs[retire]
        tower = shard.tower
        cos, sin, metadata = self.cache.eager_inputs(tower, grids, x.device)
        # The graph owns its mutable tables. Switching orientation must never
        # overwrite the read-only tables used by eager forwards.
        cos, sin = cos.clone(), sin.clone()
        hidden = x.clone(memory_format=torch.contiguous_format)
        with _capture_graph(x.device, torch.npu.current_stream(x.device)) as graph:
            output = tower.fused_blocks(tower, hidden, cos, sin, metadata, shard=shard)
        return _ShardCapture(graph, hidden, cos, sin, output, grids)


class DSV41VisionGraphCache:
    """Cache read-only grid inputs and optionally capture recurring patch shapes."""

    def __init__(self, capacity: int, *, max_patches: int = MAX_GRAPH_PATCHES_910C):
        self.max_patches = max_patches
        self.capacity = max(0, capacity)
        # A local graph can retain two orientations. Eager grids borrow only
        # the unused slots and patch rows from that same budget.
        if self.capacity:
            slots = _GRIDS_PER_GRAPH * self.capacity
            self._grid_limits = slots, slots * max_patches
        else:
            self._grid_limits = _EAGER_GRID_LIMIT, _EAGER_PATCH_LIMIT
        self.graphs = {}
        self.shard_graphs = {}
        self._shard_calls = 0
        self.seen = OrderedDict()
        self._eager_grids = OrderedDict()

    def clear(self):
        self.graphs.clear()
        self.shard_graphs.clear()
        self._shard_calls = 0
        self.seen.clear()
        self._eager_grids.clear()

    def _make_room(self, extra_rows: int = 0) -> bool:
        slots, rows = self._grid_limits
        if extra_rows:
            slots -= 1
            rows -= extra_rows
        for entry in self.graphs.values():
            grids = len(entry.tables)
            slots -= grids
            rows -= grids * entry.patches.shape[0]
        # Never evict a reusable grid for a request that cannot fit on its own.
        if slots < 0 or rows < 0:
            return False
        used = sum(n for _, n in self._eager_grids.values())
        while len(self._eager_grids) > slots or used > rows:
            _, (_, rows_freed) = self._eager_grids.popitem(last=False)
            used -= rows_freed
        return True

    def eager_inputs(self, tower, grids, device):
        """Reuse grid tables without admitting a graph or touching replay buffers."""
        stream = torch.npu.current_stream(device)
        return self._grid_inputs(tower, grids, device, stream.npu_stream, eager=True)

    def _grid_inputs(self, tower, grids, device, stream_id, *, eager=False):
        # Only share read-only grid data on its producing stream. A graph takes
        # ownership of its warmup entry, leaving its replay buffers independent.
        key = (device, stream_id, grids)
        if not eager:
            cached = self._eager_grids.pop(key, None)
            if cached is None:
                return tower.prepare_grids(grids, device)
            return cached[0]

        cached = self._eager_grids.get(key)
        if cached is not None:
            self._eager_grids.move_to_end(key)
            return cached[0]

        inputs = tower.prepare_grids(grids, device)
        rows = sum(h * w for h, w in grids)
        if self._make_room(rows):
            self._eager_grids[key] = (inputs, rows)
        return inputs

    def _record_warmup(self, key):
        self.seen[key] = self.seen.pop(key, 0) + 1
        if len(self.seen) > _WARMUP_KEYS_PER_SLOT * self.capacity:
            self.seen.popitem(last=False)

    def _full(self):
        return len(self.graphs) + len(self.shard_graphs) >= self.capacity

    def _admit(self, key):
        if self._full() or not _can_capture():
            return False
        if self.seen.get(key, 0) >= _WARMUP_RUNS:
            del self.seen[key]
            return True
        self._record_warmup(key)
        return False

    def _cold_shard(self, key, *, head_only):
        # A cheaper incoming graph can qualify sooner. Keep the same idle
        # period for its victim so alternating shapes cannot force recapture.
        required = _HEAD_REPLACEMENT_USES if head_only else _SHARD_REPLACEMENT_USES
        if self.seen.get(key, 0) < required:
            return None

        # Only lengths may differ. Never retire another group's or stream's
        # graph, even if it happens to be older.
        scope = key[:-1]
        oldest = None
        cutoff = self._shard_calls - _SHARD_REPLACEMENT_USES
        for other, entry in self.shard_graphs.items():
            if other[:-1] == scope and entry.last_use <= cutoff:
                oldest = other
                cutoff = entry.last_use
        return oldest

    def plan_shard(self, group, lengths, device, *, head_only=False):
        # Only count warmups once the ranks have agreed to shard this image.
        if not self.capacity or not _can_capture():
            return None
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        stream = torch.npu.current_stream(device)
        key = (
            group.device_group,
            group.rank_in_group,
            device,
            stream.npu_stream,
            lengths,
        )
        if key in self.shard_graphs:
            action = GraphAction.REPLAY
        elif self._full():
            # At TP2, replay gains do not amortize another HCCL capture.
            if len(lengths) == 2 or not self.shard_graphs or not is_npu_arch22():
                return None
            victim = self._cold_shard(key, head_only=head_only)
            if victim is not None:
                return _ShardPlan(self, key, GraphAction.CAPTURE, victim)
            action = GraphAction.EAGER
        else:
            warmups = _SHARD_WARMUP_RUNS_910C if is_npu_arch22() else _WARMUP_RUNS
            action = (
                GraphAction.CAPTURE
                if self.seen.get(key, 0) >= warmups
                else GraphAction.EAGER
            )
        return _ShardPlan(self, key, action)

    @staticmethod
    def _capture(tower, patches, grids, stream, inputs):
        cos, sin, metadata = inputs
        tables = {grids: (cos, sin)}
        # Replay writes into stable buffers, never into the cached tables.
        cos, sin = cos.clone(), sin.clone()
        static = patches.clone(memory_format=torch.contiguous_format)
        with _capture_graph(patches.device, stream) as graph:
            output = tower._run_blocks(static, cos, sin, metadata)
        return _Capture(graph, static, grids, cos, sin, metadata, output, tables)

    def _switch_grid(self, tower, entry, grids, stream_id):
        # Equal-length sequences share attention boundaries, but not 2D RoPE.
        if grids not in entry.tables:
            cos, sin, _ = self._grid_inputs(
                tower, grids, entry.patches.device, stream_id
            )
            entry.tables = {entry.grids: entry.tables[entry.grids], grids: (cos, sin)}
            self._make_room()
        cos, sin = entry.tables[grids]
        entry.cos.copy_(cos)
        entry.sin.copy_(sin)
        entry.grids = grids

    def run(self, tower, patches, grids):
        device = patches.device
        if not self.capacity or patches.shape[0] > self.max_patches:
            return tower._run_blocks(patches, *self.eager_inputs(tower, grids, device))

        stream = torch.npu.current_stream(device)
        # FIA captures cumulative sequence ends. Equal totals with different
        # per-image lengths must never replay the same attention graph.
        lengths = tuple(h * w for h, w in grids)
        key = (device, patches.dtype, tuple(patches.shape), stream.npu_stream, lengths)
        entry = self.graphs.get(key)
        if entry is None:
            eager = not self._admit(key)
            inputs = self._grid_inputs(
                tower, grids, device, stream.npu_stream, eager=eager
            )
            if eager:
                return tower._run_blocks(patches, *inputs)
            entry = self._capture(tower, patches, grids, stream, inputs)
            self.graphs[key] = entry
            self._make_room()
        else:
            entry.patches.copy_(patches)
            if entry.grids != grids:
                self._switch_grid(tower, entry, grids, stream.npu_stream)
        entry.graph.replay()
        # Never expose the replay buffer to another image or the embedding cache.
        return entry.output.clone()
