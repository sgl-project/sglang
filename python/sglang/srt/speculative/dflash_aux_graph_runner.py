from __future__ import annotations

import bisect
import functools
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.graph_memory_usage import GraphCaptureUsage

# append(target_hidden, cache_loc, positions, cache_loc_2d, commit_lens, corrector_locs)
AuxAppendFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ],
    None,
]


class DFlashAuxGraphRunner:
    """CUDA graphs of the DFLASH decode draft-KV append, one per decode batch bucket."""

    capture_usage: Optional[GraphCaptureUsage] = None

    def __init__(
        self,
        append_fn: AuxAppendFn,
        *,
        capture_bs: Sequence[int],
        block_size: int,
        hidden_width: int,
        hidden_dtype: torch.dtype,
        with_corrector: bool,
        device: torch.device,
        batched_small_copy: bool = False,
    ):
        self.capture_bs = sorted(set(int(bs) for bs in capture_bs))
        if not self.capture_bs or self.capture_bs[0] < 1:
            raise ValueError(f"DFLASH aux graph buckets must be positive: {capture_bs}")
        self.max_bs = self.capture_bs[-1]
        self.block_size = int(block_size)
        self.hidden_width = int(hidden_width)
        self.hidden_dtype = hidden_dtype
        self.device = device
        self._append = append_fn
        self._batched_small_copy = batched_small_copy
        rows = self.max_bs * self.block_size
        # Serving copies into these outside inference mode, so no inference tensors.
        self.hidden = torch.zeros(
            (rows, self.hidden_width), dtype=hidden_dtype, device=device
        )
        self.cache_loc = torch.zeros((rows,), dtype=torch.int64, device=device)
        self.positions = torch.zeros((rows,), dtype=torch.int64, device=device)
        self.commit_lens = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.corrector_locs = (
            torch.zeros((rows,), dtype=torch.int64, device=device)
            if with_corrector
            else None
        )
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._pool = None

    def _run(self, bs: int) -> None:
        rows = bs * self.block_size
        cache_loc = self.cache_loc[:rows]
        self._append(
            self.hidden[:rows],
            cache_loc,
            self.positions[:rows],
            cache_loc.view(bs, self.block_size),
            self.commit_lens[:bs],
            self.corrector_locs[:rows] if self.corrector_locs is not None else None,
        )

    def capture(self) -> None:
        # A private pool: the graphs may replay on a side stream beside other graphs.
        self._pool = torch.cuda.graph_pool_handle()
        # Largest first, so smaller buckets reuse the pool's blocks.
        # Warm-up on a fresh stream after the target decode capture
        # removes PDL overlap from target decode graph replays.
        stream = get_or_create_global_graph_capture_stream()
        current = torch.cuda.current_stream(self.device)
        for bs in reversed(self.capture_bs):
            stream.wait_stream(current)
            # Warm up outside capture: the zero commit lengths commit no rows.
            with torch.cuda.stream(stream):
                self._run(bs)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._pool,
                stream=stream,
                # Background CUDA threads may use CUDA concurrently during capture.
                capture_error_mode="thread_local",
            ):
                self._run(bs)
            current.wait_stream(stream)
            self.graphs[bs] = graph

    def can_run_graph(self, bs: int, target_hidden: torch.Tensor) -> bool:
        return (
            0 < bs <= self.max_bs
            and target_hidden.shape == (bs * self.block_size, self.hidden_width)
            and target_hidden.dtype == self.hidden_dtype
        )

    def bucket_for(self, bs: int) -> int:
        return self.capture_bs[bisect.bisect_left(self.capture_bs, bs)]

    def load_batch(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
        corrector_locs: Optional[torch.Tensor] = None,
    ) -> torch.cuda.CUDAGraph:
        """Copy a batch into the static inputs and return the graph to replay."""
        bs = int(commit_lens.shape[0])
        bucket = self.bucket_for(bs)
        rows = bs * self.block_size
        small_dsts = [
            self.cache_loc[:rows],
            self.positions[:rows],
            self.commit_lens[:bs],
        ]
        small_srcs = [cache_loc, positions, commit_lens]
        if self.corrector_locs is not None:
            small_dsts.append(self.corrector_locs[:rows])
            small_srcs.append(corrector_locs)
        if not (self._batched_small_copy and try_small_copy(small_dsts, small_srcs)):
            for dst, src in zip(small_dsts, small_srcs):
                dst.copy_(src)
        self.hidden[:rows].copy_(target_hidden)
        if bucket > bs:
            padded_rows = bucket * self.block_size
            # The corrector writes every location it gets, so padding points at its sink row 0.
            self.commit_lens[bs:bucket].zero_()
            self.cache_loc[rows:padded_rows].zero_()
            if self.corrector_locs is not None:
                self.corrector_locs[rows:padded_rows].zero_()
        return self.graphs[bucket]

    def cleanup(self) -> None:
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self._pool = None


# project(hidden, positions) -> (per-layer (k_nope, k_pe), the corrector's context or None)
AuxProjectFn = Callable[[torch.Tensor, torch.Tensor], tuple]
# make_store(bs, kv, context, loc, commit_lens, corrector_rpi, positions) -> store body
AuxMakeStoreFn = Callable[..., Callable[[], None]]


class DFlashSplitAuxGraphRunner:
    """The DFLASH decode draft-KV append split around the accept, for a bound runtime's
    round: per decode batch bucket, a projection graph that replays on the aux stream
    beside the accept and a store graph that writes the committed rows after it."""

    capture_usage: Optional[GraphCaptureUsage] = None

    def __init__(
        self,
        project_fn: AuxProjectFn,
        make_store_fn: AuxMakeStoreFn,
        *,
        capture_bs: Sequence[int],
        block_size: int,
        hidden_width: int,
        hidden_dtype: torch.dtype,
        with_corrector: bool,
        device: torch.device,
        batched_small_copy: bool = False,
    ):
        self.capture_bs = sorted(set(int(bs) for bs in capture_bs))
        if not self.capture_bs or self.capture_bs[0] < 1:
            raise ValueError(f"DFLASH split aux buckets must be positive: {capture_bs}")
        self.max_bs = self.capture_bs[-1]
        self.block_size = int(block_size)
        self.device = device
        self.with_corrector = with_corrector
        self._project = project_fn
        self._make_store = make_store_fn
        self._batched_small_copy = batched_small_copy
        rows = self.max_bs * self.block_size
        zeros = functools.partial(torch.zeros, device=device)
        self.hidden = zeros((rows, int(hidden_width)), dtype=hidden_dtype)
        self.positions = zeros((rows,), dtype=torch.int64)
        self.cache_loc = zeros((rows,), dtype=torch.int64)
        self.commit_lens = zeros((self.max_bs,), dtype=torch.int32)
        self.corrector_rpi = (
            zeros((self.max_bs,), dtype=torch.int64) if with_corrector else None
        )
        # (projection, store) graphs per bucket.
        self.graphs: dict[int, tuple] = {}
        # What each bucket's graphs read but do not own: the projection's outputs and
        # the store body (a runtime's store keeps its kernel's device tables there).
        self._owners: dict[int, tuple] = {}
        self._pool = None
        self._projected: Optional[tuple] = None

    def _capture_one(self, fn, stream: torch.cuda.Stream) -> tuple:
        # Warm-up, then capture into the private pool; zero commit lengths write no rows.
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            fn()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph,
            pool=self._pool,
            stream=stream,
            capture_error_mode="thread_local",
        ):
            out = fn()
        current.wait_stream(stream)
        return graph, out

    def capture(self) -> None:
        self._pool = torch.cuda.graph_pool_handle()
        # The shared capture stream, as in DFlashAuxGraphRunner.capture: a fresh one
        # after the target decode capture removes PDL overlap from its replays.
        stream = get_or_create_global_graph_capture_stream()
        # Largest first, so smaller buckets reuse the pool's blocks.
        for bs in reversed(self.capture_bs):
            rows = bs * self.block_size
            hidden, positions = self.hidden[:rows], self.positions[:rows]
            project, (kv, context) = self._capture_one(
                lambda: self._project(hidden, positions), stream
            )
            store_body = self._make_store(
                bs=bs,
                kv=kv,
                context=context,
                loc=self.cache_loc[:rows],
                commit_lens=self.commit_lens[:bs],
                corrector_rpi=(
                    self.corrector_rpi[:bs] if self.corrector_rpi is not None else None
                ),
                positions=positions,
            )
            self.graphs[bs] = (project, self._capture_one(store_body, stream)[0])
            self._owners[bs] = (kv, context, store_body)

    def can_run(self, bs: int) -> bool:
        return 0 < bs <= self.max_bs

    def bucket_for(self, bs: int) -> int:
        return self.capture_bs[bisect.bisect_left(self.capture_bs, bs)]

    def project(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        bs: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Replay the projection on ``stream`` after the current stream's work."""
        rows = bs * self.block_size
        bucket = self.bucket_for(bs)
        current = torch.cuda.current_stream(self.device)
        # Copied here: the caller may rewrite positions before it joins the aux stream.
        self.positions[:rows].copy_(positions)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self.hidden[:rows].copy_(target_hidden)
            self.graphs[bucket][0].replay()
        self._projected = (bs, bucket)

    def load_store(
        self,
        *,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        corrector_rpi: Optional[torch.Tensor] = None,
    ) -> torch.cuda.CUDAGraph:
        """Copy this round's committed rows into the static inputs and return the store
        graph of the projection ``project`` replayed."""
        projected, self._projected = self._projected, None
        if projected is None:
            raise RuntimeError("DFLASH aux store without this round's projection")
        bs, bucket = projected
        if tuple(cache_loc_2d.shape) != (bs, self.block_size):
            raise ValueError(
                f"DFLASH aux store: {tuple(cache_loc_2d.shape)=} for "
                f"{bs * self.block_size} rows"
            )
        if (corrector_rpi is not None) != self.with_corrector:
            raise ValueError(
                "DFLASH aux store: corrector rows must match the captured graphs"
            )
        rows = bs * self.block_size
        dsts = [self.cache_loc[:rows], self.commit_lens[:bs]]
        srcs = [cache_loc, commit_lens]
        if self.with_corrector:
            dsts.append(self.corrector_rpi[:bs])
            srcs.append(corrector_rpi)
        if not (self._batched_small_copy and try_small_copy(dsts, srcs)):
            for dst, src in zip(dsts, srcs):
                dst.copy_(src)
        if bucket > bs:
            # Zero commit lengths write no rows; the corrector's padding locs are its sink.
            self.commit_lens[bs:bucket].zero_()
            if self.with_corrector:
                self.corrector_rpi[bs:bucket].zero_()
        return self.graphs[bucket][1]

    def cleanup(self) -> None:
        for graphs in self.graphs.values():
            for graph in graphs:
                graph.reset()
        self.graphs.clear()
        self._owners.clear()
        self._pool = None
