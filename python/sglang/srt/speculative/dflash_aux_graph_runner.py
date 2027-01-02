from __future__ import annotations

import bisect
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
        is_mrope: bool = False,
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
        self.is_mrope = bool(is_mrope)
        rows = self.max_bs * self.block_size
        # Serving copies into these outside inference mode, so no inference tensors.
        self.hidden = torch.zeros(
            (rows, self.hidden_width), dtype=hidden_dtype, device=device
        )
        self.cache_loc = torch.zeros((rows,), dtype=torch.int64, device=device)
        positions_shape = (3, rows) if self.is_mrope else (rows,)
        self.positions = torch.zeros(positions_shape, dtype=torch.int64, device=device)
        self.positions_1d = (
            torch.zeros((rows,), dtype=torch.int64, device=device)
            if self.is_mrope
            else None
        )
        self.commit_lens = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.corrector_locs = (
            torch.zeros((rows,), dtype=torch.int64, device=device)
            if with_corrector
            else None
        )
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graphs_1d: dict[int, torch.cuda.CUDAGraph] = {}
        self._pool = None

    def _run(self, bs: int, *, use_1d: bool = False) -> None:
        rows = bs * self.block_size
        cache_loc = self.cache_loc[:rows]
        if use_1d:
            assert self.positions_1d is not None
            positions = self.positions_1d[:rows]
        elif self.is_mrope:
            positions = self.positions[:, :rows]
        else:
            positions = self.positions[:rows]
        self._append(
            self.hidden[:rows],
            cache_loc,
            positions,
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
            if self.is_mrope:
                # Separate 1-D graph set so equal-axis text decode replays fused KV commit.
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._run(bs, use_1d=True)
                current.wait_stream(stream)
                graph_1d = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_1d, pool=self._pool, stream=stream):
                    self._run(bs, use_1d=True)
                current.wait_stream(stream)
                self.graphs_1d[bs] = graph_1d

    def can_run_graph(
        self,
        bs: int,
        target_hidden: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> bool:
        rows = bs * self.block_size
        if positions is not None:
            pos_shape = tuple(positions.shape)
            if self.is_mrope:
                if pos_shape not in ((3, rows), (rows,)):
                    return False
            elif pos_shape != (rows,):
                return False
        return (
            0 < bs <= self.max_bs
            and target_hidden.shape == (rows, self.hidden_width)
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
        use_1d = self.is_mrope and positions.ndim == 1
        small_dsts = [
            self.cache_loc[:rows],
            self.commit_lens[:bs],
        ]
        small_srcs = [cache_loc, commit_lens]
        if use_1d:
            assert self.positions_1d is not None
            small_dsts.append(self.positions_1d[:rows])
            small_srcs.append(positions)
        elif not self.is_mrope:
            small_dsts.append(self.positions[:rows])
            small_srcs.append(positions)
        if self.corrector_locs is not None:
            small_dsts.append(self.corrector_locs[:rows])
            small_srcs.append(corrector_locs)
        if not (self._batched_small_copy and try_small_copy(small_dsts, small_srcs)):
            for dst, src in zip(small_dsts, small_srcs):
                dst.copy_(src)
        if self.is_mrope and not use_1d:
            # Slice along dim 1 is strided when rows < max_rows; copy outside small_copy.
            self.positions[:, :rows].copy_(positions)
        self.hidden[:rows].copy_(target_hidden)
        if bucket > bs:
            padded_rows = bucket * self.block_size
            # The corrector writes every location it gets, so padding points at its sink row 0.
            self.commit_lens[bs:bucket].zero_()
            self.cache_loc[rows:padded_rows].zero_()
            if self.corrector_locs is not None:
                self.corrector_locs[rows:padded_rows].zero_()
        return self.graphs_1d[bucket] if use_1d else self.graphs[bucket]

    def cleanup(self) -> None:
        for graph in self.graphs.values():
            graph.reset()
        for graph in self.graphs_1d.values():
            graph.reset()
        self.graphs.clear()
        self.graphs_1d.clear()
        self._pool = None
