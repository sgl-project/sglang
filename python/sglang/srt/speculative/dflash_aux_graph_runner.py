from __future__ import annotations

import bisect
from typing import Callable, Optional, Sequence

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy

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
        capture_compact_tokens: Sequence[int] = (),
    ):
        self.capture_bs = sorted(set(int(bs) for bs in capture_bs))
        if not self.capture_bs or self.capture_bs[0] < 1:
            raise ValueError(f"DFLASH aux graph buckets must be positive: {capture_bs}")
        self.capture_compact_tokens = sorted(
            set(int(n) for n in capture_compact_tokens if int(n) > 0)
        )
        self.max_bs = self.capture_bs[-1]
        self.block_size = int(block_size)
        self.hidden_width = int(hidden_width)
        self.hidden_dtype = hidden_dtype
        self.device = device
        self._append = append_fn
        self._batched_small_copy = batched_small_copy
        max_compact_rows = (
            self.capture_compact_tokens[-1] if self.capture_compact_tokens else 0
        )
        rows = max(self.max_bs * self.block_size, max_compact_rows)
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
        self.compact_graphs: dict[int, torch.cuda.CUDAGraph] = {}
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

    def _run_compact(self, num_tokens: int) -> None:
        self._append(
            self.hidden[:num_tokens],
            self.cache_loc[:num_tokens],
            self.positions[:num_tokens],
            None,
            None,
            None,
        )

    def capture(self) -> None:
        # A private pool: the graphs may replay on a side stream beside other graphs.
        self._pool = torch.cuda.graph_pool_handle()
        # Largest first, so smaller buckets reuse the pool's blocks.
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        for bs in reversed(self.capture_bs):
            stream.wait_stream(current)
            # Warm up outside capture: the zero commit lengths commit no rows.
            with torch.cuda.stream(stream):
                self._run(bs)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=stream):
                self._run(bs)
            current.wait_stream(stream)
            self.graphs[bs] = graph
        for num_tokens in reversed(self.capture_compact_tokens):
            stream.wait_stream(current)
            # cache_loc is all-zero at capture time so no KV rows are mutated.
            with torch.cuda.stream(stream):
                self._run_compact(num_tokens)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=stream):
                self._run_compact(num_tokens)
            current.wait_stream(stream)
            self.compact_graphs[num_tokens] = graph

    def can_run_compact_graph(self, target_hidden: torch.Tensor) -> bool:
        return (
            bool(self.compact_graphs)
            and target_hidden.ndim == 2
            and 0 < int(target_hidden.shape[0]) <= self.capture_compact_tokens[-1]
            and int(target_hidden.shape[1]) == self.hidden_width
            and target_hidden.dtype == self.hidden_dtype
        )

    def load_compact_batch(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.cuda.CUDAGraph:
        rows = int(target_hidden.shape[0])
        bucket = self.capture_compact_tokens[
            bisect.bisect_left(self.capture_compact_tokens, rows)
        ]
        self.cache_loc[:rows].copy_(cache_loc)
        self.positions[:rows].copy_(positions)
        self.hidden[:rows].copy_(target_hidden)
        if bucket > rows:
            self.cache_loc[rows:bucket].zero_()
            self.positions[rows:bucket].zero_()
        return self.compact_graphs[bucket]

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
