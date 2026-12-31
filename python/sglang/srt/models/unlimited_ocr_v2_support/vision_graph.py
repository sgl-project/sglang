"""Replay the Unlimited-OCR v2 vision encoder (SAM + CLIP + projector) from CUDA graphs.

The encoder runs many small kernels per batch of views; a graph per (batch, view
size) replays them with one launch. The graphs share one memory pool, so every
replay is ordered after the previous one, whichever stream ran it (prefill runs on
the forward stream, early encodes of split documents on a side stream), and its
output is copied out of the pool.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch

from sglang.srt.configs.deepseek_ocr import BASE_SIZE, IMAGE_SIZE
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
)

# The global view and the local crop.
VIEW_SIZES = (BASE_SIZE, IMAGE_SIZE)


class VisionGraphs:
    """CUDA graphs of ``encode`` for batches of 1..max_batch views of each size;
    other shapes run ``encode`` itself."""

    def __init__(
        self,
        encode: Callable[[torch.Tensor], torch.Tensor],
        *,
        max_batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self._encode = encode
        self._max_batch = max_batch
        self._device = device
        self._dtype = dtype
        self.graphs: Dict[
            torch.Size, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]
        ] = {}
        self._last_stream: Optional[torch.cuda.Stream] = None

    @torch.no_grad()
    def capture(self) -> None:
        self.graphs = {}
        self._last_stream = None
        # One stream and largest first: later captures reuse the pool memory.
        pool = torch.cuda.graph_pool_handle()
        stream = get_or_create_global_graph_capture_stream()
        for size in VIEW_SIZES:
            views = torch.zeros(
                (self._max_batch, 3, size, size), device=self._device, dtype=self._dtype
            )
            for batch in range(self._max_batch, 0, -1):
                static_in = views[:batch]
                graph = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream(self._device))
                with torch.cuda.stream(stream):
                    # Lazy initialization (autotuning, JIT compiles, the
                    # relative-position tables) stays out of the capture.
                    self._encode(static_in)
                # On a weight reload other threads may use CUDA meanwhile.
                with torch.cuda.graph(
                    graph,
                    pool=pool,
                    stream=stream,
                    capture_error_mode="thread_local",
                ):
                    static_out = self._encode(static_in)
                self.graphs[static_in.shape] = (graph, static_in, static_out)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        entry = self.graphs.get(images.shape)
        if entry is None or images.dtype != self._dtype:
            return self._encode(images)
        graph, static_in, static_out = entry
        stream = torch.cuda.current_stream()
        if self._last_stream is not None and self._last_stream != stream:
            # The previous replay may still be reading or writing the pool.
            stream.wait_stream(self._last_stream)
        self._last_stream = stream
        static_in.copy_(images)
        graph.replay()
        return static_out.clone()
