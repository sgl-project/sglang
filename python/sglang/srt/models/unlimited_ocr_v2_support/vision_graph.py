"""Replay the Unlimited-OCR v2 vision encoder (SAM + CLIP + projector) from CUDA graphs.

The encoder runs many small kernels per batch of views. A graph per (batch,
view size) replays them with one launch. Graphs are captured on the first
batch of each shape and share one
memory pool, so every replay is ordered after the previous one, whichever
stream ran it (prefill runs on the forward stream, early encodes of split
documents on a side stream), and its output is copied out of the pool.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# View sizes worth a graph: the 1024px global view and the 640px local crop.
_GRAPH_SIZES = {(1024, 1024), (640, 640)}
# Two view sizes times batch sizes 1..8 need 16; the cap guards other shapes.
_MAX_GRAPHS = 32

_GraphKey = Tuple[Tuple[int, ...], torch.dtype, torch.device]


class VisionGraphs:
    """Per-shape CUDA graphs around an image-batch encoder; eager otherwise."""

    def __init__(self, encode: Callable[[torch.Tensor], torch.Tensor], max_batch: int):
        self._encode = encode
        self._max_batch = max_batch
        self.graphs: Dict[
            _GraphKey, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]
        ] = {}
        self._failed: set = set()
        self._pool = None
        self._last_stream: Optional[torch.cuda.Stream] = None
        self._enabled = envs.SGLANG_ENABLE_UOCR_VISION_GRAPHS.get()

    def _eligible(self, images: torch.Tensor) -> bool:
        return (
            self._enabled
            and images.is_cuda
            and images.dim() == 4
            and 0 < images.shape[0] <= self._max_batch
            and tuple(images.shape[-2:]) in _GRAPH_SIZES
            and not torch.cuda.is_current_stream_capturing()
        )

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if not self._eligible(images):
            return self._encode(images)
        key = (tuple(images.shape), images.dtype, images.device)
        entry = self.graphs.get(key)
        if entry is None:
            if key in self._failed or len(self.graphs) >= _MAX_GRAPHS:
                return self._encode(images)
            entry = self._capture(key, images)
            if entry is None:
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

    def _capture(self, key: _GraphKey, images: torch.Tensor) -> Optional[Tuple]:
        try:
            cur = torch.cuda.current_stream()
            if self._last_stream is not None and self._last_stream != cur:
                cur.wait_stream(self._last_stream)
            static_in = images.clone()
            side = torch.cuda.Stream(device=images.device)
            side.wait_stream(cur)
            with torch.cuda.stream(side), torch.no_grad():
                # Lazy initialization (autotuning, JIT compiles) stays out of capture.
                self._encode(static_in)
            cur.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.no_grad(),
                torch.cuda.graph(
                    graph, pool=self._pool, capture_error_mode="thread_local"
                ),
            ):
                static_out = self._encode(static_in)
            if self._pool is None:
                self._pool = graph.pool()
            entry = (graph, static_in, static_out)
            self.graphs[key] = entry
            self._last_stream = cur
            logger.info(
                "[Unlimited-OCR v2] captured vision graph for %s", tuple(images.shape)
            )
            return entry
        except Exception:
            logger.exception(
                "[Unlimited-OCR v2] vision graph capture failed for %s; running eagerly",
                tuple(images.shape),
            )
            self._failed.add(key)
            return None
