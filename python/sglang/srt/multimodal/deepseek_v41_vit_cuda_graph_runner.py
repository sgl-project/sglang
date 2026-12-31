"""Per-grid CUDA graph runner for the DeepSeek-V4.1 image encoder."""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Callable, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# (patches, n_vit_h, n_vit_w, inputs=None) -> LLM span of the image.
EncodeFn = Callable[..., torch.Tensor]
# (n_vit_h, n_vit_w, device) -> device tensors the encoder reads for that grid.
InputsFn = Callable[[int, int, torch.device], Any]


class DeepseekV41ViTCudaGraphRunner:
    """Replays vision tower + aligner + span assembly as one graph per grid.

    The encoder is replicated on every TP rank and host-bound (hundreds of
    small launches per image), so host jitter on one rank becomes collective
    wait on the others. A grid is captured on its second sighting, so one-off
    sizes stay eager; a failed capture stays eager for that grid. Once
    ``capacity`` grids are captured the others stay eager: evicting instead
    would recapture on the scheduler thread for every mix of more than
    ``capacity`` sizes.
    """

    def __init__(
        self,
        encode: EncodeFn,
        inputs: InputsFn,
        *,
        capacity: int = 16,
        min_hits: int = 2,
        enable_memory_saver: bool = False,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if min_hits <= 0:
            raise ValueError(f"min_hits must be positive, got {min_hits}")
        self.encode = encode
        self.inputs = inputs
        self.capacity = capacity
        self.min_hits = min_hits
        # (n_h, n_w) -> (graph, static_patches, static_span, inputs).
        self.graphs: dict[Tuple[int, int], tuple] = {}
        self.seen: OrderedDict[Tuple[int, int], int] = OrderedDict()
        self.failed_keys: set[Tuple[int, int]] = set()
        self._pool: Any = None
        # These captures are outside the memory saver's tagged regions, so a
        # cuda_graph release would leave their pool and buffers allocated.
        self.graph_memory_saving = (
            enable_memory_saver and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )
        if self.graph_memory_saving:
            logger.info("DeepSeek-V4.1 ViT CUDA graph is off under graph memory saving")

    def _record_hit(self, key: Tuple[int, int]) -> int:
        count = self.seen.pop(key, 0) + 1
        self.seen[key] = count
        if len(self.seen) > self.capacity * 8:
            self.seen.popitem(last=False)
        return count

    def run(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        key = (n_h, n_w)
        if self.graph_memory_saving or torch.cuda.is_current_stream_capturing():
            return self.encode(patches, n_h, n_w)
        entry = self.graphs.get(key)
        if entry is None:
            if (
                len(self.graphs) >= self.capacity
                or key in self.failed_keys
                or self._record_hit(key) < self.min_hits
            ):
                return self.encode(patches, n_h, n_w)
            # No warm-up run: the earlier eager sightings warmed this grid.
            entry = self._capture(key, patches)
            if entry is None:
                return self.encode(patches, n_h, n_w)
        graph, static_patches, static_span, _ = entry
        static_patches.copy_(patches)
        graph.replay()
        # Spans live on in the multimodal embedding cache; the next replay
        # overwrites static_span.
        return static_span.clone()

    def _capture(self, key: Tuple[int, int], patches: torch.Tensor):
        n_h, n_w = key
        device = patches.device
        static_patches = patches.clone()
        # Passed into encode: if the geometry cache rejected them, a lookup inside
        # capture would copy from the host. The entry keeps them alive for the graph.
        inputs = self.inputs(n_h, n_w, device)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        reserved_before = torch.cuda.memory_reserved(device)
        graph = torch.cuda.CUDAGraph()
        # torch.cuda.graph leaves its capture stream current if capture_begin or
        # capture_end raises.
        caller_stream = torch.cuda.current_stream()
        try:
            # thread_local: other threads (e.g. the TP watchdog) keep running
            # CUDA calls during capture.
            with torch.cuda.graph(
                graph, pool=self._pool, capture_error_mode="thread_local"
            ):
                static_span = self.encode(static_patches, n_h, n_w, inputs)
        except RuntimeError:
            # Capture, compile, OOM and device errors; anything else is a bug.
            self.failed_keys.add(key)
            logger.exception(
                "DeepSeek-V4.1 ViT CUDA graph capture failed for grid %s; "
                "using eager fallback",
                key,
            )
            return None
        finally:
            torch.cuda.set_stream(caller_stream)
        entry = (graph, static_patches, static_span, inputs)
        self.graphs[key] = entry
        self.seen.pop(key, None)
        logger.info(
            "Captured DeepSeek-V4.1 ViT CUDA graph for grid %s (%d/%d), "
            "reserved_delta_mib=%.1f",
            key,
            len(self.graphs),
            self.capacity,
            (torch.cuda.memory_reserved(device) - reserved_before) / 2**20,
        )
        if len(self.graphs) == self.capacity:
            logger.info(
                "DeepSeek-V4.1 ViT CUDA graph cache is full; other grids stay eager"
            )
        return entry
