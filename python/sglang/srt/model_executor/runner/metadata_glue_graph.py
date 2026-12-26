"""Glue-graph capture of the per-replay attention-metadata prep.

``decode_cuda_graph_runner.load_batch`` runs
``attn_backend.init_forward_metadata_out_graph(fb_view)`` eagerly on every
replay. At bs=1 spec decode this is an "op soup": dozens of tiny tensor ops
whose HOST dispatch cost dominates the inter-phase seam, while every device
input/output lives at a stable address — the replay fb view hands backends the
runner's static buffers, and pool tensors are persistent. Capturing the op
sequence once per replay key collapses the per-step host cost to a single
graph launch.

Correctness contract:

- The caller only routes here when TBO / LoRA are off and the replay is
  padding-free (raw_bs == padded bs) or, outside ragged verify mode, a padded
  replay of a backend-declared DSV4 glue whose prep reads only the padded
  slots; so every Python-visible branch inside the backends is constant per
  key.
- Python side effects (each backend's ``forward_metadata`` object) are
  snapshotted at capture time and re-installed on every replay; the graph
  replays only the device ops that refresh the tensors those objects point to.
- ``NUM_WARMUP`` eager runs precede capture so triton JIT compile / autotune
  happen outside capture.
- Any capture failure (e.g. a backend syncing or reading host values inside
  its prep) permanently disables the glue graph and falls back to eager. A
  strict glue (a backend-declared one, in CI) raises instead.
- Backends whose prep computes values on the HOST each replay (e.g. the
  DFlash-family host-fed fast verify plans) must never be glued: capture
  records only device ops, so the host-written plan inputs would replay
  frozen at their capture-time values. Note the failure is SILENT — capture
  succeeds, outputs stay correct, only accept length collapses. Callers must
  gate such configurations off before routing here
  (``decode_cuda_graph_runner`` force-disables the glue for DFlash-family
  spec).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_buffer_registry import same_tensor_view
from sglang.srt.utils.device import (
    create_device_event,
    create_device_stream,
    current_device_stream,
    device_stream_context,
)

logger = logging.getLogger(__name__)

# Verify input slots that are final before draft replay finishes (input_ids is
# excluded because the draft graph may mutate it in place).
STAGED_VERIFY_SLOTS = frozenset(
    ("positions", "out_cache_loc", "req_pool_indices", "seq_lens")
)


class MetadataGlueGraph:
    NUM_WARMUP = 2

    def __init__(self, device, strict: bool = False):
        self.device = device
        self.strict = strict
        self.disabled = False
        # Since the first warm-up: prep steps served by a graph replay, and steps
        # that ran eagerly after it (capture failure, disabled, or never routed here).
        self.replays = 0
        self.eager = 0
        self._states: Dict[Any, dict] = {}
        self._capture_stream = None
        self._stage_stream = None
        self._stage_done = None
        self._staged: Optional[tuple] = None
        self.staged_ct = 0
        self.taken_ct = 0
        self.rejected_ct = 0

    def reset(self):
        """Drop captured graphs (call when the runner recaptures its graphs —
        static buffers and backend state may have been rebuilt)."""
        self.discard_staged()
        self._states.clear()

    def note_not_routed(self) -> None:
        """A replay the caller prepared eagerly without calling ``run`` (padding,
        TBO, LoRA, disabled)."""
        if self._states or self.disabled:
            self.eager += 1

    @staticmethod
    def _leaves(attn_backend) -> List[Any]:
        backends = [attn_backend]
        if attn_backend.attn_backend_list is not None:
            backends.extend(attn_backend.attn_backend_list)
        return backends

    def is_captured(self, key) -> bool:
        st = self._states.get(key)
        return not self.disabled and st is not None and st["graph"] is not None

    def reinstall(self, key) -> None:
        """Point each backend at the metadata ``key``'s graph writes."""
        for backend, metadata in self._states[key]["meta"]:
            backend.forward_metadata = metadata

    def replay(self, key) -> None:
        """Replay ``key``'s captured prep on the current stream (a staging side stream
        included); the caller reinstalls its metadata before the forward."""
        self.reinstall(key)
        self._states[key]["graph"].replay()
        self.replays += 1

    def stage_replay(
        self,
        *,
        key,
        registry,
        slot_sources: Dict[str, torch.Tensor],
        after,
    ) -> None:
        """Copy ``slot_sources`` into ``registry`` and replay ``key`` on a side stream
        ordered after ``after``, so verify metadata prep overlaps with draft replay."""
        self.discard_staged()
        dev = torch.device(self.device)
        if self._stage_stream is None:
            self._stage_stream = create_device_stream(dev)
            self._stage_done = create_device_event(dev)
        self._stage_stream.wait_event(after)
        with device_stream_context(self._stage_stream):
            registry.copy_slots(slot_sources)
            self.replay(key)
            self._stage_done.record()
        for src in slot_sources.values():
            src.record_stream(self._stage_stream)
        self._staged = (key, slot_sources)
        self.staged_ct += 1

    def take_staged(self, *, key, forward_batch) -> bool:
        """Wait for staged side-stream work and return True if ``key`` and every staged
        input tensor view still match ``forward_batch``."""
        staged = self._staged
        if staged is None:
            return False
        staged_key, slot_sources = staged
        self.discard_staged()
        matches = staged_key == key and all(
            (cur := getattr(forward_batch, name, None)) is not None
            and same_tensor_view(cur, src)
            for name, src in slot_sources.items()
        )
        if matches:
            self.taken_ct += 1
        else:
            self.rejected_ct += 1
            if self.rejected_ct == 1:
                logger.info(
                    "Staged target verify metadata did not match the replay "
                    "(key %s vs %s); refilling on the main stream.",
                    staged_key,
                    key,
                )
        return matches

    def discard_staged(self) -> None:
        """Order the current stream after any in-flight staged side-stream work."""
        if self._staged is not None:
            current_device_stream(torch.device(self.device)).wait_event(
                self._stage_done
            )
            self._staged = None

    def run(self, attn_backend, fb_view, key) -> None:
        """Run ``init_forward_metadata_out_graph`` for this replay, through the
        captured glue graph once it is ready."""
        backends = self._leaves(attn_backend)
        if any(
            backend.requires_eager_metadata_for(fb_view.forward_mode)
            for backend in backends
        ):
            # A mode-specific requirement must not disable other replay keys.
            self.disabled = any(backend.requires_eager_metadata for backend in backends)
            self.eager += 1
            attn_backend.init_forward_metadata_out_graph(fb_view)
            return

        st = self._states.get(key)
        if st is None:
            st = {"warmups": 0, "graph": None, "meta": None}
            self._states[key] = st

        if st["graph"] is not None:
            for backend, metadata in st["meta"]:
                backend.forward_metadata = metadata
            st["graph"].replay()
            self.replays += 1
            return

        if st["warmups"] < self.NUM_WARMUP:
            st["warmups"] += 1
            attn_backend.init_forward_metadata_out_graph(fb_view)
            return

        try:
            if torch.device(self.device).type == "npu":
                if self._capture_stream is None:
                    self._capture_stream = torch.npu.Stream()
                graph = torch.npu.NPUGraph()
                capture = torch.npu.graph(graph, stream=self._capture_stream)
            else:
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(
                        priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
                    )
                graph = torch.cuda.CUDAGraph()
                # Other threads may use CUDA during serving-time capture.
                capture = torch.cuda.graph(
                    graph,
                    stream=self._capture_stream,
                    capture_error_mode="thread_local",
                )
            with capture:
                attn_backend.init_forward_metadata_out_graph(fb_view)
        except Exception:
            if self.strict:
                raise
            logger.warning(
                "Metadata glue-graph capture failed for key %s; falling back "
                "to eager metadata prep permanently.",
                key,
                exc_info=True,
            )
            self.disabled = True
            self.eager += 1
            # Ops under a failed capture were recorded, not executed — run
            # this step's prep for real.
            attn_backend.init_forward_metadata_out_graph(fb_view)
            return

        st["meta"] = [(b, b.forward_metadata) for b in self._leaves(attn_backend)]
        st["graph"] = graph
        # Capture records without executing; replay once to do this step's prep.
        graph.replay()
