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

import contextlib
import logging
import os
from typing import Any, Dict, List

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _npu_allocator_expandable_segments() -> bool:
    conf = ",".join(
        os.environ.get(name, "")
        for name in ("PYTORCH_NPU_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    )
    return "expandable_segments:True" in conf


@contextlib.contextmanager
def _npu_graph_pool_without_expandable_segments():
    """Allocate the graph pool without expandable segments: on NPU each private
    pool otherwise reserves a large address range."""
    torch.npu.memory._set_allocator_settings("expandable_segments:False")
    try:
        yield
    finally:
        torch.npu.memory._set_allocator_settings("expandable_segments:True")


class MetadataGlueGraph:
    NUM_WARMUP = 2

    def __init__(self, device, strict: bool = False):
        self.device = device
        self.strict = strict
        self._device_type = torch.device(device).type
        if self._device_type == "npu":
            import torch_npu  # noqa: F401

            self._device_module = torch.npu
        else:
            self._device_module = torch.cuda
        # The graph's private pool is created inside the capture.
        self._capture_pool = (
            _npu_graph_pool_without_expandable_segments
            if self._device_type == "npu"
            and _npu_allocator_expandable_segments()
            and hasattr(torch.npu.memory, "_set_allocator_settings")
            else contextlib.nullcontext
        )
        self.disabled = False
        # Since the first warm-up: prep steps served by a graph replay, and steps
        # that ran eagerly after it (capture failure, disabled, or never routed here).
        self.replays = 0
        self.eager = 0
        self._states: Dict[Any, dict] = {}
        self._capture_stream = None

    def reset(self):
        """Drop captured graphs (call when the runner recaptures its graphs —
        static buffers and backend state may have been rebuilt)."""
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

    def needs_parity_check(self, key) -> bool:
        st = self._states.get(key)
        return (
            self.strict
            and not self.disabled
            and st is not None
            and st["graph"] is not None
            and not st["parity_checked"]
        )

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
            st = {"warmups": 0, "graph": None, "meta": None, "parity_checked": False}
            self._states[key] = st

        if st["graph"] is not None:
            for backend, metadata in st["meta"]:
                backend.forward_metadata = metadata
            st["graph"].replay()
            self.replays += 1
            if self.strict and not st["parity_checked"]:
                self._verify_capture_vs_eager_parity(attn_backend, fb_view, key)
                st["parity_checked"] = True
            return

        if st["warmups"] < self.NUM_WARMUP:
            st["warmups"] += 1
            attn_backend.init_forward_metadata_out_graph(fb_view)
            return

        if self._capture_stream is None:
            self._capture_stream = (
                self._device_module.Stream(device=self.device)
                if self._device_type == "npu"
                else torch.cuda.Stream(priority=envs.SGLANG_PLB_STREAM_PRIORITY.get())
            )
        graph = (
            torch.npu.NPUGraph()
            if self._device_type == "npu"
            else torch.cuda.CUDAGraph()
        )
        try:
            # Captured while serving: other threads may use the device meanwhile.
            with (
                self._capture_pool(),
                self._device_module.graph(
                    graph,
                    stream=self._capture_stream,
                    capture_error_mode="thread_local",
                ),
            ):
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
        logger.info(
            "Metadata glue graph captured on %s for key %s.", self._device_type, key
        )
        # Capture records without executing; replay once to do this step's prep.
        graph.replay()

    def _verify_capture_vs_eager_parity(self, attn_backend, fb_view, key) -> None:
        """CI guard: compare the first post-capture graph replay's metadata tensors
        bitwise against an eager ``init_forward_metadata_out_graph`` on the same
        ``fb_view`` to catch host-frozen values."""
        leaves = self._leaves(attn_backend)
        graph_snapshots = [
            _snapshot_metadata_tensors(backend.forward_metadata) for backend in leaves
        ]
        attn_backend.init_forward_metadata_out_graph(fb_view)
        for idx, (backend, expected) in enumerate(zip(leaves, graph_snapshots)):
            actual = _collect_metadata_tensors(backend.forward_metadata)
            for path, graph_tensor in expected.items():
                eager_tensor = actual.get(path)
                if eager_tensor is None:
                    continue
                if (
                    graph_tensor.shape != eager_tensor.shape
                    or graph_tensor.dtype != eager_tensor.dtype
                    or graph_tensor.device != eager_tensor.device
                    or not _tensors_bitwise_equal(graph_tensor, eager_tensor)
                ):
                    raise AssertionError(
                        f"Metadata graph replay diverged from eager prep for key={key} "
                        f"backend[{idx}]={type(backend).__name__} field={path!r} "
                        f"(graph={graph_tensor.shape}/{graph_tensor.dtype}, "
                        f"eager={eager_tensor.shape}/{eager_tensor.dtype})."
                    )
        self.reinstall(key)


def _collect_metadata_tensors(
    obj: Any,
    prefix: str = "",
    out: Dict[str, torch.Tensor] | None = None,
    seen: set[int] | None = None,
) -> Dict[str, torch.Tensor]:
    if out is None:
        out = {}
    if seen is None:
        seen = set()
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return out
    if isinstance(obj, torch.Tensor):
        out[prefix or "<root>"] = obj
        return out
    obj_id = id(obj)
    if obj_id in seen:
        return out
    seen.add(obj_id)
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_metadata_tensors(v, f"{prefix}[{k!r}]", out, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _collect_metadata_tensors(v, f"{prefix}[{i}]", out, seen)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k.startswith("_"):
                continue
            child = f"{prefix}.{k}" if prefix else k
            _collect_metadata_tensors(v, child, out, seen)
    return out


def _snapshot_metadata_tensors(obj: Any) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in _collect_metadata_tensors(obj).items()}


def _tensors_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0:
        return True
    return torch.equal(
        a.detach().contiguous().view(torch.uint8),
        b.detach().contiguous().view(torch.uint8),
    )
