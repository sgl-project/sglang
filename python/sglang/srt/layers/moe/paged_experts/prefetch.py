"""Backend-neutral prefetch hooks for Paged Experts.

This module separates the shared Paged Experts execution lifecycle from
hardware-specific prefetch backends and distinguishes two execution models:

1. ``EagerPrefetchBackend`` (``is_graph_compatible = False``): host-driven
   asynchronous prefetching for eager execution (e.g., Ascend NPU eager mode).
   It is explicitly rejected during device graph capture.
2. ``GraphPrefetchBackend`` (``is_graph_compatible = True``): graph-capturable
   prefetching driven by fixed-address ``GraphPrefetchDescriptor`` buffers and
   device-side slot metadata so full decode graphs can capture and replay
   without host synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.utils.device import is_device_stream_capturing


@dataclass(frozen=True)
class GraphPrefetchDescriptor:
    """Fixed-address device buffers for graph-capturable expert prefetching.

    All tensors must be allocated once outside graph capture so graph replay
    reads and writes stable device addresses without host involvement.
    """

    # Fixed candidate buffers populated by an on-device predictor.
    candidate_ids: torch.Tensor
    candidate_scores: torch.Tensor
    # Device-side slot metadata mirroring residency state.
    slot_expert: torch.Tensor
    expert_slot: torch.Tensor
    slot_lastuse: torch.Tensor
    # Fixed-address transfer descriptors consumed by device/DMA gather ops.
    src_indices: torch.Tensor
    dst_indices: torch.Tensor
    copy_count: torch.Tensor
    host_ptrs: torch.Tensor
    device_ptrs: torch.Tensor
    row_bytes: torch.Tensor


class PrefetchBackend:
    """Backend-neutral hook interface consumed by the shared Paged Experts executors."""

    is_graph_compatible: bool = False

    def prepare_step(
        self,
        layer,
        hidden_states: torch.Tensor,
        counts: torch.Tensor,
        num_experts: int,
    ) -> Tuple[List[int], Any]:
        """Return host routing counts and optional predictor payload for this step."""
        return counts.tolist(), None

    def promote_waves(self, layer, waves) -> Optional[List[List[int]]]:
        """Optional zero-copy physical slot promotion for each wave before routing upload."""
        return None

    def page_in_wave(self, layer, wave, store) -> None:
        """Load the wave's missing experts (promoting prefetched pages if available)."""
        store.page_in(layer=layer, loads=wave.loads)

    def launch_next(
        self, layer, hidden_states: torch.Tensor, candidates: Any
    ) -> None:
        """Schedule asynchronous prefetching for the next layer after demand copies."""

    def after_wave_compute(self, layer, wave) -> None:
        """Record compute completion for the wave's resident slots."""

    def finish_step(self, layer) -> None:
        """Finalize per-step prefetch state (e.g., tally unused staged pages)."""

    def snapshot(self) -> Dict[str, Any]:
        """Return diagnostic counters and memory usage for ``/server_info``."""
        return {}


class EagerPrefetchBackend(PrefetchBackend):
    """Explicit host-driven prefetch backend for eager execution only."""

    is_graph_compatible: bool = False

    @staticmethod
    def _assert_not_capturing(device: torch.device) -> None:
        if is_device_stream_capturing(device):
            raise RuntimeError(
                "Paged experts: EagerPrefetchBackend cannot be captured in a device "
                "graph; use a GraphPrefetchBackend or disable decode graph capture"
            )


class GraphPrefetchBackend(PrefetchBackend):
    """Graph-compatible prefetch backend interface using fixed-address descriptors."""

    is_graph_compatible: bool = True

    def bind_descriptor(self, layer) -> GraphPrefetchDescriptor:
        """Allocate and bind fixed-address buffers for ``layer`` outside capture."""
        raise NotImplementedError

    def launch_graph_prefetch(
        self, descriptor: GraphPrefetchDescriptor, hidden_states: torch.Tensor
    ) -> None:
        """Launch device-side prediction and fixed-address prefetch inside a graph."""
        raise NotImplementedError

    def join_graph_prefetch(self, descriptor: GraphPrefetchDescriptor) -> None:
        """Synchronize the compute stream with the graph prefetch stream."""
        raise NotImplementedError


PrefetchInstaller = Callable[[torch.nn.Module], Optional[PrefetchBackend]]
_INSTALLERS: Dict[str, PrefetchInstaller] = {}
_ACTIVE_BACKEND: Optional[PrefetchBackend] = None


def register_prefetch_installer(device_type: str, installer: PrefetchInstaller) -> None:
    """Register a backend-specific prefetch installer for ``device_type`` (e.g. ``npu``)."""
    _INSTALLERS[device_type] = installer


def install(model: torch.nn.Module, device_type: Optional[str] = None) -> Optional[PrefetchBackend]:
    """Install a registered prefetch backend onto the model's paged MoE executors."""
    global _ACTIVE_BACKEND
    if device_type is None:
        from sglang.srt.layers.moe.paged_experts.store import accelerator_type

        device_type = accelerator_type()
    installer = _INSTALLERS.get(device_type)
    if installer is None:
        return None
    backend = installer(model)
    if backend is not None:
        _ACTIVE_BACKEND = backend
    return backend


def active_backend() -> Optional[PrefetchBackend]:
    """Return the currently installed prefetch backend, if any."""
    return _ACTIVE_BACKEND


def active_snapshot() -> Optional[Dict[str, Any]]:
    """Return metrics from the active prefetch backend for ``/server_info``."""
    backend = _ACTIVE_BACKEND
    return backend.snapshot() if backend is not None else None
