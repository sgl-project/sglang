"""Process-wide Expert Offload Manager.

Owns the per-layer caches and transfer engines of the NPU expert-offload path, the shared
expert predictor (whose next-layer gate weights are registered from the loaded model), and
the aggregated metrics. Also hosts the multi-device budget coordinator hook.
"""

from __future__ import annotations

from typing import Mapping, Optional

import msgspec

from sglang.srt.environ import envs
from sglang.srt.layers.moe.expert_offload.budget import (
    BudgetRequest,
    MultiDeviceCoordinator,
)
from sglang.srt.layers.moe.expert_offload.predictor import (
    ExpertPredictor,
    NextLayerRouterPredictor,
    make_predictor,
)


class ExpertOffloadConfig(msgspec.Struct, frozen=True, kw_only=True):
    predictor: str = "next_layer"
    num_staging: Optional[int] = None
    max_prefetch: Optional[int] = None
    wait_sample: int = 64
    device_budget_gb: Optional[float] = None


def load_config_from_env() -> ExpertOffloadConfig:
    return ExpertOffloadConfig(
        predictor=envs.SGLANG_NPU_OFFLOAD_PREDICTOR.get(),
        num_staging=envs.SGLANG_NPU_OFFLOAD_STAGING_SLOTS.get() or None,
        max_prefetch=envs.SGLANG_NPU_OFFLOAD_PREFETCH_MAX.get() or None,
        wait_sample=envs.SGLANG_NPU_OFFLOAD_WAIT_SAMPLE.get(),
        device_budget_gb=envs.SGLANG_NPU_OFFLOAD_DEVICE_BUDGET_GB.get() or None,
    )


class ExpertOffloadManager:
    """Registry of the layers' offload state plus shared predictor and metrics."""

    def __init__(self):
        self._config: Optional[ExpertOffloadConfig] = None
        self._layers: dict[int, object] = {}
        self._gate_weights: dict[int, object] = {}
        self._predictor: Optional[ExpertPredictor] = None
        self._coordinator = MultiDeviceCoordinator()

    # ------------------------------------------------------------------ config
    def config(self) -> ExpertOffloadConfig:
        if self._config is None:
            self._config = load_config_from_env()
        return self._config

    def reset(self) -> None:
        """Drop all registered layers and cached config (tests and server restarts)."""
        self.shutdown()
        self._config = None
        self._gate_weights.clear()
        self._predictor = None
        self._coordinator = MultiDeviceCoordinator()

    # ------------------------------------------------------------------ layers
    def register_layer(self, layer_id: int, offload: object) -> None:
        self._layers[layer_id] = offload

    def layer_offload(self, layer_id: int) -> Optional[object]:
        return self._layers.get(layer_id)

    def layers(self) -> Mapping[int, object]:
        return self._layers

    # ------------------------------------------------------------------ predictor
    def gate_weight(self, layer_id: int):
        return self._gate_weights.get(layer_id)

    def register_gate_weights(self, model) -> None:
        """Find every MoE block's router gate weight and index it by its experts' layer_id."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        for module in model.modules():
            children = module._modules
            experts = children.get("experts")
            if not isinstance(experts, FusedMoE):
                continue
            gate = children.get("gate")
            if gate is None:
                gate = children.get("router")
            if gate is None:
                continue
            self._gate_weights[int(experts.layer_id)] = gate.weight

    def predictor(self) -> ExpertPredictor:
        if self._predictor is None:
            self._predictor = make_predictor(self.config().predictor, self.gate_weight)
        return self._predictor

    # ------------------------------------------------------------------ budget
    def allocate_budget(self, request: BudgetRequest) -> tuple[int, ...]:
        """Ask the coordinator (default equal-share policy) for per-layer resident slots."""
        return self._coordinator.allocate(request)

    def rebalance_budgets(
        self,
        requests,
        heat_by_device=None,
        load_by_device=None,
    ) -> dict:
        """Re-size devices by expert heat and device load through the coordinator hook."""
        return self._coordinator.rebalance(
            requests, heat_by_device=heat_by_device, load_by_device=load_by_device
        )

    # ------------------------------------------------------------------ metrics
    def snapshot(self) -> dict:
        layers = {}
        totals = {
            "demand_pages": 0,
            "demand_hits": 0,
            "demand_staged_hits": 0,
            "demand_misses": 0,
            "prefetch_pages": 0,
            "useful_prefetches": 0,
            "useless_prefetches": 0,
            "demand_h2d_bytes": 0,
            "prefetch_h2d_bytes": 0,
            "d2d_bytes": 0,
            "h2d_pages": 0,
            "h2d_bytes": 0,
            "d2d_pages": 0,
            "exposed_wait_ms": 0.0,
            "sampled_waits": 0,
            "wait_calls": 0,
            "device_bytes": 0,
        }
        for layer_id, offload in sorted(self._layers.items()):
            layer_metrics = offload.metrics()
            layers[str(layer_id)] = layer_metrics
            for key in totals:
                if key in layer_metrics:
                    totals[key] += layer_metrics[key]
        demand = (
            totals["demand_hits"]
            + totals["demand_staged_hits"]
            + totals["demand_misses"]
        )
        settled = totals["useful_prefetches"] + totals["useless_prefetches"]
        totals["cache_hit_rate"] = (
            (totals["demand_hits"] + totals["demand_staged_hits"]) / demand
            if demand
            else 0.0
        )
        totals["prefetch_accuracy"] = (
            totals["useful_prefetches"] / settled if settled else 0.0
        )
        # exposed_wait_ms sums only sampled waits; report the per-sample mean too.
        totals["mean_exposed_wait_ms"] = (
            totals["exposed_wait_ms"] / totals["sampled_waits"]
            if totals["sampled_waits"]
            else 0.0
        )
        return {"layers": layers, "total": totals}

    def shutdown(self) -> None:
        if isinstance(self._predictor, NextLayerRouterPredictor):
            self._predictor.close()
        self._predictor = None
        for offload in self._layers.values():
            offload.shutdown()
        self._layers.clear()


_MANAGER: Optional[ExpertOffloadManager] = None


def get_offload_manager() -> ExpertOffloadManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ExpertOffloadManager()
    return _MANAGER
