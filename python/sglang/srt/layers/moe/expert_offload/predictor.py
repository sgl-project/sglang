"""Pluggable expert predictors for prefetching the next MoE layer's experts.

``ExpertPredictor`` is the extension point: given the current layer's inputs, return the
experts the next layer will route to (or ``None``). The first implementation,
``NextLayerRouterPredictor``, applies the next layer's router gate to the current hidden
states, which for a plain softmax top-k router is the next layer's routing decision
itself; it overlaps with the current layer's expert compute.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol

import msgspec
import torch
import torch.nn.functional as F


class PredictContext(msgspec.Struct, kw_only=True):
    layer_id: int
    hidden_states: Any  # [num_tokens, hidden_size]
    topk_ids: Any = None  # [num_tokens, top_k] of the current layer
    top_k: int = 0
    step: int = 0


class Prediction(msgspec.Struct, frozen=True, kw_only=True):
    layer_id: int  # the layer the predicted experts run in
    experts: tuple[int, ...]
    confidence: float = 0.0


class ExpertPredictor(Protocol):
    """Predicts the experts a following layer will route to."""

    def predict(self, ctx: PredictContext) -> Optional[Prediction]:
        ...


class PredictionHandle(Protocol):
    """A prediction started asynchronously; ``result`` waits only for its own stream."""

    def result(self) -> Optional[Prediction]:
        ...


class _ReadyPrediction:
    def __init__(self, prediction: Optional[Prediction]):
        self._prediction = prediction

    def result(self) -> Optional[Prediction]:
        return self._prediction


class _AsyncNextLayerPrediction:
    """Ids copied to pinned host memory on the predictor stream; read once the event fires."""

    def __init__(self, event, ids_cpu: torch.Tensor, target: int):
        self._event = event
        self._ids_cpu = ids_cpu
        self._target = target

    def result(self) -> Optional[Prediction]:
        self._event.synchronize()
        experts = tuple(int(e) for e in torch.unique(self._ids_cpu).tolist())
        return Prediction(layer_id=self._target, experts=experts)


class NextLayerRouterPredictor:
    """Routes the current hidden states through the next layer's router gate.

    ``gate_lookup(layer_id)`` returns the next layer's router weight ``[E, H]`` (or None
    when unknown, which skips the prefetch). Only the router's linear projection is
    modelled; routers with auxiliary bias or grouping are approximated.
    """

    def __init__(self, gate_lookup: Callable[[int], Optional[torch.Tensor]]):
        self._gate_lookup = gate_lookup
        self._stream = None

    def close(self) -> None:
        """Drop the predictor stream; it is recreated on the next prediction."""
        self._stream = None

    def _target_and_weight(self, ctx: PredictContext):
        target = ctx.layer_id + 1
        weight = self._gate_lookup(target)
        if weight is None or ctx.hidden_states is None or ctx.hidden_states.shape[0] == 0:
            return None, None
        return target, weight

    def predict(self, ctx: PredictContext) -> Optional[Prediction]:
        target, weight = self._target_and_weight(ctx)
        if weight is None:
            return None
        width = min(max(ctx.top_k, 1), weight.shape[0])
        logits = F.linear(ctx.hidden_states, weight)
        ids = torch.topk(logits, k=width, dim=-1).indices
        experts = tuple(int(e) for e in torch.unique(ids.reshape(-1)).tolist())
        return Prediction(layer_id=target, experts=experts)

    def start(self, ctx: PredictContext) -> PredictionHandle:
        """Run the gate projection on a predictor stream and copy ids back without a sync."""
        target, weight = self._target_and_weight(ctx)
        if weight is None:
            return _ReadyPrediction(None)
        if ctx.hidden_states.device.type != "npu":
            return _ReadyPrediction(self.predict(ctx))
        width = min(max(ctx.top_k, 1), weight.shape[0])
        npu = torch.npu
        ready = npu.Event()
        ready.record(npu.current_stream())
        if self._stream is None:
            self._stream = npu.Stream()
        self._stream.wait_event(ready)
        ids_cpu = torch.empty(
            (ctx.hidden_states.shape[0], width), dtype=torch.int64, pin_memory=True
        )
        with npu.stream(self._stream):
            logits = F.linear(ctx.hidden_states, weight)
            ids = torch.topk(logits, k=width, dim=-1).indices
            ids_cpu.copy_(ids, non_blocking=True)
            done = npu.Event()
            done.record(self._stream)
        return _AsyncNextLayerPrediction(done, ids_cpu, target)


class RouteHistoryPredictor:
    """Predicts the next layer uses the experts this layer routed to (cheap baseline)."""

    def predict(self, ctx: PredictContext) -> Optional[Prediction]:
        if ctx.topk_ids is None or ctx.topk_ids.numel() == 0:
            return None
        experts = tuple(int(e) for e in torch.unique(ctx.topk_ids.reshape(-1)).tolist())
        return Prediction(layer_id=ctx.layer_id + 1, experts=experts)


class NoPrefetchPredictor:
    """Disables prefetching: pure on-demand paging."""

    def predict(self, ctx: PredictContext) -> Optional[Prediction]:
        return None


PREDICTOR_KINDS = ("next_layer", "route_history", "none")


class _SyncHandle:
    def __init__(self, prediction: Optional[Prediction]):
        self._prediction = prediction

    def result(self) -> Optional[Prediction]:
        return self._prediction


def start_prediction(predictor: ExpertPredictor, ctx: PredictContext) -> PredictionHandle:
    if isinstance(predictor, NextLayerRouterPredictor):
        return predictor.start(ctx)
    return _SyncHandle(predictor.predict(ctx))


def make_predictor(
    kind: str, gate_lookup: Callable[[int], Optional[torch.Tensor]]
) -> ExpertPredictor:
    if kind == "next_layer":
        return NextLayerRouterPredictor(gate_lookup)
    if kind == "route_history":
        return RouteHistoryPredictor()
    if kind == "none":
        return NoPrefetchPredictor()
    raise ValueError(
        f"unknown expert predictor {kind!r}; expected one of {PREDICTOR_KINDS}"
    )
