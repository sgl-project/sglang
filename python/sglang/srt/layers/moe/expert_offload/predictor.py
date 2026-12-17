"""Pluggable expert predictors for prefetching the next MoE layer's experts.

``ExpertPredictor`` is the extension point: given the current layer's inputs, return the
experts the next layer will route to (or ``None``). The first implementation,
``NextLayerRouterPredictor``, applies the next layer's router gate to the current hidden
states, which for a plain softmax top-k router is the next layer's routing decision
itself.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol

import msgspec
import numpy as np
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
    """Router logits copied to pinned host memory; softmax and top-k run on the host."""

    def __init__(
        self,
        event,
        logits_cpu: torch.Tensor,
        width: int,
        target: int,
        num_experts: int,
    ):
        self._event = event
        self._logits_cpu = logits_cpu
        self._width = width
        self._target = target
        self._num_experts = num_experts

    def result(self) -> Optional[Prediction]:
        # The caller usually synchronizes the device right after start() (it reads the
        # routed ids), so the event has already completed; avoid a second host stall.
        if not self._event.query():
            self._event.synchronize()
        experts = _ranked_from_logits(
            self._logits_cpu, self._width, self._num_experts
        )
        return Prediction(layer_id=self._target, experts=experts)


def _ranked_from_logits(
    logits: torch.Tensor, width: int, num_experts: int
) -> tuple[int, ...]:
    """Distinct top-k experts by descending summed predicted probability."""
    rows = logits.numpy()
    probs = np.exp(rows - rows.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    top = np.argpartition(-probs, width - 1, axis=1)[:, :width]
    values = np.take_along_axis(probs, top, axis=1)
    # Per-expert sums in Python: tiny (T x top_k) and far cheaper than torch CPU dispatch.
    scores = [0.0] * num_experts
    for expert_ids, weights in zip(top.tolist(), values.tolist()):
        for expert, weight in zip(expert_ids, weights):
            scores[expert] += weight
    order = sorted(
        (e for e, score in enumerate(scores) if score > 0.0),
        key=lambda e: (-scores[e], e),
    )
    return tuple(order)


class NextLayerRouterPredictor:
    """Routes the current hidden states through the next layer's router gate.

    ``gate_lookup(layer_id)`` returns the next layer's router weight ``[E, H]`` (or None
    when unknown, which skips the prefetch). Only the router's linear projection is
    modelled; routers with auxiliary bias or grouping are approximated.
    """

    def __init__(self, gate_lookup: Callable[[int], Optional[torch.Tensor]]):
        self._gate_lookup = gate_lookup
        self._done_event = None
        self._logits_cpu: Optional[torch.Tensor] = None

    def close(self) -> None:
        """Drop the predictor event and pinned buffer; recreated on next prediction."""
        self._done_event = None
        self._logits_cpu = None

    def _host_buffer(self, shape):
        # Pinned allocations are expensive; decode calls repeat the same shape.
        if self._logits_cpu is None or tuple(self._logits_cpu.shape) != tuple(shape):
            self._logits_cpu = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        return self._logits_cpu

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
        logits = F.linear(ctx.hidden_states, weight).float().cpu()
        experts = _ranked_from_logits(logits, width, weight.shape[0])
        return Prediction(layer_id=target, experts=experts)

    def start(self, ctx: PredictContext) -> PredictionHandle:
        """Project the gate on the current stream and copy logits to pinned host memory.

        Only the gate projection and the copy are issued; softmax, top-k and ranking
        run on the host in result(). The caller's routing sync follows on the same
        stream, so the event usually reports completion without a second stall.
        """
        target, weight = self._target_and_weight(ctx)
        if weight is None:
            return _ReadyPrediction(None)
        if ctx.hidden_states.device.type != "npu":
            return _ReadyPrediction(self.predict(ctx))
        width = min(max(ctx.top_k, 1), weight.shape[0])
        npu = torch.npu
        if self._done_event is None:
            self._done_event = npu.Event()
        done = self._done_event
        logits_cpu = self._host_buffer(
            (ctx.hidden_states.shape[0], weight.shape[0])
        )
        logits = F.linear(ctx.hidden_states, weight)
        logits_cpu.copy_(logits, non_blocking=True)
        done.record(npu.current_stream())
        return _AsyncNextLayerPrediction(
            done, logits_cpu, width, target, weight.shape[0]
        )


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
