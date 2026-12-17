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
    """Ids and weights copied to pinned host memory on the compute stream."""

    def __init__(
        self,
        event,
        ids_cpu: torch.Tensor,
        values_cpu: torch.Tensor,
        target: int,
        num_experts: int,
    ):
        self._event = event
        self._ids_cpu = ids_cpu
        self._values_cpu = values_cpu
        self._target = target
        self._num_experts = num_experts

    def result(self) -> Optional[Prediction]:
        # The caller usually synchronizes the device right after start() (it reads the
        # routed ids), so the event has already completed; avoid a second host stall.
        if not self._event.query():
            self._event.synchronize()
        experts = _ranked_experts(
            self._ids_cpu, self._values_cpu, self._num_experts
        )
        return Prediction(layer_id=self._target, experts=experts)


def _ranked_experts(
    ids: torch.Tensor, values: torch.Tensor, num_experts: int
) -> tuple[int, ...]:
    """Distinct experts by descending summed predicted routing weight."""
    # Pure Python: the tensors are tiny (T x top_k) and torch's CPU dispatch costs
    # milliseconds per call on a loaded host, times one call per MoE layer per step.
    scores = [0.0] * num_experts
    for row_ids, row_values in zip(ids.tolist(), values.tolist()):
        for expert, value in zip(row_ids, row_values):
            scores[int(expert)] += float(value)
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
        self._stream = None
        self._ready_event = None
        self._done_event = None
        self._ids_cpu: Optional[torch.Tensor] = None
        self._values_cpu: Optional[torch.Tensor] = None

    def close(self) -> None:
        """Drop the predictor stream, events and pinned buffers; recreated on demand."""
        self._stream = None
        self._ready_event = None
        self._done_event = None
        self._ids_cpu = None
        self._values_cpu = None

    def _host_buffers(self, shape):
        # Pinned allocations are expensive; decode calls repeat the same shape.
        if self._ids_cpu is None or tuple(self._ids_cpu.shape) != tuple(shape):
            self._ids_cpu = torch.empty(shape, dtype=torch.int64, pin_memory=True)
            self._values_cpu = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        return self._ids_cpu, self._values_cpu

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
        probs = torch.softmax(logits.float(), dim=-1)
        values, ids = torch.topk(probs, k=width, dim=-1)
        experts = _ranked_experts(ids.cpu(), values.cpu(), weight.shape[0])
        return Prediction(layer_id=target, experts=experts)

    def start(self, ctx: PredictContext) -> PredictionHandle:
        """Project the gate on a side stream and copy ids to pinned host memory.

        The gate must not sit in front of the caller's routing sync on the compute
        stream. Decode is serial, so one side stream, two events and one pinned buffer
        pair are reused; the caller consumes result() before starting the next
        prediction. No host sync is issued here: the copy completes before the event,
        which result() only waits on if query() still reports pending.
        """
        target, weight = self._target_and_weight(ctx)
        if weight is None:
            return _ReadyPrediction(None)
        if ctx.hidden_states.device.type != "npu":
            return _ReadyPrediction(self.predict(ctx))
        width = min(max(ctx.top_k, 1), weight.shape[0])
        npu = torch.npu
        if self._stream is None:
            self._stream = npu.Stream()
            self._ready_event = npu.Event()
            self._done_event = npu.Event()
        stream = self._stream
        ready = self._ready_event
        done = self._done_event
        ids_cpu, values_cpu = self._host_buffers(
            (ctx.hidden_states.shape[0], width)
        )
        ready.record(npu.current_stream())
        stream.wait_event(ready)
        with npu.stream(stream):
            logits = F.linear(ctx.hidden_states, weight)
            probs = torch.softmax(logits.float(), dim=-1)
            values, ids = torch.topk(probs, k=width, dim=-1)
            ids_cpu.copy_(ids, non_blocking=True)
            values_cpu.copy_(values, non_blocking=True)
            done.record(stream)
        return _AsyncNextLayerPrediction(
            done, ids_cpu, values_cpu, target, weight.shape[0]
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
