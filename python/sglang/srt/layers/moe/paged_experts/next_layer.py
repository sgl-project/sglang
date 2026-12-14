"""Decode-only prediction for host-planned eager expert paging."""

import logging

import torch

from sglang.srt.layers.moe.paged_experts.precopy import _routing_ok
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)


class NextLayerGate:
    """Estimate next-layer routes using the current MoE input and the next gate."""

    def __init__(self, weight, top_k, target):
        self.weight = weight
        self.top_k = top_k
        self.target = target

    def read_routes(self, hidden_states, counts):
        if (
            not has_forward_context()
            or get_forward_context().forward_mode != ForwardMode.DECODE
            or hidden_states.ndim != 2
            or hidden_states.shape[0] == 0
            or hidden_states.shape[1] != self.weight.shape[1]
            or hidden_states.dtype != self.weight.dtype
        ):
            return counts.tolist(), []
        logits = torch.nn.functional.linear(hidden_states, self.weight)
        # Softmax preserves the ordering. Keep the requested pages of all decode
        # tokens in score order per token. The transfer manager skips residents,
        # deduplicates, and stops when the staging budget is exhausted.
        ids = logits.topk(self.top_k, dim=-1).indices.flatten().to(counts.dtype)
        width = counts.numel()
        host = torch.cat((counts, ids)).tolist()
        return host[:width], host[width:]

    def prefetch(self, predicted):
        return self.target.prefetch(predicted)


def install(model) -> int:
    """Attach a replaceable prediction hook only between adjacent paged layers."""
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    previous = None
    linked = 0
    for layer in getattr(getattr(model, "model", None), "layers", ()):
        moe = getattr(layer, "mlp", None)
        method = getattr(getattr(moe, "experts", None), "quant_method", None)
        if not isinstance(method, PagedExpertsMoEMethod) or not method.staging_slots:
            previous = None
            continue
        executor = method.executor
        if executor is None or executor.transfer is None:
            raise RuntimeError(
                "Paged experts: initialize eager transfers before prediction"
            )
        executor.predict_next = None
        gate = getattr(moe, "gate", None)
        weight = getattr(gate, "weight", None)
        if (
            previous is not None
            and _routing_ok(moe) is None
            and weight is not None
            and weight.ndim == 2
            and weight.shape[0] == method.num_experts
            and weight.dtype == torch.bfloat16
            and getattr(gate, "bias", None) is None
        ):
            top_k = moe.topk.topk_config.top_k
            if top_k is not None and 1 <= top_k <= method.num_experts:
                previous.predict_next = NextLayerGate(weight.detach(), top_k, executor)
                linked += 1
        previous = executor
    if not linked:
        raise ValueError(
            "Paged experts: no adjacent paged layers with supported next-layer gates"
        )
    logger.info(
        "Paged experts: predicting next-layer expert transfers across %d pairs", linked
    )
    return linked
