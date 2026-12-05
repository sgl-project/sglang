"""Every EP rank routes every balanced MoE layer through the load balancer.

A MoELoadBalancer pipeline may run EP collectives while it routes (LPLB's and
METRO's global expert counts, Waterfill's global load view, UltraEP's per-layer
refresh). Those collectives only line up if every EP rank routes each layer
exactly when it dispatches that layer, including a DP-attention rank that has
no tokens this step. Which pipelines communicate is EvenMoE's business and
which models remember the empty-batch path is each model's, so SGLang enforces
the invariant for every pipeline and every model at the one place they all
meet: the MoE layer's EP dispatch.

The ledger counts, per layer, balancer routings not yet consumed by a dispatch
(a count rather than a flag, so two-batch-overlap sub-batches may route before
either dispatches). At dispatch, a pending routing is consumed; an empty batch
that was never routed is routed here through the layer's router, so the rank
joins the collectives; a non-empty batch that was never routed raises, since
its expert ids bypassed the balancer and the other ranks are waiting in it.

Captured CUDA graphs and torch.compile tracing replay or trace the forward
instead of running its Python, so both sides skip there and the check covers
eager forwards. The ledger only exists while a balancer is bound.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import torch

from sglang.srt.runtime_context import get_context


class MoeRoutingLedger:
    def __init__(self) -> None:
        self._routers: dict[int, Any] = {}
        self._pending: Counter[int] = Counter()

    def register(self, layer_id: int, router: Any) -> None:
        # A reloaded model re-registers its layers; the latest router wins.
        self._routers[layer_id] = router

    def reset(self) -> None:
        self._pending.clear()

    def mark_routed(self, layer_id: int) -> None:
        if layer_id in self._routers:
            self._pending[layer_id] += 1

    def ensure_routed(
        self, layer_id: int, num_tokens: int, device: torch.device
    ) -> Optional[Any]:
        """Consume this layer's routing; return a substitute empty TopK output
        when an empty batch had to be routed here, else None."""
        router = self._routers.get(layer_id)
        if router is None:
            return None
        if self._pending[layer_id] > 0:
            self._pending[layer_id] -= 1
            return None
        if num_tokens == 0:
            # Routes and returns without marking, so nothing is left pending.
            output = router.empty_topk_output(device)
            self._pending[layer_id] = max(self._pending[layer_id] - 1, 0)
            return output
        raise RuntimeError(
            f"MoE layer {layer_id} is dispatching {num_tokens} tokens on this EP "
            "rank that were not routed through the MoE load balancer "
            "(--moe-load-balancer-algorithm). Every EP rank must route every MoE "
            "layer through the balancer once per dispatch: the model's forward "
            "selected these experts outside TopK/HashTopK, so their ids are not "
            "physical replicas and the balancer's EP collectives would mismatch "
            "across ranks."
        )


def _suspended() -> bool:
    # Checked first: Dynamo folds it, so tracing never reaches the rest.
    if torch.compiler.is_compiling():
        return True
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode,
    )

    # Capture mode covers breakable CUDA graphs, whose Python only partly reruns.
    return get_is_capture_mode() or is_in_tc_piecewise_cuda_graph()


def _ledger() -> Optional[MoeRoutingLedger]:
    if _suspended():
        return None
    return get_context().resources.moe_routing_ledger


def register_router(router: Any) -> None:
    """Bind a (Hash)TopK that routes through the balancer to its layer."""
    if router.layer_id is None:
        return
    resources = get_context().resources
    if resources.moe_routing_ledger is None:
        resources.moe_routing_ledger = MoeRoutingLedger()
    resources.moe_routing_ledger.register(router.layer_id, router)


def reset_routing_ledger() -> None:
    """Drop counts a previous forward left (a routing nothing dispatched)."""
    ledger = get_context().resources.moe_routing_ledger
    if ledger is not None:
        ledger.reset()


def mark_routed(layer_id: int) -> None:
    ledger = _ledger()
    if ledger is not None:
        ledger.mark_routed(layer_id)


def ensure_routed(
    layer_id: int, num_tokens: int, device: torch.device
) -> Optional[Any]:
    """Call before a layer's EP dispatch. Returns the empty TopK output to
    dispatch instead when this empty batch was routed here, else None."""
    ledger = _ledger()
    if ledger is None:
        return None
    return ledger.ensure_routed(layer_id, num_tokens, device)


def _rows(hidden_states) -> torch.Tensor:
    # Pre-quantized inputs arrive as (values, scales).
    return (
        hidden_states[0] if isinstance(hidden_states, (tuple, list)) else hidden_states
    )


def install_dispatch_check(dispatcher, layer_id: int) -> None:
    """Run ensure_routed ahead of the dispatcher's EP entry points.

    Both ``dispatch`` and the two-stage ``dispatch_a`` are wrapped; a dispatcher
    whose ``dispatch`` calls its own ``dispatch_a`` is counted once.
    """
    if getattr(dispatcher, "_moe_routing_checked", False):
        return
    dispatcher._moe_routing_checked = True
    depth = [0]

    def wrap(fn):
        def checked(*args, **kwargs):
            if depth[0]:
                return fn(*args, **kwargs)
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            rows = _rows(hidden)
            substitute = ensure_routed(layer_id, rows.shape[0], rows.device)
            if substitute is not None:
                if "topk_output" in kwargs or len(args) < 2:
                    kwargs["topk_output"] = substitute
                else:
                    args = (args[0], substitute, *args[2:])
            depth[0] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                depth[0] -= 1

        return checked

    for name in ("dispatch", "dispatch_a"):
        fn = getattr(dispatcher, name, None)
        if fn is not None:
            setattr(dispatcher, name, wrap(fn))
