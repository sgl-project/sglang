"""Loop state that crosses a pipeline cut inside GLM LoopLM's loop region.

A cut there separates a later cycle from the cycle-0 slots it attends. The
hand-off then carries, besides the residual stream, the open cycle's input and
damp coefficient, and for every cycle-0 slot a later stage still attends, the
Top-K it selected and the KV rows this batch wrote. The attending stage stores
the rows in its own copy of that KV layer, at the same token slots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.srt.configs.glm_loop import GlmLoopLayout, GlmLoopStage
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.models.glm_loop import GlmLoopState

CYCLE_INPUT = "loop_cycle_input"
CYCLE_BETA = "loop_beta"
# [num_incoming_slots, num_tokens, row_bytes / 8], int64 words of the KV rows.
PREFIX_KV = "loop_prefix_kv"


def topk_field(anchor: int) -> str:
    return f"loop_topk_{anchor}"


def cycle0_topk_anchors(config, layout: GlmLoopLayout) -> Dict[int, int]:
    """Cycle-0 slot -> the slot whose Top-K tensor it attends. The first loop
    slot stands for a chain that enters the loop from the prelude."""
    anchors = {}
    anchor = layout.first_cycle_start
    for slot in range(anchor, anchor + layout.loop_layers):
        if not dsa_layer_skips_topk(config, slot):
            anchor = slot
        anchors[slot] = anchor
    return anchors


def _row_words(kv_layers: KVLayerRouter, slot: int) -> torch.Tensor:
    """The layer's KV as ``[token slots, row_bytes / 8]`` int64 words."""
    return kv_layers.layer(slot).key().flatten(1).view(torch.int64)


class LoopHandoff:
    """One stage's side of the loop hand-off; idle when neither of its cuts is
    inside the loop region."""

    def __init__(
        self,
        *,
        layout: GlmLoopLayout,
        stage: GlmLoopStage,
        topk_anchors: Dict[int, int],
    ):
        self._layout = layout
        self._stage = stage
        self._anchors = topk_anchors
        self._receives = stage.receives_cycle
        self._sends = stage.sends_cycle
        # The outgoing slots an earlier stage ran are the tail of the incoming ones.
        self._relayed = tuple(
            slot for slot in stage.outgoing_prefix if slot in stage.incoming_prefix
        )
        self._local = stage.outgoing_prefix[len(self._relayed) :]

    def receive(
        self,
        proxy: PPProxyTensors,
        *,
        state: GlmLoopState,
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
    ) -> PPProxyTensors:
        """Open the received cycle on ``state``, store the borrowed KV rows, and
        return the hand-off the base model's forward reads."""
        if not self._receives:
            return proxy
        tensors = dict(proxy.tensors)
        state.cycle_input = tensors.pop(CYCLE_INPUT)
        state.beta = tensors.pop(CYCLE_BETA)
        state.incoming_kv = tensors.pop(PREFIX_KV)
        incoming = self._stage.incoming_prefix
        topk = {
            anchor: tensors.pop(topk_field(anchor))
            for anchor in self._anchors_of(incoming)
        }
        for slot in incoming:
            state.cycle0_topk[self._layout.loop_offset(slot)] = topk[
                self._anchors[slot]
            ]
        for slot in self._stage.borrowed_prefix:
            _row_words(kv_layers, slot)[loc] = state.incoming_kv[incoming.index(slot)]
        first = self._stage.start
        if self._anchors.get(first, first) != first:
            tensors["topk_indices"] = topk[self._anchors[first]]
        return PPProxyTensors(tensors)

    def send(
        self,
        proxy: PPProxyTensors,
        *,
        state: GlmLoopState,
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
    ) -> None:
        """Add the open cycle and the prefix a later stage attends to ``proxy``."""
        if not self._sends:
            return
        tensors = proxy.tensors
        # The next stage finds it among the cycle-0 Top-K.
        tensors.pop("topk_indices", None)
        tensors[CYCLE_INPUT] = state.cycle_input
        tensors[CYCLE_BETA] = state.beta
        tensors[PREFIX_KV] = self._outgoing_rows(
            incoming_kv=state.incoming_kv, kv_layers=kv_layers, loc=loc
        )
        for slot in self._stage.outgoing_prefix:
            tensors[topk_field(self._anchors[slot])] = state.cycle0_topk[
                self._layout.loop_offset(slot)
            ]

    def dummy_fields(
        self,
        hidden_states: torch.Tensor,
        *,
        kv_layers: KVLayerRouter,
        index_topk: int,
    ) -> Dict[str, torch.Tensor]:
        """Zero loop fields for a warm-up forward, whose generic hand-off has none."""
        if not self._receives:
            return {}
        rows = hidden_states.shape[0]
        incoming = self._stage.incoming_prefix
        # A loop slot's window rows and full-length rows share one layout.
        words = _row_words(kv_layers, self._stage.start).shape[1]
        fields = {
            CYCLE_INPUT: torch.zeros_like(hidden_states),
            CYCLE_BETA: hidden_states.new_zeros((rows, 1)),
            PREFIX_KV: hidden_states.new_zeros(
                (len(incoming), rows, words), dtype=torch.int64
            ),
        }
        for anchor in self._anchors_of(incoming):
            fields[topk_field(anchor)] = hidden_states.new_zeros(
                (rows, index_topk), dtype=torch.int32
            )
        return fields

    def _anchors_of(self, slots: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(dict.fromkeys(self._anchors[slot] for slot in slots))

    def _outgoing_rows(
        self,
        *,
        incoming_kv: Optional[torch.Tensor],
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
    ) -> torch.Tensor:
        # A buffer of its own: the send runs on another stream and must not copy
        # out of one this stream may reuse.
        relayed = len(self._relayed)
        # The last slot of a stage that sends is a loop slot; see dummy_fields.
        words = _row_words(kv_layers, self._stage.end - 1).shape[1]
        rows = torch.empty(
            (relayed + len(self._local), loc.shape[0], words),
            dtype=torch.int64,
            device=loc.device,
        )
        if relayed:
            rows[:relayed] = incoming_kv[-relayed:]
        for out, slot in zip(rows[relayed:], self._local):
            torch.index_select(_row_words(kv_layers, slot), 0, loc, out=out)
        return rows
