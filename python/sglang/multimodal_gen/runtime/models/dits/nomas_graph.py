# SPDX-License-Identifier: Apache-2.0
"""Capture Nomas predictions while reading the current event mask and history at graph breaks."""

from contextvars import ContextVar

import torch
from torch import nn

from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.models.dits.nomas import NomasSegmentContext
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)


class _SegmentPrediction(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.empty_cache = model.allocate_cache(0)
        self.layer_indices = {
            id(layer): i for i, layer in enumerate(self.empty_cache.layers)
        }
        self.attention = ContextVar("nomas_offline_attention")

    def attend(self, q, k, v, layer_cache, valid_length):
        # Only the layer number is bound at capture. The request owns its K/V.
        return self._attend(q, k, v, self.layer_indices[id(layer_cache)])

    @eager_on_graph(
        output_factory=lambda self, q, k, v, *_: torch.empty_like(
            q.transpose(1, 2), memory_format=torch.contiguous_format
        ).transpose(1, 2)
    )
    def _attend(self, q, k, v, layer_index):
        attention, cache = self.attention.get()
        if cache.valid_length:
            return attention(q, k, v, cache.layers[layer_index], cache.valid_length)
        return attention(q, k, v)

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        text_mask,
        rope,
        camera_embedding,
        camera_has_mask,
    ):
        context = NomasSegmentContext(
            self.attend, rope, tuple(hidden_states.shape[2:]), 0, 0
        )
        return self.model.predict(
            hidden_states,
            timestep,
            encoder_hidden_states,
            text_mask,
            camera_embedding=camera_embedding,
            camera_has_mask=camera_has_mask,
            cache=self.empty_cache,
            _context=context,
        )[0]


class NomasGraphRunner(BaseBreakableCudaGraphRunner):
    def __init__(self, model):
        super().__init__(_SegmentPrediction(model), model.device)

    def predict(
        self, hidden_states, timestep, condition, context, *, warmup, cache=None
    ):
        inputs = dict(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=condition.text_states,
            text_mask=condition.text_mask,
            rope=context.rope,
            camera_embedding=condition.camera_embedding,
            camera_has_mask=condition.camera_has_mask,
        )
        if cache is None:
            cache = self.transformer.empty_cache
        if (
            context.shape != tuple(hidden_states.shape[2:])
            or context.history_length != cache.valid_length
            or context.frame_offset != cache.frame_offset
        ):
            raise ValueError("stale Nomas segment context; rebuild after cache changes")
        token = self.transformer.attention.set((context.attention, cache))
        try:
            if warmup:
                self.capture(**inputs)
            return self(**inputs)
        finally:
            self.transformer.attention.reset(token)
