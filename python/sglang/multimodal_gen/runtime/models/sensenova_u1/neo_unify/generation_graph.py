# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)

generation_graph = ContextVar("sensenova_generation_graph", default=None)


def write_generation_kv(layer, key, value):
    start = layer.flash_prefix_len
    end = start + key.shape[1]
    layer.flash_k_cache[:, start:end].copy_(key)
    layer.flash_v_cache[:, start:end].copy_(value)
    return layer.flash_k_cache[:, :end], layer.flash_v_cache[:, :end]


class _GenerationStack(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # The break reads the current request and CFG branch on every replay.
        self.cache = ContextVar("sensenova_generation_cache")

    @eager_on_graph(
        output_factory=lambda self, q, k, v, index, scale: torch.empty_like(
            q.transpose(1, 2), memory_format=torch.contiguous_format
        )
    )
    def attend(self, q, k, v, index, scale):
        from .modeling_qwen3 import _flash_or_sdpa

        layer = self.cache.get().layers[index]
        q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (q, k, v))
        k, v = write_generation_kv(layer, k, v)
        return _flash_or_sdpa(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
            attention_mask=None,
            actual_seq_lengths_kv=layer.flash_actual_seq_lengths_kv,
            kv_padding_size=layer.flash_kv_padding_size,
            input_layout="BSND",
        )

    def forward(self, hidden_states, indexes):
        for layer in self.model.layers[: self.model.config.num_hidden_layers]:
            hidden_states = layer.forward_gen(
                hidden_states,
                None,
                False,
                True,
                indexes=indexes,
                attention_mask=None,
                use_cache=True,
                update_cache=False,
                graph_attention=self.attend,
            )
        return hidden_states


class _Prefix(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, indexes, attention_mask):
        out = self.model(
            input_ids=input_ids,
            indexes=indexes,
            attention_mask=attention_mask,
            use_cache=True,
        )
        if not is_in_breakable_cuda_graph():
            return out.last_hidden_state, out.past_key_values

        # Let the runner clone the tensors before the next replay. The mutable
        # request cache and its flash buffers must stay outside the graph.
        states = tuple(
            (layer.keys, layer.values) for layer in out.past_key_values.layers
        )
        return out.last_hidden_state, states


class GenerationGraph(BaseBreakableCudaGraphRunner):
    def __init__(self, model):
        super().__init__(_GenerationStack(model), next(model.parameters()).device)
        attn = model.layers[0].self_attn
        self.supports_prefix = not model.has_sliding_layers and all(
            rope.rope_type in (None, "default")
            for rope in (attn.rotary_emb, attn.rotary_emb_hw)
        )
        self.prefix = BaseBreakableCudaGraphRunner(_Prefix(model), self.device)

    def reset(self, *, disabled_reason=None):
        self.prefix.reset(disabled_reason=disabled_reason)
        super().reset(disabled_reason=disabled_reason)

    def prefill(self, input_ids, indexes, attention_mask, warmup):
        inputs = dict(
            input_ids=input_ids, indexes=indexes, attention_mask=attention_mask
        )
        if warmup:
            self.prefix.capture(**inputs)
        hidden, states = self.prefix(**inputs)
        if isinstance(states, DynamicCache):
            return states, hidden

        cache = DynamicCache(config=self.transformer.model.config)
        for i, (key, value) in enumerate(states):
            cache.update(key, value, i)
        return cache, hidden

    def predict(self, hidden_states, indexes, cache, warmup):
        inputs = dict(hidden_states=hidden_states, indexes=indexes)
        token = self.transformer.cache.set(cache)
        try:
            if warmup:
                self.capture(**inputs)
            return self(**inputs)
        finally:
            self.transformer.cache.reset(token)
