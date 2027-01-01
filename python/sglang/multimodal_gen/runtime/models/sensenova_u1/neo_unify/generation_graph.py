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


def supports_generation_cache(cache, num_layers, image_tokens):
    return (
        cache is not None
        and len(cache.layers) == num_layers
        and all(
            getattr(layer, "flash_cache_layout", None) in ("BSND", "BNSD")
            and layer.flash_k_cache is not None
            and layer.flash_v_cache is not None
            and layer.flash_total_len == layer.flash_prefix_len + image_tokens
            for layer in cache.layers
        )
    )


def write_generation_kv(layer, key, value):
    start = layer.flash_prefix_len
    end = start + key.shape[1]
    layer.flash_k_cache[:, start:end].copy_(key)
    layer.flash_v_cache[:, start:end].copy_(value)
    return layer.flash_k_cache[:, :end], layer.flash_v_cache[:, :end]


def write_generation_kv_bnsd(layer, key, value):
    start = layer.flash_prefix_len
    end = start + key.shape[2]
    layer.flash_k_cache[:, :, start:end].copy_(key)
    layer.flash_v_cache[:, :, start:end].copy_(value)
    return layer.flash_k_cache[:, :, :end], layer.flash_v_cache[:, :, :end]


class _GenerationStack(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # The break reads the current request and CFG branch on every replay.
        self.cache = ContextVar("sensenova_generation_cache")

    @eager_on_graph(
        output_factory=lambda self, q, k, v, index, scale: torch.empty_like(
            q.transpose(1, 2), memory_format=torch.contiguous_format
        ),
        pass_output=True,
    )
    def attend(self, q, k, v, index, scale, out=None):
        cache = self.cache.get()
        if isinstance(cache, tuple):
            # The two CFG prefixes can have different lengths. Never pad one
            # to the other or bake either request's cache into a graph.
            return torch.cat(
                [
                    self._attend(qb, kb, vb, branch.layers[index], scale)
                    for branch, qb, kb, vb in zip(
                        cache, q.chunk(2), k.chunk(2), v.chunk(2)
                    )
                ],
                out=out,
            )
        return self._attend(q, k, v, cache.layers[index], scale)

    @staticmethod
    def _attend(q, k, v, layer, scale):
        from .modeling_qwen3 import _flash_or_sdpa

        if getattr(layer, "flash_cache_layout", "BSND") == "BNSD":
            k, v = write_generation_kv_bnsd(layer, k, v)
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
                input_layout="BNSD",
            )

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

    def forward(self, hidden_states, indexes, negative_indexes=None):
        paired_cfg = negative_indexes is not None
        if paired_cfg:
            batch = hidden_states.shape[0]
            hidden_states = torch.cat((hidden_states, hidden_states))
            # A merged pair has two positive position tables but shares
            # one negative table. Keep the same branch order as the caches.
            indexes = torch.cat(
                (indexes.expand(batch, -1, -1), negative_indexes.expand(batch, -1, -1))
            )
        layers = self.model.layers[: self.model.config.num_hidden_layers]
        from .modeling_qwen3 import _precompute_3d_rope

        precomputed_rope = (
            _precompute_3d_rope(layers[0].self_attn, hidden_states, indexes)
            if layers
            else None
        )
        residual = None
        for layer in layers:
            hidden_states, residual = layer.forward_gen_residual(
                hidden_states,
                residual,
                indexes=indexes,
                attention_mask=None,
                use_cache=True,
                update_cache=False,
                graph_attention=self.attend,
                paired_cfg=paired_cfg,
                precomputed_rope=precomputed_rope,
            )
        return hidden_states if residual is None else (residual + hidden_states)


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

    def predict_cfg(self, hidden_states, indexes, negative_indexes, caches, warmup):
        """Run both guidance branches together only on a warmed high-quality graph."""
        if (
            self._disabled_reason is not None
            or hidden_states.shape[0] not in (1, 2)
            or not isinstance(caches, tuple)
            or len(caches) != 2
        ):
            return None
        if not all(
            supports_generation_cache(
                cache, len(self.transformer.model.layers), hidden_states.shape[1]
            )
            and cache.layers[0].flash_k_cache.shape[0] == hidden_states.shape[0]
            for cache in caches
        ):
            return None
        # A second position tensor distinguishes this from ordinary B1/B2
        # generation even when the two prompts have equal lengths.
        inputs = dict(
            hidden_states=hidden_states,
            indexes=indexes,
            negative_indexes=negative_indexes,
        )
        token = self.transformer.cache.set(caches)
        try:
            if warmup and not self.capture(**inputs):
                return None
            # A miss must use the two original predictions. The base runner
            # would otherwise execute the paired stack eagerly.
            entry = self.entries.get(self._signature(inputs))
            if entry is None:
                return None
            return self.replay(entry, inputs).chunk(2)
        finally:
            self.transformer.cache.reset(token)
