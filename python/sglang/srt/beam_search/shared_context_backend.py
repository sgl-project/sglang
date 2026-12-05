# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FlashInfer backend that routes all-beam decode batches to shared-context
attention; every other batch runs the parent unchanged."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.beam_search import shared_context_attention
from sglang.srt.layers.attention.flashinfer_backend import (
    DecodeMetadata,
    FlashInferAttnBackend,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


def flashinfer_backend_cls(model_runner: ModelRunner) -> type[FlashInferAttnBackend]:
    if shared_context_attention.enabled(model_runner):
        return BeamSharedContextFlashInferAttnBackend
    return FlashInferAttnBackend


class BeamSharedContextFlashInferAttnBackend(FlashInferAttnBackend):
    def __init__(self, model_runner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        shared_context_attention.supports_shared_context(model_runner)
        self.shared_context_kernel = shared_context_attention.resolve_attention_kernel(
            model_runner
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if not shared_context_attention.has_shared_context(forward_batch):
            return super().init_forward_metadata(forward_batch)
        self.forward_metadata = DecodeMetadata([])

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
    ):
        if (
            not shared_context_attention.has_shared_context(forward_batch)
            or layer.is_cross_attention
        ):
            return super().forward_decode(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache
            )

        if k is not None:
            assert v is not None
            if save_kv_cache:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_layer(forward_batch, layer),
                    k,
                    v,
                    *self._kv_write_scales(layer),
                )

        k_buffer, v_buffer = self.kv_layers.read(layer.layer_id).kv()
        return shared_context_attention.forward(
            q=q,
            layer=layer,
            forward_batch=forward_batch,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            shared_context_kernel=self.shared_context_kernel,
        )
