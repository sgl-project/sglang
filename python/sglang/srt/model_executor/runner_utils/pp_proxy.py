# Copyright 2023-2026 SGLang Team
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
from __future__ import annotations

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors


def pack_mm_input_embeds(*, output, batch: ForwardBatch):
    if (
        not isinstance(output, PPProxyTensors)
        or batch.mm_input_embeds is None
        or batch.spec_algorithm is None
        or not batch.spec_algorithm.is_eagle()
        or not batch.forward_mode.is_extend_without_speculative()
    ):
        return output
    return PPProxyTensors({**output.tensors, "mm_input_embeds": batch.mm_input_embeds})


def unpack_mm_input_embeds(
    proxy: PPProxyTensors | None,
) -> tuple[PPProxyTensors, torch.Tensor] | None:
    if proxy is None or "mm_input_embeds" not in proxy.tensors:
        return None
    tensors = proxy.tensors.copy()
    embeds = tensors.pop("mm_input_embeds")
    return PPProxyTensors(tensors), embeds
