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
"""Wan breakable CUDA/NPU graph (BCG) prompt handling."""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)

_DEFAULT_PROMPT_LENGTH = 512


def is_wan_transformer(current_model: Any, call_kwargs: dict) -> bool:
    encoder_hidden_states = bcg_utils.first_tensor(
        call_kwargs.get("encoder_hidden_states")
    )
    return (
        bcg_utils.transformer_class_name_matches(current_model, "wan")
        and torch.is_tensor(encoder_hidden_states)
        and encoder_hidden_states.dim() >= 2
        and encoder_hidden_states.shape[1] == _DEFAULT_PROMPT_LENGTH
    )


def keep_wan_prompt_shape(
    call_kwargs: dict, current_model: Any, buckets: tuple[int, ...]
) -> dict:
    """Keep Wan's fixed 512-token UMT5 prompt shape unchanged.

    Wan's ``t5_postprocess_text`` pads every prompt embedding and mask to 512
    tokens. Letting warmup force-pad to 1024 captures an unreachable graph
    signature and emits false bucket-overflow warnings during serving.
    """
    return call_kwargs


bcg_utils.register_prompt_padder(is_wan_transformer, keep_wan_prompt_shape)
