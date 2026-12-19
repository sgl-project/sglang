# Copyright 2025-2026 SGLang Team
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
"""Ouro (Looped Language Model) configuration."""

from typing import ClassVar

from transformers.configuration_utils import PretrainedConfig

_VALID_LAYER_TYPES = frozenset({"full_attention", "sliding_attention"})


class OuroConfig(PretrainedConfig):
    """Configuration class for ByteDance Ouro looped language models."""

    model_type = "ouro"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        num_key_value_heads: int | None = None,
        head_dim: int | None = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 65536,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 0,
        eos_token_id: int | list[int] | None = 0,
        tie_word_embeddings: bool = False,
        rope_theta: float = 1000000.0,
        rope_scaling: dict | None = None,
        rope_parameters: dict | None = None,
        use_sliding_window: bool = False,
        sliding_window: int | None = 4096,
        max_window_layers: int = 24,
        layer_types: list[str] | None = None,
        attention_dropout: float = 0.0,
        total_ut_steps: int = 4,
        early_exit_threshold: float | None = 1.0,
        early_exit_step: int | None = None,
        **kwargs,
    ) -> None:
        if total_ut_steps < 1:
            raise ValueError(
                f"OuroConfig requires total_ut_steps >= 1, got {total_ut_steps}."
            )
        if early_exit_step is not None and not (0 <= early_exit_step < total_ut_steps):
            raise ValueError(
                f"OuroConfig requires 0 <= early_exit_step < total_ut_steps "
                f"({total_ut_steps}), got {early_exit_step}."
            )

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.head_dim = (
            head_dim if head_dim is not None else hidden_size // num_attention_heads
        )
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_dropout = attention_dropout

        # Normalize rope_scaling / rope_parameters across transformers v4 and v5.
        parameters = dict(
            (rope_scaling or {}) if rope_parameters is None else rope_parameters
        )
        legacy_type = parameters.pop("type", "default")
        parameters.setdefault("rope_type", legacy_type)
        parameters.setdefault("rope_theta", rope_theta)
        self.rope_parameters = parameters
        self.rope_theta = parameters["rope_theta"]

        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.max_window_layers = max_window_layers

        if layer_types is None:
            layer_types = [
                (
                    "sliding_attention"
                    if self.sliding_window is not None and i >= self.max_window_layers
                    else "full_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        else:
            layer_types = list(layer_types)
            if len(layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(layer_types)}) must match "
                    f"num_hidden_layers ({self.num_hidden_layers})."
                )
            invalid = set(layer_types) - _VALID_LAYER_TYPES
            if invalid:
                raise ValueError(
                    f"Unsupported Ouro layer_types: {sorted(invalid)}. "
                    f"Expected subset of {sorted(_VALID_LAYER_TYPES)}."
                )
        self.layer_types = layer_types

        self.total_ut_steps = total_ut_steps
        self.early_exit_threshold = early_exit_threshold
        self.early_exit_step = early_exit_step

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["OuroConfig"]
