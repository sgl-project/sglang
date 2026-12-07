# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Granite Docling (IBM) configuration.

Vendored from transformers >= 5.23 (``transformers.models.granite_docling``)
because the pinned transformers release predates this model type. Keep the
attribute names and defaults in sync with the upstream config classes.
"""

from typing import Optional, Union

from transformers import GraniteConfig, PretrainedConfig


class GraniteDoclingVisionConfig(PretrainedConfig):
    """SigLIP-style vision encoder over 512x512 page tiles + connector."""

    model_type = "granite_docling_vision"

    def __init__(
        self,
        hidden_size: int = 768,
        intermediate_size: int = 3072,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        num_channels: int = 3,
        image_size: Union[int, list, tuple] = 512,
        patch_size: Union[int, list, tuple] = 16,
        hidden_act: str = "gelu_pytorch_tanh",
        layer_norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        out_hidden_size: int = 1024,
        scale_factor: int = 4,
        deepstack_visual_indexes: Optional[list] = None,
        use_fine_route: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.out_hidden_size = out_hidden_size
        self.scale_factor = scale_factor
        self.deepstack_visual_indexes = (
            deepstack_visual_indexes
            if deepstack_visual_indexes is not None
            else [3, 7, 10]
        )
        self.use_fine_route = use_fine_route


class GraniteDoclingTextConfig(GraniteConfig):
    """Granite decoder used by Granite Docling.

    Subclasses the upstream Granite config so all MUP multipliers
    (``embedding_multiplier``, ``attention_multiplier``,
    ``residual_multiplier``, ``logits_scaling``) keep their Granite semantics.
    """

    model_type = "granite_docling_text"


class GraniteDoclingConfig(PretrainedConfig):
    """Root config: vision encoder + Granite decoder + image token glue."""

    model_type = "granite_docling"
    sub_configs = {
        "text_config": GraniteDoclingTextConfig,
        "vision_config": GraniteDoclingVisionConfig,
    }

    def __init__(
        self,
        text_config: Optional[Union[dict, GraniteDoclingTextConfig]] = None,
        vision_config: Optional[Union[dict, GraniteDoclingVisionConfig]] = None,
        image_token_id: int = 100337,
        density_router_hidden_size: Optional[int] = None,
        density_router_threshold: float = 0.4,
        density_router_loss_weight: float = 0.1,
        use_cache: bool = True,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = GraniteDoclingTextConfig(**text_config)
        if isinstance(vision_config, dict):
            vision_config = GraniteDoclingVisionConfig(**vision_config)
        self.text_config = text_config
        self.vision_config = vision_config
        self.image_token_id = image_token_id
        self.density_router_hidden_size = density_router_hidden_size
        self.density_router_threshold = density_router_threshold
        self.density_router_loss_weight = density_router_loss_weight
        self.use_cache = use_cache
        super().__init__(**kwargs)

    def get_text_config(self, decoder: bool = True) -> GraniteDoclingTextConfig:
        return self.text_config


__all__ = [
    "GraniteDoclingConfig",
    "GraniteDoclingTextConfig",
    "GraniteDoclingVisionConfig",
]
