# SPDX-License-Identifier: Apache-2.0
"""SigLIP vision tower as a diffusion image encoder, on SRT's implementation."""

from functools import partial
from typing import Iterable

import torch
from transformers import SiglipVisionConfig

from sglang.multimodal_gen.configs.models.encoders import (
    BaseEncoderOutput,
    ImageEncoderConfig,
)
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.loader.weight_utils import default_weight_loader
from sglang.multimodal_gen.runtime.models.encoders.base import ImageEncoder
from sglang.srt.models.siglip import SiglipVisionModel

_QKV_SHARDS = {".q_proj.": "q", ".k_proj.": "k", ".v_proj.": "v"}


class SiglipVisionEncoder(ImageEncoder):
    """Last hidden state (after the post layer norm) of ``SiglipVisionModel``."""

    _aliases = ["SiglipVisionModel"]
    layer_names = ["model.vision_model.encoder.layers"]

    def __init__(self, config: ImageEncoderConfig) -> None:
        super().__init__(config)
        # The loader copied the checkpoint config's fields onto arch_config.
        vision_config = SiglipVisionConfig()
        for key, default in list(vision_config.__dict__.items()):
            vision_config.__dict__[key] = getattr(config.arch_config, key, default)
        self.model = SiglipVisionModel(
            vision_config,
            act_layer=partial(get_act_fn, vision_config.hidden_act),
            qkv_backend="sdpa",
            use_data_parallel=True,
        )

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> BaseEncoderOutput:
        return BaseEncoderOutput(last_hidden_state=self.model(pixel_values))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # the attention-pooling head is not part of the conditioning
            if name.startswith("vision_model.head."):
                continue
            name = f"model.{name}".replace(".self_attn.out_proj.", ".self_attn.proj.")
            shard_id = None
            for proj, shard in _QKV_SHARDS.items():
                if f".self_attn{proj}" in name:
                    name = name.replace(f".self_attn{proj}", ".self_attn.qkv_proj.")
                    shard_id = shard
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            loaded_weight = loaded_weight.to(param.dtype)
            if shard_id is None:
                weight_loader(param, loaded_weight)
            else:
                weight_loader(param, loaded_weight, shard_id)
            loaded_params.add(name)
        return loaded_params


EntryClass = SiglipVisionEncoder
