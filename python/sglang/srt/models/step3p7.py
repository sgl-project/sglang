from array import array
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN

from sglang.srt.configs.step3p7 import Step3p7Config
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.step3_vl import embed_step3_image_items
from sglang.srt.models.step3_vl_10b import PerceptionEncoder
from sglang.srt.models.step3p5 import Step3p5ForCausalLM
from sglang.srt.multimodal.modality import Modality


def build_step_vision_modules(
    config: Step3p7Config, prefix: str = ""
) -> Tuple[PerceptionEncoder, ColumnParallelLinear]:
    vision_model = PerceptionEncoder(
        config.vision_config,
        ACT2FN[config.vision_config.hidden_act],
        quant_config=None,
        prefix=add_prefix("vision_model", prefix),
    )
    vit_large_projector = ColumnParallelLinear(
        config.vision_config.width * 4,
        config.text_config.hidden_size,
        bias=config.projector_bias,
        gather_output=True,
        quant_config=None,
        prefix=add_prefix("vit_large_projector", prefix),
    )
    return vision_model, vit_large_projector


def is_step3p7_vision_weight(name: str) -> bool:
    return "vision_model" in name or "vit_large_projector" in name


def step3p7_vision_weight_name(name: str) -> str:
    if name.startswith("model."):
        name = name[len("model.") :]
    name = name.replace(r".attn.in_proj_weight", r".attn.qkv_proj.weight")
    name = name.replace(r".attn.in_proj_bias", r".attn.qkv_proj.bias")
    name = name.replace(r".attn.out_proj.bias", r".attn.proj.bias")
    name = name.replace(r".attn.out_proj.weight", r".attn.proj.weight")
    name = name.replace(".mlp.c_fc", ".mlp.fc1")
    name = name.replace(".mlp.c_proj", ".mlp.fc2")
    return name


class Step3p7ForConditionalGeneration(nn.Module):
    # NVFP4 checkpoints (e.g. huangyu-nv/step3p7-nvfp4-moe-only-kvfp8) use
    # "model.language_model." prefix, while sglang parameters are named
    # "language_model.model.". This mapper remaps the quantization ignore
    # patterns so that is_layer_skipped works correctly.
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
            "model.vision_model": "vision_model",
            "model.vit_large_projector": "vit_large_projector",
        }
    )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return Step3p5ForCausalLM.get_model_config_for_expert_location(
            config.text_config
        )

    def __init__(
        self,
        config: Step3p7Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config

        self.vision_model, self.vit_large_projector = build_step_vision_modules(
            config, prefix=prefix
        )
        self.language_model = Step3p5ForCausalLM(
            config=config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )

    def _get_vision_model_output(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.vision_model(input_tensor)

    @property
    def device(self) -> torch.device:
        return self.vit_large_projector.weight.device

    def _process_image_features(self, image_features: torch.Tensor) -> torch.Tensor:
        image_features, _ = self.vit_large_projector(image_features)
        return image_features

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return embed_step3_image_items(
            items,
            dtype=self.vision_model.dtype,
            device=self.device,
            encode=lambda pixels: self._process_image_features(
                self._get_vision_model_output(pixels)
            ),
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
    ):
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={
                Modality.IMAGE: self.get_image_feature,
            },
            positions=positions,
        )
        return hidden_states

    def get_embed_and_head(self):
        return self.language_model.get_embed_and_head()

    def set_embed_and_head(self, embed, head):
        self.language_model.set_embed_and_head(embed, head)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        weights = list(weights)

        vision_weights = []
        language_weights = []

        for name, loaded_weight in weights:
            # NVFP4 checkpoints use "model.language_model." prefix for
            # language weights and "model.vision_model." for vision weights,
            # while FP8 checkpoints use "model." and "vision_model." directly.
            name = name.replace("language_model.", "", 1)

            if is_step3p7_vision_weight(name):
                vision_weights.append((step3p7_vision_weight_name(name), loaded_weight))
            else:
                language_weights.append((name, loaded_weight))

        # Load vision tower weights
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in vision_weights:
            if name not in params_dict:
                raise ValueError(f"Weight {name} not found in params_dict")
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)

        # Load language model weights
        if language_weights:
            self.language_model.load_weights(language_weights)

    def post_load_weights(self) -> None:
        self.language_model.post_load_weights()


EntryClass = Step3p7ForConditionalGeneration
