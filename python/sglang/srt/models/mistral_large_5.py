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
"""Mistral 5 (NemoChonk): the Nemotron Shortcut text stack and MTP head with
the Mistral-native Pixtral vision encoder, loaded from Mistral-native
checkpoints (``consolidated-*.safetensors``).

The checkpoint's names are mapped onto the Nemotron Shortcut module tree. Its
GDP projections are head-major ([heads, householder, dim]) and are reordered
into the fused ``in_proj`` / ``conv1d`` rows (householder slot major). MXFP8
trunk modules arrive as BF16 weights with power-of-two block-32 scales and are
quantized to E4M3 here.
"""

from __future__ import annotations

import logging
from array import array
from collections.abc import Iterable
from dataclasses import fields
from typing import List, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.mistral_large_5 import (
    TEXT_PREFIX,
    map_block_tensor,
    mistral_large_5_layer_index,
)
from sglang.srt.configs.nemotron_shortcut import gdp_key_dim, gdp_value_dim
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutModel,
    _check_parallel_layout,
    gdp_head_sharded_params,
    load_nemotron_shortcut_weight,
    nemotron_shortcut_expert_params_mapping,
    warn_unloaded_params,
)
from sglang.srt.models.nemotron_shortcut_mtp import NemotronShortcutMTPLayer
from sglang.srt.models.pixtral import (
    PATCH_MERGE,
    PatchMerger,
    VisionEncoderArgs,
    VisionLanguageAdapter,
    VisionTransformer,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_MTP_NAMES = {
    "mtp_norm_e.weight": "mtp.enorm.weight",
    "mtp_norm_h.weight": "mtp.hnorm.weight",
    "mtp_linear.weight": "mtp.eh_proj.weight",
    "mtp_norm.weight": "mtp.final_layernorm.weight",
}
_MTP_LAYER = "mtp_layers.0."
_QSCALE = ".qscale_weight"
# GDP mixer tensors the loader fuses: in_proj rows and conv1d channels.
_GDP_IN_PROJ = ("wo_gate", "wv", "wk", "wq", "w_beta", "w_decay")
_GDP_CONV = ("v_conv1d", "k_conv1d", "q_conv1d")
_GDP_DIRECT = {
    "decay.A_log": "A_log",
    "decay.dt_bias": "dt_bias",
    "o_norm.weight": "norm.weight",
    "wo.weight": "out_proj.weight",
}


# ---------------------------------------------------------------------------
# Weight conversion
# ---------------------------------------------------------------------------


def quantize_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A BF16 [out, in] weight and its FP32 power-of-two [out, in / 32] block
    scales as an E4M3 weight and UE8M0 (uint8) scales."""
    device = torch.cuda.current_device()
    weight = weight.to(device)
    scale = scale.to(device, torch.float32)
    rows, blocks = scale.shape
    scaled = weight.float().view(rows, blocks, -1) / scale.unsqueeze(-1)
    finfo = torch.finfo(torch.float8_e4m3fn)
    qweight = scaled.clamp(finfo.min, finfo.max).view_as(weight).to(torch.float8_e4m3fn)
    exponents = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return qweight, exponents


def _householder_major(weight: torch.Tensor, heads: int, householder: int):
    """[heads * householder * d, ...] -> [householder * heads * d, ...]."""
    rest = weight.shape[1:]
    return (
        weight.reshape(heads, householder, -1, *rest)
        .transpose(0, 1)
        .reshape(weight.shape)
    )


def gdp_fused_weights(
    parts: dict[str, torch.Tensor], config: PretrainedConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """The full-size ``in_proj`` weight, rows [z, V_0..V_n-1, K_0..K_n-1, Q,
    b_0..b_n-1, a], and ``conv1d`` weight, channels [V slots, K slots, Q], of
    one GDP mixer from its Mistral tensors."""
    heads, n = config.gdp_num_heads, config.gdp_num_householder
    in_proj = torch.cat(
        [
            parts["wo_gate"],
            _householder_major(parts["wv"], heads, n),
            _householder_major(parts["wk"], heads, n),
            parts["wq"],
            _householder_major(parts["w_beta"], heads, n),
            parts["w_decay"],
        ]
    )
    conv = torch.cat(
        [
            _householder_major(parts["v_conv1d"], heads, n),
            _householder_major(parts["k_conv1d"], heads, n),
            parts["q_conv1d"],
        ]
    )
    expected_conv = n * gdp_value_dim(config) + (n + 1) * gdp_key_dim(config)
    assert conv.shape[0] == expected_conv, (conv.shape, expected_conv)
    return in_proj, conv.unsqueeze(1)


class MistralLarge5WeightMapper:
    """Maps a stream of Mistral checkpoint tensors to (SGLang name, tensor):
    MXFP8 weight/scale pairs are quantized once both have arrived, and a GDP
    mixer's projections and convolutions are fused once all have arrived."""

    def __init__(self, config: PretrainedConfig, quant_config, *, mtp: bool):
        self.config = config
        self.quant_config = quant_config
        self.mtp = mtp
        self.layer_index = mistral_large_5_layer_index(config)
        self.pending_mxfp8: dict[str, dict[str, torch.Tensor]] = {}
        self.pending_gdp: dict[int, dict[str, torch.Tensor]] = {}

    def map(self, name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        if name.endswith(_QSCALE):
            module = name.removesuffix(_QSCALE)
            if self._map_name(module + ".weight") is None:
                return []
            return self._pair_mxfp8(module, "scale", tensor)
        mapped = self._map_name(name)
        if mapped is None:
            return []
        if isinstance(mapped, tuple):
            layer_id, part = mapped
            return self._gdp_part(layer_id, part, tensor)
        if mapped.endswith(".weight") and self._is_mxfp8(mapped):
            return self._pair_mxfp8(name.removesuffix(".weight"), "weight", tensor)
        return [(mapped, tensor)]

    def finish(self) -> None:
        if self.pending_mxfp8 or self.pending_gdp:
            raise ValueError(
                "Mistral 5 checkpoint is missing tensors: MXFP8 "
                f"{sorted(self.pending_mxfp8)[:4]}, GDP layers "
                f"{sorted(self.pending_gdp)[:4]}"
            )

    def _is_mxfp8(self, sglang_weight: str) -> bool:
        return self.quant_config is not None and self.quant_config.is_mxfp8_module(
            sglang_weight.removesuffix(".weight")
        )

    def _map_name(self, name: str):
        """SGLang name; (layer id, part) for a fused GDP tensor; None to skip."""
        if self.mtp:
            return self._map_mtp_name(name)
        if name.startswith(("mtp_", "mtp_layers.")):
            return None
        if name == "tok_embeddings.weight":
            return f"{TEXT_PREFIX}embed_tokens.weight"
        if name == "norm.weight":
            return f"{TEXT_PREFIX}norm.weight"
        if name == "output.weight":
            return "lm_head.weight"
        if name == "wide_residual_readout.read_logit":
            return f"{TEXT_PREFIX}residual_readout.logit"
        layer, _, tail = name.removeprefix("layers.").partition(".")
        layer_id = self.layer_index[int(layer)]
        layer_type = self.config.layer_types[layer_id]
        mapped = map_block_tensor(tail, layer_type)
        if mapped is None:
            return self._map_gdp(layer_id, tail.removeprefix("attention."))
        return f"{TEXT_PREFIX}layers.{layer_id}.{mapped}"

    def _map_mtp_name(self, name: str):
        if name in _MTP_NAMES:
            return _MTP_NAMES[name]
        if not name.startswith(_MTP_LAYER):
            return None
        tail = name.removeprefix(_MTP_LAYER)
        return f"mtp.block.{map_block_tensor(tail, 'shortcut_moe_attn')}"

    def _map_gdp(self, layer_id: int, tail: str):
        mixer = f"{TEXT_PREFIX}layers.{layer_id}.mixer."
        if tail in _GDP_DIRECT:
            return mixer + _GDP_DIRECT[tail]
        part = tail.removesuffix(".weight")
        if part in _GDP_IN_PROJ or part in _GDP_CONV:
            return (layer_id, part)
        raise KeyError(f"Unexpected Mistral 5 GDP tensor: {tail}")

    def _gdp_part(self, layer_id: int, part: str, tensor: torch.Tensor):
        parts = self.pending_gdp.setdefault(layer_id, {})
        parts[part] = tensor
        if len(parts) < len(_GDP_IN_PROJ) + len(_GDP_CONV):
            return []
        del self.pending_gdp[layer_id]
        in_proj, conv = gdp_fused_weights(parts, self.config)
        mixer = f"{TEXT_PREFIX}layers.{layer_id}.mixer."
        return [(mixer + "in_proj.weight", in_proj), (mixer + "conv1d.weight", conv)]

    def _pair_mxfp8(self, module: str, kind: str, tensor: torch.Tensor):
        pair = self.pending_mxfp8.setdefault(module, {})
        pair[kind] = tensor
        if len(pair) < 2:
            return []
        del self.pending_mxfp8[module]
        mapped = self._map_name(module + ".weight")
        qweight, scale = quantize_mxfp8(pair["weight"], pair["scale"])
        return [
            (mapped, qweight),
            (mapped.removesuffix("weight") + "weight_scale", scale),
        ]


# ---------------------------------------------------------------------------
# Vision
# ---------------------------------------------------------------------------


def _vision_encoder_args(vision_config: PretrainedConfig) -> VisionEncoderArgs:
    config = vision_config.to_dict()
    if config.get("rope_parameters"):
        config["rope_theta"] = config["rope_parameters"]["rope_theta"]
    names = {field.name for field in fields(VisionEncoderArgs)}
    return VisionEncoderArgs(**{k: v for k, v in config.items() if k in names})


class MistralLarge5Vision(nn.Module):
    """Pixtral encoder, pre-projector RMSNorm, 2x2 patch merger and the
    two-layer GELU adapter, under the checkpoint's top-level names."""

    def __init__(self, vision_config: PretrainedConfig, text_hidden: int):
        super().__init__()
        self.args = _vision_encoder_args(vision_config)
        if (
            self.args.mm_projector_id != PATCH_MERGE
            or not self.args.add_pre_mm_projector_layer_norm
        ):
            raise NotImplementedError(
                f"Unsupported Mistral 5 vision projector: {self.args}"
            )
        self.vision_encoder = VisionTransformer(self.args)
        self.pre_mm_projector_norm = RMSNorm(self.args.hidden_size, eps=1e-5)
        self.patch_merger = PatchMerger(
            vision_encoder_dim=self.args.hidden_size,
            spatial_merge_size=self.args.spatial_merge_size,
            use_mlp_bias=False,
        )
        tanh = vision_config.projector_gelu_tanh_approximate
        self.vision_language_adapter = VisionLanguageAdapter(
            self.args, dim=text_hidden, gelu_approximate="tanh" if tanh else "none"
        )

    def forward(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        images = [item.feature for item in items]
        features = self.vision_encoder(images)
        features = self.pre_mm_projector_norm(features.view(-1, features.shape[-1]))
        patch = self.args.patch_size
        grids = [
            (image.shape[-2] // patch, image.shape[-1] // patch)
            for image in images
            for _ in range(image.shape[0])
        ]
        features = self.patch_merger(features, image_sizes=grids)
        return self.vision_language_adapter(features)


# ---------------------------------------------------------------------------
# Target model
# ---------------------------------------------------------------------------


class MistralLarge5ForConditionalGeneration(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.model = NemotronShortcutModel(
            text_config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.has_vision = config.vision_config is not None
        if self.has_vision:
            # The vision tower runs unsharded, outside the quantized trunk.
            self.vision = MistralLarge5Vision(
                config.vision_config, text_config.hidden_size
            )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return self.vision(items)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        _load_mistral_large_5_weights(
            self,
            weights,
            params_dict=params_dict,
            mapper=MistralLarge5WeightMapper(
                self.text_config, self.quant_config, mtp=False
            ),
            vision_params={
                name.removeprefix("vision."): param
                for name, param in params_dict.items()
                if name.startswith("vision.")
            },
        )


def _load_mistral_large_5_weights(
    model: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    params_dict: dict[str, nn.Parameter],
    mapper: MistralLarge5WeightMapper,
    vision_params: dict[str, nn.Parameter],
) -> None:
    text_config = mapper.config
    expert_params_mapping = nemotron_shortcut_expert_params_mapping(
        text_config.n_routed_experts
    )
    head_sharded = gdp_head_sharded_params(model, text_config)
    loaded: set[str] = set()
    for name, tensor in weights:
        if name.startswith(_VISION_PREFIXES):
            if vision_params and "fake_quantizer" not in name:
                default_weight_loader(vision_params[name], tensor)
                loaded.add("vision." + name)
            continue
        for mapped, mapped_tensor in mapper.map(name, tensor):
            load_nemotron_shortcut_weight(
                params_dict,
                mapped,
                mapped_tensor,
                loaded,
                expert_params_mapping,
                head_sharded=head_sharded,
            )
    mapper.finish()
    warn_unloaded_params(params_dict, loaded)


# ---------------------------------------------------------------------------
# MTP draft
# ---------------------------------------------------------------------------


class MistralLarge5MTP(nn.Module):
    """The checkpoint's one MTP layer, repeated for every draft step; its
    attention is sparse MQA with the layer's own indexer, as the target's."""

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.image_token_id = config.image_token_index
        self.embed_tokens = VocabParallelEmbedding(
            text_config.vocab_size,
            text_config.hidden_size,
            # Must match the target's layout: set_embed_and_head shares its weight.
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.mtp = NemotronShortcutMTPLayer(
            text_config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            shortcut=text_config.mtp_shortcut_moe,
        )
        # Adopted from the target in set_lm_head_from_target.
        self.lm_head: Optional[nn.Module] = None
        self.logits_processor = LogitsProcessor(text_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.lm_head is None:
            raise RuntimeError("Mistral 5 MTP needs the target's lm_head (EAGLE v2).")
        if input_embeds is None:
            # Image positions hold per-image pad ids past the vocabulary.
            input_ids = torch.where(
                input_ids >= self.text_config.vocab_size,
                self.image_token_id,
                input_ids,
            )
            input_embeds = self.embed_tokens(input_ids)
        hidden_states = self.mtp(
            input_embeds, forward_batch.spec_info.hidden_states, forward_batch
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def get_embed_and_head(self):
        return self.embed_tokens.weight, None

    def set_embed_and_head(self, embed, head):
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        torch.cuda.empty_cache()

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        self.lm_head = target_lm_head

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = {
            name: param
            for name, param in self.named_parameters()
            # Shared with the target in set_embed_and_head.
            if not name.startswith("embed_tokens.")
        }
        _load_mistral_large_5_weights(
            self,
            weights,
            params_dict=params_dict,
            mapper=MistralLarge5WeightMapper(
                self.text_config, self.quant_config, mtp=True
            ),
            vision_params={},
        )


EntryClass = [MistralLarge5ForConditionalGeneration, MistralLarge5MTP]
