# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Inference-only Granite Docling (IBM) model.

Architecture (granite-docling-v2-2b):
  * a SigLIP-style vision tower (Conv2d patch embedding with learned position
    embeddings, pre-LN encoder with non-causal attention) over 512x512 tiles;
  * a pixel-shuffle connector with a fixed 2D sinusoidal position embedding;
  * DeepStack mergers whose outputs are added to the first decoder layers;
  * a Granite dense decoder sharing the MUP multipliers of ``models/granite``.
"""

import logging
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.granite_docling import (
    GraniteDoclingConfig,
    GraniteDoclingTextConfig,
    GraniteDoclingVisionConfig,
)
from sglang.srt.layers.activation import get_act_fn
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.conv import Conv2dLayer
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.granite import GraniteAttention, GraniteMLP
from sglang.srt.multimodal.modality import Modality

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------


class GraniteDoclingVisionEmbeddings(nn.Module):
    """Conv2d patch embedding + learned position embedding for 512x512 tiles."""

    def __init__(self, config: GraniteDoclingVisionConfig, prefix: str = ""):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = Conv2dLayer(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=True,
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        return embeddings + self.position_embedding.weight


class GraniteDoclingVisionMLP(nn.Module):
    def __init__(
        self,
        config: GraniteDoclingVisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.activation_fn = get_act_fn(config.hidden_act)
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states, _ = self.fc2(hidden_states)
        return hidden_states


class GraniteDoclingEncoderLayer(nn.Module):
    """Pre-LN, non-causal attention (HF order residual adds)."""

    def __init__(
        self,
        config: GraniteDoclingVisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            projection_size=config.hidden_size,
            use_qkv_parallel=True,
            quant_config=quant_config,
            dropout=config.attention_dropout,
            softmax_in_single_precision=True,
            flatten_batch=False,
            prefix=add_prefix("self_attn", prefix),
        )
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = GraniteDoclingVisionMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            cu_seqlens=cu_seqlens,
            forward_metadata=forward_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


def build_2d_sinusoidal_position_embedding(
    height: int,
    width: int,
    embed_dim: int = 256,
    temperature: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """2D sinusoidal position embeddings (row-major, ``[sin_h|cos_h|sin_w|cos_w]``)."""
    if embed_dim % 4 != 0:
        raise ValueError(f"`embed_dim` must be divisible by 4, got {embed_dim}")
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float64, device=device) / pos_dim
    omega = 1.0 / temperature**omega
    grid_h = torch.arange(height, dtype=torch.float64, device=device)
    grid_w = torch.arange(width, dtype=torch.float64, device=device)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    emb_h = grid_h.flatten().outer(omega)
    emb_w = grid_w.flatten().outer(omega)
    pos_embed = torch.cat([emb_h.sin(), emb_h.cos(), emb_w.sin(), emb_w.cos()], dim=1)
    return pos_embed.to(dtype)


class GraniteDoclingPositionEmbedding(nn.Module):
    """Fixed 2D sine-cosine embedding of the connector's token grid."""

    def __init__(self, embed_dim: int, grid_size: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        pos_embed = build_2d_sinusoidal_position_embedding(
            grid_size, grid_size, embed_dim
        )
        # The checkpoints were trained with [columns | rows], vit_mae layout is
        # [rows | columns]; roll by half the embedding to convert.
        pos_embed = pos_embed.roll(embed_dim // 2, -1)
        self.register_buffer("pos_embed", pos_embed, persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.pos_embed.to(hidden_states.dtype)


class GraniteDoclingDeepStackMerger(nn.Module):
    def __init__(self, config: GraniteDoclingVisionConfig, scale_factor: int):
        super().__init__()
        merged_dim = config.hidden_size * (scale_factor**2)
        self.layer_norm = nn.LayerNorm(merged_dim)
        self.linear_1 = nn.Linear(merged_dim, config.out_hidden_size)
        self.act = get_act_fn("gelu")
        self.linear_2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layer_norm(image_features)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.linear_2(hidden_states)


def pixel_shuffle(x: torch.Tensor, scale_factor: int) -> torch.Tensor:
    """[T, seq, d] -> [T, seq / scale^2, d * scale^2] (row-major pixel shuffle)."""
    x = x.contiguous()
    bsz, seq, embed_dim = x.size()
    height = width = int(seq**0.5)
    x = x.view(bsz, height, width, embed_dim)
    x = x.view(bsz, height, width // scale_factor, embed_dim * scale_factor)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(
        bsz, width // scale_factor, height // scale_factor, embed_dim * scale_factor**2
    )
    x = x.permute(0, 2, 1, 3)
    return x.reshape(bsz, seq // (scale_factor**2), embed_dim * scale_factor**2)


class GraniteDoclingConnector(nn.Module):
    """Pixel shuffle + projection + fixed 2D position embedding + DeepStack mergers."""

    def __init__(self, config: GraniteDoclingVisionConfig):
        super().__init__()
        self.scale_factor = config.scale_factor
        tokens_per_side = config.image_size // config.patch_size
        self.ln_in = nn.LayerNorm(config.hidden_size)
        self.projection = nn.Linear(
            config.hidden_size * (config.scale_factor**2),
            config.out_hidden_size,
            bias=False,
        )
        self.pos_embed = GraniteDoclingPositionEmbedding(
            config.out_hidden_size, tokens_per_side // config.scale_factor
        )
        self.deepstack_mergers = nn.ModuleList(
            [
                GraniteDoclingDeepStackMerger(config, config.scale_factor)
                for _ in config.deepstack_visual_indexes
            ]
        )
        self.ln_mid = nn.LayerNorm(config.out_hidden_size)
        self.mlp_fc2 = nn.Linear(
            config.out_hidden_size, config.out_hidden_size, bias=False
        )
        self.ln_out = nn.LayerNorm(config.out_hidden_size)

    def forward(
        self,
        image_hidden_states: torch.Tensor,
        deepstack_hidden_states: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        hidden_states = pixel_shuffle(
            self.ln_in(image_hidden_states), self.scale_factor
        )
        hidden_states = self.projection(hidden_states)
        hidden_states = self.pos_embed(hidden_states)
        hidden_states = F.gelu(self.ln_mid(hidden_states))
        image_features = self.ln_out(self.mlp_fc2(hidden_states))

        deepstack_features = []
        for merger, deepstack_hidden in zip(
            self.deepstack_mergers, deepstack_hidden_states
        ):
            deepstack_hidden = pixel_shuffle(
                deepstack_hidden.contiguous(), self.scale_factor
            )
            deepstack_features.append(merger(deepstack_hidden).flatten(0, 1))
        return image_features.flatten(0, 1), deepstack_features


class GraniteDoclingVisionModel(nn.Module):
    """Vision encoder + connector: tiles -> image tokens + DeepStack features."""

    def __init__(
        self,
        config: GraniteDoclingVisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embeddings = GraniteDoclingVisionEmbeddings(
            config, prefix=add_prefix("embeddings", prefix)
        )
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [
                GraniteDoclingEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"encoder.layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.connector = GraniteDoclingConnector(config)

    def encode(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run the encoder over tiles, returning tokens and DeepStack taps."""
        hidden_states = self.embeddings(pixel_values)
        num_tiles, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        cu_seqlens = torch.arange(
            0,
            (num_tiles + 1) * seq_len,
            seq_len,
            dtype=torch.int32,
            device=hidden_states.device,
        )
        forward_metadata = prepare_vision_attention_metadata(
            cu_seqlens, device=hidden_states.device
        )
        deepstack_hidden_states = []
        for layer_idx, encoder_layer in enumerate(self.encoder.layers):
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                forward_metadata=forward_metadata,
            )
            if layer_idx in self.config.deepstack_visual_indexes:
                deepstack_hidden_states.append(hidden_states)
        return self.post_layernorm(hidden_states), deepstack_hidden_states

    def forward(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        last_hidden_state, deepstack_hidden_states = self.encode(pixel_values)
        return self.connector(last_hidden_state, deepstack_hidden_states)


# ---------------------------------------------------------------------------
# Text decoder
# ---------------------------------------------------------------------------


class GraniteDoclingDecoderLayer(nn.Module):
    """Granite decoder layer with DeepStack support.

    ``post_residual_addition`` is a full-sequence tensor (zeros outside image
    token positions) added to the running residual before this layer's input
    normalization, which reproduces HF adding a DeepStack tap after the
    previous layer's output.
    """

    def __init__(
        self,
        config: GraniteDoclingTextConfig,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.residual_multiplier = config.residual_multiplier
        self.self_attn = GraniteAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_scaling=config.rope_parameters,
            rope_is_neox_style=getattr(config, "rope_is_neox_style", True),
            max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = GraniteMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual, post_residual_addition
            )
        hidden_states = (
            self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
            * self.residual_multiplier
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states) * self.residual_multiplier
        return hidden_states, residual


class GraniteDoclingTextModel(nn.Module):
    def __init__(
        self,
        config: GraniteDoclingTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                GraniteDoclingDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embedding_multiplier = config.embedding_multiplier
        self.num_deepstack_embeddings = 0

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds
        # HF multiplies inputs_embeds (text embeddings *with image features
        # already scattered in*) by embedding_multiplier inside the text model.
        hidden_states = hidden_states * self.embedding_multiplier

        residual = None
        num_ds = self.num_deepstack_embeddings
        for layer_idx in range(len(self.layers)):
            deepstack_addition = None
            if (
                input_deepstack_embeds is not None
                and layer_idx >= 1
                and layer_idx - 1 < num_ds
            ):
                start = (layer_idx - 1) * self.config.hidden_size
                deepstack_addition = input_deepstack_embeds[
                    :, start : start + self.config.hidden_size
                ]
            hidden_states, residual = self.layers[layer_idx](
                positions,
                hidden_states,
                forward_batch,
                residual,
                post_residual_addition=deepstack_addition,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


# ---------------------------------------------------------------------------
# Composite model
# ---------------------------------------------------------------------------


class GraniteDoclingForConditionalGeneration(nn.Module):
    def __init__(
        self,
        config: GraniteDoclingConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.vision_model = GraniteDoclingVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_model", prefix),
        )
        self.model = GraniteDoclingTextModel(
            config.text_config, quant_config=quant_config, prefix=prefix
        )
        self.lm_head = ParallelLMHead(
            config.text_config.vocab_size,
            config.text_config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        if config.text_config.tie_word_embeddings:
            self.lm_head.tie_weights(self.model.embed_tokens)

        logits_scaling = getattr(config.text_config, "logits_scaling", None)
        logit_scale = 1.0 / logits_scaling if logits_scaling else None
        self.logits_processor = LogitsProcessor(
            config.text_config, logit_scale=logit_scale
        )
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)

        self.image_token_id = config.image_token_id
        self.deepstack_visual_indexes = config.vision_config.deepstack_visual_indexes
        self.num_deepstack_embeddings = len(
            config.vision_config.deepstack_visual_indexes
        )
        self.model.num_deepstack_embeddings = self.num_deepstack_embeddings
        self.use_deepstack = (
            {Modality.IMAGE: True} if self.num_deepstack_embeddings > 0 else {}
        )

        self.stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

    # -- multimodal glue ---------------------------------------------------

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def pad_input_ids(self, input_ids, mm_inputs: MultimodalInputs):
        return pad_mm_tokens(input_ids, mm_inputs)

    def separate_deepstack_embeds(self, embedding: torch.Tensor):
        assert embedding.shape[-1] % (1 + self.num_deepstack_embeddings) == 0
        separate_index = self.config.text_config.hidden_size
        input_embeds = embedding[:, :separate_index]
        input_deepstack_embeds = embedding[:, separate_index:]
        return input_embeds, input_deepstack_embeds

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        weight = self.vision_model.embeddings.patch_embedding.weight
        tiles = []
        for item in items:
            # The collection layer stores pixel tensors under `feature`.
            pixel_values = getattr(item, "pixel_values", None)
            if pixel_values is None:
                pixel_values = item.feature
            if pixel_values is None:
                continue
            pixel_values = pixel_values.reshape(-1, *pixel_values.shape[-3:])
            mask = getattr(item, "pixel_attention_mask", None)
            if mask is not None:
                mask = mask.reshape(-1)[: pixel_values.shape[0]].bool()
                pixel_values = pixel_values[mask]
            tiles.append(pixel_values)
        if not tiles:
            hidden = self.config.text_config.hidden_size
            empty = weight.new_zeros(0, hidden * (1 + self.num_deepstack_embeddings))
            return empty
        pixel_values = torch.cat(tiles, dim=0).to(
            device=weight.device, dtype=weight.dtype
        )
        image_features, deepstack_features = self.vision_model(pixel_values)
        if self.num_deepstack_embeddings > 0:
            image_features = torch.cat([image_features] + deepstack_features, dim=-1)
        return image_features

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        get_embedding: bool = False,
    ):
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model,
            multimodal_model=self,
            positions=positions,
            use_deepstack=self.use_deepstack,
        )
        if not get_embedding:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        return self.pooler(hidden_states, forward_batch)

    # -- weight loading ----------------------------------------------------

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            if name.startswith("mtp."):
                # Checkpoints carry optional multi-token-prediction heads under
                # `mtp.*`; they are not part of the dense model (transformers
                # likewise ignores them).
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            if name == "lm_head.weight" or name == "model.lm_head.weight":
                # Tied to the input embeddings.
                continue
            if name.startswith("model.vision_model."):
                name = name[len("model.") :]
                # The dense checkpoint only ships the coarse connector path.
                name = name.replace(
                    "vision_model.connector.coarse.",
                    "vision_model.connector.",
                )
            elif name.startswith("model.text_model."):
                name = "model." + name[len("model.text_model.") :]
            name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")

            for param_name, weight_name, shard_id in self.stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict.get(name)
                if param is None:
                    continue
                if hasattr(param, "weight_loader"):
                    param.weight_loader(param, loaded_weight, shard_id)
                else:
                    default_weight_loader(param, loaded_weight)
                break
            else:
                param = params_dict.get(name)
                if param is None:
                    logger.warning(
                        "GraniteDocling: skipping unexpected weight %s", name
                    )
                    continue
                if hasattr(param, "weight_loader"):
                    param.weight_loader(param, loaded_weight)
                else:
                    default_weight_loader(param, loaded_weight)


EntryClass = [GraniteDoclingForConditionalGeneration]
