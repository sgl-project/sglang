# SPDX-License-Identifier: Apache-2.0
"""StableDiffusion3 Transformer model implementation."""

from typing import Any

import torch
import torch.nn as nn
from diffusers.models.attention import JointTransformerBlock
from diffusers.models.attention_processor import Attention, JointAttnProcessor2_0
from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings, PatchEmbed
from diffusers.models.normalization import AdaLayerNormContinuous

from sglang.multimodal_gen.configs.models.dits.stablediffusion3 import (
    StableDiffusion3TransformerConfig,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class SD3AscendAttentionProcessor:
    """Use Ascend fused attention when the inputs are supported by the kernel."""

    def __init__(self, fallback: JointAttnProcessor2_0):
        self.fallback = fallback

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = hidden_states.dtype
        device_type = hidden_states.device.type
        # Autocast can change the precision of the projections and SDPA.
        if torch.is_autocast_enabled(device_type) and dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            dtype = torch.get_autocast_dtype(device_type)
        if attention_mask is not None or dtype not in (torch.float16, torch.bfloat16):
            return self.fallback(
                attn,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
            )

        image_tokens = hidden_states.shape[1]
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        head_dim = query.shape[-1] // attn.heads

        def normalize(tensor, norm):
            if norm is not None:
                tensor = norm(tensor.unflatten(-1, (attn.heads, head_dim))).flatten(-2)
            return tensor

        query = normalize(query, attn.norm_q)
        key = normalize(key, attn.norm_k)
        if encoder_hidden_states is not None:
            text_query = normalize(
                attn.add_q_proj(encoder_hidden_states), attn.norm_added_q
            )
            text_key = normalize(
                attn.add_k_proj(encoder_hidden_states), attn.norm_added_k
            )
            text_value = attn.add_v_proj(encoder_hidden_states)
            query = torch.cat((query, text_query), dim=1)
            key = torch.cat((key, text_key), dim=1)
            value = torch.cat((value, text_value), dim=1)

        if query.dtype == key.dtype == value.dtype == dtype:
            import torch_npu

            padded_head_dim = (head_dim + 15) // 16 * 16
            if padded_head_dim != head_dim:
                # CANN BSH requires aligned heads. Padding preserves the dot products
                # when the original head dimension is used for the softmax scale.
                query, key, value = (
                    nn.functional.pad(
                        tensor.unflatten(-1, (attn.heads, head_dim)),
                        (0, padded_head_dim - head_dim),
                    ).flatten(-2)
                    for tensor in (query, key, value)
                )
            output, _ = torch_npu.npu_fused_infer_attention_score(
                query,
                key,
                value,
                input_layout="BSH",
                num_heads=attn.heads,
                num_key_value_heads=attn.heads,
                scale=head_dim**-0.5,
            )
            if padded_head_dim != head_dim:
                output = output.unflatten(-1, (attn.heads, padded_head_dim))[
                    ..., :head_dim
                ].flatten(-2)
        else:
            # LayerNorm can produce FP32 Q/K under autocast. Let SDPA apply its
            # own autocast policy and restore the query dtype as Diffusers does.
            query_heads, key_heads, value_heads = (
                tensor.unflatten(-1, (attn.heads, head_dim)).transpose(1, 2)
                for tensor in (query, key, value)
            )
            output = nn.functional.scaled_dot_product_attention(
                query_heads, key_heads, value_heads
            )
            output = output.transpose(1, 2).flatten(-2).to(query.dtype)

        if encoder_hidden_states is not None:
            hidden_states = output[:, :image_tokens]
            encoder_hidden_states = output[:, image_tokens:]
            if not attn.context_pre_only:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        else:
            hidden_states = output
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class SD3Transformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _no_split_modules = ["JointTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    layer_names = ["transformer_blocks"]

    def __init__(
        self,
        config: StableDiffusion3TransformerConfig,
        hf_config: dict[str, Any] | None = None,
        quant_config=None,
    ):
        super().__init__(config=config, hf_config=hf_config)
        arch_config = self.config
        sample_size = arch_config.sample_size
        patch_size = arch_config.patch_size
        in_channels = arch_config.in_channels
        num_layers = arch_config.num_layers
        attention_head_dim = arch_config.attention_head_dim
        num_attention_heads = arch_config.num_attention_heads
        joint_attention_dim = arch_config.joint_attention_dim
        caption_projection_dim = arch_config.caption_projection_dim
        pooled_projection_dim = arch_config.pooled_projection_dim
        out_channels = arch_config.out_channels
        pos_embed_max_size = arch_config.pos_embed_max_size
        dual_attention_layers = arch_config.dual_attention_layers
        qk_norm = arch_config.qk_norm

        self.out_channels = out_channels if out_channels is not None else in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.patch_size = patch_size

        self.pos_embed = PatchEmbed(
            height=sample_size,
            width=sample_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=self.inner_dim,
            pos_embed_max_size=pos_embed_max_size,
        )
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
            embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
        )
        self.context_embedder = nn.Linear(joint_attention_dim, caption_projection_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                JointTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    context_pre_only=i == num_layers - 1,
                    qk_norm=qk_norm,
                    use_dual_attention=i in dual_attention_layers,
                )
                for i in range(num_layers)
            ]
        )
        if current_platform.is_npu():
            logger.info("Enabled Ascend fused inference attention for SD3 FP16/BF16.")
            for block in self.transformer_blocks:
                block.attn.set_processor(
                    SD3AscendAttentionProcessor(block.attn.processor)
                )
                if block.attn2 is not None:
                    block.attn2.set_processor(
                        SD3AscendAttentionProcessor(block.attn2.processor)
                    )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = nn.Linear(
            self.inner_dim, patch_size * patch_size * self.out_channels, bias=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        pooled_projections: torch.Tensor | None = None,
        timestep: torch.LongTensor | None = None,
        block_controlnet_hidden_states: list | None = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        skip_layers: list[int] | None = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            raise ValueError("encoder_hidden_states must be provided.")
        if pooled_projections is None:
            raise ValueError("pooled_projections must be provided.")

        encoder_embeddings = encoder_hidden_states

        height, width = hidden_states.shape[-2:]

        hidden_states = self.pos_embed(hidden_states)
        temb = self.time_text_embed(timestep, pooled_projections)
        encoder_embeddings = self.context_embedder(encoder_embeddings)

        skip_layer_set = set(skip_layers) if skip_layers else set()

        if block_controlnet_hidden_states is not None:
            interval_control = len(self.transformer_blocks) / len(
                block_controlnet_hidden_states
            )
        else:
            interval_control = 0

        forward_batch = get_forward_context().forward_batch
        spectrum_enabled = forward_batch is not None and forward_batch.enable_spectrum
        run_transformer_blocks = (
            self.begin_spectrum_step() if spectrum_enabled else True
        )
        if run_transformer_blocks:
            for index_block, block in enumerate(self.transformer_blocks):
                if index_block not in skip_layer_set:
                    encoder_embeddings, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_embeddings,
                        temb=temb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )

                # controlnet residual
                if (
                    block_controlnet_hidden_states is not None
                    and block.context_pre_only is False
                ):
                    hidden_states = (
                        hidden_states
                        + block_controlnet_hidden_states[
                            int(index_block / interval_control)
                        ]
                    )
            if spectrum_enabled:
                self.spectrum_record_features(hidden_states)
        else:
            if spectrum_enabled:
                hidden_states = self.spectrum_predict_features(hidden_states)

        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        # unpatchify
        patch_size = self.patch_size
        height = height // patch_size
        width = width // patch_size

        hidden_states = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                height,
                width,
                patch_size,
                patch_size,
                self.out_channels,
            )
        )
        hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
        output = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                self.out_channels,
                height * patch_size,
                width * patch_size,
            )
        )

        return output


# Entry class for registry
EntryClass = SD3Transformer2DModel
