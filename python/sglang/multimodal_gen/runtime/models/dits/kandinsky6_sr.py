# SPDX-License-Identifier: Apache-2.0
"""Text-free Kandinsky 6 SR DiT, reusing the joint model's TP/SP building blocks.

Latents are [B, T, H, W, C]. Residuals, norms and modulation remain fp32;
linear inputs use the parameter dtype. A pi-Flow DX head emits n_grid velocities
per latent channel. VAE, upscaler and tile scheduling remain replicated."""

from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import BitExactFusionGate, residual_gate_fp32
from sglang.multimodal_gen.configs.models.dits.kandinsky6_sr import (
    WIDE_INPUT_INSTRUCT_TYPES,
    Kandinsky6SRArchConfig,
    Kandinsky6SRDitConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    gather_seq,
    shard_like,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.layernorm import LayerNormScaleShift
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.kandinsky6 import (
    Kandinsky6OutLayer,
    Kandinsky6RoPE3D,
    Kandinsky6TimeEmbeddings,
    Kandinsky6TransformerBlock,
    Kandinsky6VisualEmbeddings,
    _build_rotary_freqs,
    _validate_parallelism,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.utils.common import add_prefix

logger = init_logger(__name__)

_ARCH_CONFIG_DEFAULTS = Kandinsky6SRDitConfig().arch_config
_BLOCK_CONTAINERS = ("visual_transformer_blocks",)
_TIME_EMBEDDING_NAMES = ("time_embeddings", "motion_embeddings", "lq_noise_embeddings")
_SR_RESIDUAL_GATE = BitExactFusionGate(
    "Kandinsky 6 SR residual gate", per_signature=True
)


def _is_sr_transformer_block(name: str, module: object) -> bool:
    return is_module_list_entry_in(name, _BLOCK_CONTAINERS)


def _modulate(
    norm: LayerNormScaleShift, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """fp32 ``LN(x) * (scale + 1) + shift`` (no cast back: the caller picks the dtype)."""
    return norm(x.float(), shift=shift, scale=scale)


def _residual_gate(
    residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """fp32 ``residual + gate.float() * update.float()`` in one verified pass."""
    return _SR_RESIDUAL_GATE.run(
        lambda: residual_gate_fp32(residual, update, gate),
        lambda: residual + gate.float() * update.float(),
        sig=(
            residual.device,
            residual.shape,
            residual.dtype,
            update.dtype,
            gate.dtype,
        ),
        equal=lambda fused, eager: torch.equal(
            fused.view(torch.int32), eager.view(torch.int32)
        ),
        logger=logger,
    )


class Kandinsky6SRRoPE3D(Kandinsky6RoPE3D):
    """Keep fp32 RoPE angle tables across residency-manager dtype casts."""

    def _apply(self, fn, recurse=True):
        device = fn(torch.zeros(1)).device
        for name, buffer in self._buffers.items():
            if buffer is not None:
                self._buffers[name] = buffer.to(device=device)
        return self


class Kandinsky6SRDecoderBlock(Kandinsky6TransformerBlock):
    """Modulated self-attention and FFN with fp32 residuals."""

    def forward(
        self,
        visual_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        compute_dtype: torch.dtype,
        attn_mask_meta: dict | None = None,
    ) -> torch.Tensor:
        modulation = self.visual_modulation(time_embed).unsqueeze(dim=1)
        self_attn_params, ff_params = torch.chunk(modulation, 2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = _modulate(self.self_attention_norm, visual_embed, shift, scale)
        out = self.self_attention(
            out.to(compute_dtype), rotary_emb=rope, attn_mask_meta=attn_mask_meta
        )
        visual_embed = _residual_gate(visual_embed.float(), out, gate)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = _modulate(self.feed_forward_norm, visual_embed, shift, scale)
        out = self.feed_forward(out.to(compute_dtype))
        return _residual_gate(visual_embed, out, gate)


class Kandinsky6SRTransformer3DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    """Text-free Kandinsky 6 SR DiT (optionally with a DX / pi-Flow head)."""

    _fsdp_shard_conditions = [_is_sr_transformer_block]
    _compile_conditions = [_is_sr_transformer_block]
    param_names_mapping = _ARCH_CONFIG_DEFAULTS.param_names_mapping
    reverse_param_names_mapping: dict = {}
    lora_param_names_mapping: dict = {}
    # Dense attention only: the sparse (NABLA) path of the reference is not ported.
    _supported_attention_backends = {
        AttentionBackendEnum.FA,
        AttentionBackendEnum.TORCH_SDPA,
    }

    def __init__(
        self,
        config: Kandinsky6SRDitConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)
        arch: Kandinsky6SRArchConfig = self.config
        self.quant_config = quant_config
        head_dim = sum(arch.axes_dims)

        _validate_parallelism(arch.num_attention_heads, ff_dim=arch.ff_dim)

        self.in_visual_dim = arch.in_visual_dim
        self.model_dim = arch.model_dim
        self.patch_size = arch.patch_size
        self.use_motion_score = arch.use_motion_score
        self.use_lq_noise_cond = arch.use_lq_noise_cond
        # overrides change inference behavior, never the trained input width
        self.visual_embed_dim = (
            2 * arch.in_visual_dim + 1
            if arch.trained_wide_input
            else arch.in_visual_dim
        )
        self.time_embeddings = Kandinsky6TimeEmbeddings(arch.model_dim, arch.time_dim)
        if arch.use_motion_score:
            self.motion_embeddings = Kandinsky6TimeEmbeddings(
                arch.model_dim, arch.time_dim
            )
        if arch.use_lq_noise_cond:
            # Present in the checkpoint; never used at inference (kept for loading).
            self.lq_noise_embeddings = Kandinsky6TimeEmbeddings(
                arch.model_dim, arch.time_dim
            )
        # Constant that replaces the pooled empty-caption embedding of the text DiT.
        self.pooled_bias = nn.Parameter(torch.zeros(arch.time_dim))
        self.visual_embeddings = Kandinsky6VisualEmbeddings(
            self.visual_embed_dim,
            arch.model_dim,
            arch.patch_size,
            prefix=add_prefix("visual_embeddings", self.prefix),
        )
        self.visual_rope_embeddings = Kandinsky6SRRoPE3D(arch.axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                Kandinsky6SRDecoderBlock(
                    arch.model_dim,
                    arch.time_dim,
                    arch.ff_dim,
                    head_dim,
                    self._supported_attention_backends,
                    prefix=add_prefix(f"visual_transformer_blocks.{i}", self.prefix),
                    quant_config=quant_config,
                )
                for i in range(arch.num_visual_blocks)
            ]
        )
        self.out_layer = Kandinsky6OutLayer(
            arch.model_dim,
            arch.time_dim,
            arch.out_visual_dim,
            arch.patch_size,
        )

        self.instruct_type = arch.effective_override("instruct_type")
        self.visual_cond = arch.effective_override("visual_cond")
        self.attention_params = arch.effective_override("attention_params")
        run_wide = self.visual_cond or self.instruct_type in WIDE_INPUT_INSTRUCT_TYPES
        run_width = 2 * self.in_visual_dim + 1 if run_wide else self.in_visual_dim
        if run_width != self.visual_embed_dim:
            raise ValueError(
                f"Kandinsky6SR: the trained input layer takes {self.visual_embed_dim} "
                f"channels but instruct_type={self.instruct_type!r} with "
                f"visual_cond={self.visual_cond} feeds {run_width}; set "
                "attribute_overrides.visual_cond=true to run a wide-input checkpoint "
                "under instruct_type='noise'."
            )

        sparse_type = arch.requested_sparse_attention()
        if sparse_type is not None:
            logger.warning(
                "Kandinsky6SR: attention_params request %r sparse attention; this port "
                "runs dense attention, so outputs differ from the sparse reference.",
                sparse_type,
            )
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.layer_names = list(_BLOCK_CONTAINERS)
        # missing checkpoint tensors must fail, not be zero-filled
        for param in self.parameters():
            param.missing_param_init = "error"
        self.__post_init__()

    def preprocess_loaded_state_dict(
        self, weight_iterator: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Pass tensors through, then raise if the checkpoint held unexpected keys."""
        map_name = get_param_names_mapping(self.param_names_mapping)
        expected = set(self.state_dict())
        unexpected: list[str] = []
        for name, tensor in weight_iterator:
            if map_name(name)[0] not in expected:
                unexpected.append(name)
            yield name, tensor
        if unexpected:
            shown = ", ".join(unexpected[:10])
            raise ValueError(
                f"Kandinsky6SR checkpoint has {len(unexpected)} unexpected keys "
                f"(first: {shown}); the transformer config does not match the weights."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        visual_rope_pos: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor]
        ),
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        motion_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict [B, T, H, W, head_width] velocities from channel-last latents.

        timesteps are scaled by 1000. DX channels are ordered grid-major;
        the scheduler reshapes them into n_grid velocity predictions."""
        if hidden_states.ndim != 5 or hidden_states.shape[-1] != self.visual_embed_dim:
            raise ValueError(
                "Kandinsky6SR expects a [B, T, H, W, "
                f"{self.visual_embed_dim}] latent, got {tuple(hidden_states.shape)}"
            )
        height, width = hidden_states.shape[2:4]
        if height % self.patch_size[1] or width % self.patch_size[2]:
            raise ValueError(
                f"latent {height}x{width} is not divisible by patch {self.patch_size}"
            )
        compute_dtype = self.visual_embeddings.in_layer.weight.dtype
        time_embed = self.time_embeddings(timestep)
        if motion_score is not None and self.use_motion_score:
            time_embed = time_embed + self.motion_embeddings(motion_score)
        time_embed = time_embed + self.pooled_bias

        visual_embed = self.visual_embeddings(hidden_states.to(compute_dtype))
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(
            visual_shape, visual_rope_pos, scale_factor
        )
        visual_embed = visual_embed.flatten(1, 3)
        visual_rope = visual_rope.flatten(1, 3)
        visual_embed, shard = shard_seq(visual_embed)
        visual_rope = shard_like(visual_rope, shard, pad_mode="repeat_last")
        attn_meta = tail_attn_meta(shard, visual_embed.shape[0], visual_embed.device)
        for block in self.visual_transformer_blocks:
            visual_embed = block(
                visual_embed,
                time_embed,
                visual_rope,
                compute_dtype,
                attn_mask_meta=attn_meta,
            )
        visual_embed = gather_seq(visual_embed, shard.orig_len)
        return self.out_layer(
            visual_embed.reshape(*visual_shape, -1),
            time_embed,
            compute_dtype=self.out_layer.out_layer.weight.dtype,
        )

    def post_load_weights(self) -> None:
        """Rebuild RoPE / time-embedding tables that a meta-device init left on meta."""
        device = next(self.parameters()).device
        rope = self.visual_rope_embeddings
        if any(buf.is_meta for buf in rope.buffers()):
            self.visual_rope_embeddings = Kandinsky6SRRoPE3D(
                rope.axes_dims, rope.max_pos, rope.max_period
            ).to(device)
        for name in _TIME_EMBEDDING_NAMES:
            embeddings = self._modules.get(name)
            if embeddings is not None and embeddings.freqs.is_meta:
                embeddings.freqs = _build_rotary_freqs(
                    embeddings.model_dim // 2, embeddings.max_period
                ).to(device=device)


EntryClass = Kandinsky6SRTransformer3DModel
