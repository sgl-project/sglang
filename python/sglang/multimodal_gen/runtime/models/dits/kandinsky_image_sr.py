"""Native DiT for the text-free Kandinsky ImageSR2.0 checkpoint.

Adapted from kandinskylab/kandinsky-image-sr, MIT License.
Copyright (c) 2026 kandinskylab
Copyright (c) 2026 gen-ai-team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from sglang.multimodal_gen.configs.models.dits.kandinsky_image_sr import (
    KandinskyImageSRArchConfig,
    KandinskyImageSRDiTConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_world_size,
    get_tp_world_size,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.distributed.sp_shard_utils import (
    gather_seq,
    shard_like,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.kandinsky6 import (
    Kandinsky6OutLayer,
    Kandinsky6RoPE3D,
    Kandinsky6VisualEmbeddings,
    _apply_rotary,
)
from sglang.multimodal_gen.runtime.models.dits.kandinsky_image_sr_flash import (
    ImageSRFlashBlock,
    flash_rope,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    inspect_comfy_quant_markers,
    resolve_comfy_checkpoint_quantization,
)

_BLOCK_CONTAINERS = ("visual_transformer_blocks",)
_DENSE_BACKENDS = {AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}


def _is_transformer_block(name: str, module: object) -> bool:
    return is_module_list_entry_in(name, _BLOCK_CONTAINERS)


class _ImageSRAttention(nn.Module):
    def __init__(self, arch: KandinskyImageSRArchConfig, local_heads: int) -> None:
        super().__init__()
        head_dim = sum(arch.axes_dims)
        self.to_query = ColumnParallelLinear(
            arch.model_dim, arch.model_dim, params_dtype=torch.bfloat16
        )
        self.to_key = ColumnParallelLinear(
            arch.model_dim, arch.model_dim, params_dtype=torch.bfloat16
        )
        self.to_value = ColumnParallelLinear(
            arch.model_dim, arch.model_dim, params_dtype=torch.bfloat16
        )
        self.query_norm = nn.RMSNorm(head_dim, dtype=torch.bfloat16)
        self.key_norm = nn.RMSNorm(head_dim, dtype=torch.bfloat16)
        self.out_layer = RowParallelLinear(
            arch.model_dim, arch.model_dim, params_dtype=torch.bfloat16
        )
        self.local_heads = local_heads
        self.head_dim = head_dim
        self.attention = USPAttention(
            num_heads=local_heads,
            global_num_heads=arch.num_attention_heads,
            head_size=head_dim,
            causal=False,
            supported_attention_backends=_DENSE_BACKENDS,
        )

    def forward(
        self, visual: Tensor, rope: Tensor, attn_meta: dict[str, Any] | None
    ) -> Tensor:
        query, _ = self.to_query(visual)
        key, _ = self.to_key(visual)
        value, _ = self.to_value(visual)
        query = query.unflatten(-1, (self.local_heads, self.head_dim))
        key = key.unflatten(-1, (self.local_heads, self.head_dim))
        value = value.unflatten(-1, (self.local_heads, self.head_dim))
        query = _apply_rotary(self.query_norm(query.float()), rope, query.dtype)
        key = _apply_rotary(self.key_norm(key.float()), rope, key.dtype)
        output = self.attention(query, key, value, attn_mask_meta=attn_meta)
        output, _ = self.out_layer(output.flatten(-2))
        return output


class _ImageSRFeedForward(nn.Module):
    def __init__(self, arch: KandinskyImageSRArchConfig) -> None:
        super().__init__()
        self.in_layer = ColumnParallelLinear(
            arch.model_dim, arch.ff_dim, bias=False, params_dtype=torch.bfloat16
        )
        self.activation = nn.GELU()
        self.out_layer = RowParallelLinear(
            arch.ff_dim, arch.model_dim, bias=False, params_dtype=torch.bfloat16
        )

    def forward(self, visual: Tensor) -> Tensor:
        hidden, _ = self.in_layer(visual)
        output, _ = self.out_layer(self.activation(hidden))
        return output


def _modulate(
    norm: nn.LayerNorm, visual: Tensor, shift: Tensor, scale: Tensor
) -> Tensor:
    return (norm(visual.float()) * (scale.float() + 1.0) + shift.float()).type_as(
        visual
    )


class _ImageSRBlock(nn.Module):
    def __init__(self, arch: KandinskyImageSRArchConfig, local_heads: int) -> None:
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(
            arch.model_dim, elementwise_affine=False
        )
        self.self_attention = _ImageSRAttention(arch, local_heads)
        self.feed_forward_norm = nn.LayerNorm(arch.model_dim, elementwise_affine=False)
        self.feed_forward = _ImageSRFeedForward(arch)
        rows = len(arch.baked_timesteps)
        self.register_buffer(
            "visual_modulation_table",
            torch.empty(rows, 6 * arch.model_dim, dtype=torch.bfloat16),
        )
        self.register_buffer(
            "xattn_bias_table", torch.empty(rows, arch.model_dim, dtype=torch.float32)
        )

    def forward(
        self,
        visual: Tensor,
        rope: Tensor,
        timestep_indices: Tensor,
        attn_meta: dict[str, Any] | None,
    ) -> Tensor:
        modulation = self.visual_modulation_table.index_select(
            0, timestep_indices
        ).unsqueeze(1)
        attn_shift, attn_scale, attn_gate, ff_shift, ff_scale, ff_gate = (
            modulation.chunk(6, dim=-1)
        )
        hidden = _modulate(self.self_attention_norm, visual, attn_shift, attn_scale)
        output = self.self_attention(hidden, rope, attn_meta)
        visual = (visual.float() + attn_gate.float() * output.float()).type_as(visual)
        baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(
            1
        )
        visual = (visual.float() + baked_bias).type_as(visual)
        hidden = _modulate(self.feed_forward_norm, visual, ff_shift, ff_scale)
        output = self.feed_forward(hidden)
        return (visual.float() + ff_gate.float() * output.float()).type_as(visual)


class KandinskyImageSRBakedTransformer3DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    """ImageSR2.0 dense denoiser with checkpoint-baked timestep conditioning."""

    _fsdp_shard_conditions: ClassVar = [_is_transformer_block]
    _compile_conditions: ClassVar = [_is_transformer_block]
    _fsdp_mixed_dtype_params = True
    _supported_attention_backends = _DENSE_BACKENDS
    param_names_mapping: ClassVar[dict[str, str]] = {}
    reverse_param_names_mapping: ClassVar[dict[str, str]] = {}

    def __init__(
        self,
        config: KandinskyImageSRDiTConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)
        arch = config.arch_config
        self.is_flash = arch.flash_layout is not None
        self.is_gguf = quant_config is not None and quant_config.get_name() == "gguf"
        if quant_config is not None and not self.is_flash:
            raise ValueError("ImageSR 4B requires the unquantized BF16 checkpoint")
        if self.is_flash and (get_tp_world_size() != 1 or get_sp_world_size() != 1):
            raise ValueError("ImageSR Flash requires one device per replica")
        tp_size = get_tp_world_size()
        ulysses_size, _ = get_ulysses_ctx()
        if arch.num_attention_heads % (tp_size * ulysses_size) or arch.ff_dim % tp_size:
            raise ValueError(
                f"Kandinsky ImageSR heads={arch.num_attention_heads} must divide over TP={tp_size} "
                f"x Ulysses={ulysses_size}, and ff_dim={arch.ff_dim} must divide over TP"
            )

        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.in_visual_dim = arch.in_visual_dim
        self.patch_size = arch.patch_size
        self.baked_latent_size = arch.baked_latent_size
        self.baked_timesteps = arch.baked_timesteps
        self.layer_names = list(_BLOCK_CONTAINERS)
        self.visual_embeddings = Kandinsky6VisualEmbeddings(
            arch.in_visual_dim, arch.model_dim, arch.patch_size
        ).bfloat16()
        if self.is_flash:
            self.bridge = nn.Linear(
                arch.model_dim, arch.model_dim, bias=False, dtype=torch.bfloat16
            )
            self.register_buffer(
                "bridge_bias", torch.empty(arch.model_dim, dtype=torch.float32)
            )
            self.visual_transformer_blocks = nn.ModuleList(
                ImageSRFlashBlock(arch, index, quant_config)
                for index in range(arch.num_visual_blocks)
            )
        else:
            self.visual_rope_embeddings = Kandinsky6RoPE3D(arch.axes_dims)
            self.visual_transformer_blocks = nn.ModuleList(
                _ImageSRBlock(arch, arch.num_attention_heads // tp_size)
                for _ in range(arch.num_visual_blocks)
            )
        self.out_layer = Kandinsky6OutLayer(
            arch.model_dim, arch.time_dim, arch.out_visual_dim, arch.patch_size
        )
        self.out_layer.out_layer.bfloat16()
        self.out_layer.modulation.float()
        self.register_buffer(
            "time_embed_table",
            torch.empty(len(self.baked_timesteps), arch.time_dim, dtype=torch.float32),
        )
        self.register_load_state_dict_pre_hook(self._restore_buffer_registration)
        self.__post_init__()

    @staticmethod
    def resolve_checkpoint_quantization(
        weight_files: list[str],
    ) -> QuantizationConfig | None:
        """Resolve the per-layer ConvRot markers in Flash safetensors."""
        return resolve_comfy_checkpoint_quantization(
            inspect_comfy_quant_markers(weight_files)
        )

    @staticmethod
    def _restore_buffer_registration(
        module: nn.Module, state: dict[str, Tensor], prefix: str, *_: object
    ) -> None:
        """Keep loader-wrapped buffers registered as buffers when assign=True."""
        for name, _buffer in module.named_buffers():
            key = prefix + name
            tensor = state.get(key)
            if isinstance(tensor, nn.Parameter):
                state[key] = tensor.detach()

    def preprocess_loaded_state_dict(
        self, weights: Iterable[tuple[str, Tensor]]
    ) -> Iterator[tuple[str, Tensor]]:
        """Require every checkpoint tensor in its original full shape and dtype."""
        expected = {
            name: (tensor.shape, tensor.dtype)
            for name, tensor in self.state_dict().items()
        }
        for name, layer in self.named_modules():
            if isinstance(layer, (ColumnParallelLinear, RowParallelLinear)):
                expected[f"{name}.weight"] = (
                    (layer.output_size, layer.input_size),
                    torch.bfloat16,
                )
                if layer.bias is not None:
                    expected[f"{name}.bias"] = ((layer.output_size,), torch.bfloat16)
        for name, tensor in weights:
            if name not in expected:
                raise ValueError(
                    f"Unexpected or duplicate Kandinsky ImageSR checkpoint key {name!r}"
                )
            shape, dtype = expected.pop(name)
            if (
                self.is_gguf
                and dtype == torch.bfloat16
                and tensor.dtype == torch.float16
            ):
                tensor = tensor.bfloat16()
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"Kandinsky ImageSR checkpoint {name!r} expects {tuple(shape)} {dtype}, "
                    f"got {tuple(tensor.shape)} {tensor.dtype}"
                )
            yield name, tensor
        if expected:
            raise ValueError(
                f"Missing required Kandinsky ImageSR checkpoint keys: {', '.join(sorted(expected))}"
            )

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> KandinskyImageSRBakedTransformer3DModel:
        """Move tables and output modulation without rounding their storage."""
        protected = {id(buffer) for buffer in self.buffers(recurse=recurse)}
        if recurse and self.is_flash:
            protected.update(
                id(p) for p in self.parameters() if p.dtype != torch.bfloat16
            )
        if recurse:
            protected.update(
                id(parameter) for parameter in self.out_layer.modulation.parameters()
            )

        def preserve_dtype(tensor: Tensor) -> Tensor:
            if id(tensor) in protected:
                return fn(tensor.view(torch.uint8)).view(tensor.dtype)
            return fn(tensor)

        return super()._apply(preserve_dtype, recurse=recurse)

    def post_load_weights(self) -> None:
        """Materialize the nonpersistent RoPE tables after meta initialization."""
        if self.is_flash:
            return
        rope = self.visual_rope_embeddings
        if any(buffer.is_meta for buffer in rope.buffers()):
            self.visual_rope_embeddings = Kandinsky6RoPE3D(rope.axes_dims).to(
                self.time_embed_table.device
            )

    def forward(
        self,
        hidden_states: Tensor,
        visual_rope_pos: tuple[Tensor, Tensor, Tensor],
        *,
        baked_timestep_indices: Tensor,
    ) -> Tensor:
        """Predict a BF16 BTHWC velocity for one tile using a resolved table row."""
        size = self.baked_latent_size
        height, width = hidden_states.shape[2:4] if self.is_flash else (size, size)
        if self.is_flash and (min(height, width) < 62 or height % 2 or width % 2):
            raise ValueError(
                "ImageSR Flash requires even latent dimensions of at least 62"
            )
        expected_shape = (1, 1, height, width, self.in_visual_dim)
        if (
            hidden_states.shape != expected_shape
            or hidden_states.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"Kandinsky ImageSR expects a BF16 tile with shape {expected_shape}"
            )
        if (
            baked_timestep_indices.shape != (1,)
            or baked_timestep_indices.dtype != torch.long
        ):
            raise ValueError("Kandinsky ImageSR expects one int64 baked timestep index")
        device_type = hidden_states.device.type
        if (
            not torch.is_autocast_enabled(device_type)
            or torch.get_autocast_dtype(device_type) != torch.bfloat16
        ):
            raise ValueError(
                "Kandinsky ImageSR requires BF16 autocast for the output modulation"
            )

        time_embed = self.time_embed_table.index_select(0, baked_timestep_indices)
        visual = self.visual_embeddings(hidden_states)
        visual_shape = visual.shape[:-1]
        if self.is_flash:
            grid = (visual_shape[2], visual_shape[3])
            rope = flash_rope(*grid, self.config.axes_dims, visual.device)
            visual = visual.flatten(1, 3).float()
            for index, block in enumerate(self.visual_transformer_blocks):
                if index == 35:
                    visual.add_(self.bridge(visual.bfloat16()).float()).add_(
                        self.bridge_bias
                    )
                visual = block(visual, rope, baked_timestep_indices, grid)
            return self.out_layer(visual.reshape(*visual_shape, -1), time_embed)
        rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos)
        visual, shard = shard_seq(visual.flatten(1, 3))
        rope = shard_like(rope.flatten(1, 3), shard, pad_mode="repeat_last")
        attn_meta = tail_attn_meta(shard, visual.shape[0], visual.device)
        for block in self.visual_transformer_blocks:
            visual = block(visual, rope, baked_timestep_indices, attn_meta)
        visual = gather_seq(visual, shard.orig_len).reshape(*visual_shape, -1)
        return self.out_layer(visual, time_embed)


EntryClass = KandinskyImageSRBakedTransformer3DModel
