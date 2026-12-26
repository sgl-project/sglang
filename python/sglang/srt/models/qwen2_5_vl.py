# coding=utf-8
# Adapted from
# https://github.com/huggingface/transformers/blob/19e6e80e10118f855137b90740936c0b11ac397f/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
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
"""Inference-only Qwen2-VL model compatible with HuggingFace weights."""

import dataclasses
import logging
import re
from array import array
from functools import partial
from typing import Iterable, List, Optional, Tuple, Type

import torch
import torch.nn as nn
from einops import rearrange
from transformers.activations import ACT2FN
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLVisionConfig,
)

from sglang.srt.environ import envs
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.conv import Conv3dLayer
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.auto_loader import VL_STACKED_MAPPING, WeightsMapper
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2 import Qwen2Model
from sglang.srt.models.utils import (
    permute_inv,
    vision_position_ids,
    vision_window_index,
)
from sglang.srt.multimodal.deferred_image_preprocess import (
    has_deferred_image_preprocess,
)
from sglang.srt.multimodal.mm_utils import (
    run_dp_sharded_mrope_vision_model,
    run_dp_sharded_vision_model_on_items,
)
from sglang.srt.multimodal.packed_pixels import (
    has_packed_pixel_patches,
    materialize_pixel_features,
)
from sglang.srt.multimodal.vision_geometry_cache import (
    BoundedVisionGeometryCache,
    tensor_version_token,
)
from sglang.srt.multimodal.vision_warmup import qwen_vl_warmup_items
from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner
from sglang.srt.runtime_context import (
    get_mm,
    get_parallel,
    should_skip_vision_tower,
)
from sglang.srt.utils import is_cpu, is_cuda, is_npu

_is_cuda = is_cuda()
_is_cpu = is_cpu()

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Qwen2_5VisionGeometry:
    window_index: torch.Tensor
    reverse_indices: torch.Tensor
    position_embeddings: Tuple[torch.Tensor, torch.Tensor]
    cu_seqlens: torch.Tensor
    cu_window_seqlens: torch.Tensor
    full_layout: tuple[int, ...]
    cu_window_layout: tuple[int, ...]
    max_full_seqlen: int
    max_window_seqlen: int


def _resolve_qwen2_5_vision_geometry(
    vision: "Qwen2_5_VisionTransformer",
    grid_thw: torch.Tensor,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> _Qwen2_5VisionGeometry:
    """compute or reuse invariant Qwen2.5-VL grid geometry with byte-bounded LRU caching"""
    grid_thw_list = grid_thw.tolist()
    grid_key = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw_list)
    cache = vision.__dict__.get("_geometry_cache")
    use_cache = cache is not None and not torch.is_grad_enabled()

    if use_cache:
        generation_token = tensor_version_token(vision.rotary_pos_emb.inv_freq)
        cache_key = (grid_key, dtype, device)
        cached = cache.get(cache_key, generation_token=generation_token)
        if cached is not None:
            return cached

    rotary_pos_emb = vision.rot_pos_emb(grid_thw)
    window_index, cu_window_seqlens_list = vision_window_index(
        grid_thw, vision.spatial_merge_size, vision.window_size, vision.patch_size
    )
    cu_window_layout = tuple(int(v) for v in cu_window_seqlens_list)
    max_window_seqlen = max(
        (b - a for a, b in zip(cu_window_layout[:-1], cu_window_layout[1:])),
        default=0,
    )

    window_index = window_index.to(device=device, non_blocking=True)
    reverse_indices = permute_inv(window_index)
    rotary_pos_emb = rotary_pos_emb.to(device=device, dtype=dtype)
    rotary_pos_emb = rotary_pos_emb.reshape(
        seq_len // vision.spatial_merge_unit, vision.spatial_merge_unit, -1
    )
    rotary_pos_emb = rotary_pos_emb[window_index, :, :]
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (
        emb.cos().to(device, dtype),
        emb.sin().to(device, dtype),
    )

    # one full-attention segment per temporal step (h * w tokens), matching the
    # leading [0, 0] boundary layout expected by Qwen2.5-VL graphs and attention
    full_layout_list = [0, 0]
    total_tokens = 0
    max_full_seqlen = 0
    for temporal, height, width in grid_thw_list:
        hw = int(height) * int(width)
        t_int = int(temporal)
        if t_int > 0 and hw > max_full_seqlen:
            max_full_seqlen = hw
        for _ in range(t_int):
            total_tokens += hw
            full_layout_list.append(total_tokens)
    full_layout = tuple(full_layout_list)

    cu_seqlens = torch.tensor(full_layout_list, dtype=torch.int32)
    cu_window_seqlens = torch.tensor(cu_window_seqlens_list, dtype=torch.int32)
    if not is_npu():
        cu_seqlens = cu_seqlens.to(device=device, non_blocking=True)
        cu_window_seqlens = cu_window_seqlens.to(device=device, non_blocking=True)

    geometry = _Qwen2_5VisionGeometry(
        window_index=window_index,
        reverse_indices=reverse_indices,
        position_embeddings=position_embeddings,
        cu_seqlens=cu_seqlens,
        cu_window_seqlens=cu_window_seqlens,
        full_layout=full_layout,
        cu_window_layout=cu_window_layout,
        max_full_seqlen=max_full_seqlen,
        max_window_seqlen=max_window_seqlen,
    )
    if use_cache:
        cache.put(cache_key, geometry, generation_token=generation_token)
    return geometry


class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int,
        temporal_patch_size: int,
        in_channels: int,
        embed_dim: int,
        disable_linear: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        kernel_size = (temporal_patch_size, patch_size, patch_size)
        self.proj = Conv3dLayer(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=False,
            disable_linear=disable_linear,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(self.proj.weight.dtype))
        return hidden_states.view(-1, self.embed_dim)


class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Qwen2_5_VLMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        bias: bool = True,
        hidden_act="silu",
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        fuse_gate_up: bool = True,
        parallel_group: Optional[LinearParallelGroup] = None,
    ):
        super().__init__()
        if use_data_parallel and parallel_group is not None:
            raise ValueError("Explicit MLP TP cannot be combined with data parallel")
        if use_data_parallel:
            parallel_group = "replicated"
        elif parallel_group is None:
            parallel_group = "tp"
        self.fuse_gate_up = fuse_gate_up
        if fuse_gate_up:
            self.gate_up_proj = MergedColumnParallelLinear(
                input_size=in_features,
                output_sizes=[hidden_features] * 2,  # [gate_proj, up_proj]
                bias=bias,
                quant_config=quant_config,
                prefix=add_prefix("gate_up_proj", prefix),
                parallel_group=parallel_group,
            )
        else:
            projection_kwargs = dict(
                input_size=in_features,
                output_size=hidden_features,
                bias=bias,
                quant_config=quant_config,
                parallel_group=parallel_group,
            )
            self.gate_proj = ColumnParallelLinear(
                **projection_kwargs,
                prefix=add_prefix("gate_proj", prefix),
            )
            self.up_proj = ColumnParallelLinear(
                **projection_kwargs,
                prefix=add_prefix("up_proj", prefix),
            )
        self.tp_group = (
            self.gate_up_proj if self.fuse_gate_up else self.gate_proj
        ).tp_group
        tp_size = self.tp_group.world_size if self.tp_group is not None else 1
        if not self.fuse_gate_up and tp_size == 1:
            self.down_proj = ReplicatedLinear(
                hidden_features,
                in_features,
                bias=bias,
                quant_config=quant_config,
                prefix=add_prefix("down_proj", prefix),
            )
        else:
            self.down_proj = RowParallelLinear(
                hidden_features,
                in_features,
                bias=bias,
                quant_config=quant_config,
                prefix=add_prefix("down_proj", prefix),
                parallel_group=parallel_group,
            )
        self.hidden_act = hidden_act
        if self.fuse_gate_up and self.hidden_act == "silu":
            self.act = SiluAndMul()
        elif not self.fuse_gate_up:
            self.act = ACT2FN[self.hidden_act]
        else:
            base_act = ACT2FN[self.hidden_act]

            def _act_fn(x: torch.Tensor) -> torch.Tensor:
                gate, up = x.chunk(2, dim=-1)
                return base_act(gate) * up

            self.act = _act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_gate_up:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act(gate_up)
        else:
            gate, _ = self.gate_proj(x)
            up, _ = self.up_proj(x)
            x = self.act(gate) * up
        x_down, _ = self.down_proj(x)
        return x_down


class Qwen2_5_VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        num_heads: int,
        head_size: int,
        hidden_act="silu",
        norm_layer: Type[nn.Module] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        num_dummy_heads: int = 0,
        rms_norm_eps: float = 1e-6,
        use_data_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=rms_norm_eps)
        self.norm2 = RMSNorm(dim, eps=rms_norm_eps)

        self.attn = VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            head_dim=head_size,
            projection_size=num_heads * head_size,
            use_qkv_parallel=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
            num_dummy_heads=num_dummy_heads,
            use_data_parallel=use_data_parallel,
        )
        self.mlp = Qwen2_5_VLMLP(
            dim,
            intermediate_dim,
            hidden_act=hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            use_data_parallel=use_data_parallel,
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: torch.Tensor,
        output_ws=None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
    ) -> torch.Tensor:
        S, B, H = x.shape
        # norm1: flatten to 2D -> [S*B, H], then reshape back
        x2d = x.reshape(-1, H)
        hidden_states = self.norm1(x2d).reshape(S, B, H)

        # Attention expects [B, S, H]
        hidden_states = rearrange(hidden_states, "s b h -> b s h")
        attn = self.attn(
            hidden_states,
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            output_ws=output_ws,
            forward_metadata=forward_metadata,
        )
        attn = rearrange(attn, "b s h -> s b h")

        # norm2 with fused residual-add: also 2D
        attn2d = attn.reshape(-1, H)
        x_norm_2d, x_after_add_2d = self.norm2(x2d, residual=attn2d)
        x_norm = x_norm_2d.reshape(S, B, H)
        x_after_add = x_after_add_2d.reshape(S, B, H)

        # MLP and final residual
        mlp_out = self.mlp(x_norm)
        x = x_after_add + mlp_out
        return x


class Qwen2_5_VisionPatchMerger(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        padded_context_dim: int,
        spatial_merge_size: int = 2,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        cast_x_before_out_mul: bool = False,
        force_native_norm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.padded_context_dim = padded_context_dim * (spatial_merge_size**2)
        self.ln_q = RMSNorm(
            context_dim,
            eps=1e-6,
            cast_x_before_out_mul=cast_x_before_out_mul,
            force_native=force_native_norm,
        )
        self.mlp = nn.ModuleList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.padded_context_dim,
                    bias=True,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp.0", prefix),
                    parallel_group="replicated" if use_data_parallel else "tp",
                ),
                nn.GELU(),
                RowParallelLinear(
                    self.padded_context_dim,
                    dim,
                    bias=True,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp.2", prefix),
                    parallel_group="replicated" if use_data_parallel else "tp",
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.reshape(-1, x.shape[-1])
        x2d = self.ln_q(x2d)
        x2d = x2d.view(-1, self.hidden_size)  # group into spatial_merge_unit
        mlp_fc1, mlp_act, mlp_fc2 = self.mlp
        x_parallel, _ = mlp_fc1(x2d)
        x_parallel = mlp_act(x_parallel)
        out, _ = mlp_fc2(x_parallel)
        return out


class Qwen2_5_VisionTransformer(nn.Module):
    def __init__(
        self,
        vision_config: Qwen2_5_VLVisionConfig,
        norm_eps: float = 1e-6,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        max_position_embeddings: Optional[int] = None,
    ) -> None:
        super().__init__()

        patch_size: int = vision_config.patch_size
        temporal_patch_size: int = vision_config.temporal_patch_size
        spatial_merge_size: int = vision_config.spatial_merge_size
        self.spatial_merge_size = spatial_merge_size
        self.spatial_merge_unit: int = spatial_merge_size * spatial_merge_size
        in_channels: int = vision_config.in_channels
        hidden_size: int = vision_config.hidden_size
        depth: int = vision_config.depth
        num_heads: int = vision_config.num_heads
        self.fullatt_block_indexes = vision_config.fullatt_block_indexes
        self.window_size = vision_config.window_size
        self.patch_size = vision_config.patch_size
        mlp_hidden_size: int = ((vision_config.intermediate_size + 7) // 8) * 8
        self.use_data_parallel = use_data_parallel
        self.out_hidden_size = vision_config.out_hidden_size
        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            embed_dim=hidden_size,
        )

        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        if _is_cpu and hasattr(vision_config, "original_num_heads"):
            head_dim = hidden_size // vision_config.original_num_heads
        else:
            head_dim = hidden_size // num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList(
            [
                Qwen2_5_VisionBlock(
                    dim=hidden_size,
                    intermediate_dim=mlp_hidden_size,
                    num_heads=num_heads,
                    head_size=head_dim,
                    hidden_act=vision_config.hidden_act,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=add_prefix(f"blocks.{i}", prefix),
                    use_data_parallel=use_data_parallel,
                )
                for i in range(depth)
            ]
        )
        self.merger = Qwen2_5_VisionPatchMerger(
            dim=vision_config.out_hidden_size,
            context_dim=hidden_size,
            padded_context_dim=num_heads * head_dim,
            spatial_merge_size=spatial_merge_size,
            quant_config=quant_config,
            prefix=add_prefix("merger", prefix),
            use_data_parallel=use_data_parallel,
        )

        # Resource prepared for vit cuda graph
        self.max_position_embeddings = max_position_embeddings
        self.enable_cg = _is_cuda and envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()

        self.cuda_graph_runner: Optional[ViTCudaGraphRunner] = None
        if self.enable_cg:
            self.cuda_graph_runner = ViTCudaGraphRunner(self)
        self._geometry_cache = BoundedVisionGeometryCache()

    def clear_geometry_cache(self) -> None:
        if self._geometry_cache is not None:
            self._geometry_cache.clear()

    _refresh_after_direct_weight_update = clear_geometry_cache

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        pos_ids = vision_position_ids(grid_thw, self.spatial_merge_size)
        max_grid_size = int(grid_thw[:, 1:].max())
        # The vision rotary forward takes 1-D position_ids on the input device (grid_thw is CPU).
        rotary_pos_emb_full = self.rotary_pos_emb(
            torch.arange(max_grid_size, device=self.device)
        )
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        if self.enable_cg:
            return self.forward_with_cuda_graph(x, grid_thw)

        # patchify
        x = x.to(device=self.device, dtype=self.dtype)
        x = self.patch_embed(x)

        seq_len, _ = x.size()
        geometry = _resolve_qwen2_5_vision_geometry(
            self, grid_thw, seq_len, x.device, x.dtype
        )

        x = x.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        x = x[geometry.window_index, :, :]
        x = x.reshape(seq_len, -1)

        # pre-compute attention metadata once for all layers (two variants)
        full_metadata = prepare_vision_attention_metadata(
            geometry.cu_seqlens,
            device=x.device,
            max_seqlen=geometry.max_full_seqlen,
        )
        window_metadata = prepare_vision_attention_metadata(
            geometry.cu_window_seqlens,
            device=x.device,
            max_seqlen=geometry.max_window_seqlen,
        )

        # transformers
        x = x.unsqueeze(1)
        for layer_num, blk in enumerate(self.blocks):
            fullatt_indexes = self.fullatt_block_indexes
            if isinstance(fullatt_indexes, torch.Tensor):
                fullatt_indexes = fullatt_indexes.tolist()
            if layer_num in fullatt_indexes:
                cu_seqlens_now = geometry.cu_seqlens
                metadata_now = full_metadata
            else:
                cu_seqlens_now = geometry.cu_window_seqlens
                metadata_now = window_metadata
            x = blk(
                x,
                cu_seqlens=cu_seqlens_now,
                position_embeddings=geometry.position_embeddings,
                forward_metadata=metadata_now,
            )

        # adapter
        x = self.merger(x)
        x = x[geometry.reverse_indices, :]

        return x

    def forward_with_cuda_graph(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        # patchify
        x = x.to(device=self.device, dtype=self.dtype)
        x = self.patch_embed(x)

        seq_len, _ = x.size()
        geometry = _resolve_qwen2_5_vision_geometry(
            self, grid_thw, seq_len, x.device, x.dtype
        )

        # [G, M, hidden]
        x = x.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        x = x[geometry.window_index, :, :]
        x = x.reshape(seq_len, -1)

        return self.cuda_graph_runner.run(
            x=x,
            position_embeddings=geometry.position_embeddings,
            cu_seqlens=geometry.cu_seqlens,
            cu_window_seqlens=geometry.cu_window_seqlens,
            output_indices=geometry.reverse_indices,
            attention_layout_key=(geometry.full_layout, geometry.cu_window_layout),
        )


class Qwen2_5_VLForConditionalGeneration(nn.Module):
    vision_weight_prefixes = ("visual.",)
    # BitandBytes specific attributes
    default_bitsandbytes_target_modules = [
        ".gate_up_proj.",
        ".down_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
    ]
    bitsandbytes_stacked_params_mapping = {
        # shard_name, weight_name, index
        "q_proj": ("qkv_proj", 0),
        "k_proj": ("qkv_proj", 1),
        "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    # Only the text attention stacks q/k/v; the vision attn.qkv_proj is the
    # checkpoint's single attn.qkv tensor, so qkv_proj is scoped to self_attn.
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "self_attn.qkv_proj": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ],
    }
    # To ensure correct weight loading and mapping.
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_substr={
            ".attn.qkv.": ".attn.qkv_proj.",
        },
        orig_to_new_prefix={
            "attn.qkv.": "attn.qkv_proj.",
            # mapping for new names in checkpoint saved after transformers v4.52
            "model.language_model.": "language_model.model.",
            "model.visual.": "visual.",
            # mapping for original checkpoint
            "lm_head.": "language_model.lm_head.",
            "model.": "language_model.model.",
        },
        orig_to_new_suffix={
            ".attn.qkv": ".attn.qkv_proj",
            "attn.qkv": "attn.qkv_proj",
        },
    )

    def __init__(
        self,
        config: Qwen2_5_VLConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.pp_group = get_parallel().pp_group
        self.config = config
        self.use_data_parallel = get_mm().mm_enable_dp_encoder

        if not self.config.encoder_only:
            self.model = Qwen2Model(
                config,
                quant_config,
                prefix=add_prefix("model", prefix),
            )

            if self.pp_group.is_last_rank:
                if self.pp_group.world_size == 1 and self.config.tie_word_embeddings:
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        self.config.vocab_size,
                        self.config.hidden_size,
                        quant_config=quant_config,
                        prefix=add_prefix("lm_head", prefix),
                    )
            else:
                # ranks other than the last rank will have a placeholder layer
                self.lm_head = PPMissingLayer()
        else:
            # encoder_only mode: no language model, so no lm_head needed
            self.lm_head = None

        if should_skip_vision_tower(config):
            self.visual = None
        else:
            vision_quant_config = resolve_vision_quant_config(
                quant_config,
                allow_serialized_fp8=True,
                pass_through_other=True,
                vision_name_mapper=VISION_ATTN_QKV_MAPPER,
            )
            self.visual = Qwen2_5_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=vision_quant_config,
                prefix=add_prefix("visual", prefix),
                use_data_parallel=self.use_data_parallel,
                max_position_embeddings=self.config.max_position_embeddings,
            )

        self.is_mrope_enabled = "mrope_section" in self.config.rope_scaling

        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)

        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def vision_warmup_items(self, *, num_images: int) -> List[MultimodalDataItem]:
        if self.visual is None or not self.pp_group.is_first_rank:
            return []
        return qwen_vl_warmup_items(
            vision_config=self.config.vision_config,
            num_images=num_images,
            device=self.visual.device,
        )

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        expected_dim = getattr(self.visual, "embed_dim", -1)
        if expected_dim == -1:
            vision_conf = self.config.vision_config
            expected_dim = getattr(
                vision_conf, "embed_dim", getattr(vision_conf, "hidden_size", -1)
            )
        raw_patch_dim = 1176

        # Precomputed embeddings passed as plain features skip the vision tower.
        if all(
            not has_deferred_image_preprocess(item)
            and not has_packed_pixel_patches(item)
            and isinstance(item.feature, torch.Tensor)
            and item.feature.dim() == 2
            and (
                item.feature.shape[-1] == expected_dim
                or item.feature.shape[-1] != raw_patch_dim
            )
            for item in items
        ):
            return materialize_pixel_features(
                items, device=self.visual.device, dtype=self.visual.dtype
            )

        if self.use_data_parallel:
            return run_dp_sharded_vision_model_on_items(
                items,
                self.visual,
                image_grid_thw.tolist(),
                rope_type="rope_3d",
                load_local_pixel_values=lambda indices: materialize_pixel_features(
                    [items[idx] for idx in indices],
                    device=self.visual.device,
                    dtype=self.visual.dtype,
                ),
                pixel_values_device=self.visual.device,
                pixel_values_dtype=self.visual.dtype,
            )

        pixel_values = materialize_pixel_features(
            items, device=self.visual.device, dtype=self.visual.dtype
        )
        assert pixel_values.dim() == 2, pixel_values.dim()
        return self.visual(pixel_values, grid_thw=image_grid_thw)

    _lora_pattern = re.compile(
        r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(?:qkv_proj|o_proj|down_proj|gate_up_proj)$"
    )

    def should_apply_lora(self, module_name: str) -> bool:
        return bool(self._lora_pattern.match(module_name))

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        # in qwen-vl, last dim is the same
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(
            self.visual.dtype
        )
        video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()
        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual, pixel_values, video_grid_thw.tolist(), rope_type="rope_3d"
            )
        else:
            video_embeds = self.visual(pixel_values, grid_thw=video_grid_thw)
        return video_embeds

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        """Run forward pass for Qwen2_5-VL.

        Args:
            input_ids: Flattened (concatenated) input_ids corresponding to a
                batch.
            positions: Flattened (concatenated) position ids corresponding to a
                batch.
                **NOTE**: If mrope is enabled (default setting for Qwen2-VL
                opensource models), the shape will be `(3, seq_len)`,
                otherwise it will be `(seq_len,).
                (Use input_metadata.mrope_positions to replace it)
        """
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions

        if not (
            forward_batch.forward_mode.is_decode()
            or not forward_batch.contains_image_inputs()
        ):
            if self.is_mrope_enabled:
                assert positions.ndim == 2 and positions.size(0) == 3, (
                    "multimodal section rotary embedding requires "
                    f"(3, seq_len) positions, but got {positions.size()}"
                )

        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model,
            multimodal_model=self,
            positions=positions,
            pp_proxy_tensors=pp_proxy_tensors,
        )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            if not get_embedding:
                return self.logits_processor(
                    input_ids,
                    hidden_states,
                    self.lm_head,
                    forward_batch,
                    aux_hidden_states,
                )
            else:
                return self.pooler(hidden_states, forward_batch)
        else:
            return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = VL_STACKED_MAPPING.mappings
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "visual" in name and self.visual is None:
                continue

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
            ):
                if "lm_head.weight" in params_dict:
                    lm_head_param = params_dict["lm_head.weight"]
                    weight_loader = getattr(
                        lm_head_param, "weight_loader", default_weight_loader
                    )
                    weight_loader(lm_head_param, loaded_weight)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if (
                    "visual" in name
                    and "up_proj" not in name
                    and "gate_proj" not in name
                ):
                    continue
                name = name.replace(weight_name, param_name)
                layer_id = get_layer_id(name)
                if (
                    layer_id is not None
                    and hasattr(self, "model")
                    and hasattr(self.model, "start_layer")
                    and (
                        layer_id < self.model.start_layer
                        or layer_id >= self.model.end_layer
                    )
                ):
                    continue

                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip loading visual/language model weights
                if (
                    self.config.encoder_only or self.config.language_only
                ) and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if "visual" in name:
                    # adapt to VisionAttention
                    name = name.replace(r"attn.qkv.", r"attn.qkv_proj.")

                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name in params_dict.keys():
                    param = params_dict[name]
                else:
                    continue

                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [
                2,
                num_layers // 2,
                num_layers - 3,
            ]  # Specific layers for EAGLE3 support
        else:
            self.model.layers_to_capture = [val + 1 for val in layer_ids]


EntryClass = [Qwen2_5_VLForConditionalGeneration]
