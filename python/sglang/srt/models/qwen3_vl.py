# Copyright 2025 Qwen Team
# Copyright 2025 SGLang Team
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
"""Inference-only Qwen3-VL model compatible with HuggingFace weights."""

import dataclasses
import logging
import re
from array import array
from collections import defaultdict
from functools import partial
from typing import Callable, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from transformers.activations import ACT2FN

from sglang.media_input.vision_grid import (
    merge_block_positions,
)
from sglang.srt.configs.qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig
from sglang.srt.environ import envs
from sglang.srt.layers.attention.vision import (
    BATCH_BUCKETS,
    FLASHINFER_MAX_SEQLEN_BUCKETS,
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.conv import Conv3dLayer
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
    reject_attn_tp_shard_with_tp_reduce,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    RowParallelLinear,
    resolve_linear_parallel_group,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.parameter import BasevLLMParameter
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.auto_loader import VL_STACKED_MAPPING, WeightsMapper
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3Model
from sglang.srt.multimodal.mm_utils import (
    materialize_multimodal_features,
    run_dp_sharded_vision_model_on_items,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    has_packed_pixel_patches,
    materialize_pixel_features,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    RETAINED_CUDA_IPC_FEATURE_PROXY_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.vision_geometry_cache import (
    BoundedVisionGeometryCache,
    tensor_version_token,
)
from sglang.srt.multimodal.vision_warmup import qwen_vl_warmup_items
from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner
from sglang.srt.runtime_context import (
    get_exec,
    get_mm,
    get_parallel,
    should_skip_vision_tower,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_npu,
    is_sm100_supported,
    round_up,
)

_is_npu = is_npu()
graph_runners_dict = defaultdict(lambda: ViTCudaGraphRunner)
if _is_npu:
    from sglang.srt.hardware_backend.npu.graph_runner.vit_npu_graph_runner import (
        ViTNpuGraphRunner,
    )

    graph_runners_dict["npu"] = ViTNpuGraphRunner

logger = logging.getLogger(__name__)

_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()

# Below this image count the per-image loop beats the vectorized path (which has a
# fixed setup cost; measured crossover ~6 on H20); both give the same result.
_VECTORIZED_VL_POS_EMBED_MIN_IMAGES = 6


@dataclasses.dataclass(frozen=True)
class _Qwen3VisionGeometry:
    pos_embeds: torch.Tensor
    rotary_pos_emb_cos: torch.Tensor
    rotary_pos_emb_sin: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    cu_seqlens_tuple: tuple[int, ...]
    max_seqlen: int


def _build_qwen3_cu_seqlens(
    grid_thw_list: list[list[int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], int]:
    cu_list = [0]
    total = 0
    max_seqlen = 0
    for t, h, w in grid_thw_list:
        hw = int(h) * int(w)
        t_int = int(t)
        if t_int > 0 and hw > max_seqlen:
            max_seqlen = hw
        for _ in range(t_int):
            total += hw
            cu_list.append(total)
    cu_seqlens_tuple = tuple(cu_list)
    cu_seqlens_cpu = torch.tensor(cu_list, dtype=torch.int32)
    cu_seqlens = (
        cu_seqlens_cpu
        if _is_npu
        else cu_seqlens_cpu.to(device=device, non_blocking=True)
    )
    return cu_seqlens, cu_seqlens_cpu, cu_seqlens_tuple, max_seqlen


def _resolve_qwen3_vision_geometry(
    vision: "Qwen3VLMoeVisionModel",
    grid_thw: torch.Tensor | list[list[int]],
    *,
    for_graph: bool,
) -> _Qwen3VisionGeometry:
    """compute or reuse invariant grid geometry with byte-bounded LRU caching"""
    if isinstance(grid_thw, list):
        grid_thw_list = grid_thw
        grid_thw_tensor = None
    else:
        grid_thw_list = grid_thw.tolist()
        grid_thw_tensor = grid_thw

    grid_key = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw_list)
    cache = vision.__dict__.get("_geometry_cache")
    use_cache = cache is not None and not torch.is_grad_enabled()

    if use_cache:
        generation_token = (
            vision._pos_embed_load_version,
            tuple(tensor_version_token(p) for p in vision.pos_embed.parameters()),
            tensor_version_token(vision.rotary_pos_emb.cos_sin_cache),
        )
        cache_key = (
            grid_key,
            vision.dtype,
            vision.device,
            for_graph,
            vision.align_corners if for_graph else True,
        )
        cached = cache.get(cache_key, generation_token=generation_token)
        if cached is not None:
            return cached

    if for_graph:
        if vision.align_corners and vision._use_vectorized_pos_embed(
            len(grid_thw_list)
        ):
            # The vectorized implementation uses linspace coordinates. In graph mode
            # the legacy fallback honors enable_precise_embedding_interpolation, so
            # only use the vectorized path when the active graph interpolation mode
            # is also linspace; otherwise image count would change the output.
            pos_embeds = vision.fast_pos_embed_interpolate_vectorized(grid_thw_list)
        else:
            if grid_thw_tensor is None:
                grid_thw_tensor = torch.tensor(grid_thw_list, dtype=torch.int32)
            pos_embeds = vision.fast_pos_embed_interpolate(grid_thw_tensor)
    else:
        if vision._use_vectorized_pos_embed(len(grid_thw_list)):
            pos_embeds = vision.fast_pos_embed_interpolate_vectorized(grid_thw_list)
        else:
            pos_embeds = vision.fast_pos_embed_interpolate_from_list(grid_thw_list)

    rotary_pos_emb_cos, rotary_pos_emb_sin = vision.rot_pos_emb(grid_thw_list)
    cu_seqlens, cu_seqlens_cpu, cu_seqlens_tuple, max_seqlen = _build_qwen3_cu_seqlens(
        grid_thw_list, vision.device
    )
    geometry = _Qwen3VisionGeometry(
        pos_embeds=pos_embeds,
        rotary_pos_emb_cos=rotary_pos_emb_cos,
        rotary_pos_emb_sin=rotary_pos_emb_sin,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cu_seqlens_tuple=cu_seqlens_tuple,
        max_seqlen=max_seqlen,
    )
    if use_cache:
        cache.put(cache_key, geometry, generation_token=generation_token)
    return geometry


def _prepare_graph_inputs_with_geometry(
    vision: "Qwen3VLMoeVisionModel",
    x: torch.Tensor,
    grid_thw: torch.Tensor | list[list[int]],
) -> tuple[torch.Tensor, _Qwen3VisionGeometry]:
    x = x.to(device=vision.device, dtype=vision.dtype, non_blocking=True)
    x = vision.patch_embed(x)
    geometry = _resolve_qwen3_vision_geometry(vision, grid_thw, for_graph=True)
    x += geometry.pos_embeds
    return x, geometry


def _wrap_param_weight_loader(
    param: nn.Parameter,
    on_loaded: Callable[[], None],
) -> None:
    """wrap a parameter's weight_loader to run on_loaded after weight loads"""
    if isinstance(param, BasevLLMParameter):
        base_weight_loader = param._weight_loader or default_weight_loader
    else:
        base_weight_loader = param.__dict__.get("weight_loader")
        if base_weight_loader is None:
            base_weight_loader = default_weight_loader

    def _wrapped_weight_loader(p, loaded_weight, *args, **kwargs):
        try:
            return base_weight_loader(p, loaded_weight, *args, **kwargs)
        finally:
            on_loaded()

    if isinstance(param, BasevLLMParameter):
        param._weight_loader = _wrapped_weight_loader
    else:
        param.weight_loader = _wrapped_weight_loader


def _resolve_vision_parallel_group(
    *,
    use_data_parallel: bool,
    parallel_group: Optional[LinearParallelGroup],
) -> LinearParallelGroup:
    if use_data_parallel:
        if parallel_group is not None:
            raise ValueError("Explicit vision TP cannot be combined with data parallel")
        return "replicated"
    return "attn_tp" if parallel_group is None else parallel_group


class Qwen3_VisionMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        bias: bool = True,
        hidden_act="silu",
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        parallel_group: Optional[LinearParallelGroup] = None,
    ):
        super().__init__()
        parallel_group = _resolve_vision_parallel_group(
            use_data_parallel=use_data_parallel, parallel_group=parallel_group
        )
        _, tp_size = resolve_linear_parallel_group(parallel_group)
        # TODO: this layer shards over attention TP but reduces over the full TP
        # group without attention DP; reduce over the attention-TP group so
        # attention CP narrower than TP can run it.
        reject_attn_tp_shard_with_tp_reduce(
            type(self).__name__,
            shard_tp_size=tp_size,
            reduces_over_attn_tp=is_dp_attention_enabled(),
            multimodal_encoder=True,
            hint=", or --mm-enable-dp-encoder where the model supports it",
        )
        self.linear_fc1 = ColumnParallelLinear(
            in_features,
            hidden_features,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("linear_fc1", prefix),
            parallel_group=parallel_group,
        )
        self.tp_group = self.linear_fc1.tp_group
        self.linear_fc2 = RowParallelLinear(
            hidden_features,
            in_features,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("linear_fc2", prefix),
            parallel_group=parallel_group,
            use_dp_attention_reduce=is_dp_attention_enabled(),
        )
        self.act = ACT2FN[hidden_act]

        self.can_chunk = (
            (in_features, hidden_features) == (1152, 4304)
            and hidden_act == "gelu_pytorch_tanh"
            and quant_config is None
            and tp_size == 1
            and is_sm100_supported()
        )

    def add_chunk(self, x: torch.Tensor, norm: nn.Module) -> None:
        # Reuse the projection for the tanh GELU. Keep the normalized input
        # and FC2 result local to a single chunk.
        hidden, _ = self.linear_fc1(norm(x))
        nn.functional.gelu(hidden, approximate="tanh", out=hidden)
        output, _ = self.linear_fc2(hidden)
        x.add_(output)

    def forward(self, x: torch.Tensor):
        x_fc1, _ = self.linear_fc1(x)
        mlp_output, _ = self.linear_fc2(self.act(x_fc1))
        return mlp_output


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config, disable_linear: bool = False) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = Conv3dLayer(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
            disable_linear=disable_linear,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )
        return hidden_states


class Qwen3_VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        intermediate_dim: int,
        head_size: Optional[int] = None,
        hidden_act="silu",
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        workspace_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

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
            use_data_parallel=use_data_parallel,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            workspace_buffer=workspace_buffer,
        )
        self.mlp = Qwen3_VisionMLP(
            dim,
            intermediate_dim,
            hidden_act=hidden_act,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            use_data_parallel=use_data_parallel,
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        output_ws: Optional[torch.Tensor] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        max_seqlen: Optional[torch.Tensor] = None,
        sequence_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.norm1(x)
        hidden_states = rearrange(hidden_states, "s b ... -> b s ...")
        attn = self.attn(
            hidden_states,
            cu_seqlens=cu_seqlens,
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            output_ws=output_ws,
            forward_metadata=forward_metadata,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        attn = rearrange(attn, "b s ... -> s b ...")
        x += attn
        return self._apply_mlp(x)

    def _apply_mlp(self, x: torch.Tensor) -> torch.Tensor:
        # Short tails can change the GEMM reduction order. Use the full MLP there.
        chunk_size = 12288
        if (
            self.mlp.can_chunk
            and x.shape[0] >= 32_000
            and not 0 < x.shape[0] % chunk_size < 4096
            and x.shape[1] == 1
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            for chunk in x.split(chunk_size):
                self.mlp.add_chunk(chunk, self.norm2)
            return x

        norm2 = self.norm2(x)
        mlp = self.mlp(norm2)
        x += mlp
        return x


class Qwen3VLMoeVisionPatchMerger(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        padded_context_dim: int,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
        parallel_group: Optional[LinearParallelGroup] = None,
        disable_merger_proj: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.padded_context_dim = padded_context_dim * (spatial_merge_size**2)

        self.use_postshuffle_norm = use_postshuffle_norm
        self.disable_merger_proj = disable_merger_proj

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm = norm_layer(
            self.hidden_size if use_postshuffle_norm else context_dim
        )
        if not disable_merger_proj:
            parallel_group = _resolve_vision_parallel_group(
                use_data_parallel=use_data_parallel, parallel_group=parallel_group
            )
            _, tp_size = resolve_linear_parallel_group(parallel_group)
            # TODO: this layer shards over attention TP but reduces over the full TP
            # group without attention DP; reduce over the attention-TP group so
            # attention CP narrower than TP can run it.
            reject_attn_tp_shard_with_tp_reduce(
                type(self).__name__,
                shard_tp_size=tp_size,
                reduces_over_attn_tp=is_dp_attention_enabled(),
                multimodal_encoder=True,
                hint=", or --mm-enable-dp-encoder where the model supports it",
            )
            self.linear_fc1 = ColumnParallelLinear(
                self.hidden_size,
                self.padded_context_dim,
                bias=True,
                quant_config=quant_config,
                prefix=add_prefix("linear_fc1", prefix),
                parallel_group=parallel_group,
            )
            self.tp_group = self.linear_fc1.tp_group
            self.act_fn = nn.GELU()
            self.linear_fc2 = RowParallelLinear(
                self.padded_context_dim,
                dim,
                bias=True,
                quant_config=quant_config,
                prefix=add_prefix("linear_fc2", prefix),
                parallel_group=parallel_group,
                use_dp_attention_reduce=is_dp_attention_enabled(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)

        if not self.disable_merger_proj:
            x_parallel, _ = self.linear_fc1(x)
            x_parallel = self.act_fn(x_parallel)
            x, _ = self.linear_fc2(x_parallel)
        return x


def _can_fuse_position_embedding(embedding, indices, weights):
    # Sharded embeddings need the collective in VocabParallelEmbedding.forward.
    return (
        indices.shape[1] >= 8192
        and indices.is_cuda
        and torch.version.cuda is not None
        and isinstance(embedding, VocabParallelEmbedding)
        and embedding.tp_size == 1
        and isinstance(embedding.quant_method, UnquantizedEmbeddingMethod)
        and embedding.output_dtype in (None, torch.bfloat16)
        and embedding.weight.dtype == weights.dtype == torch.bfloat16
        and embedding.weight.is_contiguous()
        and not torch.is_grad_enabled()
    )


def _fused_position_embedding(embedding, indices, weights, grids, merge_size):
    if not _can_fuse_position_embedding(embedding, indices, weights):
        return None

    from sglang.kernels.ops.embeddings.weighted_position_embedding import (
        weighted_position_embedding,
    )

    # Reorder patch numbers instead of 1152-wide vectors.
    rows = torch.arange(indices.shape[1], device=indices.device)
    parts = []
    offset = 0
    for t, h, w in grids:
        frame = rows[offset : offset + h * w].view(
            h // merge_size, merge_size, w // merge_size, merge_size
        )
        parts.append(frame.transpose(1, 2).reshape(-1).expand(t, -1).reshape(-1))
        offset += h * w
    order = parts[0] if len(parts) == 1 else torch.cat(parts)
    return weighted_position_embedding(embedding.weight, indices, weights, order)


class Qwen3VLMoeVisionModel(nn.Module):
    def __init__(
        self,
        vision_config: Qwen3VLVisionConfig,
        norm_eps: float = 1e-6,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.num_position_embeddings = vision_config.num_position_embeddings
        self.num_grid_per_side = int(self.num_position_embeddings**0.5)
        self.num_grid = self.num_grid_per_side * self.num_grid_per_side
        self.align_corners = get_exec().kernel.enable_precise_embedding_interpolation
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.temporal_patch_size = vision_config.temporal_patch_size
        self.use_data_parallel = use_data_parallel
        # layer indexes of which layer's output should be deep-stacked
        self.deepstack_visual_indexes = vision_config.deepstack_visual_indexes
        self.disable_merger_proj = getattr(vision_config, "disable_merger_proj", False)
        merger_out_dim = (
            self.hidden_size * self.spatial_merge_unit
            if self.disable_merger_proj
            else vision_config.out_hidden_size
        )
        self.out_hidden_size = merger_out_dim * (1 + len(self.deepstack_visual_indexes))
        self.patch_embed = Qwen3VLVisionPatchEmbed(config=vision_config)
        if self.pp_group.is_first_rank:
            self.pos_embed = VocabParallelEmbedding(
                self.num_position_embeddings,
                self.hidden_size,
                quant_config=quant_config,
                enable_tp=not use_data_parallel,
                use_attn_tp_group=is_dp_attention_enabled() and not use_data_parallel,
                prefix=add_prefix("pos_embed", prefix),
            )
        else:
            self.pos_embed = PPMissingLayer()

        if _is_cpu and _is_cpu_amx_available:
            from sglang.srt.layers.layernorm import LayerNorm

            norm_layer = partial(LayerNorm, eps=norm_eps, dtype=self.dtype)
        else:
            norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        if _is_cpu and hasattr(vision_config, "original_num_heads"):
            head_dim = self.hidden_size // vision_config.original_num_heads
        else:
            head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            rotary_dim=head_dim // 2,
            max_position=8192,
            base=10000.0,
            is_neox_style=True,
        )

        workspace_buffer = None
        if get_mm().mm_attention_backend == "flashinfer_cudnn":
            if torch.cuda.is_available() and (not _is_npu):
                ws_device = torch.device("cuda", torch.cuda.current_device())
            else:
                ws_device = self.device
            workspace_buffer = torch.empty(
                FLASHINFER_WORKSPACE_SIZE_BYTES,
                dtype=torch.uint8,
                device=ws_device,
            )

        self.blocks = nn.ModuleList(
            [
                Qwen3_VisionBlock(
                    dim=self.hidden_size,
                    num_heads=self.num_heads,
                    intermediate_dim=vision_config.intermediate_size,
                    head_size=head_dim,
                    hidden_act=vision_config.hidden_act,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=add_prefix(f"blocks.{layer_idx}", prefix),
                    use_data_parallel=use_data_parallel,
                    workspace_buffer=workspace_buffer,
                )
                for layer_idx in range(vision_config.depth)
            ]
        )
        self.merger = Qwen3VLMoeVisionPatchMerger(
            dim=vision_config.out_hidden_size,
            context_dim=self.hidden_size,
            padded_context_dim=self.num_heads * head_dim,
            norm_layer=norm_layer,
            spatial_merge_size=self.spatial_merge_size,
            quant_config=quant_config,
            prefix=add_prefix("merger", prefix),
            use_data_parallel=use_data_parallel,
            disable_merger_proj=self.disable_merger_proj,
        )

        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLMoeVisionPatchMerger(
                    dim=vision_config.out_hidden_size,
                    context_dim=self.hidden_size,
                    padded_context_dim=self.num_heads * head_dim,
                    spatial_merge_size=self.spatial_merge_size,
                    use_postshuffle_norm=True,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=add_prefix(f"deepstack_merger_list.{layer_idx}", prefix),
                    use_data_parallel=use_data_parallel,
                    disable_merger_proj=self.disable_merger_proj,
                )
                for layer_idx in range(len(self.deepstack_visual_indexes))
            ]
        )

        self.tp_size = 1 if use_data_parallel else get_parallel().tp_size
        self._pos_embed_load_version = 0
        self._geometry_cache: Optional[BoundedVisionGeometryCache] = None
        if self.pp_group.is_first_rank:
            self._geometry_cache = BoundedVisionGeometryCache()
            for param in self.pos_embed.parameters():
                _wrap_param_weight_loader(param, self.clear_geometry_cache)
        self.graph_runners = graph_runners_dict[self.device.type](self)

    def clear_geometry_cache(self) -> None:
        self._pos_embed_load_version += 1
        if self._geometry_cache is not None:
            self._geometry_cache.clear()

    _refresh_after_direct_weight_update = clear_geometry_cache

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def rot_pos_emb(
        self, grid_thw: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # grid_thw is a list here: build the positions directly, without
        # vision_position_ids' extra call and tensor check per forward
        pos_ids = []
        for t, h, w in grid_thw:
            base = merge_block_positions(h, w, self.spatial_merge_size)
            pos_ids.append(base if t == 1 else base.repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0).to(self.device, non_blocking=True)
        max_grid_size = max(max(h, w) for _, h, w in grid_thw)

        # Use pre-computed cos_sin_cache from RotaryEmbedding
        cos, sin = self.rotary_pos_emb.get_cos_sin(max_grid_size)

        cos_combined = cos[pos_ids].flatten(1)
        sin_combined = sin[pos_ids].flatten(1)

        return cos_combined, sin_combined

    def _get_interpolation_indices(self, dim_size: int) -> torch.Tensor:
        """
        Compute continuous interpolation indices for a single dimension.

        Returns continuous indices.
        """
        if self.align_corners:
            indices = np.linspace(
                0, self.num_grid_per_side - 1, dim_size, dtype=np.float32
            )
        else:
            indices = (np.arange(dim_size, dtype=np.float32) + 0.5) * (
                self.num_grid_per_side / dim_size
            ) - 0.5
            indices = np.clip(indices, 0, self.num_grid_per_side - 1)
        return indices

    def _calculate_indices_and_weights(self, h_idxs, w_idxs):
        """
        Compute bilinear interpolation indices and weights.

        Returns tuple of (indices, weights), each as 4 numpy arrays for the 4 corner points.
        """
        h_f = np.floor(h_idxs).astype(np.int64)
        h_c = np.clip(h_f + 1, 0, self.num_grid_per_side - 1)
        dh = h_idxs - h_f

        w_f = np.floor(w_idxs).astype(np.int64)
        w_c = np.clip(w_f + 1, 0, self.num_grid_per_side - 1)
        dw = w_idxs - w_f

        side = self.num_grid_per_side

        indices = [
            (h_f[:, None] * side + w_f).flatten(),
            (h_f[:, None] * side + w_c).flatten(),
            (h_c[:, None] * side + w_f).flatten(),
            (h_c[:, None] * side + w_c).flatten(),
        ]
        weights = [
            ((1 - dh)[:, None] * (1 - dw)).flatten(),
            ((1 - dh)[:, None] * dw).flatten(),
            (dh[:, None] * (1 - dw)).flatten(),
            (dh[:, None] * dw).flatten(),
        ]
        return indices, weights

    def _get_position_embedding(self, patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        """
        Tile and reorganize position embeddings to align with the token sequence.
        """
        result_parts = []
        merge_size = self.spatial_merge_size

        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pos_embed = pos_embed.repeat(t, 1)

            h_merge = h // merge_size
            w_merge = w // merge_size

            pos_embed = (
                pos_embed.view(t, h_merge, merge_size, w_merge, merge_size, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )

            result_parts.append(pos_embed)

        return torch.cat(result_parts, dim=0)

    def fast_pos_embed_interpolate_from_list(self, grid_thw):
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        for t, h, w in grid_thw:
            h_idxs = torch.linspace(
                0, num_grid_per_side - 1, h, dtype=torch.float32, device=self.device
            )
            w_idxs = torch.linspace(
                0, num_grid_per_side - 1, w, dtype=torch.float32, device=self.device
            )

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.dtype)

            fused = _fused_position_embedding(
                self.pos_embed, indices, weights, [(t, h, w)], m_size
            )
            if fused is not None:
                if len(grid_thw) == 1:
                    return fused
                outputs.append(fused)
                continue

            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)

            combined = combined.reshape(
                h // m_size, m_size, w // m_size, m_size, hidden_dim
            )
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def _use_vectorized_pos_embed(self, num_images: int) -> bool:
        """Use the vectorized path only past a few images.

        It drops the per-image loop but has a fixed setup cost, so the loop is
        faster for a handful of images. Both give the same result.
        """
        return num_images >= _VECTORIZED_VL_POS_EMBED_MIN_IMAGES

    def fast_pos_embed_interpolate_vectorized(self, grid_thw):
        """Vectorized fast_pos_embed_interpolate_from_list (no per-image loop).

        Same result as the loop version; the cost no longer scales with the number
        of images.
        """
        num_grid_per_side = self.num_grid_per_side
        m = self.spatial_merge_size
        dtype = self.dtype
        device = self.device

        grid_list = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
        ts = [int(g[0]) for g in grid_list]
        hs = [int(g[1]) for g in grid_list]
        ws = [int(g[2]) for g in grid_list]
        num_images = len(grid_list)

        hw_list = [h * w for h, w in zip(hs, ws)]  # base tokens / frame / image
        thw_list = [t * s for t, s in zip(ts, hw_list)]  # output tokens / image
        total_hw = sum(hw_list)
        total_out = sum(thw_list)

        def _exclusive_prefix(sizes):
            out, acc = [], 0
            for s in sizes:
                out.append(acc)
                acc += s
            return torch.tensor(out, device=device, dtype=torch.long)

        hw_off = _exclusive_prefix(hw_list)  # image offset in the base layout
        thw_off = _exclusive_prefix(thw_list)  # image offset in the output layout
        image_arange = torch.arange(num_images, device=device)

        # --- 1. per base-token image id + local (row, col) (single frame) ---
        base_image_id = torch.repeat_interleave(
            image_arange, torch.tensor(hw_list, device=device)
        )
        base_local = torch.arange(total_hw, device=device) - hw_off[base_image_id]
        w_of = torch.tensor(ws, device=device)[base_image_id]
        row = base_local // w_of
        col = base_local % w_of

        # per-size linspace LUT (one entry per unique h/w), so images of the same
        # size share coords without the per-image loop
        uniq_h, inv_h = torch.unique(
            torch.tensor(hs, device=device), return_inverse=True
        )
        uniq_w, inv_w = torch.unique(
            torch.tensor(ws, device=device), return_inverse=True
        )
        h_luts = [
            torch.linspace(0, num_grid_per_side - 1, int(h), device=device)
            for h in uniq_h.tolist()
        ]
        w_luts = [
            torch.linspace(0, num_grid_per_side - 1, int(w), device=device)
            for w in uniq_w.tolist()
        ]
        h_lut_off = _exclusive_prefix([len(x) for x in h_luts])
        w_lut_off = _exclusive_prefix([len(x) for x in w_luts])
        h_idxs = torch.cat(h_luts)[h_lut_off[inv_h[base_image_id]] + row]
        w_idxs = torch.cat(w_luts)[w_lut_off[inv_w[base_image_id]] + col]

        h_floor = h_idxs.to(torch.long)
        w_floor = w_idxs.to(torch.long)
        h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
        w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)
        dh = h_idxs - h_floor
        dw = w_idxs - w_floor
        # bilinear weights (same form as ..._from_list)
        w11 = dh * dw
        w10 = dh - w11
        w01 = dw - w11
        w00 = 1 - dh - w01

        base_h = h_floor * num_grid_per_side
        base_h_ceil = h_ceil * num_grid_per_side
        indices = torch.stack(
            [
                base_h + w_floor,
                base_h + w_ceil,
                base_h_ceil + w_floor,
                base_h_ceil + w_ceil,
            ],
            dim=0,
        )
        weights = torch.stack([w00, w01, w10, w11], dim=0).to(dtype=dtype)

        # --- 2. temporal repeat (gather) ---
        out_image_id = torch.repeat_interleave(
            image_arange, torch.tensor(thw_list, device=device)
        )
        pos_in_image = torch.arange(total_out, device=device) - thw_off[out_image_id]
        hw_of_out = torch.tensor(hw_list, device=device)[out_image_id]
        frame_idx = pos_in_image // hw_of_out
        local_idx = pos_in_image % hw_of_out
        src = hw_off[out_image_id] + local_idx

        # --- 3. spatial-merge reorder (scatter) ---
        all_w = torch.tensor(ws, device=device)[out_image_id]
        rows = local_idx // all_w
        cols = local_idx % all_w
        out_within = (
            frame_idx * hw_of_out
            + ((rows // m) * (all_w // m) + (cols // m)) * m * m
            + (rows % m) * m
            + (cols % m)
        )
        dst = out_within + thw_off[out_image_id]
        if _can_fuse_position_embedding(self.pos_embed, indices, weights):
            from sglang.kernels.ops.embeddings.weighted_position_embedding import (
                weighted_position_embedding,
            )

            order = torch.empty_like(src)
            order[dst] = src
            return weighted_position_embedding(
                self.pos_embed.weight, indices, weights, order
            )

        embeds = self.pos_embed(indices) * weights[:, :, None]
        patch = embeds.sum(dim=0)[src]
        merged = torch.empty_like(patch)
        merged[dst] = patch
        return merged

    def bucket_flashinfer_max_seqlen(self, real_max_seqlen: int) -> int:
        if real_max_seqlen <= 0:
            return FLASHINFER_MAX_SEQLEN_BUCKETS[0]
        return next(
            (s for s in FLASHINFER_MAX_SEQLEN_BUCKETS if s >= real_max_seqlen),
            # For large sequences (> max bucket), round up to a multiple of
            # the largest bucket to avoid under-estimation.
            round_up(real_max_seqlen, FLASHINFER_MAX_SEQLEN_BUCKETS[-1]),
        )

    def fast_pos_embed_interpolate(self, grid_thw):
        """Interpolate position embeddings for (batch, 3) size input dimensions.

        Performs bilinear interpolation on spatial dimensions (height, width) and replicates
        along temporal dimension. The result is reorganized according to spatial_merge_size.

        Args:
            grid_thw: Tensor of shape [batch_size, 3] with (temporal, height, width) dimensions
                     in patches for each sample.

        Returns:
            Interpolated position embeddings tensor.
        """
        grid_thw_cpu = grid_thw.cpu().numpy()

        # transfer data to CPU before loop
        temporal_dims = grid_thw_cpu[:, 0].tolist()
        height_dims = grid_thw_cpu[:, 1].tolist()
        width_dims = grid_thw_cpu[:, 2].tolist()

        device = self.pos_embed.weight.device
        dtype = self.pos_embed.weight.dtype

        patches_size = [h * w for h, w in zip(height_dims, width_dims)]
        total_patches = sum(patches_size)
        all_indices_np = np.zeros((4, total_patches), dtype=np.int64)
        all_weights_np = np.zeros((4, total_patches), dtype=np.float32)

        current_idx = 0

        # calculate indices and weights on CPU
        for t, h, w in zip(temporal_dims, height_dims, width_dims):
            h_idxs = self._get_interpolation_indices(h)
            w_idxs = self._get_interpolation_indices(w)

            indices, weights = self._calculate_indices_and_weights(h_idxs, w_idxs)

            end_idx = current_idx + h * w
            for i in range(4):
                all_indices_np[i, current_idx:end_idx] = indices[i]
                all_weights_np[i, current_idx:end_idx] = weights[i]
            current_idx = end_idx

        # The driver stages a pageable non-blocking copy without waiting for queued
        # work (measured up to 2 MB); pinning it first costs more per call.
        idx_tensor = torch.from_numpy(all_indices_np).to(device, non_blocking=True)
        weight_tensor = (
            torch.from_numpy(all_weights_np).to(dtype).to(device, non_blocking=True)
        )

        # calculate interpolation
        fused = _fused_position_embedding(
            self.pos_embed,
            idx_tensor,
            weight_tensor,
            zip(temporal_dims, height_dims, width_dims),
            self.spatial_merge_size,
        )
        if fused is not None:
            return fused
        pos_embeds = self.pos_embed(idx_tensor.view(-1))
        pos_embeds = pos_embeds.view(4, total_patches, -1)
        patch_pos_embeds = (pos_embeds * weight_tensor.unsqueeze(-1)).sum(dim=0)
        patch_pos_embeds = patch_pos_embeds.split(patches_size)
        return self._get_position_embedding(
            patch_pos_embeds, temporal_dims, height_dims, width_dims
        )

    def compute_flashinfer_batch_offsets_packed(
        self,
        token_cu_seqlens: np.ndarray,
        *,
        elem_per_token: int,
    ) -> np.ndarray:
        """
        Build packed *element* indptrs for FlashInfer cuDNN prefill.

        Input:
        token_cu_seqlens: (B+1,) token indptr
        elem_per_token: per-token element width on THIS TP rank
                        (usually hidden_size / attn_tp_size)

        Output:
        packed_offsets: (3 * (B_padded + 1),) int32
            [qk_indptr, v_indptr, o_indptr] concatenated,
            each indptr is (B_padded + 1,) in element units.
        """
        assert token_cu_seqlens.ndim == 1 and token_cu_seqlens.size >= 2
        B = int(token_cu_seqlens.size - 1)
        B_padded = self.bucket_flashinfer_batch_size(B)

        # token indptr -> pad to (B_padded+1,) by appending total_tokens for extra empty sequences
        token_indptr = token_cu_seqlens.astype(np.int64, copy=False)  # (B+1,)
        if B_padded != B:
            pad = np.full((B_padded - B,), token_indptr[-1], dtype=token_indptr.dtype)
            token_indptr = np.concatenate([token_indptr, pad], axis=0)  # (B_padded+1,)

        # convert token indptr -> element indptr
        elem_indptr = (token_indptr * int(elem_per_token)).astype(
            np.int32
        )  # (B_padded+1,)

        # q/k/v/o in this ViT path share the same indptr
        return np.concatenate([elem_indptr, elem_indptr, elem_indptr], axis=0)

    def bucket_flashinfer_batch_size(self, batch_size: int) -> int:
        """Bucketize batch size for cuDNN graph caching."""
        return next(
            (b for b in BATCH_BUCKETS if b >= batch_size),
            round_up(batch_size, BATCH_BUCKETS[0]),
        )

    def compute_flashinfer_sequence_lengths_padded(
        self,
        token_cu_seqlens: np.ndarray,
    ) -> np.ndarray:
        """
        token_cu_seqlens: (B+1,) token indptr
        return: (B_padded,) token lengths (padded with 0)
        """
        assert token_cu_seqlens.ndim == 1 and token_cu_seqlens.size >= 2
        B = int(token_cu_seqlens.size - 1)

        seq_lens = (token_cu_seqlens[1:] - token_cu_seqlens[:-1]).astype(
            np.int32
        )  # (B,)

        B_padded = self.bucket_flashinfer_batch_size(B)
        if B_padded != B:
            pad = np.zeros((B_padded - B,), dtype=np.int32)
            seq_lens = np.concatenate([seq_lens, pad], axis=0)  # (B_padded,)
        return seq_lens

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        if envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get():
            if _is_npu:
                return self.forward_with_npu_graph(x, grid_thw)
            return self.forward_with_cuda_graph(x, grid_thw)

        x = x.to(device=self.device, dtype=self.dtype, non_blocking=True)
        x = self.patch_embed(x)

        geometry = _resolve_qwen3_vision_geometry(self, grid_thw, for_graph=False)
        x += geometry.pos_embeds

        rotary_pos_emb_cos = geometry.rotary_pos_emb_cos
        rotary_pos_emb_sin = geometry.rotary_pos_emb_sin
        cu_seqlens = geometry.cu_seqlens

        # ---- pre-compute attention metadata once for all layers ----
        packed_indptrs = None
        flashinfer_sequence_lengths = None
        flashinfer_max_seqlen = 0

        if get_mm().mm_attention_backend == "flashinfer_cudnn":
            token_cu_seqlens = geometry.cu_seqlens_cpu.numpy()
            flashinfer_max_seqlen = self.bucket_flashinfer_max_seqlen(
                geometry.max_seqlen
            )

            # (B_padded,) token lengths
            seq_lens_padded = self.compute_flashinfer_sequence_lengths_padded(
                token_cu_seqlens
            )

            # element-per-token width on THIS ATTENTION TP rank
            attn_tp_size = 1 if self.use_data_parallel else self.tp_size
            elem_per_token = self.hidden_size // attn_tp_size

            # (3*(B_padded+1),) packed element indptrs
            offsets_packed = self.compute_flashinfer_batch_offsets_packed(
                token_cu_seqlens,
                elem_per_token=elem_per_token,
            )

            flashinfer_sequence_lengths = (
                torch.from_numpy(seq_lens_padded)
                .to(device=self.device, dtype=torch.int32, non_blocking=True)
                .view(-1, 1, 1, 1)
            )
            packed_indptrs = torch.from_numpy(offsets_packed).to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )

        # SDPA reads the host offsets instead of copying cu_seqlens back in every block.
        actual_seq_lengths_cpu = None
        if not _is_npu and get_mm().mm_attention_backend in ("sdpa", "auto"):
            actual_seq_lengths_cpu = list(geometry.cu_seqlens_tuple[1:])
        forward_metadata = prepare_vision_attention_metadata(
            cu_seqlens,
            device=self.device,
            max_seqlen=geometry.max_seqlen,
            actual_seq_lengths_cpu=actual_seq_lengths_cpu,
            packed_indptrs=packed_indptrs,
            sequence_lengths=flashinfer_sequence_lengths,
            flashinfer_max_seqlen=flashinfer_max_seqlen,
        )

        x = x.unsqueeze(1)

        deepstack_feature_lists = []
        num_deepstack_captured = 0

        for layer_num, blk in enumerate(self.blocks):
            x = blk(
                x,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                forward_metadata=forward_metadata,
            )

            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[num_deepstack_captured](
                    x
                )
                deepstack_feature_lists.append(deepstack_feature)
                num_deepstack_captured += 1
        x = self.merger(x)
        hidden_states = torch.cat(
            [x] + deepstack_feature_lists, dim=1
        )  # [seq_len, hidden_size * (1 + depth_of_deepstack)]
        return hidden_states

    def forward_with_npu_graph(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        x, geometry = _prepare_graph_inputs_with_geometry(self, x, grid_thw)
        return self.graph_runners.run(
            x=x,
            rotary_pos_emb_cos=geometry.rotary_pos_emb_cos,
            rotary_pos_emb_sin=geometry.rotary_pos_emb_sin,
            cu_seqlens=geometry.cu_seqlens_cpu,
            output_indices=None,
            attention_layout_key=(geometry.cu_seqlens_tuple, None),
        )

    def forward_with_cuda_graph(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        x, geometry = _prepare_graph_inputs_with_geometry(self, x, grid_thw)
        return self.graph_runners.run(
            x=x,
            position_embeddings=None,
            rotary_pos_emb_cos=geometry.rotary_pos_emb_cos,
            rotary_pos_emb_sin=geometry.rotary_pos_emb_sin,
            cu_seqlens=geometry.cu_seqlens,
            cu_window_seqlens=None,
            output_indices=None,
            attention_layout_key=(geometry.cu_seqlens_tuple, None),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("attn.qkv.", "attn.q.", "q"),
            ("attn.qkv.", "attn.k.", "k"),
            ("attn.qkv.", "attn.v.", "v"),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        self.clear_geometry_cache()
        return loaded_params

    def _prepare_graph_inputs(
        self, x: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x, geometry = _prepare_graph_inputs_with_geometry(self, x, grid_thw)
        return (
            x,
            geometry.cu_seqlens_cpu,
            geometry.rotary_pos_emb_cos,
            geometry.rotary_pos_emb_sin,
        )


class Qwen3LLMModel(Qwen3Model):
    def __init__(
        self,
        *,
        config: Qwen3VLConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        if not self.pp_group.is_first_rank:
            assert self.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to len(deepstack_visual_indexes)"
            )

        self.hidden_size = config.hidden_size
        self.deepstack_embed_to_decoder_layer = range(
            len(config.vision_config.deepstack_visual_indexes)
        )
        # Use HF deepstack order only if rl_on_policy_target is set;
        # otherwise, retain original order for inference accuracy.
        self.use_hf_deepstack_order = (
            get_exec().deterministic.rl_on_policy_target is not None
        )

    def get_deepstack_embeds(
        self, layer_idx: int, input_deepstack_embeds: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Get deepstack embeddings for a given layer index, or None if not applicable."""
        if (
            input_deepstack_embeds is None
            or layer_idx not in self.deepstack_embed_to_decoder_layer
        ):
            return None
        sep = self.hidden_size * layer_idx
        return input_deepstack_embeds[:, sep : sep + self.hidden_size]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:

        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        aux_hidden_states = AuxHiddenStateList()
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer]
        ):
            layer_idx = layer_idx + self.start_layer
            capture_output = (
                aux_hidden_states.capture
                if layer_idx in self.layers_to_capture
                else None
            )

            if self.use_hf_deepstack_order:
                # HF-order path (RL on-policy / FSDP). SGLang applies residual at the START of the
                # next layer, so to match HF's (hidden_states + residual) + deepstack, deepstack for
                # the previous layer is added after residual via post_residual_addition.
                deepstack_embeds = self.get_deepstack_embeds(
                    layer_idx - 1, input_deepstack_embeds
                )
                hidden_states = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    post_residual_addition=deepstack_embeds,
                    capture_output=capture_output,
                )
            else:
                # Inference path: add deepstack directly to hidden_states at the end of the layer
                # (original, grounding-correct order).
                hidden_states = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    capture_output=capture_output,
                )
                if (
                    input_deepstack_embeds is not None
                    and layer_idx in self.deepstack_embed_to_decoder_layer
                ):
                    sep = self.hidden_size * layer_idx
                    hidden_states = residual_batch.add_to_output(
                        hidden_states,
                        forward_batch,
                        input_deepstack_embeds[:, sep : sep + self.hidden_size],
                    )

        # Handle deepstack for the last processed layer (HF-order path only).
        last_deepstack = (
            self.get_deepstack_embeds(self.end_layer - 1, input_deepstack_embeds)
            if self.use_hf_deepstack_order
            else None
        )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            self.norm,
            post_residual_addition=last_deepstack,
            skip_empty=True,
        )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


# Matched per dotted component, so `final_layernorm` and friends stay clear.
IMAGE_GENERATION_HEAD_RE = re.compile(r"(?:x_embedder|t_embedder|final_layer)\d*")


# HiDream-O1-Image ships a stock qwen3_vl config and declares this architecture, but
# bolts a flow-matching pixel head onto the backbone. load_weights drops names it has
# no parameter for, so without this the server starts clean and then answers empty.
def check_not_image_generation_head(name: str) -> None:
    if not any(IMAGE_GENERATION_HEAD_RE.fullmatch(part) for part in name.split(".")):
        return
    raise ValueError(
        f"Weight '{name}' belongs to a pixel-level image-generation head. This "
        "checkpoint (e.g. HiDream-ai/HiDream-O1-Image) only borrows the Qwen3-VL "
        "architecture string and generates images rather than text, so it cannot be "
        "loaded as Qwen3-VL. Serve it with the diffusion runtime instead, e.g. "
        "`sglang serve --model-path HiDream-ai/HiDream-O1-Image`; that dispatch keys "
        "off the model path, so keep the checkpoint's original directory name."
    )


# Matches mm_schedule._DEFAULT_IMAGE_VIT_MAX_PATCHES_PER_CALL so 5x 1080p images
# (~40,800 patches) stay in one ViT call while long whole-item videos split.
_DEFAULT_VIT_MAX_PATCHES_PER_CALL = 40960


def _resolve_vit_max_patches_per_call() -> int:
    max_patches = envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.get()
    if max_patches is None:
        return _DEFAULT_VIT_MAX_PATCHES_PER_CALL
    return max_patches


def _plan_visual_patch_chunks(
    item_row_counts: List[int],
    grid_rows: List[Tuple[int, int, int]],
    max_patches: int,
) -> List[List[Tuple[int, int, int, int, int, int]]]:
    # Entry layout: (item_idx, local_patch_offset, global_patch_offset, t, h, w).
    chunks: List[List[Tuple[int, int, int, int, int, int]]] = []
    current: List[Tuple[int, int, int, int, int, int]] = []
    current_patches = 0
    global_offset = 0
    row_cursor = 0

    for item_idx, row_count in enumerate(item_row_counts):
        local_offset = 0
        for _ in range(row_count):
            t, h, w = grid_rows[row_cursor]
            row_cursor += 1
            frame_patches = h * w
            row_patches = t * frame_patches
            if row_patches <= max_patches:
                if current and current_patches + row_patches > max_patches:
                    chunks.append(current)
                    current = []
                    current_patches = 0
                current.append((item_idx, local_offset, global_offset, t, h, w))
                current_patches += row_patches
            else:
                if current:
                    chunks.append(current)
                    current = []
                    current_patches = 0
                # Qwen3-VL ViT attention, pos-embed, and 2D RoPE are independent per
                # temporal patch; a single spatial frame (t <= 1) cannot be split.
                if t <= 1 or frame_patches <= 0:
                    chunks.append([(item_idx, local_offset, global_offset, t, h, w)])
                else:
                    max_t = max(1, max_patches // frame_patches)
                    for t_start in range(0, t, max_t):
                        sub_t = min(max_t, t - t_start)
                        delta = t_start * frame_patches
                        chunks.append(
                            [
                                (
                                    item_idx,
                                    local_offset + delta,
                                    global_offset + delta,
                                    sub_t,
                                    h,
                                    w,
                                )
                            ]
                        )
            local_offset += row_patches
            global_offset += row_patches

    if current:
        chunks.append(current)
    return chunks


class Qwen3VLForConditionalGeneration(nn.Module):
    supports_cuda_vmm_feature_transport = True
    vision_weight_prefixes = ("visual.",)
    # Vision attention, position embedding and rotary are per temporal patch, so
    # a long video is encoded one temporal patch per frame group. Read from this
    # class only: a subclass declares it once validated.
    video_frame_group_temporal_patches = 1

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
        config: Qwen3VLConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen3LLMModel,
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.quant_config = quant_config

        self.use_data_parallel = get_mm().mm_enable_dp_encoder

        self.language_model_only = getattr(config, "language_model_only", False)
        if should_skip_vision_tower(config):
            self.visual = None
        else:
            vision_quant_config = resolve_vision_quant_config(
                quant_config,
                vision_name_mapper=VISION_ATTN_QKV_MAPPER,
                preserved_types=(ModelSlimConfig,),
                preserved_name_mapper=Qwen3VLForConditionalGeneration.hf_to_sglang_mapper,
            )
            # MoE and Qwen3.5 keep only the text config in self.config.
            self.vision_config = config.vision_config
            self.visual = Qwen3VLMoeVisionModel(
                self.vision_config,
                quant_config=vision_quant_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                prefix=add_prefix("model.visual", prefix),
                use_data_parallel=self.use_data_parallel,
            )

        # TODO: make it more elegant
        if language_model_cls is Qwen3LLMModel:
            self.config: Qwen3VLConfig = config  # for qwen3-vl
        else:
            self.config = config.text_config  # for qwen3-omni / qwen3-vl-moe
            self.config.encoder_only = getattr(config, "encoder_only", False)
            self.config.language_only = getattr(config, "language_only", False)
            # Propagate tie_word_embeddings from parent config. In transformers
            # v5.5.3+, Qwen3VLMoeTextConfig sets tie_word_embeddings=True by
            # default but the actual model checkpoint has a separate lm_head.
            # The parent Qwen3VLMoeConfig correctly has tie_word_embeddings=False.
            if hasattr(config, "tie_word_embeddings"):
                self.config.tie_word_embeddings = config.tie_word_embeddings

        if not hasattr(config, "encoder_only") or not config.encoder_only:
            self.model = language_model_cls(
                config=self.config,
                quant_config=quant_config,
                prefix=add_prefix("model.language_model", prefix),
            )
            if self.pp_group.is_last_rank:
                if (
                    self.pp_group.world_size == 1
                    and self.config.tie_word_embeddings
                    and not (_is_cpu and _is_cpu_amx_available)
                ):
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        self.config.vocab_size,
                        self.config.hidden_size,
                        quant_config=quant_config,
                        use_attn_tp_group=get_parallel().enable_dp_lm_head,
                        prefix=add_prefix("lm_head", prefix),
                    )
            else:
                self.lm_head = PPMissingLayer()
        else:
            # encoder_only mode: no language model, so no lm_head needed
            self.lm_head = None

        self.is_mrope_enabled = (
            not self.language_model_only and "mrope_section" in self.config.rope_scaling
        )

        self.logits_processor = LogitsProcessor(self.config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        self.capture_aux_hidden_states = False
        # like {8:0, 16:1, 24:2}, which stands for the captured deepstack features on
        # 8, 16, 24 layer will be merged to 0, 1, 2 layer of decoder output hidden_states

        # deepstack
        if not self.language_model_only:
            self.deepstack_visual_indexes = (
                config.vision_config.deepstack_visual_indexes
            )
            self.num_deepstack_embeddings = len(self.deepstack_visual_indexes)
            # Only enable deepstack when the checkpoint declares deepstack
            # capture layers (Qwen4-Exp ships an empty list).
            self.use_deepstack = (
                {Modality.IMAGE: True, Modality.VIDEO: True}
                if self.num_deepstack_embeddings > 0
                else {}
            )
        else:
            self.deepstack_visual_indexes = []
            self.num_deepstack_embeddings = 0
            self.use_deepstack = {}

        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    def video_embedding_bytes_per_token(self) -> int:
        # The weights' element size; a quantized tower can only make this an underestimate.
        visual = require_vision_tower(self.visual, type(self).__name__)
        return visual.out_hidden_size * visual.dtype.itemsize

    # Opt-in for the prefill graph runner's DeepStack replay slot; 0 means no slot.
    def get_num_deepstack_embeddings(self) -> int:
        return self.num_deepstack_embeddings

    def separate_deepstack_embeds(self, embedding):
        assert embedding.shape[-1] % (1 + self.num_deepstack_embeddings) == 0, (
            f"hidden_state of {embedding.shape} should be divisible by ({1 + self.num_deepstack_embeddings})"
        )

        separate_index = self.config.hidden_size
        input_embeds = embedding[:, :separate_index]
        input_deepstack_embeds = embedding[:, separate_index:]
        return input_embeds, input_deepstack_embeds

    @property
    def start_layer(self) -> int:
        return getattr(getattr(self, "model", None), "start_layer", 0)

    @property
    def end_layer(self) -> int:
        model = getattr(self, "model", None)
        end_layer = getattr(model, "end_layer", None)
        if end_layer is not None:
            return end_layer
        cfg = getattr(model, "config", None)
        return int(getattr(cfg, "num_hidden_layers", 0))

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        if mm_inputs and mm_inputs.mm_items:
            _require_vision(self)
        return pad_mm_tokens(input_ids, mm_inputs)

    def vision_warmup_items(self, *, num_images: int) -> List[MultimodalDataItem]:
        if self.visual is None or not self.pp_group.is_first_rank:
            return []
        return qwen_vl_warmup_items(
            vision_config=self.vision_config,
            num_images=num_images,
            device=self.visual.device,
        )

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        item_row_counts = [int(item.image_grid_thw.shape[0]) for item in items]
        image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
        return self._get_visual_feature(
            items, image_grid_thw, item_row_counts=item_row_counts
        )

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        item_row_counts = [int(item.video_grid_thw.shape[0]) for item in items]
        video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)
        return self._get_visual_feature(
            items, video_grid_thw, item_row_counts=item_row_counts
        )

    def _get_visual_feature(
        self,
        items: List[MultimodalDataItem],
        grid_thw: torch.Tensor,
        *,
        item_row_counts: Optional[List[int]] = None,
    ) -> torch.Tensor:
        assert grid_thw.dim() == 2, grid_thw.dim()
        if self.use_data_parallel:
            return run_dp_sharded_vision_model_on_items(
                items,
                self.visual,
                grid_thw.tolist(),
                rope_type="rope_3d",
                load_local_pixel_values=partial(self._materialize_visual_items, items),
                pixel_values_device=self.visual.device,
                pixel_values_dtype=self.visual.dtype,
            )

        max_patches = _resolve_vit_max_patches_per_call()
        if max_patches > 0:
            grid_rows = [(int(t), int(h), int(w)) for t, h, w in grid_thw.tolist()]
            total_patches = sum(t * h * w for t, h, w in grid_rows)
            if total_patches > max_patches:
                row_counts = item_row_counts
                if row_counts is None and len(items) == len(grid_rows):
                    row_counts = [1] * len(items)
                chunks = _plan_visual_patch_chunks(
                    row_counts if row_counts is not None else [len(grid_rows)],
                    grid_rows,
                    max_patches,
                )
                if len(chunks) > 1:
                    return self._run_chunked_visual_feature(
                        items,
                        grid_thw,
                        grid_rows,
                        chunks,
                        row_counts=row_counts,
                    )

        pixel_values, borrowed_items, packed_ready = self._materialize_visual_items(
            items, range(len(items)), preserve_for_reprefill=True
        )
        assert pixel_values.dim() == 2, pixel_values.dim()
        visual_features = self.visual(pixel_values, grid_thw=grid_thw)
        if borrowed_items:
            self._offload_packed_visual_inputs(
                pixel_values, borrowed_items, packed_ready
            )
        return visual_features

    def _run_chunked_visual_feature(
        self,
        items: List[MultimodalDataItem],
        grid_thw: torch.Tensor,
        grid_rows: List[Tuple[int, int, int]],
        chunks: List[List[Tuple[int, int, int, int, int, int]]],
        *,
        row_counts: Optional[List[int]],
    ) -> torch.Tensor:
        can_slice_items = False
        if (
            row_counts is not None
            and len(row_counts) == len(items)
            and sum(row_counts) == len(grid_rows)
        ):
            cursor = 0
            can_slice_items = True
            for item, count in zip(items, row_counts):
                expected_patches = sum(
                    t * h * w for t, h, w in grid_rows[cursor : cursor + count]
                )
                cursor += count
                if not isinstance(item, MultimodalDataItem):
                    can_slice_items = False
                    break
                feature = item.feature
                model_specific_data = item.model_specific_data or {}
                has_ipc_proxy = isinstance(
                    item.precomputed_embeddings,
                    CudaIpcTensorTransportProxy,
                ) or any(
                    key != RETAINED_CUDA_IPC_FEATURE_PROXY_KEY
                    and isinstance(value, CudaIpcTensorTransportProxy)
                    for key, value in model_specific_data.items()
                )
                if (
                    has_ipc_proxy
                    or not isinstance(feature, torch.Tensor)
                    or feature.dim() != 2
                    or feature.shape[0] != expected_patches
                ):
                    can_slice_items = False
                    break

        if can_slice_items:
            device = self.visual.device
            if device.type == "cuda":
                device_index = (
                    device.index
                    if device.index is not None
                    else torch.cuda.current_device()
                )
                current_stream = torch.cuda.current_stream(device_index)
                for item in items:
                    model_specific_data = item.model_specific_data
                    if model_specific_data is not None:
                        pending_copy = model_specific_data.pop(
                            CUDA_IPC_FEATURE_COPY_EVENT_KEY, None
                        )
                        if pending_copy is not None:
                            current_stream.wait_event(pending_copy)
                        model_specific_data.pop(BORROW_CUDA_IPC_FEATURE_KEY, None)

            # Narrow each chunk on its source device before upload so neither pixel
            # staging nor ViT activations scale with the full video length.
            outputs = []
            for chunk in chunks:
                chunk_items = [items[item_idx] for item_idx, _, _, _, _, _ in chunk]
                chunk_features = [
                    items[item_idx].feature.narrow(0, local_off, sub_t * h * w)
                    for item_idx, local_off, _, sub_t, h, w in chunk
                ]
                chunk_grid = grid_thw.new_tensor(
                    [[sub_t, h, w] for _, _, _, sub_t, h, w in chunk]
                )
                if any(has_packed_pixel_patches(item) for item in chunk_items):
                    chunk_pixels = materialize_pixel_features(
                        chunk_items,
                        features=chunk_features,
                        device=device,
                        dtype=self.visual.dtype,
                    )
                else:
                    chunk_pixels = materialize_multimodal_features(
                        chunk_features, device=device, dtype=self.visual.dtype
                    )
                assert chunk_pixels.dim() == 2, chunk_pixels.dim()
                outputs.append(self.visual(chunk_pixels, grid_thw=chunk_grid))
                del chunk_pixels
            return torch.cat(outputs, dim=0)

        pixel_values, borrowed_items, packed_ready = self._materialize_visual_items(
            items, range(len(items)), preserve_for_reprefill=True
        )
        assert pixel_values.dim() == 2, pixel_values.dim()
        outputs = []
        for chunk in chunks:
            chunk_start = chunk[0][2]
            chunk_len = sum(sub_t * h * w for _, _, _, sub_t, h, w in chunk)
            chunk_grid = grid_thw.new_tensor(
                [[sub_t, h, w] for _, _, _, sub_t, h, w in chunk]
            )
            outputs.append(
                self.visual(
                    pixel_values.narrow(0, chunk_start, chunk_len),
                    grid_thw=chunk_grid,
                )
            )
        visual_features = torch.cat(outputs, dim=0)
        if borrowed_items:
            self._offload_packed_visual_inputs(
                pixel_values, borrowed_items, packed_ready
            )
        return visual_features

    def _materialize_visual_items(
        self,
        items: List[MultimodalDataItem],
        indices: Iterable[int],
        preserve_for_reprefill: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, list, Optional[torch.cuda.Event]]]:
        device = self.visual.device
        device_index = device.index
        if device.type == "cuda" and device_index is None:
            device_index = torch.cuda.current_device()
        if device.type == "cuda":
            parallel = get_parallel()
            consumer_count = max(parallel.tp_size, 1)

        selected_items = []
        features = []
        borrowed_items = []
        feature_offset = 0
        for index in indices:
            item = items[index]
            selected_items.append(item)
            if device.type == "cuda":
                proxy = item.feature
                model_specific_data = getattr(item, "model_specific_data", {})
                pending_copy = model_specific_data.pop(
                    CUDA_IPC_FEATURE_COPY_EVENT_KEY, None
                )
                if pending_copy is not None:
                    torch.cuda.current_stream(device_index).wait_event(pending_copy)
                borrow_requested = model_specific_data.pop(
                    BORROW_CUDA_IPC_FEATURE_KEY, False
                )
                can_borrow = (
                    preserve_for_reprefill
                    and consumer_count == 1
                    and isinstance(proxy, CudaIpcTensorTransportProxy)
                    and borrow_requested
                )
                borrowed = (
                    proxy.borrow_on_target_device(device_index) if can_borrow else None
                )
                if borrowed is not None:
                    item.feature = borrowed
                    model_specific_data[RETAINED_CUDA_IPC_FEATURE_PROXY_KEY] = proxy
                    borrowed_items.append(
                        (item, proxy, feature_offset, borrowed.shape[0])
                    )
                elif RETAINED_CUDA_IPC_FEATURE_PROXY_KEY not in model_specific_data:
                    item.reconstruct(device_index)
            features.append(item.feature)
            feature_offset += item.feature.shape[0]
        try:
            if any(has_packed_pixel_patches(item) for item in selected_items):
                materialized = materialize_pixel_features(
                    selected_items,
                    features=features,
                    device=device,
                    dtype=self.visual.dtype,
                )
            else:
                materialized = materialize_multimodal_features(
                    features, device=device, dtype=self.visual.dtype
                )
        except Exception:
            for item, proxy, _, _ in borrowed_items:
                try:
                    proxy.release_borrowed_on_current_stream()
                    item.model_specific_data.pop(
                        RETAINED_CUDA_IPC_FEATURE_PROXY_KEY, None
                    )
                except Exception:
                    logger.warning(
                        "Failed to release a borrowed CUDA IPC feature after "
                        "materialization failed",
                        exc_info=True,
                    )
                item.feature = None
            raise
        packed_ready = None
        if borrowed_items:
            source_stream = torch.cuda.current_stream(device_index)
            packed_ready = torch.cuda.Event()
            packed_ready.record(source_stream)
            for item, proxy, offset, length in borrowed_items:
                item.feature = materialized.narrow(0, offset, length)
                # Replaced with the unpacked slice; drop packed metadata for re-prefill.
                item.model_specific_data.pop(PACKED_PIXEL_PATCHES_KEY, None)
                item.model_specific_data[CUDA_IPC_FEATURE_COPY_EVENT_KEY] = packed_ready
                try:
                    proxy.release_borrowed_on_current_stream()
                    item.model_specific_data.pop(
                        RETAINED_CUDA_IPC_FEATURE_PROXY_KEY, None
                    )
                except Exception:
                    logger.warning(
                        "Failed to release a copied CUDA IPC feature; retaining "
                        "its lease until request cleanup",
                        exc_info=True,
                    )
        if preserve_for_reprefill:
            return materialized, borrowed_items, packed_ready
        return materialized

    def _offload_packed_visual_inputs(
        self, materialized: torch.Tensor, borrowed_items: list, packed_ready
    ) -> None:
        """Preserve inputs for re-prefill without delaying the ViT launch."""
        try:
            host_features = torch.empty(
                materialized.shape,
                dtype=materialized.dtype,
                device="cpu",
                pin_memory=torch.cuda.is_available(),
            )
            copy_stream = getattr(self, "_mm_feature_copy_stream", None)
            if copy_stream is None:
                copy_stream = torch.cuda.Stream(device=self.visual.device)
                self._mm_feature_copy_stream = copy_stream
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(packed_ready)
                host_features.copy_(materialized, non_blocking=True)
                host_ready = torch.cuda.Event()
                host_ready.record(copy_stream)
            if materialized.is_cuda:
                materialized.record_stream(copy_stream)
            for item, _, offset, length in borrowed_items:
                item.feature = host_features.narrow(0, offset, length)
                item.model_specific_data[CUDA_IPC_FEATURE_COPY_EVENT_KEY] = host_ready
        except Exception:
            # The generic multimodal path will offload the owned CUDA slices.
            logger.warning(
                "Failed to preserve CUDA IPC features on the copy stream; "
                "falling back to the generic offload path",
                exc_info=True,
            )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    _lora_pattern = re.compile(
        r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(?:qkv_proj|o_proj|down_proj|gate_up_proj)$"
    )

    def should_apply_lora(self, module_name: str) -> bool:
        return bool(self._lora_pattern.match(module_name))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        """Run forward pass for Qwen3-VL.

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

        if self.language_model_only:
            hidden_states = self.model(
                input_ids=input_ids,
                forward_batch=forward_batch,
                positions=positions,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        else:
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
                use_deepstack=self.use_deepstack,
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

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        self.model.set_dflash_layers_to_capture([val + 1 for val in layer_ids])

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = VL_STACKED_MAPPING.mappings
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            check_not_image_generation_head(name)
            if "rotary_emb.inv_freq" in name:
                continue
            if "language_model" in name:
                name = name.replace(r"model.language_model.", r"model.")
            layer_id = get_layer_id(name)

            # Only copy embed_tokens to lm_head when tie_word_embeddings=True
            # For models with tie_word_embeddings=False (e.g. 8B), lm_head has independent weights
            if (
                self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and self.config.tie_word_embeddings
            ):
                if "lm_head.weight" in params_dict:
                    lm_head_param = params_dict["lm_head.weight"]
                    weight_loader = getattr(
                        lm_head_param, "weight_loader", default_weight_loader
                    )
                    weight_loader(lm_head_param, loaded_weight)

            is_visual = "visual" in name
            if is_visual and self.visual is None:
                continue
            if (
                not is_visual
                and layer_id is not None
                and hasattr(self, "model")
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name:
                    continue
                name = name.replace(weight_name, param_name)

                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip unexpected stacked names (e.g. ModelOpt quantizer buffers
                # that were remapped gate_proj -> gate_up_proj but are not params).
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if "visual" in name:
                    # adapt to VisionAttention
                    name = name.replace(r"attn.qkv.", r"attn.qkv_proj.")
                    name = name.replace(r"model.visual.", r"visual.")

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
        if not self.pp_group.is_last_rank:
            return
        self.capture_aux_hidden_states = True
        self.model.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            layers_to_capture = [
                2,
                num_layers // 2,
                num_layers - 3,
            ]  # Specific layers for EAGLE3 support
        else:
            layers_to_capture = [val + 1 for val in layer_ids]

        if hasattr(self.model, "set_eagle3_layers_to_capture"):
            self.model.set_eagle3_layers_to_capture(layers_to_capture)
        else:
            self.model.layers_to_capture = layers_to_capture


def _require_vision(model) -> None:
    if (
        getattr(model, "language_model_only", False)
        and getattr(model, "visual", None) is None
    ):
        raise RuntimeError(
            "Checkpoint is marked language_model_only=True and was loaded "
            "without a vision encoder; multimodal inputs are not supported."
        )


EntryClass = Qwen3VLForConditionalGeneration
