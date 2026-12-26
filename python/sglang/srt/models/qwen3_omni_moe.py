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

import fnmatch
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput

from sglang.srt.configs.qwen3_omni import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from sglang.srt.configs.qwen3_vl import Qwen3VLMoeConfig
from sglang.srt.layers.attention.vision import VisionAttention
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import require_vision_tower
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.models.qwen3_vl_moe import (
    Qwen3MoeLLMModel,
    Qwen3MoeWeightLoader,
    Qwen3VLMoeForConditionalGeneration,
)
from sglang.srt.multimodal.mrope_rope_index import (
    _get_feat_extract_output_lengths,
)
from sglang.srt.runtime_context import get_parallel, should_skip_vision_tower
from sglang.srt.utils import is_cpu, is_npu, logger

_is_cpu = is_cpu()


def get_head_dim_and_projection_size(
    embed_dim: int,
    num_heads: int,
    original_num_heads: Optional[int] = None,
) -> Tuple[Optional[int], int]:
    if (not _is_cpu) or original_num_heads is None:
        return None, embed_dim

    # On CPU, TP may pad num_heads (e.g. for tp=3/6). In that case we keep the
    # original per-head width (from original_num_heads) and recompute projection_size
    # with padded num_heads, so attention tensor shapes stay TP-friendly while
    # preserving checkpoint semantics.
    head_dim = embed_dim // original_num_heads
    projection_size = num_heads * head_dim
    return head_dim, projection_size


class Qwen3OmniMoeAudioEncoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3OmniMoeAudioEncoderConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        embed_dim = config.d_model
        self.embed_dim = config.d_model
        head_dim, projection_size = get_head_dim_and_projection_size(
            embed_dim=embed_dim,
            num_heads=config.encoder_attention_heads,
            original_num_heads=getattr(
                config, "original_encoder_attention_heads", None
            ),
        )
        self.self_attn = VisionAttention(
            embed_dim=embed_dim,
            num_heads=config.encoder_attention_heads,
            head_dim=head_dim,
            projection_size=projection_size,
            use_qkv_parallel=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = ACT2FN[config.activation_function]
        tp_size = get_parallel().tp_size
        use_replicated = config.encoder_ffn_dim % tp_size != 0
        fc1_cls = ReplicatedLinear if use_replicated else ColumnParallelLinear
        fc2_cls = ReplicatedLinear if use_replicated else RowParallelLinear
        self.fc1 = fc1_cls(
            self.embed_dim,
            config.encoder_ffn_dim,
            quant_config=quant_config,
            bias=True,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = fc2_cls(
            config.encoder_ffn_dim,
            self.embed_dim,
            quant_config=quant_config,
            bias=True,
            prefix=f"{prefix}.fc2",
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            layer_head_mask (`torch.FloatTensor`): mask for attention heads in a given layer of size
                `(encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            x=hidden_states,
            cu_seqlens=cu_seqlens,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states, _ = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states, _ = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value
            )

        outputs = (hidden_states,)

        return outputs


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels input")
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(
            -log_timescale_increment * torch.arange(channels // 2).float()
        )
        scaled_time = (
            torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        )
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


class Qwen3OmniMoeAudioEncoder(PreTrainedModel):
    config: Qwen3OmniMoeAudioEncoderConfig

    def __init__(
        self,
        config: Qwen3OmniMoeAudioEncoderConfig,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__(config)

        embed_dim = config.d_model
        self.max_source_positions = config.max_source_positions
        self.n_window = config.n_window
        self.positional_embedding = SinusoidsPositionEmbedding(
            self.max_source_positions, embed_dim
        )
        self.layers = nn.ModuleList(
            [
                Qwen3OmniMoeAudioEncoderLayer(
                    config, prefix=add_prefix(f"layers.{layer_idx}", prefix)
                )
                for layer_idx in range(config.encoder_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )
        self.conv2d3 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )
        conv_out_dim = config.downsample_hidden_size * (
            (((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        )
        self.conv_out = ReplicatedLinear(
            conv_out_dim,
            config.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("conv_out", prefix),
        )
        self.proj1 = ReplicatedLinear(
            config.d_model,
            config.d_model,
            quant_config=quant_config,
            prefix=add_prefix("proj1", prefix),
        )
        self.act = ACT2FN[config.activation_function]
        self.proj2 = ReplicatedLinear(
            config.d_model,
            config.output_dim,
            quant_config=quant_config,
            prefix=add_prefix("proj2", prefix),
        )
        self.n_window_infer = self.config.n_window_infer
        self.conv_chunksize = self.config.conv_chunksize

    def forward(
        self,
        input_features,
        feature_lens=None,
    ):
        r"""
        feature_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length
        """
        aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.tensor(
            [self.n_window * 2] * chunk_num.sum(),
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(
            chunk_list, batch_first=True
        ).transpose(1, 2)

        # Introduce vectorized mask to avoid many small tensors
        feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
        max_len_after_cnn = (
            int(feature_lens_after_cnn.max().item())
            if feature_lens_after_cnn.numel()
            else 0
        )

        idx = torch.arange(max_len_after_cnn, device=padded_feature.device)
        padded_mask_after_cnn = idx.unsqueeze(0) < feature_lens_after_cnn.unsqueeze(1)

        padded_feature = padded_feature.unsqueeze(1)

        # Add fast path + chunk normal path
        if padded_feature.size(0) <= self.conv_chunksize:
            padded_embed = F.gelu(self.conv2d1(padded_feature))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
        else:
            padded_embeds = []
            for chunk in padded_feature.split(self.conv_chunksize, dim=0):
                x = F.gelu(self.conv2d1(chunk))
                x = F.gelu(self.conv2d2(x))
                x = F.gelu(self.conv2d3(x))
                padded_embeds.append(x)
            padded_embed = torch.cat(padded_embeds, dim=0)

        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out(
            padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        )[0]

        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding
        hidden_states = padded_embed[padded_mask_after_cnn]
        cu_chunk_lens = [0]
        window_aftercnn = padded_mask_after_cnn.shape[-1] * (
            self.n_window_infer // (self.n_window * 2)
        )
        # Use tolist() for efficient batch conversion from tensor to Python
        for cnn_len in aftercnn_lens.tolist():
            num_full_chunks = cnn_len // window_aftercnn
            remainder = cnn_len % window_aftercnn
            cu_chunk_lens.extend([window_aftercnn] * num_full_chunks)
            if remainder:
                cu_chunk_lens.append(remainder)
        cu_seqlens = torch.tensor(cu_chunk_lens, device=aftercnn_lens.device).cumsum(
            -1, dtype=torch.int32
        )
        # cu_seqlens must be on cpu because of npu_flash_attention_unpad operator restriction
        if is_npu():
            cu_seqlens = cu_seqlens.to("cpu")

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens,
            )

            hidden_states = layer_outputs[0]

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)[0]
        hidden_states = self.act(hidden_states)
        hidden_states = self.proj2(hidden_states)[0]
        return BaseModelOutput(last_hidden_state=hidden_states)


class Qwen3OmniMoeVisionPatchMerger(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        spatial_merge_size: int = 2,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_postshuffle_norm=False,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.ln_q = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else context_dim, eps=1e-6
        )
        self.mlp = nn.ModuleList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.hidden_size,
                    bias=True,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp.0", prefix),
                ),
                nn.GELU(),
                RowParallelLinear(
                    self.hidden_size,
                    dim,
                    bias=True,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp.2", prefix),
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (
            x.view(-1, self.hidden_size)
            if self.use_postshuffle_norm
            else x.view(-1, x.shape[-1])
        )
        hidden = self.ln_q(x).view(-1, self.hidden_size)
        for layer in self.mlp:
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            hidden = layer(hidden)

        if isinstance(hidden, tuple):
            hidden = hidden[0]

        return hidden


class Qwen3OmniMoeVisionEncoder(Qwen3VLMoeVisionModel):
    config: Qwen3OmniMoeVisionEncoderConfig

    def __init__(
        self,
        config: Qwen3OmniMoeVisionEncoderConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = None,
        **kwargs,
    ):
        super().__init__(
            vision_config=config,
            quant_config=quant_config,
            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
            prefix=prefix,
        )

    def _init_mergers(self, vision_config, quant_config, prefix, **kwargs) -> None:
        # Built in place of Qwen3-VL's mergers rather than after them: those
        # would be built under names the checkpoint does not exclude
        # (`linear_fc2`, not `mlp.2`), and quantized at TP8 their 576-wide input
        # per partition fails Marlin's 128 min_thread_k check.
        self.merger = Qwen3OmniMoeVisionPatchMerger(
            dim=vision_config.out_hidden_size,
            context_dim=vision_config.hidden_size,
            spatial_merge_size=vision_config.spatial_merge_size,
            quant_config=quant_config,
            use_postshuffle_norm=False,
            prefix=add_prefix("merger", prefix),
        )
        self.merger_list = nn.ModuleList(
            [
                Qwen3OmniMoeVisionPatchMerger(
                    dim=vision_config.out_hidden_size,
                    context_dim=vision_config.hidden_size,
                    spatial_merge_size=vision_config.spatial_merge_size,
                    use_postshuffle_norm=True,
                    quant_config=quant_config,
                    prefix=add_prefix(f"merger_list.{layer_idx}", prefix),
                )
                for layer_idx in range(len(vision_config.deepstack_visual_indexes))
            ]
        )

    @property
    def deepstack_merger_list(self):
        return self.merger_list

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device


class Qwen3OmniMoeThinkerForConditionalGeneration(Qwen3VLMoeForConditionalGeneration):
    config: Qwen3OmniMoeThinkerConfig
    vision_weight_prefixes = ("visual.", "audio_tower.")

    def __init__(
        self,
        config: Qwen3OmniMoeThinkerConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(
            config, quant_config, prefix, language_model_cls=Qwen3MoeLLMModel
        )
        if should_skip_vision_tower(config):
            self.audio_tower = None
            self.visual = None
        else:
            self.audio_tower = Qwen3OmniMoeAudioEncoder(
                config.audio_config,
                quant_config,
                prefix=add_prefix("audio_tower", prefix),
            )
            self.visual = Qwen3OmniMoeVisionEncoder(
                config.vision_config,
                quant_config=quant_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                prefix=add_prefix("visual", prefix),
            )

    def get_audio_feature(self, items: List[MultimodalDataItem]):
        audio_tower = require_vision_tower(self.audio_tower, type(self).__name__)
        device = next(audio_tower.parameters()).device
        feature_attention_mask = (
            torch.cat([item.feature_attention_mask for item in items], dim=0)
            .type(torch.long)
            .to(device)
        )
        input_features = (
            torch.cat([item.feature for item in items])
            .type(self.audio_tower.dtype)
            .to(next(self.audio_tower.parameters()).device)
        )
        audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        input_features = input_features.permute(0, 2, 1)[
            feature_attention_mask.bool()
        ].permute(1, 0)
        audio_outputs = self.audio_tower(
            input_features,
            feature_lens=audio_feature_lengths,
        )
        audio_features = audio_outputs.last_hidden_state

        return audio_features


# The vision tower's unfused `attn.qkv` as a whole name component: a module
# name (`blocks.0.attn.qkv`), a tensor name (`blocks.0.attn.qkv.weight`) or a
# bare substring / glob entry (`attn.qkv`, `*attn.qkv*`). The fused
# `attn.qkv_proj` and the text model's `self_attn.*` do not match.
_VISION_QKV_NAME_RE = re.compile(r"(?<!\w)attn\.qkv(?!\w)")
_GLOB_CHARS_RE = re.compile(r"[*?\[]")


@dataclass
class _Qwen3OmniQuantNameMapper(WeightsMapper):
    vision_depth: int = 0
    # {fused text or audio QKV layer SGLang builds: its q/k/v_proj names in the
    # checkpoint}; no checkpoint name spelled `qkv` refers to these layers
    non_vision_qkv_shards: Dict[str, List[str]] = field(default_factory=dict)

    def _renamed(self, key: str) -> Optional[str]:
        key = _VISION_QKV_NAME_RE.sub("attn.qkv_proj", key, count=1)
        # An entry may name a whole tower without the prefix's trailing dot
        # (`thinker.visual*`, `thinker.audio_tower`).
        for prefix, new_prefix in self.orig_to_new_prefix.items():
            tower = prefix.removesuffix(".")
            rest = key.removeprefix(tower)
            if key.startswith(tower) and (not rest or _GLOB_CHARS_RE.match(rest)):
                return new_prefix.removesuffix(".") + rest
        return super()._map_name(key)

    def _narrows(self, key: str) -> bool:
        """Whether `key` is a glob whose rename reaches text or audio QKV that
        the glob did not name in the checkpoint.

        - `*attn.qkv`: a wildcard before `attn.qkv` can also cover `self_`, so
          the renamed `*attn.qkv_proj` would reach the text model's fused QKV,
          though in the checkpoint the glob named only vision QKV.
        - `thinker.model.*.self_attn.qkv*`: the checkpoint stores q/k/v_proj, so
          the glob named nothing, but under the renamed prefix it would reach
          the fused `self_attn.qkv_proj`.
        """
        if key.startswith("re:") or not _GLOB_CHARS_RE.search(key):
            return False
        is_vision_spelling = _VISION_QKV_NAME_RE.search(key) is not None
        renamed = self._renamed(key)
        if renamed is None or (not is_vision_spelling and renamed == key):
            return False
        reached = [
            shards
            for name, shards in self.non_vision_qkv_shards.items()
            if fnmatch.fnmatchcase(name, renamed)
        ]
        if is_vision_spelling:
            return bool(reached)
        return bool(reached) and not any(
            fnmatch.fnmatchcase(shard, key) for shards in reached for shard in shards
        )

    def _map_name(self, key: str) -> Optional[str]:
        # A `re:` entry is matched against SGLang's module names as is, as it
        # was before this mapper existed: rewriting an arbitrary pattern cannot
        # be done safely (lookarounds, named groups, exclusions), and no
        # published Qwen3-Omni checkpoint writes one against `attn.qkv`.
        if key.startswith("re:"):
            return key
        # A narrowed glob has no one-name form that is safe under every
        # matcher: its rename reaches text or audio QKV, compressed-tensors
        # reads `*` literally, and ModelOpt reads `[!0]` unlike fnmatch. It is
        # kept as written, as without this mapper, so a dict keyed by it keeps
        # its entry; Quark's fnmatch fields resolve it in map_fnmatch_glob.
        if self._narrows(key):
            return key
        return self._renamed(key)

    def map_fnmatch_glob(self, glob: str) -> List[str]:
        if not self._narrows(glob):
            return self.apply_list([glob])
        # name the vision blocks the glob matched in the checkpoint
        blocks = [
            i
            for i in range(self.vision_depth)
            if fnmatch.fnmatchcase(f"thinker.visual.blocks.{i}.attn.qkv", glob)
        ]
        if blocks and len(blocks) == self.vision_depth:
            return ["visual.blocks.*.attn.qkv_proj"]
        # With no vision block the glob named no QKV in the checkpoint (only the
        # vision tower stores it fused), so it selects nothing here either.
        return [f"visual.blocks.{i}.attn.qkv_proj" for i in blocks]

    def keeps_unmapped_glob(self, glob: str) -> bool:
        # a narrowed glob as written would reach text or audio QKV
        return not self._narrows(glob)


class Qwen3OmniMoeForConditionalGeneration(PreTrainedModel):
    vision_weight_prefixes = (
        "thinker.visual.",
        "thinker.model.visual.",
        "thinker.audio_tower.",
        "thinker.model.audio_tower.",
    )

    @staticmethod
    def get_hf_to_sglang_mapper(config) -> WeightsMapper:
        """Renames checkpoint module names (quantization ignore lists) to SGLang's."""
        # The audio tower fuses q/k/v into attn.qkv_proj and names out_proj
        # attn.proj; the rules are per layer so text-model names stay untouched.
        thinker_config = config.thinker_config
        audio_layers = thinker_config.audio_config.encoder_layers
        audio_attn = {}
        for layer_idx in range(audio_layers):
            ckpt = f"audio_tower.layers.{layer_idx}.self_attn."
            sglang = f"audio_tower.layers.{layer_idx}.attn."
            for shard in ("q_proj", "k_proj", "v_proj"):
                audio_attn[ckpt + shard] = sglang + "qkv_proj"
            audio_attn[ckpt + "out_proj"] = sglang + "proj"
        text_layers = thinker_config.text_config.num_hidden_layers
        return _Qwen3OmniQuantNameMapper(
            vision_depth=thinker_config.vision_config.depth,
            non_vision_qkv_shards={
                f"{sglang}.{i}.{attn}.qkv_proj": [
                    f"{ckpt}.{i}.self_attn.{shard}_proj" for shard in "qkv"
                ]
                for sglang, attn, ckpt, num_layers in (
                    (
                        "model.language_model.layers",
                        "self_attn",
                        "thinker.model.layers",
                        text_layers,
                    ),
                    (
                        "audio_tower.layers",
                        "attn",
                        "thinker.audio_tower.layers",
                        audio_layers,
                    ),
                )
                for i in range(num_layers)
            },
            orig_to_new_substr=audio_attn,
            orig_to_new_prefix={
                "thinker.model.": "model.language_model.",
                "thinker.lm_head": "lm_head",
                "thinker.visual.": "visual.",
                "thinker.audio_tower.": "audio_tower.",
            },
        )

    def __init__(
        self,
        config: Qwen3VLMoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config)
        self.config = config

        self.thinker = Qwen3OmniMoeThinkerForConditionalGeneration(
            config.thinker_config, quant_config=quant_config, prefix=prefix
        )
        self.enable_talker = False
        self.pad_input_ids = self.thinker.pad_input_ids
        self.forward = self.thinker.forward

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        loader = Qwen3MoeWeightLoader(
            self, self.thinker.config.num_experts, skip_missing_experts=True
        )
        for name, weight in weights:
            if self.thinker.visual is None and name.startswith(
                self.vision_weight_prefixes
            ):
                continue
            if ("talker" in name or "code2wav" in name) and not self.enable_talker:
                continue
            name = name.replace(".self_attn.out_proj", ".self_attn.proj")
            if "visual" in name or "audio_tower" in name:
                name = name.replace("attn.out_proj.", "attn.proj.")
            missing = loader.load(name, weight)
            if missing:
                logger.warning(
                    "Loaded weight with name=%r not found in params_dict", missing
                )


EntryClass = Qwen3OmniMoeForConditionalGeneration
