# Copyright 2024 SGLang Team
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

"""
Using mistral-community/pixtral-12b as reference.
"""

import itertools
from array import array
from dataclasses import dataclass, fields
from typing import Iterable, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
from transformers import PixtralVisionConfig, PretrainedConfig
from transformers.models.pixtral.modeling_pixtral import (
    PixtralVisionRotaryEmbedding,
)

from sglang.kernels.ops.attention.vision_rope import (
    PreparedInplaceComplexRoPE,
    apply_fused_qk_complex_rope_inplace,
)
from sglang.srt.hf_transformers.mistral_utils import build_pixtral_image_processor
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    VisionAttention,
    VisionAttentionMetadata,
    default_mm_attention_backend,
    prepare_flashinfer_cudnn_vision_attention_metadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.conv import Conv2dLayer
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    attn_tp_allreduce_add_rmsnorm,
    flashinfer_ar_fusion_applies,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    prepare_mm_inputs,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM
from sglang.srt.models.mistral import MistralForCausalLMMistralFormat
from sglang.srt.models.mistral_large_3 import MistralLarge3ForCausalLM
from sglang.srt.models.mistral_large_4 import MistralLarge4ForCausalLM
from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput
from sglang.srt.multimodal.mm_utils import (
    gather_dp_encoder_embeddings,
    get_dp_encoder_lb_assignment,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_exec, get_mm, get_parallel
from sglang.srt.utils import get_device_capability, is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()

PATCH_MERGE = "patch_merge"


# Vision encoder
@dataclass
class VisionEncoderArgs:
    hidden_size: int
    num_channels: int
    image_size: int
    patch_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    rope_theta: float  # for rope-2D
    image_token_id: int
    adapter_bias: bool = True
    spatial_merge_size: int = 1
    add_pre_mm_projector_layer_norm: bool = False
    mm_projector_id: str = ""


def _fused_moe_text_config(hf_config):
    """Return the nested fusable MoE config, or None for other branches."""
    text_config = hf_config.text_config
    if getattr(text_config, "model_type", "") != "deepseek_v3":
        return None
    return text_config


class PixtralForConditionalGeneration(nn.Module):
    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        if getattr(hf_config.text_config, "model_type", "") == "mistral_large_4":
            return MistralLarge4ForCausalLM.shared_experts_fusion_disable_reason(
                hf_config.text_config, quant_config
            )
        text_config = _fused_moe_text_config(hf_config)
        if text_config is None:
            return None
        return MistralLarge3ForCausalLM.shared_experts_fusion_disable_reason(
            text_config, quant_config
        )

    @staticmethod
    def num_fusable_shared_experts(hf_config) -> int:
        if getattr(hf_config.text_config, "model_type", "") == "mistral_large_4":
            return MistralLarge4ForCausalLM.num_fusable_shared_experts(
                hf_config.text_config
            )
        text_config = _fused_moe_text_config(hf_config)
        if text_config is None:
            return 0
        return MistralLarge3ForCausalLM.num_fusable_shared_experts(text_config)

    def __init__(self, *, config, prefix: str = "", **kwargs):
        super().__init__()
        self.config = config
        dataclass_fields = {field.name for field in fields(VisionEncoderArgs)}
        config_dict = self.config.vision_config.to_dict()
        if config_dict.get("rope_parameters"):  # transformers v5 compatibility
            config_dict["rope_theta"] = config_dict["rope_parameters"].get("rope_theta")
            config_dict["rope_scaling"] = config_dict["rope_parameters"]
            config_dict.pop("rope_parameters")
        # Restore to original values if padded
        # since VisionTransformers defined in this file does not apply TP
        original_num_heads = config_dict.get("original_num_attention_heads")
        if original_num_heads:
            config_dict["num_attention_heads"] = original_num_heads
        original_intermediate_size = config_dict.get("original_intermediate_size")
        if original_intermediate_size:
            config_dict["intermediate_size"] = original_intermediate_size
        vision_args = {
            key: value for key, value in config_dict.items() if key in dataclass_fields
        }

        self.vision_args = VisionEncoderArgs(**vision_args)

        self.language_model = None
        if not config.encoder_only:
            text_config = self.config.text_config
            if text_config.model_type == "mistral_large_4":
                self.language_model = MistralLarge4ForCausalLM(
                    config=text_config,
                    quant_config=kwargs.get("quant_config"),
                )
            elif text_config.model_type == "deepseek_v3":
                self.language_model = MistralLarge3ForCausalLM(
                    config=text_config,
                    quant_config=kwargs.get("quant_config"),
                )
            else:
                self.language_model = MistralForCausalLMMistralFormat(
                    config=text_config,
                    quant_config=kwargs.get("quant_config"),
                )

            if isinstance(self.language_model, DeepseekV2ForCausalLM):
                self.prepare_context_parallel_metadata_for_dcp = (
                    self.language_model.prepare_context_parallel_metadata_for_dcp
                )

        if config.language_only:
            return

        self._fallback_image_processor = None
        self.use_data_parallel = get_mm().mm_enable_dp_encoder
        self._shard_images_over_attn_tp = (
            self.use_data_parallel and get_parallel().attn_tp_size > 1
        )
        self.vision_encoder = VisionTransformer(
            self.vision_args,
            fuse_final_ar=self.vision_args.add_pre_mm_projector_layer_norm,
            use_data_parallel=self.use_data_parallel,
        )

        if self.vision_args.add_pre_mm_projector_layer_norm:
            self.pre_mm_projector_norm = RMSNorm(self.vision_args.hidden_size, eps=1e-5)

        if self.vision_args.mm_projector_id == PATCH_MERGE:
            self.patch_merger = PatchMerger(
                vision_encoder_dim=self.vision_args.hidden_size,
                spatial_merge_size=self.vision_args.spatial_merge_size,
                use_mlp_bias=False,
            )

        self.vision_language_adapter = VisionLanguageAdapter(
            self.vision_args,
            dim=self.config.text_config.hidden_size,
            use_tp=not self.use_data_parallel,
        )

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("language_model.")

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        vision = name.startswith(
            (
                "vision_encoder.",
                "vision_language_adapter.",
                "patch_merger.",
                "pre_mm_projector_norm.",
            )
        )
        return self.config.language_only if vision else self.config.encoder_only

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        if self.config.language_only:
            # The standalone ML4 loader already skips Pixtral weights.
            self.language_model.load_weights(weights)
            return

        # Get references to parameters for direct loading
        vision_encoder_dict = dict(self.vision_encoder.named_parameters())
        patch_merger_dict = (
            dict(self.patch_merger.named_parameters())
            if self.vision_args.mm_projector_id == PATCH_MERGE
            else dict()
        )
        pre_mm_projector_norm_dict = (
            dict(self.pre_mm_projector_norm.named_parameters())
            if self.vision_args.add_pre_mm_projector_layer_norm
            else dict()
        )
        vision_lang_adapter_dict = dict(self.vision_language_adapter.named_parameters())

        vision_stacked_params_mapping = (
            (".attention.qkv_proj", ".attention.wq", "q"),
            (".attention.qkv_proj", ".attention.wk", "k"),
            (".attention.qkv_proj", ".attention.wv", "v"),
            (".feed_forward.gate_up_proj", ".feed_forward.w1", 0),
            (".feed_forward.gate_up_proj", ".feed_forward.w3", 1),
        )

        def llm_weights_generator():
            # Single pass over weights
            for name, w in weights:
                if name.startswith("vision_encoder."):
                    # Load vision encoder weights directly
                    trimmed_name = ".".join(name.split(".")[1:])
                    # NOTE: The current nvfp4 model has extra weights that we need to ignore, called
                    # vision_encoder.transformer.layers.*.attention.{k,v}_fake_quantizer.qscale_act
                    # TODO: Remove this if condition once the model is fixed
                    if "fake_quantizer.qscale_act" in trimmed_name:
                        continue
                    for (
                        param_name,
                        weight_name,
                        shard_id,
                    ) in vision_stacked_params_mapping:
                        if weight_name in trimmed_name:
                            transformed_name = trimmed_name.replace(
                                weight_name, param_name
                            )
                            param = vision_encoder_dict[transformed_name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            with torch.no_grad():
                                weight_loader(param, w, shard_id)
                            break
                    else:
                        if ".attention.wo." in trimmed_name:
                            trimmed_name = trimmed_name.replace(
                                ".attention.wo.", ".attention.proj."
                            )
                        elif ".feed_forward.w2." in trimmed_name:
                            trimmed_name = trimmed_name.replace(
                                ".feed_forward.w2.", ".feed_forward.down_proj."
                            )
                        param = vision_encoder_dict[trimmed_name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        with torch.no_grad():
                            weight_loader(param, w)
                elif name.startswith("patch_merger."):
                    # Load vision patch merger weights directly
                    trimmed_name = ".".join(name.split(".")[1:])
                    param = patch_merger_dict[trimmed_name]
                    with torch.no_grad():
                        default_weight_loader(param, w)
                elif name.startswith("pre_mm_projector_norm."):
                    # Load vision pre_mm_projector_norm weights directly
                    trimmed_name = ".".join(name.split(".")[1:])
                    param = pre_mm_projector_norm_dict[trimmed_name]
                    with torch.no_grad():
                        default_weight_loader(param, w)
                elif name.startswith("vision_language_adapter."):
                    # Load vision-language adapter weights directly
                    trimmed_name = ".".join(name.split(".")[1:])
                    param = vision_lang_adapter_dict[trimmed_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    with torch.no_grad():
                        weight_loader(param, w)
                else:
                    # LLM weights: yield them to be loaded
                    # by language_model.load_weights
                    yield (name, w)

        if self.language_model is None:
            for _ in llm_weights_generator():
                pass
        else:
            self.language_model.load_weights(llm_weights_generator())

    def post_load_weights(self) -> None:
        if hasattr(self.language_model, "post_load_weights"):
            self.language_model.post_load_weights()

    def preprocess_mm_for_encoder(self, mm_data, modality, config, *, image_processor):
        if modality != Modality.IMAGE:
            raise ValueError("Pixtral supports images only")
        patch = self.vision_args.patch_size
        merge = self.vision_args.spatial_merge_size
        if image_processor is None:
            if self._fallback_image_processor is None:
                self._fallback_image_processor = build_pixtral_image_processor(
                    self.config,
                    get_mm().image_processor_backend,
                    spatial_merge_size=merge,
                )
            image_processor = self._fallback_image_processor
        options = dict(config.get("image", {}))
        options.update(patch_size=patch * merge, return_tensors="pt")
        batch = image_processor(images=mm_data, **options)
        pixels = []
        grids = []
        for image, (height, width) in zip(
            batch["pixel_values"], batch["image_sizes"].tolist(), strict=True
        ):
            pixels.append(image[None, :, :height, :width].contiguous())
            grids.append([1, height // patch, width // patch])
        return EncoderPreprocessOutput(
            {"pixel_values": pixels, "image_grid_thw": torch.tensor(grids)},
            mm_items=[MultimodalDataItem(modality=modality, feature=x) for x in pixels],
        )

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        images = [item.feature for item in items]
        if self._shard_images_over_attn_tp:
            return self._get_dp_sharded_image_feature(images)
        return self._encode_images(images)

    def _encode_images(self, images: List[torch.Tensor]) -> torch.Tensor:
        # A remote encoder receives CPU images. Transfer only this rank's share.
        device = self.vision_encoder.device
        images = [image.to(device, non_blocking=True) for image in images]
        post_norm = (
            self.pre_mm_projector_norm
            if self.vision_args.add_pre_mm_projector_layer_norm
            else None
        )
        image_features = self.vision_encoder(images, post_norm=post_norm)
        if post_norm is not None or self.vision_args.mm_projector_id == PATCH_MERGE:
            image_features = image_features.reshape(-1, image_features.shape[-1])
        if self.vision_args.mm_projector_id == PATCH_MERGE:
            patch_size = self.vision_args.patch_size
            img_patch_dims = [
                (img.shape[-2] // patch_size, img.shape[-1] // patch_size)
                for img in images
                for _ in range(img.shape[0])
            ]
            image_features = self.patch_merger(
                image_features, image_sizes=img_patch_dims
            )
        image_embeds = self.vision_language_adapter(image_features)
        return image_embeds

    def _get_dp_sharded_image_feature(self, images: List[torch.Tensor]) -> torch.Tensor:
        # Validate before sharding so idle ranks never wait for a failed convolution.
        patch_size = self.vision_args.patch_size
        channels = self.vision_args.num_channels
        units = []
        for image in images:
            if image.ndim != 4 or not image.shape[0] or image.shape[1] != channels:
                raise ValueError(
                    f"Expected a nonempty NCHW batch with {channels} channels"
                )
            if min(image.shape[-2:]) < patch_size:
                raise ValueError(
                    f"Each image must fit a {patch_size}x{patch_size} patch"
                )
            units.extend(image.split(1))
        grid_dims = [
            (unit.shape[-2] // patch_size, unit.shape[-1] // patch_size)
            for unit in units
        ]
        side = self.vision_args.image_size // patch_size
        if any(rows > side or cols > side for rows, cols in grid_dims):
            raise ValueError(
                f"An image's patch grid exceeds the {side}x{side} RoPE table; "
                f"resize images to at most {self.vision_args.image_size} pixels per side."
            )
        patches = [rows * cols for rows, cols in grid_dims]
        if self.vision_args.mm_projector_id == PATCH_MERGE:
            merge = self.vision_args.spatial_merge_size
            output_lengths = [
                (rows // merge) * (cols // merge) for rows, cols in grid_dims
            ]
        else:
            output_lengths = patches
        parallel = get_parallel()
        item_order, rank_item_counts, _ = get_dp_encoder_lb_assignment(
            patches, parallel.attn_tp_size
        )
        start = sum(rank_item_counts[: parallel.attn_tp_rank])
        local_items = item_order[
            start : start + rank_item_counts[parallel.attn_tp_rank]
        ]
        if local_items:
            local_embeddings = self._encode_images([units[i] for i in local_items])
            local_embeddings = local_embeddings.reshape(-1, local_embeddings.shape[-1])
        else:
            local_embeddings = torch.empty(
                (0, self.config.text_config.hidden_size),
                dtype=self.vision_encoder.dtype,
                device=self.vision_encoder.device,
            )
        return gather_dp_encoder_embeddings(
            local_embeddings,
            output_lengths=output_lengths,
            item_order=item_order,
            rank_item_counts=rank_item_counts,
            dtype=local_embeddings.dtype,
            device=local_embeddings.device,
        )

    @property
    def start_layer(self) -> int:
        return self.language_model.start_layer

    @property
    def end_layer(self) -> int:
        return self.language_model.end_layer

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            multimodal_model=self,
            positions=positions,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def get_embed_and_head(self):
        return self.language_model.get_embed_and_head()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        self.language_model.set_dflash_layers_to_capture(layer_ids)

    @property
    def capture_aux_hidden_states(self) -> bool:
        return self.language_model.capture_aux_hidden_states

    @property
    def pp_group(self):
        return self.language_model.pp_group

    @property
    def logits_processor(self) -> nn.Module:
        return self.language_model.logits_processor

    @property
    def routed_experts_weights_of_layer(self):
        return (
            self.language_model.routed_experts_weights_of_layer
            if isinstance(self.language_model, DeepseekV2ForCausalLM)
            else {}
        )

    def get_cp_language_model(self) -> nn.Module:
        return self.language_model.model

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        """Embed images over the full sequence before the CP runner shards tokens."""
        input_embeds = kwargs.pop("input_embeds", None)
        if input_embeds is None or forward_batch.contains_mm_inputs():
            input_embeds = prepare_mm_inputs(
                forward_batch.input_ids,
                forward_batch,
                self.language_model,
                kwargs,
                multimodal_model=self,
            )
        return input_embeds, forward_batch.positions, kwargs


class PatchMerger(nn.Module):
    """
    Learned merging of spatial_merge_size ** 2 patches
    """

    def __init__(
        self,
        vision_encoder_dim: int,
        spatial_merge_size: int,
        use_mlp_bias: bool = False,
    ) -> None:
        super().__init__()

        mlp_input_dim = vision_encoder_dim * (spatial_merge_size**2)

        self.spatial_merge_size = spatial_merge_size
        self.mlp_input_dim = mlp_input_dim

        self.merging_layer = nn.Linear(
            mlp_input_dim,
            vision_encoder_dim,
            bias=use_mlp_bias,
        )

    def forward(
        self, x: torch.Tensor, image_sizes: list[tuple[int, int]]
    ) -> torch.Tensor:
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        # image_sizes specified in tokens
        assert sum([h * w for h, w in image_sizes]) == x.shape[0]

        # x is (N, vision_encoder_dim)
        x = self.permute(x, image_sizes)

        # x is (N / spatial_merge_size ** 2,
        #       vision_encoder_dim * spatial_merge_size ** 2)
        x = self.merging_layer(x)

        # x is (N / spatial_merge_size ** 2, vision_encoder_dim)
        return x

    def permute(
        self,
        x: torch.Tensor,
        image_sizes: list[tuple[int, int]],
    ) -> torch.Tensor:
        """
        Args:
            x: (N, D) where N is flattened and concatenated patch tokens
                for all images
            image_sizes: list of tuple of (height, width) in tokens for
                each image
        Returns:
            image_features: reorders patch tokens so each grid of
                (spatial_merge_size, spatial_merge_size) is contiguous.
                now (N / spatial_merge_size ** 2, D * spatial_merge_size ** 2)
        """
        m = self.spatial_merge_size
        d = x.shape[-1]
        if not image_sizes:
            return x.new_empty((0, d * m * m))
        if all(sz == image_sizes[0] for sz in image_sizes):
            h, w = image_sizes[0]
            h_blocks, w_blocks = h // m, w // m
            h_use, w_use = h_blocks * m, w_blocks * m
            grid = x.reshape(len(image_sizes), h, w, d)
            if h_use != h or w_use != w:
                grid = grid[:, :h_use, :w_use]
            return (
                grid.reshape(len(image_sizes), h_blocks, m, w_blocks, m, d)
                .permute(0, 1, 3, 5, 2, 4)
                .reshape(len(image_sizes) * h_blocks * w_blocks, d * m * m)
            )
        tokens_per_image = [h * w for h, w in image_sizes]
        permuted_tensor: list[torch.Tensor] = []
        for (h, w), image_tokens in zip(image_sizes, x.split(tokens_per_image)):
            h_blocks, w_blocks = h // m, w // m
            h_use, w_use = h_blocks * m, w_blocks * m
            grid = image_tokens.reshape(h, w, d)
            if h_use != h or w_use != w:
                grid = grid[:h_use, :w_use]
            permuted_tensor.append(
                grid.reshape(h_blocks, m, w_blocks, m, d)
                .permute(0, 2, 4, 1, 3)
                .reshape(h_blocks * w_blocks, d * m * m)
            )
        return torch.cat(permuted_tensor, dim=0)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        fuse_final_ar: bool = False,
        use_data_parallel: bool = False,
    ):
        super().__init__()
        self.args = args
        self.patch_conv = Conv2dLayer(
            in_channels=args.num_channels,
            out_channels=args.hidden_size,
            kernel_size=args.patch_size,
            stride=args.patch_size,
            bias=False,
        )
        self.ln_pre = RMSNorm(args.hidden_size, eps=1e-5)
        self.transformer = Transformer(
            args, fuse_final_ar=fuse_final_ar, use_data_parallel=use_data_parallel
        )

        head_dim = self.args.hidden_size // self.args.num_attention_heads
        assert head_dim % 2 == 0, "ROPE requires even head_dim"
        # fp32 [cos | sin] rows indexed by row * max_patches_per_side + col.
        self._rope_cache: Optional[torch.Tensor] = None

    @property
    def max_patches_per_side(self) -> int:
        return self.args.image_size // self.args.patch_size

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _get_rope_cache(self, device: torch.device) -> torch.Tensor:
        if self._rope_cache is None or self._rope_cache.device != device:
            side = self.max_patches_per_side
            cos_2d, sin_2d = precompute_cos_sin_2d(
                dim=self.args.hidden_size // self.args.num_attention_heads,
                height=side,
                width=side,
                theta=self.args.rope_theta,
            )
            self._rope_cache = (
                torch.cat([cos_2d, sin_2d], dim=-1).view(side * side, -1).to(device)
            )
        return self._rope_cache

    def forward(
        self,
        images: list[torch.Tensor],
        post_norm: Optional[RMSNorm] = None,
    ) -> torch.Tensor:
        """
        Args:
            images: list of N_img images of variable sizes,
                each of shape (B, C, H, W)
        Returns:
            image_features: tensor of token features for
                all tokens of all images of shape (N_toks, D)
        """
        dtype = self.dtype
        if len(images) == 1:
            p = self.patch_conv(images[0].to(dtype))
            patch_embeds_list = [p]
            patch_embeds = p.flatten(2).permute(0, 2, 1).reshape(-1, p.shape[1])
        elif len(images) > 1 and all(
            img.shape[1:] == images[0].shape[1:] for img in images[1:]
        ):
            p = self.patch_conv(torch.cat(images, dim=0).to(dtype))
            patch_embeds_list = [p]
            patch_embeds = p.flatten(2).permute(0, 2, 1).reshape(-1, p.shape[1])
        else:
            patch_embeds_list = [self.patch_conv(img.to(dtype)) for img in images]
            patch_embeds = torch.cat(
                [
                    p.flatten(2).permute(0, 2, 1).reshape(-1, p.shape[1])
                    for p in patch_embeds_list
                ],
                dim=0,
            )

        seqlens = [
            p.shape[-2] * p.shape[-1]
            for p in patch_embeds_list
            for _ in range(p.shape[0])
        ]
        # The single-tensor paths reshape a permuted view; the JIT RMSNorm needs contiguous rows.
        patch_embeds = self.ln_pre(patch_embeds.contiguous())

        side = self.max_patches_per_side
        if any(p.shape[-2] > side or p.shape[-1] > side for p in patch_embeds_list):
            raise ValueError(
                f"An image's patch grid exceeds the {side}x{side} RoPE table; "
                f"resize images to at most {self.args.image_size} pixels per side."
            )
        # positional embeddings
        positions = position_meshgrid(
            patch_embeds_list, expand_batch=True, device=patch_embeds.device
        )
        position_embeddings = _prepare_pixtral_rope(
            self._get_rope_cache(patch_embeds.device),
            positions[:, 0] * self.max_patches_per_side + positions[:, 1],
            dtype=patch_embeds.dtype,
            # RL on-policy mode keeps the fp32 complex rotation for training parity.
            allow_fused=get_exec().deterministic.rl_on_policy_target is None,
        )

        cu_seqlens, forward_metadata = _prepare_pixtral_vision_attention_metadata(
            seqlens, self.transformer.layers, patch_embeds.device
        )
        out = self.transformer(
            patch_embeds,
            cu_seqlens=cu_seqlens,
            freqs_cis=position_embeddings,
            forward_metadata=forward_metadata,
            post_norm=post_norm,
        )
        if len(images) == 1 and images[0].shape[0] > 1:
            bsz = images[0].shape[0]
            return out.view(bsz, -1, out.shape[-1])
        return out.unsqueeze(0)


def _allocate_vision_workspace() -> Optional[torch.Tensor]:
    if get_mm().mm_attention_backend == "flashinfer_cudnn":
        return torch.empty(
            FLASHINFER_WORKSPACE_SIZE_BYTES, dtype=torch.uint8, device="cuda"
        )
    return None


def _prepare_pixtral_vision_attention_metadata(
    seqlens: list[int], layers: nn.ModuleList, device: torch.device
):
    # The varlen backends read the device copy in forward_metadata; SDPA reads the
    # host offsets, so no layer has to copy them back.
    cu_seqlens = torch.tensor([0, *itertools.accumulate(seqlens)], dtype=torch.int32)
    max_seqlen = max(seqlens) if seqlens else 0
    first_attn = layers[0].attention if layers else None
    if first_attn is not None and first_attn.qkv_backend_name == "flashinfer_cudnn":
        forward_metadata = prepare_flashinfer_cudnn_vision_attention_metadata(
            cu_seqlens,
            device=device,
            elem_per_token=first_attn.q_size,
            max_seqlen=max_seqlen,
        )
    else:
        forward_metadata = prepare_vision_attention_metadata(
            cu_seqlens,
            device=device,
            max_seqlen=max_seqlen,
            actual_seq_lengths_cpu=cu_seqlens[1:].tolist(),
        )
    return cu_seqlens, forward_metadata


def position_meshgrid(
    patch_embeds_list: list[torch.Tensor],
    expand_batch: bool = False,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    grids = []
    for p in patch_embeds_list:
        grid = torch.stack(
            torch.meshgrid(
                torch.arange(p.shape[-2], device=device),
                torch.arange(p.shape[-1], device=device),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)
        if expand_batch and p.ndim == 4 and p.shape[0] > 1:
            grid = grid.repeat(p.shape[0], 1)
        grids.append(grid)
    return torch.cat(grids)


class PixtralHFMLP(nn.Module):
    """MLP for PixtralHFVisionModel using SGLang components."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        *,
        prefix: str = "",
    ) -> None:
        super().__init__()

        assert config.intermediate_size is not None

        # Use MergedColumnParallelLinear for gate_up_proj to handle combined weights
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size, config.intermediate_size],
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=f"{prefix}.gate_up_proj",
        )

        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=f"{prefix}.down_proj",
        )

        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up_output, _ = self.gate_up_proj(x)

        # Apply SiLU activation and multiply
        gate_up = self.act_fn(gate_up_output)

        # Project back to hidden size
        out, _ = self.down_proj(gate_up)
        return out


class VisionLanguageAdapter(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        dim: int,
        gelu_approximate: str = "none",
        use_tp: bool = False,
    ):
        super().__init__()
        assert isinstance(args, VisionEncoderArgs)
        attn_tp_size = get_parallel().attn_tp_size if use_tp else 1
        self._use_tp = use_tp and attn_tp_size > 1 and (dim % attn_tp_size == 0)
        if self._use_tp:
            self.w_in = ColumnParallelLinear(
                args.hidden_size,
                dim,
                bias=args.adapter_bias,
                gather_output=False,
                parallel_group="attn_tp",
                prefix="vision_language_adapter.w_in",
            )
            self.gelu = nn.GELU(approximate=gelu_approximate)
            self.w_out = RowParallelLinear(
                dim,
                dim,
                bias=args.adapter_bias,
                parallel_group="attn_tp",
                use_dp_attention_reduce=True,
                prefix="vision_language_adapter.w_out",
            )
        else:
            self.w_in = nn.Linear(
                args.hidden_size,
                dim,
                bias=args.adapter_bias,
            )
            self.gelu = nn.GELU(approximate=gelu_approximate)
            self.w_out = nn.Linear(dim, dim, bias=args.adapter_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_tp:
            x, _ = self.w_in(x)
            x = self.gelu(x)
            x, _ = self.w_out(x)
            return x
        return self.w_out(self.gelu(self.w_in(x)))


class PixtralHFTransformerBlock(nn.Module):
    """Transformer block for PixtralHFVisionModel using SGLang components."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        *,
        prefix: str = "",
        workspace_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()

        self.layer_id = layer_id
        self.attention_norm = RMSNorm(config.hidden_size, eps=1e-5)

        num_attention_heads = config.num_attention_heads
        num_dummy_heads = 0
        projection_size = config.hidden_size
        # Update input params if padded
        if hasattr(config, "original_num_attention_heads"):
            num_attention_heads = config.original_num_attention_heads
            num_dummy_heads = config.num_attention_heads - num_attention_heads
            projection_size = (
                projection_size // num_attention_heads * config.num_attention_heads
            )

        # Use SGLang's VisionAttention instead of vLLM's PixtralHFAttention
        self.attention = VisionAttention(
            embed_dim=config.hidden_size,
            workspace_buffer=workspace_buffer,
            num_heads=num_attention_heads,
            projection_size=projection_size,
            use_qkv_parallel=True,
            quant_config=quant_config,
            dropout=0.0,
            use_context_forward=False,
            flatten_batch=True,
            num_dummy_heads=num_dummy_heads,
            qkv_bias=False,
            proj_bias=False,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=f"{prefix}.attention",
        )

        self.feed_forward = PixtralHFMLP(
            config, quant_config=quant_config, prefix=f"{prefix}.feed_forward"
        )

        self.ffn_norm = RMSNorm(config.hidden_size, eps=1e-5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        forward_metadata: Optional[VisionAttentionMetadata] = None,
    ) -> torch.Tensor:
        # Ensure hidden_states has the batch dimension [batch, seq_len, hidden_dim]
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Apply attention norm - normalize along the last dimension
        attn_normalized = self.attention_norm(hidden_states.view(-1, hidden_dim)).view(
            batch_size, seq_len, hidden_dim
        )

        # Pass through attention layer
        attention_output = self.attention(
            attn_normalized,
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=forward_metadata,
        )

        # Apply first residual connection and feed-forward norm in one kernel
        ffn_normalized, residual = self.ffn_norm(
            attention_output.view(-1, hidden_dim), hidden_states.view(-1, hidden_dim)
        )
        ffn_output = self.feed_forward(
            ffn_normalized.view(batch_size, seq_len, hidden_dim)
        )

        # Apply second residual connection
        output = residual.view(batch_size, seq_len, hidden_dim) + ffn_output

        return output


def _reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    freqs_cis: complex - (seq_len, head_dim / 2)
    x: complex - (bsz, seq_len, head_dim / 2)
    """
    ndim = x.ndim
    assert ndim > 1
    assert freqs_cis.shape == (x.shape[1], x.shape[-1]), (
        freqs_cis.shape,
        (x.shape[1], x.shape[-1]),
    )
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def precompute_cos_sin_2d(
    dim: int,
    height: int,
    width: int,
    theta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height)
    w = torch.arange(width)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return freqs_2d.cos(), freqs_2d.sin()


def apply_rotary_emb_vit(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    assert freqs_cis.dtype == torch.complex64
    freqs_cis = _reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class FeedForward(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        prefix: str = "",
        use_data_parallel: bool = False,
    ):
        super().__init__()
        assert args.intermediate_size is not None
        attn_tp_size = get_parallel().attn_tp_size
        use_tp = not use_data_parallel and args.intermediate_size % attn_tp_size == 0
        parallel_group = "attn_tp" if use_tp else "replicated"
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=args.hidden_size,
            output_sizes=[args.intermediate_size, args.intermediate_size],
            bias=False,
            parallel_group=parallel_group,
            prefix=f"{prefix}.gate_up_proj" if prefix else "",
        )
        self.down_proj = RowParallelLinear(
            input_size=args.intermediate_size,
            output_size=args.hidden_size,
            bias=False,
            parallel_group=parallel_group,
            use_dp_attention_reduce=use_tp,
            prefix=f"{prefix}.down_proj" if prefix else "",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        out, _ = self.down_proj(x)
        return out


def _prepare_pixtral_rope(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    dtype: torch.dtype,
    allow_fused: bool = True,
) -> PreparedInplaceComplexRoPE:
    """(table, ids) for the in-place kernel, else (complex freqs, ids) gathered once for every layer."""
    # The in-place kernel is tested for fp16/bf16 q/k only (test_vision_rope_inplace)
    # and reads an fp32 table.
    if (
        allow_fused
        and _is_cuda
        and dtype in (torch.float16, torch.bfloat16)
        and cos_sin_cache.dtype == torch.float32
        and not torch.compiler.is_compiling()
    ):
        return cos_sin_cache, positions
    cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
    return torch.complex(cos, sin), positions


def _apply_pixtral_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    position_embeddings: PreparedInplaceComplexRoPE,
    x_shape: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    del x_shape
    freqs_or_table, _ = position_embeddings
    if not freqs_or_table.is_complex():
        return apply_fused_qk_complex_rope_inplace(q, k, position_embeddings)
    q_rot, k_rot = apply_rotary_emb_vit(
        q.unsqueeze(0), k.unsqueeze(0), freqs_cis=freqs_or_table
    )
    return q_rot.squeeze(0), k_rot.squeeze(0)


def _native_qkv_backend() -> Optional[str]:
    # FA3, FA4 and aiter require half precision. Triton uses TF32 for fp32 dots
    # on devices that support it, including xf32 on gfx94x.
    if torch.get_default_dtype() != torch.float32:
        return None
    default = default_mm_attention_backend()
    triton_fp32_ok = torch.get_float32_matmul_precision() != "highest" or (
        _is_hip and get_device_capability() < (9, 4)
    )
    if default == "sdpa" or (default == "triton_attn" and triton_fp32_ok):
        return None
    return "sdpa"


class TransformerBlock(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        layer_id: int = 0,
        fuse_final_ar: bool = False,
        workspace_buffer: Optional[torch.Tensor] = None,
        use_data_parallel: bool = False,
    ):
        super().__init__()
        parallel = get_parallel()
        attn_tp_size = parallel.attn_tp_size
        replicate_attention = (
            use_data_parallel or (args.num_attention_heads % attn_tp_size) != 0
        )
        self.attention = VisionAttention(
            embed_dim=args.hidden_size,
            num_heads=args.num_attention_heads,
            qkv_backend=_native_qkv_backend(),
            workspace_buffer=workspace_buffer,
            projection_size=args.hidden_size,
            use_qkv_parallel=True,
            dropout=0.0,
            flatten_batch=True,
            qkv_bias=False,
            proj_bias=False,
            use_data_parallel=replicate_attention,
            use_dp_attention_reduce=not replicate_attention,
            customized_position_embedding_applier=_apply_pixtral_rotary_emb,
            # The prepared fp32 table or complex freqs and the int ids are used as built.
            cast_position_embeddings_for_rl=False,
            prefix=f"transformer.layers.{layer_id}.attention",
        )
        self.feed_forward = FeedForward(
            args,
            prefix=f"transformer.layers.{layer_id}.feed_forward",
            use_data_parallel=use_data_parallel,
        )
        self.attention_norm = RMSNorm(args.hidden_size, eps=1e-5)
        self.ffn_norm = RMSNorm(args.hidden_size, eps=1e-5)
        ar_fusion_eligible = (
            get_exec().comm.flashinfer_allreduce_fusion_backend is not None
            and not parallel.attn_dp_enabled
            and attn_tp_size > 1
            and not use_data_parallel
        )
        self._fuse_attn_ar = ar_fusion_eligible and not replicate_attention
        mlp_ar_eligible = (
            ar_fusion_eligible and args.intermediate_size % attn_tp_size == 0
        )
        self._fuse_prev_mlp_ar = layer_id > 0 and mlp_ar_eligible
        if self._fuse_attn_ar:
            self.attention.proj.reduce_results = False
        self._fuse_mlp_ar_out = mlp_ar_eligible and (
            layer_id < args.num_hidden_layers - 1 or fuse_final_ar
        )
        if self._fuse_mlp_ar_out:
            self.feed_forward.down_proj.reduce_results = False

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        freqs_cis: PreparedInplaceComplexRoPE,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        residual: Optional[torch.Tensor] = None,
        *,
        use_ar_fusion: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            x = self.attention_norm(x)
        elif self._fuse_prev_mlp_ar:
            x, residual = attn_tp_allreduce_add_rmsnorm(
                self.attention_norm, x, residual, use_ar_fusion=use_ar_fusion
            )
        else:
            x, residual = self.attention_norm(x, residual)
        r = self.attention(
            x.unsqueeze(0),
            cu_seqlens=cu_seqlens,
            position_embeddings=freqs_cis,
            forward_metadata=forward_metadata,
        ).squeeze(0)
        if self._fuse_attn_ar:
            x, residual = attn_tp_allreduce_add_rmsnorm(
                self.ffn_norm, r, residual, use_ar_fusion=use_ar_fusion
            )
        else:
            x, residual = self.ffn_norm(r, residual)
        x = self.feed_forward(x)
        return x, residual


class Transformer(nn.Module):
    def __init__(
        self,
        args: VisionEncoderArgs,
        fuse_final_ar: bool = False,
        use_data_parallel: bool = False,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        workspace_buffer = _allocate_vision_workspace()
        for layer_id in range(args.num_hidden_layers):
            self.layers.append(
                TransformerBlock(
                    args,
                    layer_id=layer_id,
                    workspace_buffer=workspace_buffer,
                    fuse_final_ar=(
                        fuse_final_ar and layer_id == args.num_hidden_layers - 1
                    ),
                    use_data_parallel=use_data_parallel,
                )
            )
        self._fuse_final_mlp_ar = bool(self.layers) and self.layers[-1]._fuse_mlp_ar_out

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        freqs_cis: PreparedInplaceComplexRoPE,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        post_norm: Optional[RMSNorm] = None,
    ) -> torch.Tensor:
        use_ar_fusion = flashinfer_ar_fusion_applies(x.shape[0])
        residual: Optional[torch.Tensor] = None
        for layer in self.layers:
            x, residual = layer(
                x,
                cu_seqlens=cu_seqlens,
                freqs_cis=freqs_cis,
                forward_metadata=forward_metadata,
                residual=residual,
                use_ar_fusion=use_ar_fusion,
            )
        if residual is not None:
            if post_norm is not None:
                if self._fuse_final_mlp_ar:
                    x, _ = attn_tp_allreduce_add_rmsnorm(
                        post_norm, x, residual, use_ar_fusion=use_ar_fusion
                    )
                else:
                    x, _ = post_norm(x, residual)
            else:
                if self._fuse_final_mlp_ar:
                    x = get_parallel().attn_tp_group.all_reduce(x)
                x = x + residual
        elif post_norm is not None:
            x = post_norm(x)
        return x


class PixtralHFTransformer(nn.Module):
    """Transformer for PixtralHFVisionModel using SGLang components."""

    def __init__(
        self,
        config: PixtralVisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        *,
        num_hidden_layers_override: Optional[int] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        num_hidden_layers = config.num_hidden_layers
        if num_hidden_layers_override is not None:
            num_hidden_layers = num_hidden_layers_override

        workspace_buffer = _allocate_vision_workspace()
        self.layers = nn.ModuleList(
            [
                PixtralHFTransformerBlock(
                    config=config,
                    layer_id=layer_idx,
                    workspace_buffer=workspace_buffer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                )
                for layer_idx in range(num_hidden_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        return_all_hidden_states: bool = False,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Forward pass through transformer layers.

        Args:
            x: Input tensor
            cu_seqlens: Offsets of each image in the packed patch sequence
            position_embeddings: Optional position embeddings for rotary attention
            return_all_hidden_states: Whether to return all hidden states
            forward_metadata: Attention metadata shared by all layers

        Returns:
            Either the final hidden state, or a list of all hidden states if
            return_all_hidden_states is True
        """
        # For HF model compatibility, always start with the input
        hidden_states = x
        # A block's fused add-norm writes the residual sum into its input in place.
        all_hidden_states = (
            [hidden_states.clone()] if return_all_hidden_states else None
        )

        last_layer = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states, cu_seqlens, position_embeddings, forward_metadata
            )
            if return_all_hidden_states:
                # The next block overwrites its input; the last one is not read again.
                all_hidden_states.append(
                    hidden_states.clone() if i < last_layer else hidden_states
                )

        if return_all_hidden_states:
            return all_hidden_states
        return hidden_states


class PixtralHFVisionModel(nn.Module):
    """Hugging Face Pixtral Vision Model implemented using SGLang components."""

    DEFAULT_IMAGE_TOKEN_ID = 10

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def __init__(
        self,
        config: PixtralVisionConfig,
        quant_config: Optional[QuantizationConfig] = None,
        *,
        num_hidden_layers_override: Optional[int] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.config = config

        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_conv = Conv2dLayer(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )

        self.ln_pre = RMSNorm(config.hidden_size, eps=1e-5)

        self.transformer = PixtralHFTransformer(
            config,
            quant_config,
            num_hidden_layers_override=num_hidden_layers_override,
            prefix=f"{prefix}.transformer",
        )

        # Check that num_hidden_layers is valid
        num_hidden_layers = config.num_hidden_layers
        if len(self.transformer.layers) > config.num_hidden_layers:
            raise ValueError(
                f"The original encoder only has {num_hidden_layers} "
                f"layers, but you requested {len(self.transformer.layers)} "
                "layers."
            )

        # Initialize patch position embedding
        self.patch_positional_embedding = PixtralVisionRotaryEmbedding(config)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_sizes: list[tuple[int, int]],
        output_hidden_states: bool = False,
    ) -> Union[torch.Tensor, tuple]:
        """
        Args:
            pixel_values: [batch_size, C, H, W], padded if multiple images
            image_sizes: list of (H, W) for each image in the batch
            output_hidden_states: Whether to return all hidden states.

        Returns:
            A tuple containing:
              - hidden_states: Final model outputs
              - hidden_states tuple (optional): All hidden states if output_hidden_states=True
        """
        # batch patch images
        embeds_orig = self.patch_conv(
            pixel_values.to(device=self.device, dtype=self.dtype)
        )
        # crop the embeddings
        embeds_2d = [
            embed[..., : h // self.patch_size, : w // self.patch_size]
            for embed, (h, w) in zip(embeds_orig, image_sizes)
        ]

        # flatten to sequence
        embeds_1d = torch.cat([p.flatten(1).T for p in embeds_2d], dim=0)
        embeds_featurized = self.ln_pre(embeds_1d).unsqueeze(0)

        # Axial rope indexes the (h, w) grid coordinates directly, so the ids are
        # per-patch pairs rather than the flattened `h * max_width + w` offsets.
        position_ids = position_meshgrid(embeds_2d, device=embeds_featurized.device)

        position_embedding = self.patch_positional_embedding(
            embeds_featurized, position_ids
        )
        # Each image attends only to its own patches. Pass that as varlen
        # offsets: FA3 and Triton ignore a dense attention_mask.
        patch_counts = [p.shape[-2] * p.shape[-1] for p in embeds_2d]
        cu_seqlens, forward_metadata = _prepare_pixtral_vision_attention_metadata(
            patch_counts, self.transformer.layers, embeds_featurized.device
        )

        transformer_outputs = self.transformer(
            embeds_featurized,  # add batch dimension
            cu_seqlens,
            position_embedding,
            return_all_hidden_states=output_hidden_states,
            forward_metadata=forward_metadata,
        )

        # Store all hidden states if requested
        all_hidden_states = None
        if isinstance(transformer_outputs, list):
            all_hidden_states = transformer_outputs
            out = transformer_outputs[-1]
        else:
            out = transformer_outputs

        # Format return to be compatible with HuggingFace vision models
        if output_hidden_states:
            return type(
                "VisualOutput",
                (),
                {
                    "last_hidden_state": out,
                    "hidden_states": all_hidden_states,
                },
            )
        else:
            return out

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        """Load weights from a HuggingFace checkpoint with proper parameter mapping."""
        params_dict = dict(self.named_parameters())

        # for (param, weight, shard_id): load weight into param as param's shard_id part
        stacked_params_mapping = [
            (".attention.qkv_proj", ".attention.q_proj", "q"),
            (".attention.qkv_proj", ".attention.k_proj", "k"),
            (".attention.qkv_proj", ".attention.v_proj", "v"),
            (".feed_forward.gate_up_proj", ".feed_forward.gate_proj", 0),
            (".feed_forward.gate_up_proj", ".feed_forward.up_proj", 1),
        ]

        # Process each weight
        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name in name:
                    # Replace the weight name part with the combined parameter name
                    transformed_name = name.replace(weight_name, param_name)
                    if transformed_name in params_dict:
                        param = params_dict[transformed_name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight, shard_id)
                        break
            else:
                if ".attention.o_proj" in name:
                    alt_name = name.replace(".attention.o_proj", ".attention.proj")
                    if alt_name in params_dict:
                        name = alt_name
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)


class PixtralVisionModel(PixtralHFVisionModel):
    pass


# Register the model classes for external access
EntryClass = [PixtralForConditionalGeneration, PixtralVisionModel]
