"""Standalone UNLIMITED-OCR model (SAM + CLIP vision encoders, Deepseek backbone)."""

import logging
from array import array
from typing import Iterable, List, Optional, Set, Tuple, TypeAlias, Union

import torch
from torch import nn

from sglang.srt.configs.unlimited_ocr import UnlimitedVLConfig
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek import DeepseekForCausalLM
from sglang.srt.models.deepseek_ocr import (
    MlpProjector,
    _process_ocr_amx_weights,
    build_clip_l,
    build_sam_vit_b,
    clear_sam_rel_pos_cache,
)
from sglang.srt.utils import cpu_has_amx_support, is_cpu

_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()

NestedTensors: TypeAlias = Union[
    list["NestedTensors"],
    list["torch.Tensor"],
    "torch.Tensor",
    tuple["torch.Tensor", ...],
]

logger = logging.getLogger(__name__)


def _parse_spatial_crop_shape(
    crop_shape: Union[torch.Tensor, Tuple[int, int], List[int]],
) -> Tuple[int, int]:
    """Extract host (width_tiles, height_tiles) from host metadata or fallback tensor."""
    if isinstance(crop_shape, (tuple, list)):
        return int(crop_shape[0]), int(crop_shape[1])
    return int(crop_shape[0]), int(crop_shape[1])


def _collect_spatial_crop_shapes(
    items: List[MultimodalDataItem],
) -> Optional[List[Tuple[int, int]]]:
    """Collect host (width_tiles, height_tiles) metadata across multimodal items."""
    shapes: List[Tuple[int, int]] = []
    for item in items:
        value = getattr(item, "spatial_crop_shapes", None)
        if value is None:
            return None
        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and not isinstance(value[0], (list, tuple))
        ):
            shapes.append((int(value[0]), int(value[1])))
        elif isinstance(value, (list, tuple)):
            for entry in value:
                shapes.append((int(entry[0]), int(entry[1])))
        else:
            return None
    return shapes


class UnlimitedOCRForCausalLM(nn.Module):
    """Standalone UNLIMITED-OCR model (SAM + CLIP ViT) with prefill-aware SWA."""

    def __init__(
        self,
        *,
        config: UnlimitedVLConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        """Initialize UnlimitedOCRForCausalLM with vision encoders, projector, and LM."""
        super().__init__()

        self.config = config
        self.vision_config = config.vision_config
        self.projector_config = config.projector_config
        self.text_config = config.text_config

        n_embed = getattr(self.projector_config, "n_embed", 1280)

        self.tile_tag = config.tile_tag
        self.global_view_pos = config.global_view_pos

        embed_std = 1 / torch.sqrt(torch.tensor(n_embed, dtype=torch.float32))
        if self.tile_tag == "2D":
            self.view_seperator = nn.Parameter(torch.randn(n_embed) * embed_std)
            self.image_newline = nn.Parameter(torch.randn(n_embed) * embed_std)
        else:
            raise ValueError(
                f"Only 2D tile_tag is supported currently, got: {self.tile_tag}"
            )

        self.model = self._build_language_model(config, quant_config, prefix)

        self.sam_model = build_sam_vit_b()
        self.vision_model = build_clip_l()

        self.projector = MlpProjector(
            projector_type=self.projector_config.projector_type,
            input_dim=self.projector_config.input_dim,
            n_embed=n_embed,
            depth=self.projector_config.depth,
            mlp_ratio=self.projector_config.mlp_ratio,
            downsample_ratio=self.projector_config.downsample_ratio,
        )

    def _build_language_model(self, config, quant_config, prefix):
        return DeepseekForCausalLM(
            config=config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("language", prefix),
        )

    def get_attention_sliding_window_size(self) -> Optional[int]:
        """Return the sliding window size from the model config, or None."""
        return getattr(self.config, "sliding_window_size", None)

    def is_prefill_aware_swa(self) -> bool:
        """Prefill tokens are always retained in KV cache during decode."""
        return True

    def _encode_ocr1_features(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images through SAM and CLIP encoders, then project features."""
        features_1 = self.sam_model(images)
        features_2 = self.vision_model(images, features_1)
        features = torch.cat(
            (
                features_2[:, 1:],
                features_1.flatten(2).permute(0, 2, 1),
            ),
            dim=-1,
        )
        return self.projector(features)

    def _format_ocr1_global_features(self, features: torch.Tensor) -> torch.Tensor:
        """Reshape global features into a flat sequence with newline tokens."""
        _, hw, n_dim = features.shape
        h = w = int(hw**0.5)
        features = features.view(h, w, n_dim)
        features = torch.cat(
            [features, self.image_newline[None, None, :].expand(h, 1, n_dim)],
            dim=1,
        )
        return features.view(-1, n_dim)

    def _format_ocr1_local_features(
        self,
        features: torch.Tensor,
        crop_shape: Union[torch.Tensor, Tuple[int, int]],
    ) -> torch.Tensor:
        """Reshape local crop features into a flat sequence with newline tokens."""
        _, hw2, n_dim2 = features.shape
        h2 = w2 = int(hw2**0.5)
        width_crop_num, height_crop_num = _parse_spatial_crop_shape(crop_shape)
        features = (
            features.view(height_crop_num, width_crop_num, h2, w2, n_dim2)
            .permute(0, 2, 1, 3, 4)
            .reshape(height_crop_num * h2, width_crop_num * w2, n_dim2)
        )
        features = torch.cat(
            [
                features,
                self.image_newline[None, None, :].expand(
                    height_crop_num * h2, 1, n_dim2
                ),
            ],
            dim=1,
        )
        return features.view(-1, n_dim2)

    @staticmethod
    def _collect_mm_flag(
        items: List[MultimodalDataItem], flag_name: str
    ) -> Optional[List[bool]]:
        """Collect a boolean multimodal flag from all data items."""
        values = []
        for item in items:
            value = getattr(item, flag_name, None)
            if value is None:
                return None
            if isinstance(value, list):
                values.extend(value)
            else:
                values.append(bool(value))
        return values

    def _assemble_ocr1_page_features(
        self,
        global_features: torch.Tensor,
        local_features: Optional[torch.Tensor] = None,
        crop_shape: Optional[Union[torch.Tensor, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """Write reordered local tiles, row separators, global view, and view separator directly into one output buffer."""
        _, hw, n_dim = global_features.shape
        h = w = int(hw**0.5)
        global_tokens = h * (w + 1)

        local_tokens = 0
        if local_features is not None:
            assert crop_shape is not None
            _, hw2, n_dim2 = local_features.shape
            h2 = w2 = int(hw2**0.5)
            width_crop_num, height_crop_num = _parse_spatial_crop_shape(crop_shape)
            local_rows = height_crop_num * h2
            local_cols = width_crop_num * w2
            local_tokens = local_rows * (local_cols + 1)

        out_dtype = global_features.dtype
        if self.image_newline.dtype != out_dtype:
            out_dtype = torch.result_type(global_features, self.image_newline)
        if self.view_seperator.dtype != out_dtype:
            out_dtype = torch.result_type(
                torch.empty((), dtype=out_dtype), self.view_seperator
            )

        out = torch.empty(
            (local_tokens + global_tokens + 1, n_dim),
            dtype=out_dtype,
            device=global_features.device,
        )

        if local_features is not None:
            local_view = out[:local_tokens].view(local_rows, local_cols + 1, n_dim)
            local_view[:, :local_cols].view(
                height_crop_num, h2, width_crop_num, w2, n_dim2
            ).copy_(
                local_features.view(
                    height_crop_num, width_crop_num, h2, w2, n_dim2
                ).permute(0, 2, 1, 3, 4)
            )
            local_view[:, local_cols].copy_(self.image_newline)

        global_view = out[local_tokens : local_tokens + global_tokens].view(
            h, w + 1, n_dim
        )
        global_view[:, :w].copy_(global_features.view(h, w, n_dim))
        global_view[:, w].copy_(self.image_newline)
        out[-1].copy_(self.view_seperator)
        return out

    def _pixel_values_to_embedding(
        self,
        pixel_values: torch.Tensor,
        images_crop: torch.Tensor,
        images_spatial_crop: torch.Tensor,
        has_local_crops: Optional[List[bool]] = None,
        spatial_crop_shapes: Optional[List[Tuple[int, int]]] = None,
    ) -> NestedTensors:
        """Encode pixel values into per-image embedding sequences."""
        images_in_this_batch = []

        with torch.no_grad():
            for jdx in range(images_spatial_crop.size(0)):
                patches = images_crop[jdx][0].to(torch.bfloat16)
                image_ori = pixel_values[jdx]
                crop_shape = (
                    spatial_crop_shapes[jdx]
                    if spatial_crop_shapes is not None
                    else images_spatial_crop[jdx][0]
                )
                use_local_crops = (
                    has_local_crops[jdx]
                    if has_local_crops is not None
                    else torch.sum(patches).item() != 0
                )

                global_features = self._encode_ocr1_features(image_ori)
                local_features = (
                    self._encode_ocr1_features(patches) if use_local_crops else None
                )
                global_local_features = self._assemble_ocr1_page_features(
                    global_features,
                    local_features=local_features,
                    crop_shape=crop_shape if use_local_crops else None,
                )

                images_in_this_batch.append(global_local_features)

        return images_in_this_batch

    def _stack_crop_inputs(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        has_local_crops: Optional[List[bool]],
        target_dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stack local crops on ``device`` and keep crop-shape metadata on host."""
        if has_local_crops is not None and not any(has_local_crops):
            shape = (len(mm_items),) + tuple(mm_items[0].images_crop.shape)
            images_crop = torch.zeros(shape, dtype=target_dtype, device=device)
        else:
            images_crop = (
                torch.stack([item.images_crop for item in mm_items], dim=0)
                .type(target_dtype)
                .to(device=device)
            )
        images_spatial_crop = torch.cat(
            [item.images_spatial_crop for item in mm_items], dim=0
        ).type(torch.long)
        return images_crop, images_spatial_crop

    def _process_image_input(self, mm_items: List[MultimodalDataItem]) -> torch.Tensor:
        """Process multimodal data items into concatenated vision features."""
        if len(mm_items) > 1 and (
            len({item.feature.shape for item in mm_items}) > 1
            or len({item.images_crop.shape for item in mm_items}) > 1
        ):
            return torch.cat(
                [self._process_image_input([item]) for item in mm_items], dim=0
            )
        target_dtype = self.vision_model.dtype
        has_local_crops = self._collect_mm_flag(mm_items, "has_local_crops")
        spatial_crop_shapes = _collect_spatial_crop_shapes(mm_items)
        pixel_values = torch.stack([item.feature for item in mm_items], dim=0).type(
            target_dtype
        )

        images_crop, images_spatial_crop = self._stack_crop_inputs(
            mm_items,
            has_local_crops=has_local_crops,
            target_dtype=target_dtype,
            device=pixel_values.device,
        )
        pixel_values = pixel_values.view(
            pixel_values.shape[0] * pixel_values.shape[1], 1, *pixel_values.shape[2:]
        )
        images_crop = images_crop.view(
            images_crop.shape[0] * images_crop.shape[1], 1, *images_crop.shape[2:]
        )
        images_spatial_crop = images_spatial_crop.view(
            images_spatial_crop.shape[0] * images_spatial_crop.shape[1],
            1,
            *images_spatial_crop.shape[2:],
        )

        assert images_crop.dim() == 6
        assert images_spatial_crop.dim() == 3

        embed_kwargs = {}
        if spatial_crop_shapes is not None:
            embed_kwargs["spatial_crop_shapes"] = spatial_crop_shapes
        vision_feature_lists = self._pixel_values_to_embedding(
            pixel_values=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
            has_local_crops=has_local_crops,
            **embed_kwargs,
        )
        if len(vision_feature_lists) == 1:
            vision_features = vision_feature_lists[0]
            if vision_features.dtype != target_dtype:
                vision_features = vision_features.type(target_dtype)
            return vision_features
        vision_features = torch.cat(vision_feature_lists, dim=0).type(target_dtype)
        return vision_features

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        """Pad input token IDs with multimodal placeholder tokens."""
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        """Extract vision features from multimodal data items."""
        vision_embeddings = self._process_image_input(items)
        return vision_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: object,
    ):
        """Run the full multimodal forward pass (embed, encode, decode)."""
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model,
            multimodal_model=self,
            positions=positions,
        )
        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load and remap checkpoint weights into the model parameters."""
        clear_sam_rel_pos_cache()
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if name == "lm_head.weight":
                name = "model.lm_head.weight"
            elif name.startswith("model."):
                if (
                    "image_newline" in name
                    or ".projector" in name
                    or "vision_model" in name
                    or "sam_model" in name
                    or "view_seperator" in name
                ):
                    name = name[len("model.") :]
                elif not (
                    ".projector" in name
                    or "vision_model" in name
                    or "sam_model" in name
                    or "image_newline" in name
                ):
                    name = name.replace("model.", "model.model.")

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if (
                    "mlp.experts." in name or "mlp.shared_experts." in name
                ) and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if (
                    "mlp.experts." in name or "mlp.shared_experts." in name
                ) and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        unloaded_params = params_dict.keys() - loaded_params
        if unloaded_params:
            raise RuntimeError(
                f"Some weights are not initialized from checkpoints: {unloaded_params}"
            )
        self.post_load_weights()

    def post_load_weights(self):
        """Apply post-loading weight transformations (e.g., AMX repacking on CPU)."""
        if _is_cpu and _is_cpu_amx_available:
            _process_ocr_amx_weights(self)


EntryClass = [UnlimitedOCRForCausalLM]
