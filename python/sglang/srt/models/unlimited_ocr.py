"""Unlimited-OCR with SAM + CLIP vision encoders and prefill-aware SWA."""

from typing import List, Optional, Tuple

import torch

from sglang.srt.configs.model_config import is_unlimited_ocr_v2
from sglang.srt.configs.unlimited_ocr import UnlimitedVLConfig
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.deepseek import DeepseekForCausalLM
from sglang.srt.models.deepseek_ocr import BaseOCRForCausalLM
from sglang.srt.utils import is_npu

_is_npu = is_npu()


def _collect_spatial_crop_shapes(
    items: List[MultimodalDataItem],
) -> Optional[List[Tuple[int, int]]]:
    """Collect host (width_tiles, height_tiles) metadata across multimodal items."""
    shapes: List[Tuple[int, int]] = []
    for item in items:
        value = item.model_specific_data.get("spatial_crop_shapes")
        if not isinstance(value, (list, tuple)) or not value:
            return None
        if len(value) == 2 and not isinstance(value[0], (list, tuple)):
            value = [value]
        shapes.extend((int(cols), int(rows)) for cols, rows in value)
    return shapes


class UnlimitedOCRForCausalLM(BaseOCRForCausalLM):
    def __init__(
        self,
        *,
        config: UnlimitedVLConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(
            config=config, quant_config=quant_config, prefix=prefix, is_ocr2=False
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
        crop_shape: Optional[torch.Tensor | Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Interleave local tiles and separators directly in the final page buffer."""
        _, hw, n_dim = global_features.shape
        h = w = int(hw**0.5)
        global_tokens = h * (w + 1)

        local_tokens = 0
        if local_features is not None:
            assert crop_shape is not None
            _, hw2, n_dim2 = local_features.shape
            h2 = w2 = int(hw2**0.5)
            width_crop_num, height_crop_num = int(crop_shape[0]), int(crop_shape[1])
            local_rows = height_crop_num * h2
            local_cols = width_crop_num * w2
            local_tokens = local_rows * (local_cols + 1)

        out_dtype = torch.promote_types(global_features.dtype, self.image_newline.dtype)
        out_dtype = torch.promote_types(out_dtype, self.view_seperator.dtype)
        if local_features is not None:
            out_dtype = torch.promote_types(out_dtype, local_features.dtype)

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

    @torch.no_grad()
    def _pixel_values_to_embedding(
        self,
        pixel_values: torch.Tensor,
        images_crop: torch.Tensor,
        images_spatial_crop: torch.Tensor,
        has_local_crops: Optional[List[bool]] = None,
        spatial_crop_shapes: Optional[List[Tuple[int, int]]] = None,
    ) -> List[torch.Tensor]:
        pages = []
        for i in range(images_spatial_crop.size(0)):
            patches = images_crop[i][0].to(torch.bfloat16)
            use_local = (
                has_local_crops[i]
                if has_local_crops is not None
                else torch.sum(patches).item() != 0
            )
            global_features = self._encode_ocr1_features(pixel_values[i])
            local_features = self._encode_ocr1_features(patches) if use_local else None
            shape = (
                spatial_crop_shapes[i]
                if spatial_crop_shapes is not None
                else images_spatial_crop[i][0]
            )
            pages.append(
                self._assemble_ocr1_page_features(
                    global_features, local_features, shape
                )
            )
        return pages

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
        # Guard clause rather than a call-site fork: v2 overrides this method
        # and calls super(), so the choice has to follow virtual dispatch.
        if _is_npu and not is_unlimited_ocr_v2(self.config):
            return self._process_image_input_per_page(mm_items)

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

        vision_feature_lists = self._pixel_values_to_embedding(
            pixel_values=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
            has_local_crops=has_local_crops,
            spatial_crop_shapes=spatial_crop_shapes,
        )
        if len(vision_feature_lists) == 1:
            return vision_feature_lists[0].to(target_dtype)
        return torch.cat(vision_feature_lists, dim=0).type(target_dtype)

    def _process_image_input_per_page(
        self, mm_items: List[MultimodalDataItem]
    ) -> torch.Tensor:
        """Ascend: encode each item, and each bundled page, on its own.

        Local crop counts vary with an image's aspect ratio, so stacking items
        breaks multi-image batches; a processor item may also bundle several
        pages that must stay distinct through the encoder.
        """
        target_dtype = self.vision_model.dtype
        vision_feature_lists: List[torch.Tensor] = []
        for item in mm_items:
            pixel_values = item.feature.type(target_dtype).reshape(
                -1, 1, *item.feature.shape[-3:]
            )
            images_crop = (
                item.images_crop.type(target_dtype)
                .to(device=pixel_values.device)
                .reshape(-1, 1, *item.images_crop.shape[-4:])
            )
            images_spatial_crop = (
                item.images_spatial_crop.type(torch.long)
                .to(device=pixel_values.device)
                .reshape(-1, 1, 2)
            )

            num_pages = pixel_values.shape[0]
            assert images_crop.dim() == 6
            assert images_spatial_crop.dim() == 3
            assert images_crop.shape[0] == images_spatial_crop.shape[0] == num_pages
            item_has_local_crops = self._collect_mm_flag([item], "has_local_crops")
            if item_has_local_crops is not None:
                if len(item_has_local_crops) == 1 and num_pages > 1:
                    item_has_local_crops = item_has_local_crops * num_pages
                assert len(item_has_local_crops) == num_pages
            vision_feature_lists.extend(
                self._pixel_values_to_embedding(
                    pixel_values=pixel_values,
                    images_crop=images_crop,
                    images_spatial_crop=images_spatial_crop,
                    has_local_crops=item_has_local_crops,
                )
            )

        return torch.cat(vision_feature_lists, dim=0).type(target_dtype)


EntryClass = [UnlimitedOCRForCausalLM]
