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

    def _stack_crop_inputs(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        has_local_crops: Optional[List[bool]],
        target_dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stack the items' local crops and their crop shapes, both on ``device``."""
        images_crop = (
            torch.stack([item.images_crop for item in mm_items], dim=0)
            .type(target_dtype)
            .to(device=device)
        )
        images_spatial_crop = (
            torch.cat([item.images_spatial_crop for item in mm_items], dim=0)
            .type(torch.long)
            .to(device=device)
        )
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
        )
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
