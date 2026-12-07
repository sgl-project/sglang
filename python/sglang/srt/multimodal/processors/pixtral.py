import bisect
import copy
import math
from typing import Any, List, Optional, Tuple, Union

import torch
from PIL import Image
from transformers import PreTrainedTokenizerBase
from transformers.models.pixtral.image_processing_pixtral import (
    _num_image_tokens as _get_pixtral_hf_num_image_tokens,
)

from sglang.srt.configs.model_config import is_mistral_large_4
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.mistral_utils import mistral_common_image_encoder
from sglang.srt.managers.io_struct import EmbeddingReqInput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.pixtral import (
    PixtralForConditionalGeneration,
    PixtralVisionModel,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)


class PixtralProcessor(BaseMultimodalProcessor):
    models = [PixtralVisionModel, PixtralForConditionalGeneration]
    # Native Pixtral masks vision attention between images; its causal decoder
    # receives their embeddings only at the per-image patch rows. The standalone
    # encoder and architectures sharing this processor are not decoder opt-ins.
    causal_media_prefix_models = (PixtralForConditionalGeneration,)
    gpu_image_decode = False  # Pixtral processes loaded image as PIL image explicitly

    PAD_TOKEN = "<pad>"
    DEFAULT_IMAGE_TOKEN = "[IMG]"

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.IM_TOKEN_ID = getattr(
            hf_config, "image_token_index", PixtralVisionModel.DEFAULT_IMAGE_TOKEN_ID
        )

        self.vision_config = hf_config.vision_config
        self.image_size = self.vision_config.image_size
        self.patch_size = self.vision_config.patch_size

        # spatial_merge_size may live on vision_config (Mistral native) or
        # on the top-level config (HF native Mistral3Config).
        self._spatial_merge_size = getattr(
            self.vision_config,
            "spatial_merge_size",
            getattr(hf_config, "spatial_merge_size", 1),
        )
        self._effective_patch_size = self.patch_size * self._spatial_merge_size

        self._processor.patch_size = self.patch_size
        if self._spatial_merge_size > 1:
            self._processor.spatial_merge_size = self._spatial_merge_size

        tokenizer = (
            _processor
            if isinstance(_processor, PreTrainedTokenizerBase)
            else _processor.tokenizer
        )
        self.image_token = getattr(_processor, "image_token", self.DEFAULT_IMAGE_TOKEN)

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.image_token,
            image_token_id=self.IM_TOKEN_ID,
        ).build(_processor)
        image_break_token = (
            getattr(_processor, "image_break_token", None) or "[IMG_BREAK]"
        )
        image_end_token = getattr(_processor, "image_end_token", None) or "[IMG_END]"
        self._img_break_id = tokenizer.convert_tokens_to_ids(image_break_token)
        self._img_end_id = tokenizer.convert_tokens_to_ids(image_end_token)
        self._grid_token_ids = {
            self.IM_TOKEN_ID,
            self._img_break_id,
            self._img_end_id,
        } - {None, tokenizer.unk_token_id}
        self._non_img_grid_token_ids = tuple(self._grid_token_ids - {self.IM_TOKEN_ID})
        self._mistral_common_image_encoder = mistral_common_image_encoder(tokenizer)
        self._is_mistral_large_4 = is_mistral_large_4(hf_config)
        tokenizer.add_special_tokens(
            {
                "pad_token": getattr(hf_config, "pad_token", self.PAD_TOKEN),
            }
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        if self._is_placeholder_prompt(input_text, image_data):
            return await self._process_placeholder_prompt(image_data, input_text)

        mm_data = await self.load_mm_data(
            prompt=input_text,
            multimodal_tokens=self.mm_tokens,
            image_data=image_data,
            return_text=True,
        )
        processor_kwargs = {}
        add_special_tokens = (
            request_obj.embedding_add_special_tokens
            if isinstance(request_obj, EmbeddingReqInput)
            else None
        )
        if add_special_tokens is not None:
            processor_kwargs["add_special_tokens"] = add_special_tokens
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            mm_data, self.mm_tokens, **processor_kwargs
        )

        return MultimodalProcessorOutput(
            mm_items=mm_items,
            input_ids=input_ids.tolist(),
            im_token_id=self.IM_TOKEN_ID,
        )

    def _is_placeholder_prompt(self, input_text, image_data) -> bool:
        return (
            (
                self._mistral_common_image_encoder is not None
                or (self._is_mistral_large_4 and envs.SGLANG_MM_AVOID_RETOKENIZE.get())
            )
            and self._img_end_id in self._grid_token_ids
            and isinstance(input_text, list)
            and isinstance(image_data, (list, tuple))
            and bool(image_data)
            and not self._all_mm_data_is_preprocessed(image_data)
            and input_text.count(self.IM_TOKEN_ID) == len(image_data)
            and not any(tid in input_text for tid in self._non_img_grid_token_ids)
        )

    async def _process_placeholder_prompt(
        self, image_data: List[Union[str, bytes]], prompt_ids: List[int]
    ) -> MultimodalProcessorOutput:
        """Expand each [IMG] placeholder in pre-tokenized prompt_ids into Pixtral's
        2D [IMG]/[IMG_BREAK]/[IMG_END] grid without decoding or retokenizing text."""
        mm_data = await self.load_mm_data(
            prompt=self.image_token * len(image_data),
            multimodal_tokens=self.mm_tokens,
            image_data=image_data,
            return_text=True,
        )
        grids = None
        if self._mistral_common_image_encoder is not None:
            grids = []
            for image in mm_data.images:
                cols, rows = self._mistral_common_image_encoder._image_to_num_tokens(
                    image
                )
                grids.append((rows, cols))
            mm_data.images = self._fit_images_to_grids(mm_data.images, grids)
        mm_items, grid_ids, _ = await self.process_and_combine_mm_data_async(
            mm_data, self.mm_tokens
        )
        grid_ids = grid_ids.tolist()
        actual_grids = self._prompt_grids(grid_ids)
        if grids is not None:
            if actual_grids != grids:
                raise ValueError(
                    f"Image grids {actual_grids} do not match the expected {grids}"
                )
        elif len(actual_grids) != len(mm_data.images):
            raise ValueError(
                f"Image grids count {len(actual_grids)} does not match "
                f"{len(mm_data.images)} image(s)"
            )
        input_ids = self._expand_image_placeholders(prompt_ids, grid_ids, mm_items)
        return MultimodalProcessorOutput(
            mm_items=mm_items,
            input_ids=input_ids,
            im_token_id=self.IM_TOKEN_ID,
        )

    def _expand_image_placeholders(
        self,
        prompt_ids: List[int],
        grid_ids: List[int],
        mm_items: List[MultimodalDataItem],
    ) -> List[int]:
        # Each image's grid is one contiguous run in grid_ids, ending at [IMG_END].
        runs: List[Tuple[int, int]] = []
        run_start: Optional[int] = None
        for pos, token_id in enumerate(grid_ids):
            if token_id in self._grid_token_ids:
                if run_start is None:
                    run_start = pos
                if token_id == self._img_end_id:
                    runs.append((run_start, pos + 1))
                    run_start = None

        expected_runs = prompt_ids.count(self.IM_TOKEN_ID)
        if len(runs) != expected_runs:
            raise ValueError(
                f"Pixtral placeholder expansion expected {expected_runs} image run(s), "
                f"but found {len(runs)}"
            )

        input_ids: List[int] = []
        run_starts: List[int] = []
        run_deltas: List[int] = []
        cursor = 0
        for start, end in runs:
            idx = prompt_ids.index(self.IM_TOKEN_ID, cursor)
            input_ids.extend(prompt_ids[cursor:idx])
            run_starts.append(start)
            run_deltas.append(len(input_ids) - start)
            input_ids.extend(grid_ids[start:end])
            cursor = idx + 1
        input_ids.extend(prompt_ids[cursor:])
        for item in mm_items:
            new_offsets = []
            for s, e in item.offsets:
                delta = run_deltas[bisect.bisect_right(run_starts, s) - 1]
                new_offsets.append((s + delta, e + delta))
            item.offsets = new_offsets
        return input_ids

    def _postprocess_mm_items_before_transport(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        if not images or len(images) <= 1:
            return mm_items

        image_items = [item for item in mm_items if item.modality == Modality.IMAGE]
        if len(image_items) == len(images):
            for item in image_items:
                feature = item.feature
                image_sizes = item.model_specific_data.get("image_sizes")
                if (
                    isinstance(feature, torch.Tensor)
                    and feature.ndim == 4
                    and image_sizes is not None
                    and len(image_sizes) == 1
                ):
                    height, width = (int(v) for v in image_sizes[0])
                    if feature.shape[-2] != height or feature.shape[-1] != width:
                        item.feature = feature[..., :height, :width].contiguous()
                        item.clear_identity()
            return mm_items
        if len(image_items) != 1:
            raise ValueError(
                "Pixtral multi-image processing expected one bundled IMAGE item or "
                f"{len(images)} split items, but found {len(image_items)}"
            )

        old_item = image_items[0]
        all_offsets = old_item.offsets
        old_feature = old_item.feature
        old_image_sizes = old_item.model_specific_data.get("image_sizes")
        image_nrows = self._get_image_nrows(images)
        if old_feature is None or len(old_feature) != len(image_nrows):
            raise ValueError(
                "Pixtral multi-image feature count does not match the number of "
                f"images: features={0 if old_feature is None else len(old_feature)}, "
                f"images={len(image_nrows)}"
            )
        if all_offsets is None or sum(image_nrows) != len(all_offsets):
            raise ValueError(
                "Pixtral image patch rows do not match the computed offsets: "
                f"rows={sum(image_nrows)}, "
                f"offsets={0 if all_offsets is None else len(all_offsets)}"
            )

        split_items = [item for item in mm_items if item.modality != Modality.IMAGE]
        offset_idx = 0
        for image_idx, num_rows in enumerate(image_nrows):
            item_offsets = all_offsets[offset_idx : offset_idx + num_rows]
            offset_idx += num_rows
            new_item = copy.copy(old_item)
            feature = old_feature[image_idx : image_idx + 1]
            if old_image_sizes is not None:
                # The HF processor pads every image of a request to the largest one;
                # the encoder derives the patch grid from the pixel shape.
                height, width = (int(v) for v in old_image_sizes[image_idx])
                feature = feature[..., :height, :width].contiguous()
            new_item.feature = feature
            new_item.offsets = item_offsets
            new_item.model_specific_data = copy.copy(old_item.model_specific_data)
            if old_image_sizes is not None:
                new_item.model_specific_data["image_sizes"] = old_image_sizes[
                    image_idx : image_idx + 1
                ]
            new_item.clear_identity()
            new_item.pad_value = None
            split_items.append(new_item)
        if offset_idx != len(all_offsets):
            raise ValueError(
                "Pixtral multi-image split did not consume every offset: "
                f"consumed={offset_idx}, offsets={len(all_offsets)}"
            )
        return split_items

    def _prompt_grids(self, prompt_ids: List[int]) -> List[Tuple[int, int]]:
        grids, rows, cols, row_width = [], 0, 0, None
        for token_id in prompt_ids:
            if token_id == self.IM_TOKEN_ID:
                cols += 1
            elif token_id in (self._img_break_id, self._img_end_id):
                rows += 1
                row_width = cols if row_width is None else row_width
                cols = 0
                if token_id == self._img_end_id:
                    grids.append((rows, row_width))
                    rows, row_width = 0, None
        return grids

    def _fit_images_to_grids(
        self, images: List[Any], grids: List[Tuple[int, int]]
    ) -> List[Any]:
        """mistral-common rounds the downscaled size where the HF processor floors,
        which can drop a patch row or column; resize to mistral-common's grid."""
        patch = self._effective_patch_size
        return [
            (
                image
                if self._hf_grid(image) == grid
                else image.resize(
                    (grid[1] * patch, grid[0] * patch), Image.Resampling.BICUBIC
                )
            )
            for image, grid in zip(images, grids)
        ]

    def _hf_grid(self, image: Any) -> Tuple[int, int]:
        width, height = image.size
        ratio = max(width / self.image_size, height / self.image_size)
        if ratio > 1:
            width = int(math.floor(width / ratio))
            height = int(math.floor(height / ratio))
        return tuple(
            _get_pixtral_hf_num_image_tokens(
                (height, width),
                (self._effective_patch_size, self._effective_patch_size),
            )
        )

    def _get_image_nrows(self, images: List[Any]) -> List[int]:
        return [self._hf_grid(image)[0] for image in images]
