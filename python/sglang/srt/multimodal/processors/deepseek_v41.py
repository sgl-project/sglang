"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_IMAGE_DECODE,
    GPU_PLAN_KEY,
    gpu_preprocessing_mode,
    image_token_types,
    num_image_tokens,
    prepare_image_gpu,
    preprocess_on_gpu,
    select_cpu_patchify,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_mm

logger = logging.getLogger(__name__)


class DeepseekV41ImageProcessor(BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        # Resolved before super().__init__(), which fingerprints the backend;
        # a load failure falls back to PIL, later image errors do not.
        self.gpu_preprocessing = gpu_preprocessing_mode()
        self.preprocess_backend, self.cpu_patchify = select_cpu_patchify(
            get_mm().image_processor_backend
        )
        # Image loading is a classmethod, so the decode mode is a class attribute.
        type(self).gpu_image_decode = (
            GPU_IMAGE_DECODE if self.gpu_preprocessing != "cpu" else False
        )
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_token_id = hf_config.image_token_id
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.convert_ids_to_tokens(self.image_token_id),
            image_token_id=self.image_token_id,
        ).build(_processor)

    def get_mm_data(self, prompt, embeddings, **kwargs):
        """Rebuild the image spans around embeddings from an EPD encoder; each
        ``img_grid_thw`` row is (1, n_llm_h, n_llm_w)."""
        ids = prompt if isinstance(prompt, list) else self._processor.encode(prompt)
        grids = kwargs["img_grid_thw"].tolist()
        if ids.count(self.image_token_id) != len(grids):
            raise ValueError("Image placeholders and encoded images must match")
        grids = iter(grids)
        image_embeddings = embeddings[Modality.IMAGE]
        tokens, items, consumed = [], [], 0
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            _, lh, lw = next(grids)
            start, count = len(tokens), num_image_tokens(lh, lw)
            tokens.extend([self.image_token_id] * count)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(start, start + count - 1)],
                    precomputed_embeddings=image_embeddings[
                        consumed : consumed + count
                    ],
                )
            )
            consumed += count
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=items,
            im_token_id=self.image_token_id,
        )

    def preprocess_fingerprint_payload(self):
        payload = super().preprocess_fingerprint_payload()
        payload["dsv41_preprocess_backend"] = self.preprocess_backend
        payload["dsv41_gpu_preprocessing"] = self.gpu_preprocessing
        return payload

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        if isinstance(input_text, list):
            # Decoded text spells image-token text like a placeholder; the IDs
            # tell them apart, so the count below is the alignment check.
            ids = input_text
            self.validate_mm_data(image_data)
            base = await self.fast_load_mm_data(
                input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                input_ids=ids,
            )
        else:
            ids = self._processor.encode(input_text)
            base = await self.load_mm_data(
                input_text, image_data=image_data, multimodal_tokens=self.mm_tokens
            )
        if ids.count(self.image_token_id) != len(base.images):
            raise ValueError("Image placeholders and images must match")
        images = iter(base.images)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            image = next(images)
            plan = None
            if preprocess_on_gpu(image, self.gpu_preprocessing):
                patches, plan, lh, lw = await asyncio.to_thread(
                    prepare_image_gpu, image, self.hf_config
                )
                h = plan["height"] // plan["patch_size"]
                w = plan["width"] // plan["patch_size"]
            else:
                patches, h, w, lh, lw = await asyncio.to_thread(
                    self.cpu_patchify, image, self.hf_config
                )
            if self.keep_mm_features_on_device:
                patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
            elif patches.is_cuda:
                # A JPEG decoded on the GPU; the scheduler takes CPU features.
                patches = patches.cpu()
            metadata = {"n_vit_h": h, "n_vit_w": w}
            if plan is not None:
                metadata[GPU_PLAN_KEY] = plan
            count = len(image_token_types(lh, lw))
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=patches,
                    offsets=[(start, start + count - 1)],
                    model_specific_data=metadata,
                )
            )
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )
