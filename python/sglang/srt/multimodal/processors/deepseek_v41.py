"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging
from functools import partial

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    patchify_image,
    patchify_image_rust,
    prepare_image_gpu,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_context, get_mm
from sglang.srt.rust_extensions import load_rust_extension

logger = logging.getLogger(__name__)


class DeepseekV41ImageProcessor(BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        # _feature_device reads server_args before super().__init__ sets it.
        self.server_args = server_args
        self.preprocess_backend = "cpu"
        self.cpu_patchify = patchify_image
        backend = get_mm().image_processor_backend
        if backend == "pil":
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend != "pil" and self._feature_device.type == "npu":
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_vision import (
                is_npu_dsv4_on_device_preprocess_enabled,
            )

            if is_npu_dsv4_on_device_preprocess_enabled():
                self.preprocess_backend = "npu"
        if self.preprocess_backend == "cpu" and backend == "auto":
            # Resolved before super().__init__(), which fingerprints the backend;
            # a load failure falls back to PIL, later image errors do not.
            try:
                extension = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal"
                )
                resize_patchify = extension.dsv41.resize_patchify
            except (ImportError, OSError, RuntimeError, AttributeError) as error:
                logger.warning(
                    "V4.1 Rust image processor unavailable; using PIL: %s", error
                )
            else:
                self.preprocess_backend = "rust"
                self.cpu_patchify = partial(
                    patchify_image_rust, resize_patchify=resize_patchify
                )
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_token_id = hf_config.image_token_id
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.convert_ids_to_tokens(self.image_token_id),
            image_token_id=self.image_token_id,
        ).build(_processor)

    def preprocess_fingerprint_payload(self):
        payload = super().preprocess_fingerprint_payload()
        payload["dsv41_preprocess_backend"] = self.preprocess_backend
        return payload

    @property
    def _feature_device(self) -> torch.device:
        raw_device = getattr(self.server_args, "device", None)
        base_gpu_id = getattr(self.server_args, "base_gpu_id", 0)
        ctx = get_context()
        if ctx._config_bags is not None and ctx._server_args is self.server_args:
            try:
                raw_device = ctx.config_leaf("device") or raw_device
            except Exception:
                pass
            try:
                leaf_base = ctx.config_leaf("base_gpu_id")
                if leaf_base is not None:
                    base_gpu_id = leaf_base
            except Exception:
                pass
        device = str(raw_device or "").split(":", 1)[0]
        if device == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu", base_gpu_id)
        if device != "cpu" and torch.cuda.is_available():
            return torch.device("cuda", base_gpu_id)
        return torch.device("cpu")

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        is_tokenized = isinstance(input_text, list)
        ids = input_text if is_tokenized else self._processor.encode(input_text)
        # Count request images before the legacy loader can drop unmatched ones.
        # For tokenized prompts, the IDs distinguish placeholders from literal text.
        num_placeholders = ids.count(self.image_token_id)
        num_images = len(image_data or [])
        if num_placeholders != num_images:
            raise ValueError(
                f"Prompt has {num_placeholders} image placeholders "
                f"but {num_images} image inputs were provided"
            )
        if is_tokenized:
            self.validate_mm_data(image_data)
            base = await self.fast_load_mm_data(
                input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                input_ids=ids,
            )
        else:
            base = await self.load_mm_data(
                input_text, image_data=image_data, multimodal_tokens=self.mm_tokens
            )
        if num_placeholders != len(base.images):
            raise ValueError("Image placeholders and images must match")
        images = iter(base.images)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            image = next(images)
            plan = None
            if self.preprocess_backend == "gpu":
                patches, plan, lh, lw = await asyncio.to_thread(
                    prepare_image_gpu, image, self.hf_config
                )
                h = plan["height"] // plan["patch_size"]
                w = plan["width"] // plan["patch_size"]
            elif self.preprocess_backend == "npu":
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_vision import (
                    prepare_image_npu,
                )

                patches, plan, lh, lw = await asyncio.to_thread(
                    prepare_image_npu, image, self.hf_config
                )
                h = plan["height"] // plan["patch_size"]
                w = plan["width"] // plan["patch_size"]
            else:
                patches, h, w, lh, lw = await asyncio.to_thread(
                    self.cpu_patchify, image, self.hf_config
                )
            if self.keep_mm_features_on_device:
                patches = patches.to(self._feature_device)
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
