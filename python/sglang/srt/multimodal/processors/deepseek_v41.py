"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Optional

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
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_mm
from sglang.srt.rust_extensions import load_rust_extension

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepseekV41ImagePreprocessArtifact:
    """Reusable DeepSeek-V4.1 image preprocessing artifact."""

    content_digest: str
    artifact_key: str
    feature_hash: int
    num_tokens: int
    feature: Optional[torch.Tensor]
    model_specific_data: dict[str, Any]

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> "DeepseekV41ImagePreprocessArtifact":
        if isinstance(self.feature, torch.Tensor) and self.feature.device.type != "cpu":
            return replace(self, feature=None)
        return self

    def cache_size_items(self) -> tuple[Any, ...]:
        return (self.feature,) if self.feature is not None else ()


class DeepseekV41ImageProcessor(MediaArtifactCacheMixin, BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    artifact_modality = Modality.IMAGE
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.preprocess_backend = "cpu"
        self.cpu_patchify = patchify_image
        backend = get_mm().image_processor_backend
        if backend == "pil":
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend == "auto":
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
        payload.update(
            {
                "dsv41_preprocess_backend": self.preprocess_backend,
                "vision_patch_size": getattr(self.hf_config, "vision_patch_size", None),
                "vision_max_wh_ratio": getattr(
                    self.hf_config, "vision_max_wh_ratio", None
                ),
                "vision_min_pixels": getattr(self.hf_config, "vision_min_pixels", None),
                "vision_downsample_ratio": getattr(
                    self.hf_config, "vision_downsample_ratio", None
                ),
                "vision_max_n_token": getattr(
                    self.hf_config, "vision_max_n_token", None
                ),
            }
        )
        return payload

    def prepare_artifact_batch(
        self, entries: Sequence[MediaArtifactInput]
    ) -> list[DeepseekV41ImagePreprocessArtifact]:
        artifacts: list[DeepseekV41ImagePreprocessArtifact] = []
        for entry in entries:
            image = entry.media
            plan = None
            if self.preprocess_backend == "gpu":
                patches, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
                h = plan["height"] // plan["patch_size"]
                w = plan["width"] // plan["patch_size"]
            else:
                patches, h, w, lh, lw = self.cpu_patchify(image, self.hf_config)
            metadata: dict[str, Any] = {"n_vit_h": h, "n_vit_w": w}
            if plan is not None:
                metadata[GPU_PLAN_KEY] = plan
            num_tokens = len(image_token_types(lh, lw))
            feature_hash = self.compute_media_identity(
                feature=patches,
                metadata=metadata,
                modality=Modality.IMAGE,
            )
            artifacts.append(
                DeepseekV41ImagePreprocessArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=feature_hash,
                    num_tokens=num_tokens,
                    feature=patches,
                    model_specific_data=metadata,
                )
            )
        return artifacts

    def compose_image_artifacts(
        self,
        ids: Sequence[int],
        artifacts: Sequence[DeepseekV41ImagePreprocessArtifact],
    ) -> MultimodalProcessorOutput:
        tokens: list[int] = []
        items: list[MultimodalDataItem] = []
        artifact_iter = iter(artifacts)
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            artifact = next(artifact_iter)
            feature = artifact.feature
            if feature is not None and self.keep_mm_features_on_device:
                feature = feature.to(torch.device("cuda", self.server_args.base_gpu_id))
            start = len(tokens)
            tokens.extend([self.image_token_id] * artifact.num_tokens)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                offsets=[(start, start + artifact.num_tokens - 1)],
                model_specific_data=dict(artifact.model_specific_data),
            )
            item.processor_fingerprint = self.processor_fingerprint
            item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )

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
        cache = getattr(self, "mm_preprocess_cache", None)
        if (
            cache is not None
            and cache.enabled
            and image_data
            and not any(self._is_preprocessed_input(item) for item in image_data)
        ):
            if is_tokenized:
                self.validate_mm_data(image_data)
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=getattr(request_obj, "mm_content_hashes", None),
                modality=Modality.IMAGE,
            )
            return self.compose_image_artifacts(ids, artifacts)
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
            else:
                patches, h, w, lh, lw = await asyncio.to_thread(
                    self.cpu_patchify, image, self.hf_config
                )
            if self.keep_mm_features_on_device:
                patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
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
