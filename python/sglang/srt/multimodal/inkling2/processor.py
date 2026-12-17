from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache import MediaSnapshot, resolve_multimodal_item_hash
from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput
from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_io import ImageData, download_remote_media
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID


@dataclass(frozen=True)
class Inkling2ImagePreprocessArtifact:
    """Reusable Inkling2 image preprocessing artifact."""

    content_digest: str
    artifact_key: str
    feature_hash: int
    legacy_hash: int
    num_tokens: int
    feature: Optional[torch.Tensor]
    vision_grid_thw: torch.Tensor
    vision_original_thw: torch.Tensor

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> Inkling2ImagePreprocessArtifact:
        if isinstance(self.feature, torch.Tensor) and self.feature.device.type != "cpu":
            return replace(self, feature=None)
        return self

    def cache_size_items(self) -> tuple[Any, ...]:
        items: list[Any] = [self.vision_grid_thw, self.vision_original_thw]
        if self.feature is not None:
            items.append(self.feature)
        return tuple(items)


class Inkling2Processor:
    def __init__(self, tokenizer, image_processor: Inkling2ImageProcessor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    @classmethod
    def from_pretrained(cls, path, *, tokenizer_path=None, revision=None, **kwargs):
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        return cls(
            get_tokenizer(tokenizer_path or path, revision=revision, **kwargs),
            Inkling2ImageProcessor.from_pretrained(path, revision=revision),
        )


def _resolve_image(image):
    if isinstance(image, Mapping):
        image = image["url"]
    elif isinstance(image, ImageData):
        image = image.url
    if isinstance(image, str) and image.startswith(("http://", "https://")):
        return download_remote_media(image, timeout=30)
    return image


def build_encoder_inputs(images, modality: Modality) -> EncoderPreprocessOutput:
    """EPD encoder preprocessing: the colocated patches, one item per image."""
    if modality != Modality.IMAGE:
        raise ValueError("Inkling2 encoders support images only")
    image_processor = Inkling2ImageProcessor()
    items, grids, features = [], [], []
    for image in images:
        encoded = image_processor.preprocess([image])
        patches = encoded["vision_patches_bthwc"]
        grid = encoded["vision_grid_thw"]
        items.append(
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=patches,
                model_specific_data={
                    "vision_grid_thw": grid,
                    "vision_original_thw": encoded["vision_original_thw"],
                },
            )
        )
        grids.append(grid)
        features.append(patches)
    return EncoderPreprocessOutput(
        {"image_grid_thw": torch.cat(grids), "pixel_values": features},
        mm_items=items,
    )


class Inkling2MultimodalProcessor(MediaArtifactCacheMixin, BaseMultimodalProcessor):
    artifact_modality = Modality.IMAGE
    gpu_image_decode = False
    prefer_tokenized_input = True

    def __init__(self, hf_config, server_args, processor, *args, **kwargs):
        if hf_config.vision_config is None:
            raise ValueError("Inkling2 image requests require vision_config")
        self.image_processor = processor.image_processor
        super().__init__(hf_config, server_args, processor, *args, **kwargs)
        self.IMAGE_TOKEN_ID = IMAGE_TOKEN_ID

    def preprocess_fingerprint_payload(self) -> dict[str, Any]:
        payload = super().preprocess_fingerprint_payload()
        payload.update(
            {
                "inkling2_image_processor": self.image_processor.name(),
                "patch_size": getattr(self.image_processor, "patch_size", None),
                "temporal_patch_size": getattr(
                    self.image_processor, "temporal_patch_size", None
                ),
            }
        )
        return payload

    def decode_media_snapshot(
        self, snapshot: MediaSnapshot, modality: Modality
    ) -> Any:
        if modality != Modality.IMAGE:
            raise ValueError("Inkling2 supports text and images only")
        # Pass raw bytes or PIL.Image directly to Inkling2ImageProcessor so its
        # RGBA checkerboard overlay, truncated-JPEG handling, and non-EXIF
        # decoding remain identical to assemble().
        return snapshot.data

    def prepare_artifact_batch(
        self, entries: Sequence[MediaArtifactInput]
    ) -> list[Inkling2ImagePreprocessArtifact]:
        if not entries:
            return []
        features = self.image_processor.preprocess([entry.media for entry in entries])
        artifacts: list[Inkling2ImagePreprocessArtifact] = []
        patch_offset = 0
        for index, entry in enumerate(entries):
            num_tokens = int(features["num_tokens"][index])
            patches = (
                features["vision_patches_bthwc"][
                    patch_offset : patch_offset + num_tokens
                ]
                .clone()
            )
            grid = features["vision_grid_thw"][index : index + 1].clone()
            original = features["vision_original_thw"][index : index + 1].clone()
            patch_offset += num_tokens
            legacy_hash = resolve_multimodal_item_hash(feature=[patches, grid])
            # Match assemble() + finalize_cache_identities(): MultimodalDataItem.__post_init__
            # derives the unbound identity from the 256-bit hash, then bind_processor_fingerprint()
            # scopes it to self.processor_fingerprint.
            unbound_item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=patches,
                hash=legacy_hash,
                model_specific_data={
                    "vision_grid_thw": grid,
                    "vision_original_thw": original,
                },
            )
            if self.processor_fingerprint is not None:
                unbound_item.bind_processor_fingerprint(self.processor_fingerprint)
            else:
                unbound_item.set_pad_value()
            feature_hash = int.from_bytes(unbound_item.identity, "big")
            artifacts.append(
                Inkling2ImagePreprocessArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=feature_hash,
                    legacy_hash=legacy_hash,
                    num_tokens=num_tokens,
                    feature=patches,
                    vision_grid_thw=grid,
                    vision_original_thw=original,
                )
            )
        return artifacts

    def compose_image_artifacts(
        self,
        input_ids: list[int],
        artifacts: Sequence[Inkling2ImagePreprocessArtifact],
    ) -> MultimodalProcessorOutput:
        count = input_ids.count(self.IMAGE_TOKEN_ID)
        if count != len(artifacts):
            raise ValueError(
                f"Image placeholder count {count} does not match image count {len(artifacts)}"
            )
        items: list[MultimodalDataItem] = []
        output: list[int] = []
        for token in input_ids:
            if token != self.IMAGE_TOKEN_ID:
                output.append(token)
                continue
            artifact = artifacts[len(items)]
            start = len(output)
            output.extend([self.IMAGE_TOKEN_ID] * artifact.num_tokens)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=artifact.feature,
                offsets=[(start, len(output) - 1)],
                model_specific_data={
                    "vision_grid_thw": artifact.vision_grid_thw,
                    "vision_original_thw": artifact.vision_original_thw,
                },
            )
            item.processor_fingerprint = self.processor_fingerprint
            item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
            item.hash = artifact.legacy_hash
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=output, mm_items=items, im_token_id=self.IMAGE_TOKEN_ID
        )

    def assemble(self, input_ids: list[int], image_data=None):
        images = list(image_data or [])
        count = input_ids.count(self.IMAGE_TOKEN_ID)
        if count != len(images):
            raise ValueError(
                f"Image placeholder count {count} does not match image count {len(images)}"
            )
        features = self.image_processor.preprocess(
            [_resolve_image(image) for image in images]
        )
        items = []
        output = []
        patch_offset = 0
        for token in input_ids:
            if token != self.IMAGE_TOKEN_ID:
                output.append(token)
                continue
            index = len(items)
            num_tokens = features["num_tokens"][index]
            start = len(output)
            output.extend([self.IMAGE_TOKEN_ID] * num_tokens)
            patches = features["vision_patches_bthwc"][
                patch_offset : patch_offset + num_tokens
            ]
            grid = features["vision_grid_thw"][index : index + 1]
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=patches,
                    hash=resolve_multimodal_item_hash(feature=[patches, grid]),
                    offsets=[(start, len(output) - 1)],
                    model_specific_data={
                        "vision_grid_thw": grid,
                        "vision_original_thw": features["vision_original_thw"][
                            index : index + 1
                        ],
                    },
                )
            )
            patch_offset += num_tokens
        return MultimodalProcessorOutput(
            input_ids=output, mm_items=items, im_token_id=self.IMAGE_TOKEN_ID
        )

    def get_mm_data(self, prompt, embeddings, **kwargs):
        """Language-only EPD: expand placeholders from encoder grids like ``assemble``."""
        if not isinstance(prompt, list):
            raise ValueError("Inkling2 EPD expects tokenized prompts")
        img_grid_thw = kwargs.get("img_grid_thw")
        grids = [
            torch.as_tensor(grid, dtype=torch.int64).reshape(1, 3)
            for grid in ([] if img_grid_thw is None else img_grid_thw)
        ]
        count = prompt.count(self.IMAGE_TOKEN_ID)
        if count != len(grids):
            raise ValueError(
                f"Image placeholder count {count} does not match encoded image count {len(grids)}"
            )
        image_embeddings = embeddings.get(Modality.IMAGE)
        items = []
        output = []
        row = 0
        for token in prompt:
            if token != self.IMAGE_TOKEN_ID:
                output.append(token)
                continue
            grid = grids[len(items)]
            num_tokens = int(grid.prod())
            start = len(output)
            output.extend([self.IMAGE_TOKEN_ID] * num_tokens)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(start, len(output) - 1)],
                    precomputed_embeddings=image_embeddings[row : row + num_tokens],
                    model_specific_data={"vision_grid_thw": grid},
                )
            )
            row += num_tokens
        return MultimodalProcessorOutput(
            input_ids=output, mm_items=items, im_token_id=self.IMAGE_TOKEN_ID
        )

    async def process_mm_data_async(
        self,
        image_data=None,
        audio_data=None,
        video_data=None,
        input_text="",
        request_obj=None,
        **kwargs,
    ):
        if audio_data or video_data or request_obj.video_data:
            raise ValueError("Inkling2 supports text and images only")
        input_ids = request_obj.input_ids
        if input_ids is None:
            input_ids = (
                self._tokenizer.encode(input_text, add_special_tokens=False)
                if isinstance(input_text, str)
                else input_text
            )
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.flatten().tolist()
        input_ids_list = list(input_ids)
        cache = getattr(self, "mm_preprocess_cache", None)
        if cache is not None and cache.enabled and image_data:
            images = list(image_data)
            count = input_ids_list.count(self.IMAGE_TOKEN_ID)
            if count != len(images):
                raise ValueError(
                    f"Image placeholder count {count} does not match image count {len(images)}"
                )
            artifacts = await self.prepare_media_artifacts(
                images,
                content_hashes=getattr(request_obj, "mm_content_hashes", None),
                modality=Modality.IMAGE,
            )
            return self.compose_image_artifacts(input_ids_list, artifacts)
        return await asyncio.get_running_loop().run_in_executor(
            self.io_executor, self.assemble, input_ids_list, image_data
        )
