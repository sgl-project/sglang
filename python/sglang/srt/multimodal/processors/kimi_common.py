"""Kimi-specific grid-based multimodal data helpers.

Shared by KimiVLImageProcessor and KimiK2_5VLImageProcessor.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache import (
    build_artifact_key,
    build_processor_fingerprint,
    derive_artifact_feature_identity,
    snapshot_media,
)
from sglang.srt.multimodal.media_budget import decoding_admitted_media
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.runtime_context import get_context, get_mm
from sglang.srt.utils import is_hip

_CALLER_IDENTITY_KEYS = ("hash", "pad_value", "pad_values", "identity")


@dataclass(frozen=True)
class KimiLoadedImage:
    """Decoded image and the digest of the exact input bytes read by its loader."""

    image: Any
    content_digest: str


def unwrap_kimi_images(images):
    return [
        image.image if isinstance(image, KimiLoadedImage) else image for image in images
    ]


def kimi_image_identity(
    content_config_digest: str,
    grid_thw: Sequence[int],
    *,
    checkpoint_retry: bool = False,
) -> bytes:
    """Bind a full source/config digest to the image's token grid."""
    grid = tuple(int(dim) for dim in grid_thw)
    return derive_artifact_feature_identity(
        content_config_digest,
        modality="image",
        metadata=grid,
        variant="checkpoint-resize" if checkpoint_retry else None,
    )


def _item_grid_thw(item: MultimodalDataItem) -> List[int]:
    grid = item.model_specific_data.get("image_grid_thw")
    if grid is None:
        grid = item.model_specific_data.get("grid_thws")
    if grid is None:
        raise ValueError("Kimi image item is missing image_grid_thw")
    values = torch.as_tensor(grid).reshape(-1).tolist()
    if len(values) == 2:
        values.insert(0, 1)
    if len(values) != 3:
        raise ValueError(f"Kimi image item needs one [t, h, w] grid, got {values}")
    return values


class KimiGridMMDataMixin:
    """Mixin providing Kimi-specific grid-based multimodal data helpers.

    Expects the concrete class to supply:
      - self.hf_config  (with vision_config.merge_kernel_size)
      - self._tokenizer (with .encode())
    """

    # Opt-in: processors whose image spans use full identities and wide pads.
    uses_wide_image_identity = False
    apply_exif_orientation: bool = True

    @classmethod
    def _load_single_item(cls, data, modality, *args, **kwargs):
        if (
            not cls.uses_wide_image_identity
            or modality != Modality.IMAGE
            or cls._is_preprocessed_input(data)
            or envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
        ):
            return super()._load_single_item(data, modality, *args, **kwargs)
        # hash the bytes already on the host, before nvJPEG creates a GPU tensor
        snapshot = snapshot_media(
            data, apply_exif_orientation=cls.apply_exif_orientation
        )
        with decoding_admitted_media(snapshot.data):
            image = super()._load_single_item(snapshot.data, modality, *args, **kwargs)
        return KimiLoadedImage(image, snapshot.content_digest)

    def process_mm_data(self, input_text, images=None, **kwargs):
        return super().process_mm_data(
            input_text,
            images=unwrap_kimi_images(images) if images else images,
            **kwargs,
        )

    @staticmethod
    def reject_caller_image_identity(image_data, request_obj) -> None:
        """Image identities must come from this processor unless caller MM hashes are trusted."""
        trust_caller = (
            get_context().is_config_namespace_published("mm")
            and get_mm().trust_caller_mm_hashes
        )
        if (
            isinstance(request_obj, GenerateReqInput)
            and request_obj.mm_hashes
            and not trust_caller
        ):
            raise ValueError("Caller-supplied mm_hashes are not supported for Kimi.")
        for item in image_data or []:
            if isinstance(item, Mapping):
                for key in _CALLER_IDENTITY_KEYS:
                    if key in item:
                        raise ValueError(
                            f"Caller-supplied multimodal {key} is not supported "
                            "for Kimi."
                        )

    def _kimi_config_fingerprint(self) -> str:
        fingerprint = self.processor_fingerprint
        if fingerprint is None:
            fingerprint = build_processor_fingerprint(self, self.hf_config)
            self.processor_fingerprint = fingerprint
        return fingerprint

    def kimi_content_config_digest(self, media: Any) -> str:
        return build_artifact_key(
            media.content_digest
            if isinstance(media, KimiLoadedImage)
            else snapshot_media(
                media, apply_exif_orientation=self.apply_exif_orientation
            ).content_digest,
            modality="image",
            processor_fingerprint=self._kimi_config_fingerprint(),
        )

    def assign_kimi_image_identities(
        self, mm_items: List[MultimodalDataItem], images: Optional[List[Any]]
    ) -> None:
        """Identify raw images by source/config/grid, or prepared inputs by value.

        Prepared inputs use the common typed identity, including their format
        and encoder metadata. Only digests, not full features, leave the GPU.
        """
        if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
            return
        image_items = [item for item in mm_items if item.is_image()]
        use_sources = (
            images is not None
            and len(images) == len(image_items)
            and all(item.format == MultimodalInputFormat.NORMAL for item in image_items)
        )
        for index, item in enumerate(image_items):
            grid = _item_grid_thw(item)
            if not use_sources:
                if item.feature is None and item.precomputed_embeddings is None:
                    raise ValueError(
                        "Kimi prepared image requires features or embeddings"
                    )
                # Recompute from the prepared input, not a caller's hash hint.
                item.bind_processor_fingerprint(self._kimi_config_fingerprint())
                item.clear_identity()
                item.set_pad_value()
                continue
            item.set_identity(
                kimi_image_identity(
                    self.kimi_content_config_digest(images[index]),
                    grid,
                    # K2.5 and K3 bind identity before moving GPU patches to CPU.
                    checkpoint_retry=is_hip()
                    and item.feature is not None
                    and item.feature.device.type == "cpu",
                )
            )

    def _postprocess_mm_items_before_transport(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        mm_items = super()._postprocess_mm_items_before_transport(
            mm_items, images=images
        )
        if self.uses_wide_image_identity:
            self.assign_kimi_image_identities(mm_items, images)
        return mm_items

    def resolve_image_token_counts(self, images):
        """Kimi's processor is remote-code and does not implement the
        transformers ``_get_num_multimodal_tokens`` convention; use its
        ``media_tokens_calculator`` instead.

        """
        assert images is not None
        images = unwrap_kimi_images(images)
        media_tokens_calculator = (
            self._processor.media_processor.media_tokens_calculator
        )
        return [
            int(media_tokens_calculator({"type": "image", "image": image}))
            for image in images
        ]

    @staticmethod
    def count_image_placeholders(input_ids, image_token_id: int) -> Optional[int]:
        """Structural image tokens in a pre-tokenized prompt, None if it is text."""
        if not isinstance(input_ids, (list, torch.Tensor)):
            return None

        token_ids = np.asarray(
            (
                input_ids.detach().flatten().cpu()
                if isinstance(input_ids, torch.Tensor)
                else input_ids
            ),
            dtype=np.int64,
        )
        return int(np.count_nonzero(token_ids == image_token_id))

    def _num_image_tokens_from_grid(
        self, grid_thw: Union[torch.Tensor, np.ndarray, list, tuple]
    ) -> int:
        """Compute Kimi-style image token count from 2D/3D grid metadata."""
        merge_h, merge_w = self.hf_config.vision_config.merge_kernel_size

        if isinstance(grid_thw, torch.Tensor):
            vals = grid_thw.flatten().tolist()
        elif isinstance(grid_thw, np.ndarray):
            vals = grid_thw.reshape(-1).tolist()
        elif isinstance(grid_thw, (list, tuple)):
            vals = list(np.array(grid_thw).reshape(-1).tolist())
        else:
            raise TypeError(
                f"Unsupported grid type for kimi image tokens: {type(grid_thw)}"
            )

        if len(vals) >= 3:
            _t, h, w = vals[-3], vals[-2], vals[-1]
        elif len(vals) == 2:
            _t, h, w = 1, vals[0], vals[1]
        else:
            raise ValueError(
                f"Invalid grid metadata for kimi image tokens: {vals} "
                "(expected [t,h,w] or [h,w])"
            )

        h, w = int(h), int(w)
        return (h * w) // (merge_h * merge_w)

    def _build_kimi_mm_data_from_grids(
        self, prompt, embeddings, **kwargs
    ) -> MultimodalProcessorOutput:
        image_token_id = kwargs.get("image_token_id", 0)
        img_grid_thw = kwargs.get("img_grid_thw", None)

        if not isinstance(prompt, list):
            prompt = self._tokenizer.encode(prompt)

        image_token_counts = [
            self._num_image_tokens_from_grid(grid) for grid in img_grid_thw
        ]

        input_ids = []
        offsets = []
        img_idx = 0

        for token in prompt:
            if token != image_token_id:
                input_ids.append(token)
                continue

            if img_idx >= len(image_token_counts):
                raise ValueError(
                    "The number of image placeholders exceeds img_grid_thw entries."
                )

            num_tokens = image_token_counts[img_idx]
            start = len(input_ids)
            input_ids.extend([image_token_id] * num_tokens)
            offsets.append((start, len(input_ids) - 1))
            img_idx += 1

        if img_idx != len(image_token_counts):
            raise ValueError(
                "The number of image placeholders does not match img_grid_thw entries."
            )

        image_embeddings = embeddings[Modality.IMAGE]
        mm_items = []
        consumed = 0
        for (start, end), grid in zip(offsets, img_grid_thw):
            num_tokens = end - start + 1
            embedding_slice = image_embeddings[consumed : consumed + num_tokens]
            consumed += num_tokens
            mm_items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(start, end)],
                    precomputed_embeddings=embedding_slice,
                    model_specific_data={"image_grid_thw": grid},
                )
            )

        if self.uses_wide_image_identity:
            self.assign_kimi_image_identities(mm_items, None)

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_token_id=image_token_id,
        )
