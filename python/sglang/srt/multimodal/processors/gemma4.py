# Copyright 2025 SGLang Team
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

import logging
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from transformers import BaseImageProcessor
from transformers.video_utils import VideoMetadata, make_batched_metadata

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.gemma4_audio import _SSCP_CONV_STRIDE_SIZES
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.srt.multimodal.cache import resolve_multimodal_item_hash
from sglang.srt.multimodal.media_artifacts.base import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.serving_preprocessing import retry_on_cpu_after_gpu_oom
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Gemma4ImagePreprocessArtifact:
    """Prompt-independent Gemma4 image-processor output for one image."""

    content_digest: str
    artifact_key: str
    feature_hash: int
    # pixel_values of one image: [1, max_patches, patch_pixels].
    feature: Optional[torch.Tensor]
    # Soft tokens the image expands to in the prompt.
    num_soft_tokens: int
    # image_position_ids of one image: [1, max_patches, 2].
    model_specific_data: dict[str, Any]

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> "Gemma4ImagePreprocessArtifact":
        """Keep CPU processor outputs but never retain a CUDA tensor."""
        if self.feature is None or self.feature.device.type == "cpu":
            return self
        return replace(self, feature=None)

    def cache_size_items(self) -> tuple:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
            self.num_soft_tokens,
            self.model_specific_data,
        )


class Gemma4SGLangProcessor(MediaArtifactCacheMixin, SGLangBaseProcessor):
    """Multimodal processor for Gemma4 supporting image, video, and audio inputs.

    Image-only requests reuse preprocessed images through the preprocess cache
    (``--mm-preprocess-cache-size-mb``): a multi-turn request resends every
    earlier image, which would otherwise be decoded and resized again on each
    turn although the prompt prefix is already cached.
    """

    models = [Gemma4ForConditionalGeneration]
    # Gemma4ForConditionalGeneration.get_image_feature casts pixel values to
    # the language-model dtype before the vision tower runs.
    pixel_values_in_model_dtype = True
    artifact_modality = Modality.IMAGE
    # Subclasses whose image path has not been checked against full
    # preprocessing keep every request on full preprocessing.
    supports_image_artifacts = True

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.IM_START_TOKEN_ID = hf_config.boi_token_id
        self.IM_END_TOKEN_ID = hf_config.eoi_token_id

        self.mm_tokens = MultimodalSpecialTokens(
            image_token="<|image|>",
            image_token_id=hf_config.image_token_id,
            image_token_regex=re.compile(
                r"<\|image>(?:<\|image\|>)+<image\|>|<\|image\|>"
            ),
            video_token="<|video|>",
            video_token_id=hf_config.video_token_id,
            video_token_regex=re.compile(
                r"<\|image>(?:<\|video\|>)+<image\|>|<\|video\|>"
            ),
            audio_token="<|audio|>",
            audio_token_id=hf_config.audio_token_id,
            audio_token_regex=re.compile(
                r"<\|audio>(?:<\|audio\|>)+<audio\|>|<\|audio\|>"
            ),
        ).build(_processor)

        # Register image-processor and video-processor outputs so they are stored on
        # MultimodalDataItem via collect_mm_items_from_processor_output.
        self.ATTR_NAME_TO_MODALITY["image_position_ids"] = Modality.IMAGE
        self.ATTR_NAME_TO_MODALITY["video_position_ids"] = Modality.VIDEO

    def _get_audio_pad_multiple(self) -> int:
        """Derive the waveform padding alignment from processor config.

        The HF processor's ceil(duration_ms / audio_ms_per_token) formula can
        overshoot by 1 token relative to what the SSCP convolutions produce.
        Padding waveforms to a multiple of (hop_length * first_conv_stride)
        aligns the two calculations.
        See: gemma-4-eap-extras/examples/gemma-4-audio-examples.ipynb
        """
        fe = getattr(self._processor, "feature_extractor", None)
        hop = getattr(fe, "hop_length", 160)
        first_stride = _SSCP_CONV_STRIDE_SIZES[0][0]
        return hop * first_stride

    def _video_decoder_to_tensor(
        self, vdw: VideoDecoderWrapper
    ) -> tuple[torch.Tensor, VideoMetadata]:
        """Return the sampled (frames, C, H, W) tensor and source frame metadata.

        SGLang's load_video returns VideoDecoderWrapper which the HF
        Gemma4VideoProcessor does not recognise (expects torch.Tensor or
        np.ndarray).  We replicate HF's uniform frame sampling here to
        avoid materialising the entire video in memory, then delegate the
        rest (resize, patchify, position IDs) to the HF video processor.
        """
        total = len(vdw)
        num_frames = getattr(
            getattr(self._processor, "video_processor", None),
            "num_frames",
            32,
        )
        if total <= num_frames:
            indices = list(range(total))
        else:
            indices = torch.arange(0, total, total / num_frames).int().tolist()
        frames_np = vdw.get_frames_at(indices)  # (N, H, W, C)
        fps = vdw.avg_fps
        metadata = VideoMetadata(
            total_num_frames=total,
            fps=fps if fps and fps > 0 else None,
            frames_indices=indices,
        )
        return torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous(), metadata

    def process_mm_data(
        self, input_text, images=None, videos=None, audios=None, **kwargs
    ):
        if audios:
            pad_multiple = self._get_audio_pad_multiple()
            padded = []
            for a in audios:
                a = np.asarray(a)
                remainder = len(a) % pad_multiple
                if remainder != 0:
                    a = np.pad(a, (0, pad_multiple - remainder), mode="constant")
                padded.append(a)
            audios = padded
        if videos:
            sampled = [
                self._video_decoder_to_tensor(video)
                if isinstance(video, VideoDecoderWrapper)
                else (video, None)
                for video in videos
            ]
            videos, sampled_metadata = map(list, zip(*sampled))
            kwargs.setdefault("do_sample_frames", False)
            if (
                not kwargs["do_sample_frames"]
                and "video_metadata" not in kwargs
                and any(item is not None for item in sampled_metadata)
            ):
                kwargs.setdefault("videos_kwargs", {}).setdefault(
                    "video_metadata",
                    [
                        item
                        if item is not None
                        else make_batched_metadata([video], None)[0]
                        for video, item in zip(videos, sampled_metadata)
                    ],
                )
        return super().process_mm_data(
            input_text, images=images, videos=videos, audios=audios, **kwargs
        )

    async def process_mm_data_async(
        self,
        image_data: Optional[List[Union[str, bytes, Dict]]] = None,
        audio_data: Optional[List[Union[str, bytes, Dict]]] = None,
        input_text: str = "",
        request_obj=None,
        *args,
        **kwargs,
    ):
        """Process multimodal data including images, video, and audio."""
        if self._can_use_image_artifacts(
            image_data, audio_data, input_text, request_obj
        ):
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=getattr(request_obj, "mm_content_hashes", None),
            )
            composed = self.compose_image_artifacts(input_text, artifacts)
            if composed is not None:
                return composed

        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=request_obj.video_data if request_obj else None,
            audio_data=audio_data,
            multimodal_tokens=self.mm_tokens,
        )

        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
        )

    def _can_use_image_artifacts(
        self, image_data, audio_data, input_text, request_obj
    ) -> bool:
        return (
            self.supports_image_artifacts
            and self.mm_preprocess_cache.enabled
            and bool(image_data)
            and not audio_data
            and not (request_obj is not None and request_obj.video_data)
            and isinstance(input_text, str)
            and not any(self._is_preprocessed_input(item) for item in image_data)
            # Checked before preprocessing: a prompt the artifact path cannot
            # compose would otherwise be preprocessed twice.
            and self._has_one_plain_placeholder_per_image(input_text, len(image_data))
        )

    def _has_one_plain_placeholder_per_image(
        self, input_text: str, num_images: int
    ) -> bool:
        """Whether the prompt holds one plain image placeholder per image and
        nothing else to expand.

        Full preprocessing takes any other prompt: it expands an already
        expanded image span itself, and rejects a video or audio placeholder
        that has no media. The artifact path would tokenize those as text.
        """
        processor = self._processor
        if (
            input_text.count(processor.image_token) != num_images
            or processor.boi_token in input_text
        ):
            return False
        return not any(
            token in input_text
            for token in (self.mm_tokens.video_token, self.mm_tokens.audio_token)
            if token
        )

    def prepare_artifact_batch(
        self,
        entries: List[MediaArtifactInput],
        *,
        processor=None,
    ) -> List[Gemma4ImagePreprocessArtifact]:
        """Preprocess image cache misses without retaining prompt-specific state.

        Runs the image processor with the kwargs, device and dtype of full
        preprocessing (process_mm_data), then keeps one CPU copy per image.
        """
        if not entries:
            return []

        processor, _ = self._resolve_processor(processor)
        image_kwargs = dict(self.image_config or {})
        processor_device = None
        if (
            isinstance(processor.image_processor, BaseImageProcessor)
            and not self.disable_fast_image_processor
        ):
            processor_device = self._fast_image_processor_device(processor)
        images = [entry.media for entry in entries]
        pixel_values, position_ids, num_soft_tokens = retry_on_cpu_after_gpu_oom(
            lambda: self._run_image_processor(
                processor, images, image_kwargs, processor_device
            ),
            lambda: self._run_image_processor(processor, images, image_kwargs, "cpu"),
            device=processor_device if self.retry_on_cpu_after_gpu_oom else None,
            what=f"Multimodal preprocessing of {len(images)} image(s)",
        )
        if (
            pixel_values.shape[0] != len(entries)
            or position_ids.shape[0] != len(entries)
            or len(num_soft_tokens) != len(entries)
        ):
            raise RuntimeError(
                "Gemma4 image processor returned "
                f"{pixel_values.shape[0]} images for {len(entries)} inputs"
            )

        artifacts = []
        for index, entry in enumerate(entries):
            # Each image owns its storage: the cache charges a view its whole batch.
            feature = pixel_values[index : index + 1].clone()
            positions = position_ids[index : index + 1].clone()
            artifacts.append(
                Gemma4ImagePreprocessArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=resolve_multimodal_item_hash(
                        feature=(feature, positions), namespace=entry.artifact_key
                    ),
                    feature=feature,
                    num_soft_tokens=int(num_soft_tokens[index]),
                    model_specific_data={"image_position_ids": positions},
                )
            )
        return artifacts

    def _run_image_processor(self, processor, images, image_kwargs, device):
        kwargs = dict(image_kwargs)
        if device is not None:
            kwargs["device"] = device
        with self._temporary_fast_processor_cuda_pool(device):
            result = processor.image_processor(
                images=images, return_tensors="pt", **kwargs
            )
            # Cast on the device, as full preprocessing does, so the host copy
            # and the cache hold half the bytes.
            pixel_values = self._cast_pixel_values(result["pixel_values"]).cpu()
            position_ids = result["image_position_ids"].cpu()
            num_soft_tokens = (
                torch.as_tensor(result["num_soft_tokens_per_image"]).cpu().tolist()
            )
        return pixel_values, position_ids, num_soft_tokens

    def compose_image_artifacts(
        self,
        input_text: str,
        artifacts: List[Gemma4ImagePreprocessArtifact],
    ) -> Optional[MultimodalProcessorOutput]:
        """Build prompt tokens and request-owned items from prepared images.

        Mirrors Gemma4Processor: each image placeholder becomes the begin-of-image
        token, one image token per soft token, and the end-of-image token, and
        the expanded text is tokenized once. Returns None when the prompt does
        not hold exactly one plain placeholder per image and nothing else to
        expand (e.g. an already expanded prompt, or a video placeholder), so
        the caller falls back to full preprocessing.
        """
        processor, tokenizer = self._resolve_processor()
        image_token = processor.image_token
        if not self._has_one_plain_placeholder_per_image(input_text, len(artifacts)):
            logger.debug(
                "Gemma4 artifact path skipped: the prompt does not hold one plain "
                "placeholder per image; falling back to full preprocessing"
            )
            return None
        parts = input_text.split(image_token)

        pieces = [parts[0]]
        for artifact, tail in zip(artifacts, parts[1:]):
            pieces.append(
                processor.boi_token
                + image_token * artifact.num_soft_tokens
                + processor.eoi_token
            )
            pieces.append(tail)
        expanded = "".join(pieces)

        tokenizer_kwargs = {}
        # Same rule as process_mm_data: no second BOS after the chat template's.
        if self._tokenizer_auto_adds_specials:
            bos = getattr(tokenizer, "bos_token", None)
            if bos and expanded.startswith(bos):
                tokenizer_kwargs["add_special_tokens"] = False
        input_ids = tokenizer(expanded, **tokenizer_kwargs)["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        input_ids = list(input_ids)

        offsets = self.get_mm_items_offset(
            torch.as_tensor(input_ids, dtype=torch.long),
            self.mm_tokens.image_token_id,
        )
        if [end - start + 1 for start, end in offsets] != [
            artifact.num_soft_tokens for artifact in artifacts
        ]:
            logger.debug(
                "Gemma4 artifact path skipped: tokenized image spans do not match "
                "the prepared images; falling back to full preprocessing"
            )
            return None

        mm_items = []
        for artifact, offset in zip(artifacts, offsets):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=artifact.feature,
                offsets=[offset],
                # The cached tensors stay shared; each request gets its own copy.
                model_specific_data=deepcopy(artifact.model_specific_data),
            )
            item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
            mm_items.append(item)

        padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
            input_ids, mm_items
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            padded_input_ids=padded_input_ids,
            mm_items=self._prepare_mm_items_for_transport(mm_items),
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
        )
