# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The SwissAI Initiative
"""Multimodal request processing for Apertus 1.5."""

from typing import Dict, List, Optional, Union

import torch

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.apertus_mm import Apertus1p5ForConditionalGeneration
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.token_space_mm_process.expansion import (
    expand_token_placeholders,
)

_DEFAULT_IMAGE_TOKEN_ID = 131079
_DEFAULT_AUDIO_TOKEN_ID = 131085
_DEFAULT_IMAGE_START_TOKEN_ID = 131073
_DEFAULT_IMAGE_END_TOKEN_ID = 131074
_DEFAULT_AUDIO_START_TOKEN_ID = 131080
_DEFAULT_AUDIO_END_TOKEN_ID = 131081
_DEFAULT_AUDIO_SAMPLE_RATE = 24_000


def _as_payloads(payload):
    """Return source payloads without splitting a single rank-2 embedding."""
    if isinstance(payload, (list, tuple)):
        return list(payload)
    if isinstance(payload, torch.Tensor) and payload.dim() > 2:
        return list(payload.unbind(dim=0))
    return [payload]


def _split_precomputed_embeddings(embeddings, lengths):
    if (
        len(lengths) > 1
        and isinstance(embeddings, torch.Tensor)
        and embeddings.ndim == 2
    ):
        if embeddings.shape[0] != sum(lengths):
            raise ValueError("Apertus embedding rows do not match the prompt spans.")
        return embeddings.split(lengths)

    # The model concatenates supplied rows with encoded rows in mixed batches.
    # Flatten spatial axes and remove padding before concatenation.
    payloads = _as_payloads(embeddings)
    for i, (tensor, length) in enumerate(zip(payloads, lengths)):
        if tensor.ndim < 2:
            raise ValueError("Apertus embeddings need a token and a hidden dimension.")
        rows = tensor.flatten(0, -2)
        if rows.shape[0] < length:
            raise ValueError("Apertus embedding rows do not match the prompt spans.")
        payloads[i] = rows[:length]
    return payloads


class Apertus1p5SGLangProcessor(SGLangBaseProcessor):
    """Use the HF Apertus processor's exact discrete-token prompt expansion."""

    models = [Apertus1p5ForConditionalGeneration]
    # Apertus's HF processor batches images itself. Disabling generic GPU JPEG
    # decoding prevents mixed CUDA/CPU image tensors when a request has several images.
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # Match HF's CPU resizing and avoid passing device to the audio extractor.
        self.disable_fast_image_processor = True
        self.ATTR_NAME_TO_MODALITY.update(
            {"input_values": Modality.AUDIO, "padding_mask": Modality.AUDIO}
        )
        self.FEATURE_NAMES.append("input_values")
        self.mm_tokens = MultimodalSpecialTokens(
            image_token_id=getattr(
                hf_config, "image_token_id", _DEFAULT_IMAGE_TOKEN_ID
            ),
            audio_token_id=getattr(
                hf_config, "audio_token_id", _DEFAULT_AUDIO_TOKEN_ID
            ),
        ).build(_processor)
        tokenizer = _processor.tokenizer
        self.image_start_token_id = getattr(
            tokenizer, "boi_token_id", _DEFAULT_IMAGE_START_TOKEN_ID
        )
        self.image_end_token_id = getattr(
            tokenizer, "eoi_token_id", _DEFAULT_IMAGE_END_TOKEN_ID
        )
        self.audio_start_token_id = getattr(
            tokenizer, "boa_token_id", _DEFAULT_AUDIO_START_TOKEN_ID
        )
        self.audio_end_token_id = getattr(
            tokenizer, "eoa_token_id", _DEFAULT_AUDIO_END_TOKEN_ID
        )
        self.audio_sample_rate = getattr(
            getattr(_processor, "feature_extractor", None),
            "sampling_rate",
            _DEFAULT_AUDIO_SAMPLE_RATE,
        )

    def process_mm_data(
        self,
        input_text: str,
        images=None,
        videos=None,
        audios=None,
        processor=None,
        canonical_input_ids=None,
        **kwargs,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        outputs = super().process_mm_data(
            input_text,
            images=images,
            videos=None,
            audios=audios,
            processor=processor,
            **kwargs,
        )
        input_ids = outputs["input_ids"]
        if canonical_input_ids is not None:
            input_ids = self._expand_raw_placeholders(
                canonical_input_ids, input_ids.flatten()
            )
        result = {"input_ids": input_ids}
        if images:
            result.update(self._normalize_image_outputs([outputs]))
        if audios:
            result.update(self._normalize_audio_outputs([outputs]))
        return result

    @staticmethod
    def _normalize_image_outputs(outputs: List[Dict]) -> Dict[str, List[torch.Tensor]]:
        pixel_values = []

        # Apertus1p5 input-processor from transformers pads images in a multimodal batch to a common size. Crop each
        # item to its reported dimensions before encoding it.
        for output in outputs:
            pixel_values.extend(
                image[:, : int(height), : int(width)].contiguous()
                for image, (height, width) in zip(
                    output["pixel_values"], output["image_sizes"]
                )
            )
        return {"pixel_values": pixel_values}

    @staticmethod
    def _normalize_audio_outputs(outputs: List[Dict]) -> Dict[str, List[torch.Tensor]]:
        input_values = []

        # HF pads audio waveforms to a common length within each batch.
        # Trim each item to its valid sample count before encoding it.
        for output in outputs:
            input_values.extend(
                audio[0, : int(mask.sum())].contiguous()
                for audio, mask in zip(output["input_values"], output["padding_mask"])
            )

        return {"input_values": input_values}

    def get_mm_item_offsets(self, input_ids, mm_tokens, modality):
        # Split once per source. One image can contain many rows of patch tokens.
        if modality == Modality.IMAGE:
            start, end = self.image_start_token_id, self.image_end_token_id
        else:
            start, end = self.audio_start_token_id, self.audio_end_token_id
        return self.get_mm_items_offset_by_pair(input_ids, start, end)

    def _prepare_bundle(self, bundle, modality, input_ids):
        """Give the shared splitter one tensor per image or audio clip."""
        fmt = self._get_bundle_format(bundle)
        data = {"format": fmt}
        if fmt == MultimodalInputFormat.PRECOMPUTED_EMBEDDING:
            if bundle.get("feature") is None:
                raise ValueError(f"Missing Apertus {modality.name.lower()} features.")
            # Expanding raw media of another modality can shift these regions
            # but cannot change their number of embedding rows.
            token = self.mm_tokens.get_token_id_by_modality(modality)
            regions = self.get_mm_item_offsets(input_ids, self.mm_tokens, modality)
            lengths = [
                int((input_ids[start : end + 1] == token).sum())
                for start, end in regions
            ]
            data["feature"] = _split_precomputed_embeddings(bundle["feature"], lengths)
        else:
            if bundle.get("pixel_values") is not None:
                data.update(self._normalize_image_outputs([bundle]))
            if bundle.get("input_values") is not None:
                data.update(self._normalize_audio_outputs([bundle]))
            if len(data) == 1:
                raise ValueError(f"Missing Apertus {modality.name.lower()} features.")
        return data

    def _postprocess_mm_items_before_transport(self, mm_items, *, images):
        # The shared splitter keeps list features in single-element lists.
        # A count mismatch leaves the bundle unsplit. Reject it before CUDA IPC.
        seen = set()
        for item in mm_items:
            if len(item.offsets) != 1 or len(item.feature) != 1:
                raise ValueError(
                    "Apertus multimodal feature count does not match the number of "
                    f"{item.modality.name.lower()} prompt spans."
                )
            # A complete processor_output can contain both images and audio.
            key = (item.modality, item.offsets[0])
            if key in seen:
                raise ValueError(
                    "Multiple Apertus features for the same prompt region."
                )
            seen.add(key)
            item.feature = item.feature[0]
            item.model_specific_data.pop("format", None)
        # The combined helper collects raw items before formatted items.
        mm_items.sort(key=lambda item: item.modality == Modality.AUDIO)
        return super()._postprocess_mm_items_before_transport(mm_items, images=images)

    def _set_placeholder_offsets(self, mm_items, input_ids):
        # Only offsets change here. Published features can be CUDA IPC proxies.
        for item in mm_items:
            token_id = self.mm_tokens.get_token_id_by_modality(item.modality)
            (start, end) = item.offsets[0]
            # Include both delimiters so runs at slice boundaries stay separate.
            base = start - 1
            rows = self.get_mm_items_offset(input_ids[base : end + 2], token_id)
            item.offsets = [(base + left, base + right) for left, right in rows]

    @staticmethod
    def _has_special_format(image_data, audio_data) -> bool:
        return any(
            SGLangBaseProcessor._is_preprocessed_input(item)
            for item in list(image_data or []) + list(audio_data or [])
        )

    @staticmethod
    def _split_raw_and_preprocessed(data):
        raw_items = []
        preprocessed_items = []
        for item in data or []:
            if SGLangBaseProcessor._is_preprocessed_input(item):
                preprocessed_items.append(item)
            else:
                raw_items.append(item)
        return raw_items, preprocessed_items

    @staticmethod
    def _get_bundle_format(bundle: Dict) -> MultimodalInputFormat:
        fmt = bundle["format"]
        return MultimodalInputFormat[fmt.upper()] if isinstance(fmt, str) else fmt

    def _get_raw_only_prompt(self, raw_images, raw_audios) -> str:
        return " ".join(
            [self.mm_tokens.image_token] * len(raw_images)
            + [self.mm_tokens.audio_token] * len(raw_audios)
        )

    def _expand_raw_placeholders(self, input_ids, raw_ids):
        """Insert HF media regions without retokenizing the caller's text."""
        expansions = {}
        for modality, start, end in (
            (Modality.IMAGE, self.image_start_token_id, self.image_end_token_id),
            (Modality.AUDIO, self.audio_start_token_id, self.audio_end_token_id),
        ):
            if start in input_ids:
                # This modality already has its expanded layout.
                continue
            regions = self.get_mm_items_offset_by_pair(raw_ids, start, end)
            if regions:
                token = self.mm_tokens.get_token_id_by_modality(modality)
                # The offset helper excludes the start and end delimiters.
                expansions[token] = [
                    raw_ids[i - 1 : j + 2].tolist() for i, j in regions
                ]
        if not expansions:
            return input_ids
        return torch.tensor(expand_token_placeholders(input_ids.tolist(), expansions))

    async def _prepare_special_format(self, image_data, audio_data, input_text):
        """Prepare precomputed/processor-output requests with canonical IDs.

        Assumptions:
        - The caller supplies the complete prompt as token IDs or text.
          Raw media can use bare placeholders or already-expanded regions.
        - Formatted payloads are already in Apertus processor output or
          embedding form and must not be sent back through the HF processor.
        - Raw and formatted payloads are not mixed within one modality; the
          shared multimodal validation below enforces that existing contract.

        Raw media is loaded and processed against a synthetic raw-only prompt.
        Only its media regions are used to expand bare placeholders.
        """
        self.validate_mm_data(image_data=image_data, audio_data=audio_data)

        if isinstance(input_text, list):
            canonical_input_ids = torch.tensor(input_text, dtype=torch.long)
        else:
            canonical_input_ids = self._tokenizer(
                input_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.flatten()

        raw_images, formatted_images = self._split_raw_and_preprocessed(image_data)
        raw_audios, formatted_audios = self._split_raw_and_preprocessed(audio_data)
        if raw_images or raw_audios:
            raw_prompt = self._get_raw_only_prompt(raw_images, raw_audios)
            base_output = await self.load_mm_data(
                prompt=raw_prompt,
                image_data=raw_images or None,
                audio_data=raw_audios or None,
                multimodal_tokens=self.mm_tokens,
                audio_sample_rate=self.audio_sample_rate,
            )
        else:
            base_output = BaseMultiModalProcessorOutput(
                input_text="",
                input_ids=canonical_input_ids,
            )

        for modality, bundles, target in (
            (Modality.IMAGE, formatted_images, base_output.images),
            (Modality.AUDIO, formatted_audios, base_output.audios),
        ):
            for bundle in bundles:
                target.append(
                    self._prepare_bundle(bundle, modality, canonical_input_ids)
                )
        return base_output, canonical_input_ids

    async def process_mm_data_async(
        self,
        image_data: Optional[List[Union[str, bytes, Dict]]] = None,
        audio_data: Optional[List[Union[str, bytes, Dict]]] = None,
        input_text: Union[str, List[int]] = "",
        request_obj=None,
        *args,
        **kwargs,
    ):
        canonical_input_ids = None
        if isinstance(input_text, list) or self._has_special_format(
            image_data, audio_data
        ):
            base_output, canonical_input_ids = await self._prepare_special_format(
                image_data, audio_data, input_text
            )
        else:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                audio_data=audio_data,
                multimodal_tokens=self.mm_tokens,
                audio_sample_rate=self.audio_sample_rate,
            )

        if canonical_input_ids is not None and not (
            base_output.images or base_output.audios
        ):
            mm_items, input_ids = [], canonical_input_ids
        else:
            mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
                base_output, self.mm_tokens, canonical_input_ids=canonical_input_ids
            )
            self._set_placeholder_offsets(mm_items, input_ids)

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
        )
