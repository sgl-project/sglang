"""Token-space media processing for GLM LoopLM."""

from dataclasses import replace
from types import MappingProxyType

import torch
from transformers import BatchFeature

from sglang.srt.multimodal.media_io import GLM_MEDIA_CONFIG_KEYS
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
    _media_spans,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

_MODELS = ("GlmLoopForConditionalGeneration",)


class Glm4vTokenSpaceServingSpec(TokenSpaceServingSpec):
    models = _MODELS

    def build_mm_tokens(self, processor):
        # Serving-only: trainers import this module without the serving base.
        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        return MultimodalSpecialTokens(
            image_token="<|image|>",
            image_token_id=self.hf_config.image_token_id,
            video_token="<|video|>",
            # GLM expands videos into <|image|> tokens between video markers.
            video_token_id=self.hf_config.image_token_id,
        ).build(processor)


class Glm4vTokenSpaceProcessStrategy(TokenSpaceProcessStrategy):
    rgb_conversion = "smart"
    video_preprocessing_device = "cpu"
    models = _MODELS
    mm_item_fields = MappingProxyType(
        {
            "pixel_values": Modality.IMAGE,
            "image_grid_thw": Modality.IMAGE,
            "pixel_values_videos": Modality.VIDEO,
            "video_grid_thw": Modality.VIDEO,
        }
    )
    mm_feature_fields = frozenset({"pixel_values", "pixel_values_videos"})

    def __init__(self, hf_config, processor, *, mm_process_config=None):
        super().__init__(hf_config, processor, mm_process_config=mm_process_config)
        vision_config = hf_config.vision_config
        self._video_placeholder_token_id = hf_config.video_token_id
        self._image_start_token_id = hf_config.image_start_token_id
        self._image_end_token_id = hf_config.image_end_token_id
        self._video_start_token_id = hf_config.video_start_token_id
        self._video_end_token_id = hf_config.video_end_token_id
        self.mm_token_expansion_params = {
            "image_token_id": hf_config.image_token_id,
            # Output video_token_id names the expanded token that pad_mm_tokens replaces.
            "video_token_id": hf_config.image_token_id,
            "spatial_merge_size": vision_config.spatial_merge_size,
        }

    def resolve_media_options(
        self, processor, *, image_device=None, video_device=None
    ) -> dict:
        processor_kwargs = processor._merge_kwargs(
            processor.valid_processor_kwargs,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            return_tensors="pt",
            padding=True,
        )
        image_kwargs = processor_kwargs["images_kwargs"]
        video_kwargs = processor_kwargs["videos_kwargs"]
        image_kwargs.update(self.image_config)
        video_kwargs.update(self.video_config)
        if image_device is not None:
            image_kwargs["device"] = image_device
            video_kwargs.setdefault("device", image_device)
        if video_device is not None:
            video_kwargs["device"] = video_device
        return {
            Modality.IMAGE: image_kwargs,
            Modality.VIDEO: video_kwargs,
            Modality.AUDIO: dict(self.audio_config),
        }

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        return dict(
            processor.image_processor([image], **{**kwargs, **preprocess_kwargs})
        )

    def process_video(
        self, video, processor, preprocess_kwargs, video_metadata=None, **kwargs
    ):
        # Lazy: processors/glm4v imports serving model classes, which trainers avoid on import.
        from sglang.srt.multimodal.processors.glm4v import (
            _clamp_glm_video_request_config,
            _passthrough_video_metadata,
            glm_processor_video_config,
            glm_sample_and_decode_sync,
            preprocess_video_frames_sync,
        )

        video_processor = processor.video_processor
        defaults = {**glm_processor_video_config(video_processor), **self.video_config}
        request_config = {
            key: preprocess_kwargs[key]
            for key in GLM_MEDIA_CONFIG_KEYS
            if preprocess_kwargs.get(key) is not None
        }
        video_config = _clamp_glm_video_request_config(defaults, request_config)

        if isinstance(video, VideoDecoderWrapper):
            frames, metadata = glm_sample_and_decode_sync(
                video, video_config, video_processor
            )
        elif isinstance(video, list) and (not video or isinstance(video[0], dict)):
            frames, metadata = preprocess_video_frames_sync(video)
        else:
            frames = video
            metadata = (
                video_metadata
                if video_metadata is not None
                else _passthrough_video_metadata(video, video_config)
            )

        processor_kwargs = {
            key: value
            for key, value in {**kwargs, **preprocess_kwargs}.items()
            if key not in {"fps", "max_frames", "max_tokens_per_frame"}
        }
        processor_kwargs["do_sample_frames"] = False
        processor_kwargs["return_metadata"] = True
        output = dict(
            video_processor([frames], video_metadata=[metadata], **processor_kwargs)
        )
        if "video_metadata" in output:
            output["video_metadata"] = [
                replace(item, fps=24) if item.fps is None else item
                for item in output["video_metadata"]
            ]
        return output

    def build_processor_output(
        self,
        media_features: BatchFeature,
        input_ids: list[int],
        *,
        processor,
    ) -> BatchFeature:
        text_kwargs = processor._merge_kwargs(
            processor.valid_processor_kwargs,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
        )["text_kwargs"]
        output = {"input_ids": torch.tensor([input_ids], dtype=torch.long)}
        if text_kwargs.get("return_mm_token_type_ids", False):
            output["mm_token_type_ids"] = torch.tensor(
                processor.create_mm_token_type_ids([input_ids]), dtype=torch.long
            )
        output.update(media_features)
        output.pop("video_metadata", None)
        return BatchFeature(output)

    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        image_token_id = self.mm_token_expansion_params["image_token_id"]
        merge_length = self.mm_token_expansion_params["spatial_merge_size"] ** 2
        image_expansions, video_expansions = [], []
        if "image_grid_thw" in media_features:
            image_expansions = [
                [image_token_id] * (int(grid.prod()) // merge_length)
                for grid in media_features["image_grid_thw"]
            ]
        if "video_grid_thw" in media_features:
            for index, grid in enumerate(media_features["video_grid_thw"]):
                num_frames, height, width = grid.tolist()
                num_frame_tokens = height * width // merge_length
                metadata = media_features["video_metadata"][index]
                timestamps = list(metadata.timestamps[::2])[:num_frames]
                while len(timestamps) < num_frames:
                    timestamps.append(timestamps[-1] if timestamps else 0)
                expanded_tokens = []
                for timestamp_sec in timestamps:
                    expanded_tokens.append(self._image_start_token_id)
                    expanded_tokens.extend([image_token_id] * num_frame_tokens)
                    expanded_tokens.append(self._image_end_token_id)
                    expanded_tokens.extend(
                        encode_expansion_text(f"{timestamp_sec:.1f} seconds")
                    )
                video_expansions.append(expanded_tokens)
        return {
            image_token_id: image_expansions,
            self._video_placeholder_token_id: video_expansions,
        }

    def locate_media(
        self, input_ids: list[int], media_items, mm_token_expansion_spec
    ) -> list[list[tuple[int, int]]]:
        """Disambiguate image and video runs that both expand into ``image_token_id``."""
        image_token_id = self.mm_token_expansion_params["image_token_id"]
        indices_by_modality: dict[Modality, list[int]] = {}
        for index, (modality, *_) in enumerate(media_items):
            indices_by_modality.setdefault(modality, []).append(index)

        image_ids, video_ids = input_ids.copy(), input_ids.copy()
        in_video = False
        for pos, token in enumerate(input_ids):
            if token == self._video_start_token_id:
                in_video = True
            elif token == self._video_end_token_id:
                in_video = False
            elif token == image_token_id:
                (image_ids if in_video else video_ids)[pos] = -1

        spans = [None] * len(media_items)
        for modality, placeholder_id, ids in (
            (Modality.IMAGE, image_token_id, image_ids),
            (Modality.VIDEO, self._video_placeholder_token_id, video_ids),
        ):
            indices = indices_by_modality.get(modality)
            if not indices:
                continue
            counts = [
                expansion.count(image_token_id)
                for expansion in mm_token_expansion_spec[placeholder_id]
            ]
            found = ids.count(image_token_id)
            if found != sum(counts):
                raise ValueError(
                    f"{modality.name}: {found} placeholder tokens in "
                    f"input_ids for {len(indices)} media expanding to {sum(counts)}; "
                    "a partial expansion needs every media of its prefix"
                )
            media_spans = _media_spans(ids, token_id=image_token_id, counts=counts)
            for index, item_spans in zip(indices, media_spans):
                spans[index] = item_spans
        return spans

    def compute_mrope_positions(self, output):
        from sglang.srt.multimodal.mrope_rope_index import (
            get_rope_index_glm4v,
        )

        input_ids = torch.as_tensor(output["input_ids"], dtype=torch.long).reshape(
            1, -1
        )
        mrope_positions, mrope_position_delta = get_rope_index_glm4v(
            input_ids=input_ids,
            hf_config=self.hf_config,
            image_grid_thw=output.get("image_grid_thw"),
            video_grid_thw=output.get("video_grid_thw"),
            attention_mask=None,
        )
        return mrope_positions.squeeze(1), mrope_position_delta
