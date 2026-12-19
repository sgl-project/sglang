import re
import threading
from dataclasses import replace
from types import MappingProxyType

import torch
from transformers import BatchFeature

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import (
    _get_feat_extract_output_lengths,
    get_rope_index,
)
from sglang.srt.multimodal.qwen_vl_media_processing import (
    FPS_MAX_FRAMES,
    QWEN_VIDEO_PREPROCESS_CONFIG_KEYS,
    VIDEO_MAX_PIXELS,
    VIDEO_MIN_PIXELS,
    VIDEO_TOTAL_PIXELS,
    normalize_qwen_chat_messages,
    preprocess_video_sync,
    qwen3_vl_video_gpu_chunk_frames,
    qwen3_vl_video_gpu_chunks,
    qwen3_vl_video_gpu_resize_frames,
    qwen3_vl_video_pixel_limits,
    resize_qwen3_vl_video_frames,
    sample_qwen3_vl_video,
)
from sglang.srt.multimodal.serving_preprocessing import retry_on_cpu_after_gpu_oom
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

_ITEM_VIDEO_LAYOUT_KEYS = frozenset(
    {
        "video_metadata",
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "device",
        "return_tensors",
    }
)


# Adapted from the serving defaults in sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.__init__.
class QwenTokenSpaceServingSpec(TokenSpaceServingSpec):
    models = (
        "Qwen2VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLMMTP",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
    )
    auto_mm_io_worker_num = 16
    # The legacy QwenVLImageProcessor serves these towers with the same flag.
    pixel_values_in_model_dtype = True

    def __init__(self, hf_config):
        super().__init__(hf_config)
        if hf_config.model_type == "qwen2_5_vl" and tuple(
            getattr(hf_config, "architectures", None) or ()
        ) == ("Qwen2_5_VLForConditionalGeneration",):
            self.causal_media_prefix_modalities = frozenset(
                (Modality.IMAGE, Modality.VIDEO)
            )
        if hf_config.model_type == "qwen3_omni_moe":
            # Legacy Omni sits outside the Qwen tuning branch and keeps the default.
            self.auto_mm_io_worker_num = TokenSpaceServingSpec.auto_mm_io_worker_num

    def normalize_chat_messages(self, processor, messages, template_kwargs):
        return normalize_qwen_chat_messages(processor, messages, template_kwargs)

    def build_mm_tokens(self, processor):
        # Serving-only: the trainer imports this module without the serving base.
        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        hf_config = self.hf_config
        if hf_config.model_type == "qwen3_omni_moe":
            hf_config = hf_config.thinker_config
        return MultimodalSpecialTokens(
            image_token="<|vision_start|><|image_pad|><|vision_end|>",
            image_token_id=hf_config.image_token_id,
            image_token_regex=re.compile(
                r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<image>"
            ),
            video_token_id=hf_config.video_token_id,
            audio_token_id=getattr(hf_config, "audio_token_id", None),
        ).build(processor)


class QwenTokenSpaceProcessStrategy(TokenSpaceProcessStrategy):
    models = (
        "Qwen2VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLMMTP",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
    )
    mm_item_fields = MappingProxyType(
        {
            "pixel_values": Modality.IMAGE,
            "image_grid_thw": Modality.IMAGE,
            "pixel_values_videos": Modality.VIDEO,
            "video_grid_thw": Modality.VIDEO,
            "second_per_grid_ts": Modality.VIDEO,
            # Omni's name for it; an item field so it scopes the item hash.
            "video_second_per_grid": Modality.VIDEO,
            "input_features": Modality.AUDIO,
            "feature_attention_mask": Modality.AUDIO,
        }
    )
    mm_feature_fields = frozenset(
        {"pixel_values", "pixel_values_videos", "input_features"}
    )
    # As sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor for the
    # same family: a video decode or resize that runs out of GPU memory retries
    # on CPU instead of failing the request.
    retry_on_cpu_after_gpu_oom = True

    # Adapted from sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.__init__;
    # token IDs go to mm_token_expansion_params instead of MultimodalSpecialTokens.
    def __init__(self, hf_config, processor, *, mm_process_config=None):
        self.model_type = hf_config.model_type
        # Qwen3-VL and later: the models with HF's Qwen3VLVideoProcessor.
        self._qwen3_vl_family = self.model_type not in {
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_omni_moe",
        }
        if self.model_type == "qwen3_omni_moe":
            hf_config = hf_config.thinker_config

        super().__init__(hf_config, processor, mm_process_config=mm_process_config)

        vision_config = hf_config.vision_config
        self._tokens_per_second = getattr(vision_config, "tokens_per_second", None)
        self._audio_start_token_id = getattr(hf_config, "audio_start_token_id", None)
        self._position_id_per_seconds = getattr(
            hf_config, "position_id_per_seconds", None
        )

        if not isinstance(vision_config.temporal_patch_size, int):
            raise ValueError(
                "Qwen token expansion requires an int temporal_patch_size, "
                f"got {vision_config.temporal_patch_size!r}"
            )
        self.mm_token_expansion_params = {
            "image_token_id": hf_config.image_token_id,
            "video_token_id": hf_config.video_token_id,
            "vision_start_token_id": hf_config.vision_start_token_id,
            "vision_end_token_id": hf_config.vision_end_token_id,
            "audio_token_id": getattr(hf_config, "audio_token_id", None),
            "spatial_merge_size": vision_config.spatial_merge_size,
            "temporal_patch_size": vision_config.temporal_patch_size,
            # Qwen3-VL and later prefix every frame with a timestamp and vision markers.
            "frame_timestamps": self._qwen3_vl_family,
        }

    def resolve_media_options(
        self, processor, *, image_device=None, video_device=None
    ) -> dict:
        """Per-modality options as the HF processor call merges them, plus the config."""
        processor_kwargs = processor._merge_kwargs(
            processor.valid_processor_kwargs,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            return_tensors="pt",
            padding=True,
        )
        image_kwargs = processor_kwargs["images_kwargs"]
        video_kwargs = processor_kwargs["videos_kwargs"]
        audio_kwargs = processor_kwargs["audio_kwargs"]
        image_kwargs.update(self.image_config)
        video_kwargs.update(self.video_config)
        audio_kwargs.update(self.audio_config)
        if image_device is not None:
            image_kwargs["device"] = image_device
            video_kwargs.setdefault("device", image_device)
            # The legacy call's common `device` reaches audio only where HF accepts it.
            if (
                "device"
                in processor.valid_processor_kwargs.__annotations__[
                    "audio_kwargs"
                ].__annotations__
            ):
                audio_kwargs.setdefault("device", image_device)
        if video_device is not None:
            video_kwargs["device"] = video_device
        return {
            Modality.IMAGE: image_kwargs,
            Modality.VIDEO: video_kwargs,
            Modality.AUDIO: audio_kwargs,
        }

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        return retry_on_cpu_after_gpu_oom(
            lambda: dict(
                processor.image_processor([image], **{**kwargs, **preprocess_kwargs})
            ),
            lambda: dict(
                processor.image_processor(
                    [image],
                    **{**kwargs, **preprocess_kwargs, "device": "cpu"},
                )
            ),
            device=kwargs.get("device") if self.retry_on_cpu_after_gpu_oom else None,
            what="Qwen-VL image processing",
        )

    # Adapted from the video steps of sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor._process_mm_data_uncached;
    # per item, calling the video processor directly and adding HF's per-grid seconds.
    def process_video(
        self,
        video,
        processor,
        preprocess_kwargs,
        video_metadata=None,
        *,
        features_to_host=False,
        pixel_values_dtype=None,
        **kwargs,
    ):
        if kwargs.pop("use_audio_in_video", False) or preprocess_kwargs.get(
            "use_audio_in_video", False
        ):
            raise ValueError("Qwen token expansion does not support use_audio_in_video")
        kwargs.pop("seconds_per_chunk", None)
        kwargs.pop("position_id_per_seconds", None)
        # This family takes frames that qwen-vl-utils already sampled and resized.
        qwen3_vl_video = self._qwen3_vl_family and isinstance(
            video, VideoDecoderWrapper
        )
        pixel_limits = None
        if qwen3_vl_video:
            image_factor = (
                processor.video_processor.patch_size
                * processor.video_processor.merge_size
            )
            pixel_limits = qwen3_vl_video_pixel_limits(image_factor)
        hf_video_keys = processor.video_processor.valid_kwargs.__annotations__
        item_options = {
            key: value
            for key, value in self._bound_item_video_options(
                preprocess_kwargs, pixel_limits=pixel_limits
            ).items()
            if key not in _ITEM_VIDEO_LAYOUT_KEYS
            and (key in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS or key in hf_video_keys)
        }
        # kwargs already holds video_config (see resolve_media_options); the item's
        # own options override it for sampling and the HF processor alike.
        item_video_config = {
            key: value
            for key, value in {**kwargs, **item_options}.items()
            if key in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
        }
        processor_kwargs = {
            **kwargs,
            **{
                key: value
                for key, value in item_options.items()
                if key not in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
            },
        }
        if qwen3_vl_video:
            return self._process_qwen3_vl_video(
                video,
                processor,
                item_video_config,
                processor_kwargs,
                image_factor=image_factor,
                features_to_host=features_to_host,
                pixel_values_dtype=pixel_values_dtype,
            )
        frames, metadata = preprocess_video_sync(
            video,
            video_config=item_video_config,
            retry_on_cpu_after_gpu_oom=self.retry_on_cpu_after_gpu_oom,
        )
        if metadata is None:
            metadata = video_metadata
        if metadata is not None:
            processor_kwargs = {
                key: value
                for key, value in processor_kwargs.items()
                if key not in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS - {"fps"}
            }
            processor_kwargs["do_sample_frames"] = False
        else:
            processor_kwargs.update(
                {
                    key: value
                    for key, value in item_options.items()
                    if key in hf_video_keys
                }
            )
        processor_kwargs["return_metadata"] = True
        output = retry_on_cpu_after_gpu_oom(
            lambda: dict(
                processor.video_processor(
                    [frames],
                    video_metadata=None if metadata is None else [metadata],
                    **processor_kwargs,
                )
            ),
            lambda: dict(
                processor.video_processor(
                    [frames],
                    video_metadata=None if metadata is None else [metadata],
                    **{**processor_kwargs, "device": "cpu"},
                )
            ),
            device=_processing_device(frames, processor_kwargs.get("device"))
            if self.retry_on_cpu_after_gpu_oom
            else None,
            what="Qwen-VL video processing",
        )
        if self.model_type == "qwen2_5_vl":
            # From the sampled fps, as qwen-vl-utils computes it; float32 like HF.
            output["second_per_grid_ts"] = torch.tensor(
                [
                    processor.video_processor.temporal_patch_size / item.sampled_fps
                    for item in output["video_metadata"]
                ],
                dtype=torch.float32,
            )
        elif self.model_type == "qwen3_omni_moe":
            # From the fps the frames were sampled at (default 1.0), as the HF Omni
            # processor does; an item's own fps counts too.
            output["video_second_per_grid"] = torch.tensor(
                [
                    processor.video_processor.temporal_patch_size
                    / item_video_config.get("fps", 1.0)
                ],
                dtype=torch.float32,
            )
        elif self.model_type != "qwen2_vl":
            output["video_metadata"] = [
                replace(item, fps=24) if item.fps is None else item
                for item in output["video_metadata"]
            ]
        return output

    def _bound_item_video_options(self, preprocess_kwargs, *, pixel_limits=None):
        """Let per-item options lower, never raise, the configured frame and pixel
        limits: in serving they come from the client's video_url.

        ``pixel_limits`` replaces the default min_pixels, max_pixels and total_pixels
        the configuration falls back to; the Qwen3-VL route passes its own.
        """
        if pixel_limits is None:
            pixel_limits = {
                "min_pixels": VIDEO_MIN_PIXELS,
                "max_pixels": VIDEO_MAX_PIXELS,
                "total_pixels": VIDEO_TOTAL_PIXELS,
            }
        frame_cap = self.video_config.get("max_frames", FPS_MAX_FRAMES)
        min_pixel_cap = self.video_config.get("min_pixels", pixel_limits["min_pixels"])
        max_pixel_cap = self.video_config.get("max_pixels", pixel_limits["max_pixels"])
        total_pixel_cap = self.video_config.get(
            "total_pixels", pixel_limits["total_pixels"]
        )
        caps = {
            "nframes": frame_cap,
            "max_frames": frame_cap,
            "min_pixels": min_pixel_cap,
            "max_pixels": max_pixel_cap,
            "total_pixels": total_pixel_cap,
        }
        options = {
            key: min(value, caps[key]) if key in caps else value
            for key, value in preprocess_kwargs.items()
        }
        # smart_nframes takes fps or nframes, not both; the configured one wins.
        if "nframes" in self.video_config:
            options.pop("fps", None)
        elif "fps" in self.video_config:
            options.pop("nframes", None)
        # smart_resize applies no pixel limit to an explicit size.
        if (
            options.get("resized_height", 0) * options.get("resized_width", 0)
            > max_pixel_cap
        ):
            raise ValueError(
                f"resized_height * resized_width exceeds the video max_pixels {max_pixel_cap}"
            )
        return options

    def _process_qwen3_vl_video(
        self,
        video,
        processor,
        item_video_config,
        processor_kwargs,
        *,
        image_factor,
        features_to_host,
        pixel_values_dtype,
    ):
        video_processor = processor.video_processor
        retry = self.retry_on_cpu_after_gpu_oom
        frames, metadata, size = sample_qwen3_vl_video(
            video,
            image_factor=image_factor,
            video_config=item_video_config,
            retry_on_cpu_after_gpu_oom=retry,
        )
        processor_kwargs = {
            key: value
            for key, value in processor_kwargs.items()
            if key not in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
        }
        # The frames are final: no second sampling or resize in the HF processor.
        processor_kwargs.update(
            do_sample_frames=False, do_resize=False, return_metadata=True
        )
        chunk_frames = len(frames)
        if features_to_host and _runs_on_cuda(frames, processor_kwargs.get("device")):
            chunk_frames = qwen3_vl_video_gpu_chunk_frames(
                num_frames=len(frames),
                source_size=tuple(frames.shape[-2:]),
                target_size=size,
                temporal_patch_size=processor_kwargs.get(
                    "temporal_patch_size", video_processor.temporal_patch_size
                ),
            )
        if chunk_frames < len(frames):
            return _process_video_to_host_in_chunks(
                video_processor,
                frames=frames,
                size=size,
                metadata=metadata,
                processor_kwargs=processor_kwargs,
                chunk_frames=chunk_frames,
                # Split only across chunks: for a video of one chunk, one call is faster.
                resize_frames=qwen3_vl_video_gpu_resize_frames(
                    source_size=tuple(frames.shape[-2:]), target_size=size
                ),
                pixel_values_dtype=pixel_values_dtype,
                retry_on_cpu=retry,
            )
        frames = resize_qwen3_vl_video_frames(
            frames, size, retry_on_cpu_after_gpu_oom=retry
        )
        return retry_on_cpu_after_gpu_oom(
            lambda: dict(
                video_processor([frames], video_metadata=[metadata], **processor_kwargs)
            ),
            lambda: dict(
                video_processor(
                    [frames],
                    video_metadata=[metadata],
                    **{**processor_kwargs, "device": "cpu"},
                )
            ),
            device=(
                _processing_device(frames, processor_kwargs.get("device"))
                if retry
                else None
            ),
            what="Qwen3-VL video processing",
        )

    def process_audio(self, audio, processor, preprocess_kwargs, **kwargs):
        output = dict(
            processor.feature_extractor([audio], **{**kwargs, **preprocess_kwargs})
        )
        output["feature_attention_mask"] = output.pop("attention_mask")
        return output

    def merge_audio_features(self, item_features: list[dict]) -> dict:
        merged = {}
        if all("input_features" in features for features in item_features):
            merged["input_features"] = torch.nn.utils.rnn.pad_sequence(
                [
                    feature.T
                    for features in item_features
                    for feature in features["input_features"]
                ],
                batch_first=True,
            ).transpose(1, 2)
        merged["feature_attention_mask"] = torch.nn.utils.rnn.pad_sequence(
            [
                mask
                for features in item_features
                for mask in features["feature_attention_mask"]
            ],
            batch_first=True,
        )
        return merged

    def build_processor_output(
        self,
        media_features: BatchFeature,
        input_ids: list[int],
        *,
        processor,
    ) -> BatchFeature:
        """Return what processor(text, media) returns, from expanded input_ids.

        Text keys follow the processor defaults, as in ProcessorMixin.__call__:
        mm_token_type_ids only when the processor returns them, and no
        video_metadata. A single unpadded request needs no attention_mask.
        """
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

    # Adapted from sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.build_input_ids_with_timestamps;
    # returns per-media expansions instead of building input_ids and offsets.
    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        image_token_id = self.mm_token_expansion_params["image_token_id"]
        video_token_id = self.mm_token_expansion_params["video_token_id"]
        audio_token_id = self.mm_token_expansion_params["audio_token_id"]
        merge_length = self.mm_token_expansion_params["spatial_merge_size"] ** 2
        image_expansions, video_expansions, audio_expansions = [], [], []
        if "image_grid_thw" in media_features:
            image_expansions = [
                [image_token_id] * (int(grid.prod()) // merge_length)
                for grid in media_features["image_grid_thw"]
            ]
        if "video_grid_thw" in media_features:
            for index, grid in enumerate(media_features["video_grid_thw"]):
                if not self.mm_token_expansion_params["frame_timestamps"]:
                    video_expansions.append(
                        [video_token_id] * (int(grid.prod()) // merge_length)
                    )
                    continue
                metadata = media_features["video_metadata"][index]
                frame_count, height, width = grid.tolist()
                timestamps = _frame_timestamps(
                    frame_indices=metadata.frames_indices,
                    fps=metadata.fps,
                    temporal_patch_size=self.mm_token_expansion_params[
                        "temporal_patch_size"
                    ],
                )
                expanded_tokens = []
                for frame_index in range(frame_count):
                    expanded_tokens.extend(
                        encode_expansion_text(
                            f"<{timestamps[frame_index]:.1f} seconds>"
                        )
                        + [self.mm_token_expansion_params["vision_start_token_id"]]
                        + [video_token_id] * (height * width // merge_length)
                        + [self.mm_token_expansion_params["vision_end_token_id"]]
                    )
                video_expansions.append(expanded_tokens)
        if "feature_attention_mask" in media_features:
            audio_token_counts = _get_feat_extract_output_lengths(
                media_features["feature_attention_mask"].sum(-1)
            )
            audio_expansions = [
                [audio_token_id] * int(token_count)
                for token_count in audio_token_counts
            ]
        mm_token_expansion_spec = {
            image_token_id: image_expansions,
            video_token_id: video_expansions,
        }
        if audio_token_id is not None:
            mm_token_expansion_spec[audio_token_id] = audio_expansions
        return mm_token_expansion_spec

    _SECOND_PER_GRID_MODEL_TYPES = frozenset(
        {"qwen2_5_vl", "paddleocr_vl", "qwen3_omni_moe"}
    )

    @property
    def uses_second_per_grid_ts(self) -> bool:
        return self.model_type in self._SECOND_PER_GRID_MODEL_TYPES

    # Adapted from the M-RoPE block of sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor._process_mm_data_uncached;
    # reads the processor output instead of precomputed M-RoPE or mm_items.
    def compute_mrope_positions(self, output):
        input_ids = torch.as_tensor(output["input_ids"], dtype=torch.long).flatten()
        image_grid_thw = output.get("image_grid_thw")
        video_grid_thw = output.get("video_grid_thw")
        second_per_grid_ts = None
        if self.uses_second_per_grid_ts:
            second_per_grid_ts = output.get("second_per_grid_ts")
            if second_per_grid_ts is None:
                second_per_grid_ts = output.get("video_second_per_grid")
        audio_feature_lengths = None
        if output.get("feature_attention_mask") is not None:
            audio_feature_lengths = output["feature_attention_mask"].sum(-1)

        mrope_result = None
        # The scheduler fallback has no mm_spans and, like legacy's, takes get_rope_index.
        if (
            video_grid_thw is None
            and second_per_grid_ts is None
            and audio_feature_lengths is None
            and "mm_spans" in output
        ):
            mrope_result = self._image_only_mrope_positions(
                input_ids, image_grid_thw, output["mm_spans"]
            )
        if mrope_result is None:
            mrope_result = get_rope_index(
                spatial_merge_size=self.mm_token_expansion_params["spatial_merge_size"],
                image_token_id=self.mm_token_expansion_params["image_token_id"],
                video_token_id=self.mm_token_expansion_params["video_token_id"],
                vision_start_token_id=self.mm_token_expansion_params[
                    "vision_start_token_id"
                ],
                model_type=self.model_type,
                tokens_per_second=self._tokens_per_second,
                input_ids=input_ids.unsqueeze(0),
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                use_audio_in_video=False,
                audio_seqlens=audio_feature_lengths,
                audio_token_id=self.mm_token_expansion_params["audio_token_id"],
                audio_start_token_id=self._audio_start_token_id,
                position_id_per_seconds=self._position_id_per_seconds,
            )
        mrope_positions, mrope_position_delta = mrope_result
        if mrope_positions.ndim == 3:
            mrope_positions = mrope_positions.squeeze(1)
        return mrope_positions, mrope_position_delta

    # Adapted from sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor._compute_image_only_mrope_positions_from_offsets;
    # spans come from the core's mm_spans, not mm_items offsets.
    def _image_only_mrope_positions(self, input_ids, image_grid_thw, mm_spans):
        """get_rope_index for image-only prompts, from each image's [start, end) span.

        Returns None when the model or the prompt layout is outside this fast path.
        """
        if image_grid_thw is None or self.model_type not in (
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
        ):
            return None
        spans = [span for media_spans in mm_spans for span in media_spans]
        if len(spans) != image_grid_thw.shape[0]:
            return None

        merge_size = self.mm_token_expansion_params["spatial_merge_size"]
        input_len = input_ids.numel()
        dtype, device = input_ids.dtype, input_ids.device
        position_segments = []
        st = 0
        next_pos = 0
        for (start, end), grid in zip(spans, image_grid_thw):
            text_len = start - st
            if text_len > 0:
                position_segments.append(
                    torch.arange(text_len, dtype=dtype, device=device)
                    .view(1, -1)
                    .expand(3, -1)
                    + next_pos
                )
                next_pos += text_len
            llm_grid_t, h, w = [int(x) for x in grid.tolist()]
            llm_grid_h, llm_grid_w = h // merge_size, w // merge_size
            if llm_grid_t * llm_grid_h * llm_grid_w != end - start:
                return None
            t_index = (
                torch.arange(llm_grid_t, dtype=dtype, device=device)
                .view(-1, 1)
                .expand(llm_grid_t, llm_grid_h * llm_grid_w)
                .reshape(-1)
            )
            h_index = (
                torch.arange(llm_grid_h, dtype=dtype, device=device)
                .view(1, -1, 1)
                .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                .reshape(-1)
            )
            w_index = (
                torch.arange(llm_grid_w, dtype=dtype, device=device)
                .view(1, 1, -1)
                .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                .reshape(-1)
            )
            position_segments.append(
                torch.stack([t_index, h_index, w_index]) + next_pos
            )
            next_pos += max(llm_grid_t, llm_grid_h, llm_grid_w)
            st = end
        if st < input_len:
            position_segments.append(
                torch.arange(input_len - st, dtype=dtype, device=device)
                .view(1, -1)
                .expand(3, -1)
                + next_pos
            )
        mrope_positions = torch.cat(position_segments, dim=1).unsqueeze(1)
        mrope_position_delta = (mrope_positions.max() + 1 - input_len).reshape(1, 1)
        return mrope_positions, mrope_position_delta


# Adapted from sglang.srt.disaggregation.encoder.preprocessor.EncoderPreprocessor._calculate_timestamps;
# keyword-only, and the caller's frame indices are not extended in place.
def _frame_timestamps(*, frame_indices, fps, temporal_patch_size):
    """Seconds per temporal patch: the mean of its first and last frame."""
    frame_indices = list(frame_indices)
    frame_indices += [frame_indices[-1]] * (-len(frame_indices) % temporal_patch_size)
    timestamps = [index / fps for index in frame_indices]
    return [
        (timestamps[start] + timestamps[start + temporal_patch_size - 1]) / 2
        for start in range(0, len(timestamps), temporal_patch_size)
    ]


def _runs_on_cuda(frames, device) -> bool:
    return frames.is_cuda or (
        device is not None and torch.device(device).type == "cuda"
    )


def _processing_device(frames, device) -> str | None:
    """Where the HF video processor runs: its `device` kwarg, else where the
    frames already are."""
    if device is not None:
        return str(device)
    return str(frames.device) if isinstance(frames, torch.Tensor) else None


def _process_video_to_host_in_chunks(
    video_processor,
    *,
    frames,
    size,
    metadata,
    processor_kwargs,
    chunk_frames,
    resize_frames,
    pixel_values_dtype,
    retry_on_cpu,
):
    """The video processor's output for all frames, at most `chunk_frames` per call.

    Each chunk is resized, processed and copied to its rows on the host; a
    chunk's copy runs while the GPU works on the next one, so the GPU holds one
    chunk's working set and the previous chunk's rows, not the video's.
    Chunks hold whole temporal patches and no step mixes frames, so unless a
    chunk falls back to the CPU the rows equal those of one call over the whole
    video; a CPU resize need not match the GPU one bit for bit.
    """
    num_frames = len(frames)
    device = frames.device if frames.is_cuda else processor_kwargs["device"]
    kwargs = processor_kwargs
    temporal_patch_size = kwargs.get(
        "temporal_patch_size", video_processor.temporal_patch_size
    )
    pixel_values = None
    grid_t = 0
    pending_copy = None
    for start, end in qwen3_vl_video_gpu_chunks(
        num_frames=num_frames,
        max_chunk_frames=chunk_frames,
        temporal_patch_size=temporal_patch_size,
    ):

        def run():
            chunk = frames[start:end]
            if device is None:
                chunk = chunk.cpu()
            return _process_video_chunk(
                video_processor,
                frames=chunk,
                size=size,
                resize_frames=resize_frames if chunk.is_cuda else None,
                metadata=metadata,
                processor_kwargs=kwargs,
                pixel_values_dtype=pixel_values_dtype,
            )

        def run_on_cpu():
            nonlocal kwargs, device
            # The rest of the video stays on the CPU too, instead of another
            # GPU attempt per chunk.
            kwargs = {**processor_kwargs, "device": "cpu"}
            device = None
            return run()

        output = retry_on_cpu_after_gpu_oom(
            run,
            run_on_cpu,
            device=str(device) if retry_on_cpu and device is not None else None,
            what="Qwen3-VL video processing",
        )
        chunk_grid_t, grid_h, grid_w = output["video_grid_thw"][0].tolist()
        chunk_values = output.pop("pixel_values_videos")
        if pixel_values is None:
            num_patches = -(-num_frames // temporal_patch_size) * grid_h * grid_w
            pixel_values = torch.empty(
                (num_patches, chunk_values.shape[1]), dtype=chunk_values.dtype
            )
        if pending_copy is not None:
            pending_copy.run()
        row = grid_t * grid_h * grid_w
        pending_copy = _ChunkHostCopy(
            values=chunk_values, out=pixel_values[row : row + len(chunk_values)]
        )
        grid_t += chunk_grid_t
        del chunk_values
    pending_copy.run()
    output["pixel_values_videos"] = pixel_values
    output["video_grid_thw"] = torch.tensor(
        [[grid_t, grid_h, grid_w]], dtype=output["video_grid_thw"].dtype
    )
    return output


class _ChunkCopyStreams(threading.local):
    def __init__(self):
        self.by_device = {}


_chunk_copy_streams = _ChunkCopyStreams()


class _ChunkHostCopy:
    """A chunk's host copy, on a side stream once the chunk's GPU work is done,
    so that the GPU work queued after it runs meanwhile."""

    def __init__(self, *, values, out):
        self._values, self._out = values, out
        self._ready = None
        if values.is_cuda:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(values.device))

    def run(self) -> None:
        if self._ready is None:
            copy_to_host(self._values, out=self._out)
            return
        streams = _chunk_copy_streams.by_device
        stream = streams.get(self._values.device)
        if stream is None:
            stream = streams[self._values.device] = torch.cuda.Stream(
                self._values.device
            )
        stream.wait_event(self._ready)
        # copy_to_host returns once the rows are on the host, so the values may
        # be freed on their own stream afterwards.
        with torch.cuda.stream(stream):
            copy_to_host(self._values, out=self._out)


def _process_video_chunk(
    video_processor,
    *,
    frames,
    size,
    resize_frames,
    metadata,
    processor_kwargs,
    pixel_values_dtype,
):
    output = dict(
        video_processor(
            [resize_qwen3_vl_video_frames(frames, size, frames_per_call=resize_frames)],
            video_metadata=[metadata],
            **processor_kwargs,
        )
    )
    values = output["pixel_values_videos"]
    # On the GPU, as the caller would cast the whole tensor before its host copy.
    if pixel_values_dtype is not None and values.dtype == torch.float32:
        output["pixel_values_videos"] = values.to(pixel_values_dtype)
    return output
