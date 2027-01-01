"""CPU parity tests for the Qwen token-space strategy; real HF processors, no weights.

One row per test: what it pins, then the test.

    helper  _frame_timestamps == HF Qwen3VLProcessor
            -> test_frame_timestamps_match_hf_qwen3_vl_processor
    startup Omni keeps the outer config once serving unwraps the thinker
            -> test_omni_strategy_keeps_model_config_after_serving_unwraps_thinker
            registry picks token-space or legacy; M-RoPE hook matches legacy
            -> test_selected_token_space_processor_keeps_the_scheduler_mrope_hook
    serving served output and core mm_spans == the legacy processor's
            -> test_serving_output_matches_legacy_processor
            quoted media tokens, once escaped, take no media slot on either route
            -> test_escaped_media_tokens_take_no_media_slot
            a processor that takes ids counts media in the ids, not the decoded text
            -> test_prompt_ids_decide_the_media_slots_of_a_processor_that_takes_ids
    image   BatchFeature == processor(text, images)
            -> test_token_space_batch_feature_matches_hf_processor
            partial expansion, offsets and shared source views
            -> test_real_images_partial_expansion_and_source_views
    video   IDs, grids and seconds per grid == HF
            -> test_real_video_features_timestamps_and_sampling_intervals
            each worker encodes timestamps with its own tokenizer
            -> test_worker_threads_encode_timestamps_with_their_own_tokenizer
            per-source preprocess_kwargs and serving views
            -> test_video_preprocess_kwargs_apply_per_item_and_keep_serving_views
            per-source frame and pixel options stay within the configured limits,
            and the configured fps or nframes wins over the item's other one
            -> test_video_preprocess_kwargs_cannot_raise_configured_limits
            a video reader's own HF options reach the HF processor (Qwen2.5, Qwen3)
            -> test_video_reader_items_keep_their_own_hf_options
    audio   feature mask and CNN chunk lengths
            -> test_omni_audio_mask_and_cnn_chunk_lengths
    video   the Qwen2 decoder keeps the legacy resize
            -> test_qwen2_video_reader_keeps_legacy_resize
            the legacy processor samples a request's videos in one job, off the event loop
            -> test_legacy_videos_preprocess_one_request_at_a_time_off_the_event_loop
            with two decode slots, a third request decodes only after the first
            request's processor call returns and drops its frames
            -> test_decode_slots_hold_back_a_third_video_until_the_first_is_processed
            a cancelled request keeps its slot until its processor call returns
            -> test_a_cancelled_request_keeps_its_slot_until_its_processor_call_returns
            Intern-S1-Pro takes no slot for precomputed videos
            -> test_interns1pro_takes_no_decode_slot_for_precomputed_videos
            Omni seconds per grid follow each video's own fps
            -> test_omni_seconds_per_grid_follow_the_item_fps
    audio   use_audio_in_video is rejected
            -> test_omni_audio_in_video_is_not_implicitly_enabled
            per-source truncation, batch padding and M-RoPE lengths
            -> test_audio_preprocess_kwargs_keep_truncation_and_batch_padding
"""

import asyncio
import functools
import re
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3OmniMoeProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
    WhisperFeatureExtractor,
)

from sglang.srt.entrypoints.openai.media_token_text import escape_media_tokens
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import base_processor
from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
from sglang.srt.multimodal.processors.interns1pro import InternS1_1ImageProcessor
from sglang.srt.multimodal.processors.qwen_vl import (
    QwenVLImageProcessor,
)
from sglang.srt.multimodal.qwen_vl_media_processing import (
    qwen_video_frame_timestamps,
)
from sglang.srt.multimodal.token_space_mm_process.expansion import (
    expand_token_placeholders,
)
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
    QwenTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.processor import (
    TokenSpaceProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

IMAGE, VIDEO, AUDIO, START, END, EOS = 101, 102, 103, 104, 105, 106
TOKEN_TEXT = {
    IMAGE: "<|image_pad|>",
    VIDEO: "<|video_pad|>",
    AUDIO: "<|audio_pad|>",
    START: "<|vision_start|>",
    END: "<|vision_end|>",
    EOS: "<|im_end|>",
}
# Cache identity: legacy keys it by artifact or by feature bytes, token space by
# feature bytes scoped by the item's grids, so the routes never compare it.
_CACHE_IDENTITY_ITEM_FIELDS = (
    "hash",
    "pad_value",
    "pad_values",
    "identity",
    "processor_fingerprint",
)


QwenTokenSpaceCore = TokenSpaceProcessor.for_strategy(QwenTokenSpaceProcessStrategy)
QwenVLTokenSpaceProcessor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
    QwenTokenSpaceProcessStrategy, QwenTokenSpaceServingSpec
)


def _process_loaded(
    processor,
    *,
    images=None,
    videos=None,
    audios=None,
    preprocess_kwargs=None,
    **kwargs,
):
    # Runs the core on already loaded media; only the loader is stubbed.
    # `preprocess_kwargs` maps "images" / "videos" / "audios" to one dict per source.
    core = processor._core
    loaded = (images or [], videos or [], audios or [])
    per_source = preprocess_kwargs or {}
    sources = [
        (
            [{"preprocess_kwargs": options} for options in per_source[name]]
            if name in per_source
            else ["media"] * len(items) or None
        )
        for name, items in zip(("images", "videos", "audios"), loaded)
    ]
    with patch.object(core, "_load_media_lists", AsyncMock(return_value=loaded)):
        return asyncio.run(core.process(*sources, **kwargs))


def _process_media(processor, **kwargs):
    # The merged media fields, before expansion.
    with patch.object(
        processor._core,
        "_build_output",
        lambda *, media_items, item_features, **_: processor._core.strategy.merge_media(
            media_items, item_features
        ),
    ):
        return _process_loaded(processor, input_ids=[], **kwargs)


def _post_process(processor, input_ids, media):
    # What the core returns for already-expanded IDs, then the serving package.
    strategy = processor._core.strategy
    spec = _expansion_spec(processor, media)
    # One entry per media, in the modality order the core lists them.
    media_items = [
        (modality,)
        for modality in (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)
        for _ in spec.get(
            strategy.mm_token_expansion_params[f"{modality.name.lower()}_token_id"],
            (),
        )
    ]
    ret = strategy.build_processor_output(
        media, input_ids, processor=processor._core._processor
    )
    ret["mm_modalities"] = [modality for (modality,) in media_items]
    ret["mm_spans"] = strategy.locate_media(input_ids, media_items, spec)
    mrope_positions, mrope_position_delta = strategy.compute_mrope_positions(ret)
    if mrope_positions is not None:
        ret["mrope_positions"] = mrope_positions
        ret["mrope_position_delta"] = mrope_position_delta
    return processor._package_output(ret)


def _expansion_spec(processor, media):
    # Resolved here, so a patched tokenizer encode is the one the spec calls.
    return processor._core.strategy.get_mm_token_expansion_spec(
        media,
        encode_expansion_text=functools.partial(
            processor._core._tokenizer.encode, add_special_tokens=False
        ),
    )


def _attach_core(processor, strategy):
    # The serving wrapper over a core that shares the fixture's processor and tokenizer.
    core = object.__new__(QwenTokenSpaceCore)
    core._processor = processor._processor
    core._tokenizer = processor._tokenizer
    core.strategy = strategy
    core.mm_processor_executor = None
    core._worker_thread_device = None
    core.FEATURE_NAMES = sorted(strategy.mm_feature_fields)
    core.keep_mm_features_on_device = False
    processor._core = core


class _VideoDecoder(VideoDecoderWrapper):
    avg_fps = 2.0

    def __init__(self, frames, fps=2.0):
        self.frames = frames
        self.avg_fps = fps
        self.close_count = 0
        self.decode_requests = []

    def __len__(self):
        return len(self.frames)

    def get_frames_as_tensor(self, indices):
        self.decode_requests.append(list(indices))
        return self.frames[indices]

    @property
    def frame_shape(self):
        return tuple(self.frames.shape[1:3])

    def close(self):
        self.close_count += 1


@contextmanager
def _ban_text_processing(processor):
    encode = processor._tokenizer.encode

    def encode_timestamp(text, **kwargs):
        if not re.fullmatch(r"<\d+\.\d seconds>", text):
            raise AssertionError(f"Only new timestamp text may be encoded: {text}")
        return encode(text, **kwargs)

    with (
        patch.object(
            type(processor._processor),
            "__call__",
            side_effect=AssertionError("No full HF processor"),
        ),
        patch.object(
            processor._tokenizer,
            "decode",
            side_effect=AssertionError("No prompt decode"),
        ),
        patch.object(processor._tokenizer, "encode", side_effect=encode_timestamp),
    ):
        yield


def _component_config(processor):
    if processor.model_type == "qwen3_omni_moe":
        return SimpleNamespace(
            model_type=processor.model_type, thinker_config=processor.hf_config
        )
    return processor.hf_config


def _make_processor(model_type="qwen3_vl"):
    processor = object.__new__(QwenVLTokenSpaceProcessor)
    processor.model_type = model_type
    processor._tokenizer = SimpleNamespace(
        eos_token="<|im_end|>",
        eos_token_id=EOS,
        convert_ids_to_tokens=lambda ids: [TOKEN_TEXT[i] for i in ids],
        decode=Mock(side_effect=AssertionError("Caller IDs must not be decoded")),
    )
    processor._processor = SimpleNamespace(tokenizer=processor._tokenizer)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor.hf_config = SimpleNamespace(
        model_type=processor.model_type,
        vision_start_token_id=START,
        vision_end_token_id=END,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        audio_token_id=AUDIO,
        vision_config=SimpleNamespace(
            spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=25
        ),
    )
    processor._disable_fast_image_processor = True
    processor._processor_fingerprint = "sha256:" + "0" * 64
    processor._serving_spec = processor._serving_spec_class(processor.hf_config)
    _attach_core(
        processor,
        QwenTokenSpaceProcessStrategy(
            _component_config(processor), processor._processor
        ),
    )
    return processor


def _make_hf_processor(processor_class, patch_size, *, model_type="qwen3_vl"):
    # This tokenizer has a real noncanonical sequence: [D, escribe] decodes to
    # Describe, whose canonical encoding is one token.
    tokens = ["[UNK]", "[PAD]", "Describe", "D", "escribe"] + [
        f"unused_{i}" for i in range(5, EOS + 1)
    ]
    for token_id, text in TOKEN_TEXT.items():
        tokens[token_id] = text
    tokens.extend([f"<{tenth / 10:.1f}" for tenth in range(100)] + ["seconds>"])
    vocab = {text: token_id for token_id, text in enumerate(tokens)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="<|im_end|>",
        additional_special_tokens=[
            text for token_id, text in TOKEN_TEXT.items() if token_id != EOS
        ],
    )
    processor = _make_processor(model_type)
    processor._tokenizer = tokenizer
    processor_kwargs = {}
    if processor_class is Qwen3OmniMoeProcessor:
        for attr, value in {
            "image_token": "<|image_pad|>",
            "video_token": "<|video_pad|>",
            "audio_token": "<|audio_pad|>",
            "vision_bos_token": "<|vision_start|>",
            "vision_eos_token": "<|vision_end|>",
            "audio_bos_token": "<|vision_start|>",
            "audio_eos_token": "<|vision_end|>",
        }.items():
            setattr(tokenizer, attr, value)
        processor_kwargs["feature_extractor"] = WhisperFeatureExtractor(
            feature_size=128
        )
    vision_kwargs = {
        "patch_size": patch_size,
        "size": {
            "shortest_edge": (4 * patch_size) ** 2,
            "longest_edge": (8 * patch_size) ** 2,
        },
    }
    processor._processor = processor_class(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(**vision_kwargs),
        video_processor=(
            Qwen3VLVideoProcessor
            if processor_class is Qwen3VLProcessor
            else Qwen2VLVideoProcessor
        )(**vision_kwargs),
        **processor_kwargs,
    )
    # The strategy resolves its tokenizer at construction, so rebuild it on the HF processor.
    _attach_core(
        processor,
        QwenTokenSpaceProcessStrategy(
            _component_config(processor), processor._processor
        ),
    )
    return processor


def _qwen3_vl_config():
    # What the legacy processor and the serving factory read from a Qwen3-VL config.
    return SimpleNamespace(
        architectures=["Qwen3VLForConditionalGeneration"],
        model_type="qwen3_vl",
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=START,
        vision_end_token_id=END,
        vision_config=SimpleNamespace(
            spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=25
        ),
        to_dict=lambda: {"model_type": "qwen3_vl"},
    )


class TestQwenTokenizedMedia(CustomTestCase):
    def setUp(self):
        # Serving hooks read the published runtime config.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    def test_frame_timestamps_match_hf_qwen3_vl_processor(self):
        """Our copy of Qwen3VLProcessor._calculate_timestamps must not drift from HF."""
        for frame_indices, fps in (
            ([0, 15, 30, 45], 30.0),
            ([0, 12, 24, 36, 48], 29.97),
            ([3], 2.0),
            (np.arange(0, 240, 7), 23.976),
        ):
            for temporal_patch_size in (1, 2, 3):
                with self.subTest(
                    frame_indices=frame_indices,
                    fps=fps,
                    temporal_patch_size=temporal_patch_size,
                ):
                    expected = Qwen3VLProcessor._calculate_timestamps(
                        None, list(frame_indices), fps, temporal_patch_size
                    )
                    actual = qwen_video_frame_timestamps(
                        frame_indices=frame_indices,
                        fps=fps,
                        temporal_patch_size=temporal_patch_size,
                    )
                    self.assertEqual(actual, expected)

    def _legacy_image_output(self, legacy_processor, images, prompt):
        return asyncio.run(
            legacy_processor.process_mm_data_async(
                image_data=images,
                input_text=prompt,
                request_obj=GenerateReqInput(text=prompt, image_data=images),
            )
        )

    def _token_space_args(self):
        return ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
            enable_token_space_processor=True,
        )

    def test_serving_output_matches_legacy_processor(self):
        """A model moved to token space must hand the scheduler the legacy output.

        Every field but the cache identity is compared exactly: final IDs, special token IDs,
        M-RoPE, and each item's modality, offsets, feature and model-specific data.
        """
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        config = _qwen3_vl_config()
        reset_context()
        self.addCleanup(reset_context)
        server_args = self._token_space_args()
        publish(server_args, role="test")
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|> " * 2
        images = [Image.new("RGB", (64, 64), (9, 99, 199)), Image.new("RGB", (64, 128))]
        legacy_processor = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(legacy_processor.shutdown)
        native = QwenVLTokenSpaceProcessor(config, server_args, hf_processor, None)
        self.addCleanup(native.shutdown)
        input_ids = hf_processor.tokenizer.encode(prompt, add_special_tokens=False)

        legacy = self._legacy_image_output(legacy_processor, images, prompt)
        served = asyncio.run(
            native.process_mm_data_async(image_data=images, input_text=input_ids)
        )
        self.assert_same_output(served, legacy)
        # Equal four-word padding alone cannot establish this property. Check
        # what the second, differently shaped image does to image A's model inputs.
        first_prompt = "Describe <|vision_start|><|image_pad|><|vision_end|> "
        first = asyncio.run(
            native.process_mm_data_async(
                image_data=images[:1],
                input_text=hf_processor.tokenizer.encode(
                    first_prompt, add_special_tokens=False
                ),
            )
        )
        self.assertTrue(
            first.has_causal_image_positions and served.has_causal_image_positions
        )
        prefix = first.mm_items[0].offsets[-1][1] + 1
        self.assertEqual(first.input_ids[:prefix], served.input_ids[:prefix])
        self.assertEqual(first.mm_items[0].offsets, served.mm_items[0].offsets)
        self.assert_tensor_bytes_equal(
            first.mm_items[0].feature, served.mm_items[0].feature
        )
        self.assert_tensor_bytes_equal(
            first.mrope_positions[..., :prefix], served.mrope_positions[..., :prefix]
        )
        # The core's spans are the legacy offsets, half-open.
        core_output = asyncio.run(native._core.process(images, input_ids=input_ids))
        self.assertEqual(
            core_output["mm_spans"],
            [
                [(start, end + 1) for start, end in item.offsets]
                for item in legacy.mm_items
            ],
        )

    def test_escaped_media_tokens_take_no_media_slot(self):
        """Text that quotes media tokens beside a real image must not be rejected.

        Goes red when a route stops naming a media token of its config, because the
        chat API then leaves that token in the caller's text.
        """
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        config = _qwen3_vl_config()
        server_args = self._token_space_args()
        reset_context()
        publish(server_args, role="test")
        slot = "<|vision_start|><|image_pad|><|vision_end|>"
        quoted = f"{slot} <|image_pad|> <|video_pad|>"
        for processor_cls in (QwenVLImageProcessor, QwenVLTokenSpaceProcessor):
            with self.subTest(processor_cls.__name__):
                processor = processor_cls(config, server_args, hf_processor, None)
                self.addCleanup(processor.shutdown)
                text = escape_media_tokens(quoted, processor.chat_text_media_tokens)
                served = self._legacy_image_output(
                    processor, [Image.new("RGB", (64, 64))], f"{text} {slot}"
                )
                self.assertEqual(len(served.mm_items), 1)
                (start, end), *rest = served.mm_items[0].offsets
                self.assertEqual(rest, [])
                self.assertEqual(served.input_ids.count(IMAGE), end - start + 1)
                self.assertNotIn(VIDEO, served.input_ids)

    def test_prompt_ids_decide_the_media_slots_of_a_processor_that_takes_ids(self):
        """Qwen4 prompt ids keep quoted media tokens as text, so the decoded prompt,
        where a quoted token looks like a slot, must not be used to count them."""

        class Qwen4VLProcessor(Qwen3VLProcessor):
            """Expands the placeholders of the ids it is given, like Qwen4's."""

            def __call__(self, *args, text=None, input_ids=None, **kwargs):
                if input_ids is None:
                    return super().__call__(*args, text=text, **kwargs)
                media = super().__call__(*args, text=[slot], **kwargs)
                pads = media["input_ids"][0].tolist().count(IMAGE)
                media["input_ids"] = torch.tensor(
                    [expand_token_placeholders(input_ids, {IMAGE: [[IMAGE] * pads]})]
                )
                return media

        slot = "<|vision_start|><|image_pad|><|vision_end|>"
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        tokenizer = hf_processor.tokenizer
        hf_processor = Qwen4VLProcessor(
            tokenizer=tokenizer,
            image_processor=hf_processor.image_processor,
            video_processor=hf_processor.video_processor,
        )
        server_args = self._token_space_args()
        reset_context()
        publish(server_args, role="test")
        config = _qwen3_vl_config()
        config.model_type = "qwen4_exp"
        processor = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(processor.shutdown)
        # As Qwen4Tokenizer encodes it: ordinary ids that decode to the marker.
        quoted_id = 5
        slot_ids = tokenizer.encode(slot, add_special_tokens=False)
        prompt_ids = [quoted_id] + slot_ids
        decode = type(tokenizer).decode

        def decode_quoted(self, ids, **kwargs):
            return decode(self, ids, **kwargs).replace("unused_5", slot)

        images = [Image.new("RGB", (64, 64))]
        with patch.object(type(tokenizer), "decode", decode_quoted):
            served = self._legacy_image_output(processor, images, prompt_ids)
            self.assertEqual(served.input_ids[0], quoted_id)
            self.assertEqual(len(served.mm_items), 1)
            # A slot in the ids without its image is still refused.
            with self.assertRaisesRegex(ValueError, "placeholders but 1 image"):
                self._legacy_image_output(processor, images, prompt_ids + slot_ids)

    def test_image_artifacts_without_a_cache_match_the_full_processor_call(self):
        """Every model type that does not opt out composes image requests from
        artifacts without a cache, never through the whole-prompt call, and equals
        its output."""
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|> " * 2
        images = [Image.new("RGB", (64, 64), (9, 99, 199)), Image.new("RGB", (64, 128))]
        for model_type, architecture in (
            ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
            ("qwen3_vl_moe", "Qwen3VLMoeForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
            ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
            ("intern_s2_preview", "InternS2PreviewForConditionalGeneration"),
            ("interns2_mobius", "InternS2MobiusForConditionalGeneration"),
            ("cosmos3_omni", "Cosmos3ForConditionalGeneration"),
        ):
            with self.subTest(model_type=model_type):
                config = _qwen3_vl_config()
                config.model_type = model_type
                config.architectures = [architecture]
                config.to_dict = functools.partial(dict, model_type=model_type)
                processor = QwenVLImageProcessor(
                    config, server_args, hf_processor, None
                )
                self.addCleanup(processor.shutdown)
                request = GenerateReqInput(text=prompt, image_data=images)

                with patch.object(
                    processor,
                    "_process_mm_data_uncached",
                    side_effect=AssertionError("took the whole-prompt path"),
                ):
                    composed = asyncio.run(
                        processor.process_mm_data_async(
                            image_data=images, input_text=prompt, request_obj=request
                        )
                    )
                full = asyncio.run(
                    processor._process_mm_data_uncached(images, prompt, request)
                )

                self.assert_same_output(composed, full)

    def test_served_pixels_travel_in_the_model_dtype_as_legacy(self):
        """Built by the server's factory, the token-space route hands the scheduler
        pixel values in the model dtype, with the legacy route's bytes."""
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        config = _qwen3_vl_config()
        server_args = self._token_space_args()
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        # a visible pre-sm80 GPU keeps fp32 pixels, so pin the branch without one
        no_cuda = patch.object(base_processor, "is_cuda", return_value=False)
        no_cuda.start()
        self.addCleanup(no_cuda.stop)
        register_token_space_models()
        native = get_mm_processor(
            config,
            server_args,
            hf_processor,
            None,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        self.addCleanup(native.shutdown)
        self.assertIsInstance(native, TokenSpaceSGLangProcessor)
        legacy_processor = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(legacy_processor.shutdown)
        legacy_processor.bind_model_dtype(torch.bfloat16)
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|> " * 2
        images = [Image.new("RGB", (64, 64), (9, 99, 199)), Image.new("RGB", (64, 128))]
        legacy = self._legacy_image_output(legacy_processor, images, prompt)
        served = asyncio.run(
            native.process_mm_data_async(
                image_data=images,
                input_text=hf_processor.tokenizer.encode(
                    prompt, add_special_tokens=False
                ),
            )
        )
        self.assertEqual(
            [item.feature.dtype for item in served.mm_items], [torch.bfloat16] * 2
        )
        self.assert_same_output(served, legacy)
        native._core.strategy.video_config = {}
        frames = torch.full((16, 3, 64, 64), 127, dtype=torch.uint8)
        video = _process_media(native, videos=[frames])
        self.assertIs(video["pixel_values_videos"].dtype, torch.bfloat16)

    def _make_image_processor(self):
        hf = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy", mm_process_config={}, mm_feature_transport="cpu"
        )
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(_qwen3_vl_config(), server_args, hf, None)
        self.addCleanup(processor.shutdown)
        return hf, processor

    def test_image_prompt_encode_leaves_the_shared_tokenizer_alone(self):
        """An image prompt is encoded in an io thread, so it must not reconfigure
        the tokenizer on which other threads set padding between their own calls."""
        hf, processor = self._make_image_processor()
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        hf.tokenizer(["Describe"], padding=True)

        prompt_ids = processor._tokenize_image_prompt(
            prompt, image_count=1, add_special_tokens=None
        )

        self.assertIsNotNone(hf.tokenizer.backend_tokenizer.padding)
        self.assertEqual(prompt_ids, hf.tokenizer.encode(prompt))

    def test_epd_image_identity_tracks_its_own_mrope_grid(self):
        _, processor = self._make_image_processor()

        prompt = [START, IMAGE, END, 2]
        rows = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        grid = torch.tensor([[1, 4, 8]])
        rotated_grid = grid[:, [0, 2, 1]]
        first = processor.get_validated_mm_data(
            prompt, {Modality.IMAGE: rows}, img_grid_thw=grid
        )
        rotated = processor.get_validated_mm_data(
            prompt, {Modality.IMAGE: rows}, img_grid_thw=rotated_grid
        )
        self.assertEqual(first.input_ids, rotated.input_ids)
        self.assertFalse(torch.equal(first.mrope_positions, rotated.mrope_positions))
        self.assertNotEqual(first.mm_items[0].cache_key, rotated.mm_items[0].cache_key)

        appended = processor.get_validated_mm_data(
            prompt + [START, VIDEO, END, 2] + prompt,
            {Modality.IMAGE: torch.cat([rows, rows]), Modality.VIDEO: rows},
            img_grid_thw=torch.cat([grid, rotated_grid]),
            video_grid_thw=grid,
        )
        torch.testing.assert_close(
            first.mrope_positions, appended.mrope_positions[:, : len(first.input_ids)]
        )
        self.assertEqual(first.mm_items[0].cache_key, appended.mm_items[0].cache_key)
        self.assertEqual(rotated.mm_items[0].cache_key, appended.mm_items[2].cache_key)

    def test_qwen4_processor_receives_input_ids(self):
        seen, b = [], _make_hf_processor(Qwen3VLProcessor, 16)._processor
        b.tokenizer.add_tokens(["<|im_", "end|>"])
        t = b.tokenizer.convert_tokens_to_ids(["<|im_", "end|>"])
        ids = [*t, START, IMAGE, END]

        def _call(slf, *a, input_ids=None, **kw):
            seen.append(list(input_ids))
            out = Qwen3VLProcessor.__call__(slf, *a, **kw)
            n = int(out["image_grid_thw"].prod()) // 4
            exp = expand_token_placeholders(list(input_ids), {IMAGE: [[IMAGE] * n]})
            return {**out, "input_ids": torch.tensor([exp], dtype=torch.long)}

        b.__class__ = type("Qwen4VLProcessor", (Qwen3VLProcessor,), {"__call__": _call})
        cfg, sa = _qwen3_vl_config(), ServerArgs(model_path="dummy")
        cfg.model_type, sa.mm_process_config = "qwen4_exp", {}
        reset_context(), publish(sa, role="test")
        proc = QwenVLImageProcessor(cfg, sa, b, None)
        self.addCleanup(lambda: (proc.shutdown(), reset_context()))
        img = [Image.new("RGB", (64, 64))]
        # Composed from artifacts by default, without the processor call; the
        # whole-prompt call is the fallback. Both keep the request's token ids.
        for process, calls in (
            (proc.process_mm_data_async, []),
            (proc._process_mm_data_uncached, [ids]),
        ):
            with self.subTest(path=process.__name__):
                seen.clear()
                r = asyncio.run(process(img, ids, GenerateReqInput()))
                offset = r.mm_items[0].offsets[0][0]
                got = (seen, r.input_ids[:3], EOS in r.input_ids, offset)
                self.assertEqual(got, (calls, ids[:3], False, 3))

    def test_legacy_videos_preprocess_one_request_at_a_time_off_the_event_loop(self):
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(
            _qwen3_vl_config(), server_args, hf_processor, None
        )
        self.addCleanup(processor.shutdown)
        processor.retry_on_cpu_after_gpu_oom = True
        lock, running, peak, threads, order = threading.Lock(), [0], [0], [], []

        def preprocess_video_sync(video, video_config, retry_on_cpu_after_gpu_oom):
            self.assertTrue(retry_on_cpu_after_gpu_oom)
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            threads.append(threading.current_thread())
            order.append(video)
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            return video, {"source": video}

        async def preprocess_two_requests():
            return await asyncio.gather(
                processor._preprocess_videos(["a", "b"]),
                processor._preprocess_videos(["c"]),
            )

        with patch(
            "sglang.srt.multimodal.processors.qwen_vl.preprocess_video_sync",
            preprocess_video_sync,
        ):
            first, second = asyncio.run(preprocess_two_requests())

        self.assertEqual(first, [("a", {"source": "a"}), ("b", {"source": "b"})])
        self.assertEqual(second, [("c", {"source": "c"})])
        self.assertEqual(peak[0], 1)
        # a request's videos are not interleaved with another request's
        self.assertIn(order, (["a", "b", "c"], ["c", "a", "b"]))
        self.assertEqual(len(set(threads)), 1)
        self.assertIsNot(threads[0], threading.main_thread())
        self.assertTrue(threads[0].name.startswith("sglang-mm-video"))

    def test_decode_slots_hold_back_a_third_video_until_the_first_is_processed(
        self,
    ):
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_decode_slots=2,
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(
            _qwen3_vl_config(), server_args, hf_processor, None
        )
        self.addCleanup(processor.shutdown)
        events, held, peak, outputs = [], [0], [0], {}
        lock = threading.Lock()

        class Released(Exception):
            pass

        def preprocess_video_sync(video, video_config, retry_on_cpu_after_gpu_oom):
            with lock:
                events.append(("decode", video))
                held[0] += 1
                peak[0] = max(peak[0], held[0])
            time.sleep(0.05)
            return video, {"source": video}

        async def load_mm_data(*, video_data, **kwargs):
            outputs[video_data[0]] = SimpleNamespace(
                videos=list(video_data), input_ids=None
            )
            return outputs[video_data[0]]

        async def process_and_combine(base_output, mm_tokens, **kwargs):
            await asyncio.sleep(0.15)
            events.append(("processed", base_output.videos[0]))
            return [], torch.tensor([1]), {}

        def after_release(mm_items):
            with lock:
                held[0] -= 1
            raise Released

        async def three_requests():
            return await asyncio.gather(
                *(
                    processor._process_mm_data_uncached(
                        [],
                        "",
                        SimpleNamespace(video_data=[video], audio_data=None, rid=video),
                    )
                    for video in ("a", "b", "c")
                ),
                return_exceptions=True,
            )

        with (
            patch(
                "sglang.srt.multimodal.processors.qwen_vl.preprocess_video_sync",
                preprocess_video_sync,
            ),
            patch.object(processor, "load_mm_data", load_mm_data),
            patch.object(
                processor, "process_and_combine_mm_data_async", process_and_combine
            ),
            patch.object(
                processor,
                "_mark_cuda_ipc_features_for_deferred_reconstruction",
                after_release,
            ),
        ):
            results = asyncio.run(three_requests())

        self.assertTrue(all(isinstance(r, Released) for r in results), results)
        self.assertEqual(peak[0], 2)
        # the second decode overlaps the first processor call; the third waits for it
        self.assertLess(events.index(("decode", "b")), events.index(("processed", "a")))
        self.assertGreater(
            events.index(("decode", "c")), events.index(("processed", "a"))
        )
        # a request drops its decoded frames before it gives up its slot
        self.assertTrue(all(o.videos is None for o in outputs.values()))

    def _legacy_processor(self, processor_cls=QwenVLImageProcessor, **server_args):
        hf_processor = _make_hf_processor(Qwen3VLProcessor, 16)._processor
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            **server_args,
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        processor = processor_cls(_qwen3_vl_config(), server_args, hf_processor, None)
        self.addCleanup(processor.shutdown)
        return processor

    def test_a_cancelled_request_keeps_its_slot_until_its_processor_call_returns(
        self,
    ):
        processor = self._legacy_processor(mm_decode_slots=1)
        workers = MultimodalProcessorExecutor(lambda: None, max_workers=2)
        self.addCleanup(workers.shutdown)
        events, outputs = [], {}
        started, release = threading.Event(), threading.Event()

        class Released(Exception):
            pass

        def preprocess_video_sync(video, video_config, retry_on_cpu_after_gpu_oom):
            events.append(("decode", video))
            return video, {"source": video}

        async def load_mm_data(*, video_data, **kwargs):
            outputs[video_data[0]] = SimpleNamespace(
                videos=list(video_data), input_ids=None
            )
            return outputs[video_data[0]]

        def processor_call(video, processor):
            if video == "a":
                started.set()
                release.wait(5)
            events.append(("processed", video))
            return [], torch.tensor([1]), {}

        async def process_and_combine(base_output, mm_tokens, **kwargs):
            # through the processor workers, as with --mm-processor-worker-num
            return await workers.run(processor_call, base_output.videos[0])

        def after_release(mm_items):
            raise Released

        def request(video):
            return processor._process_mm_data_uncached(
                [], "", SimpleNamespace(video_data=[video], audio_data=None, rid=video)
            )

        async def cancel_a_during_its_processor_call():
            a = asyncio.create_task(request("a"))
            while not started.is_set():
                await asyncio.sleep(0.005)
            b = asyncio.create_task(request("b"))
            await asyncio.sleep(0.05)
            a.cancel()
            await asyncio.sleep(0.1)
            events.append(("release", "a"))
            release.set()
            return await asyncio.gather(a, b, return_exceptions=True)

        with (
            patch(
                "sglang.srt.multimodal.processors.qwen_vl.preprocess_video_sync",
                preprocess_video_sync,
            ),
            patch.object(processor, "load_mm_data", load_mm_data),
            patch.object(
                processor, "process_and_combine_mm_data_async", process_and_combine
            ),
            patch.object(
                processor,
                "_mark_cuda_ipc_features_for_deferred_reconstruction",
                after_release,
            ),
        ):
            results = asyncio.run(cancel_a_during_its_processor_call())

        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertIsInstance(results[1], Released)
        # b decodes once a's worker returns, not once a is cancelled
        self.assertEqual(
            events,
            [
                ("decode", "a"),
                ("release", "a"),
                ("processed", "a"),
                ("decode", "b"),
                ("processed", "b"),
            ],
        )
        self.assertTrue(all(o.videos is None for o in outputs.values()))

    def test_interns1pro_takes_no_decode_slot_for_precomputed_videos(self):
        processor = self._legacy_processor(InternS1_1ImageProcessor, mm_decode_slots=1)
        precomputed = {"format": "processor_output"}
        seen = {}

        class Stop(Exception):
            pass

        async def load_mm_data(*, video_data, **kwargs):
            return SimpleNamespace(videos=list(video_data), input_ids=None)

        async def process_and_combine(base_output, mm_tokens, **kwargs):
            seen.update(
                videos=base_output.videos,
                slot_held=processor.media_decode_slots.locked(),
            )
            raise Stop

        with (
            patch.object(processor, "load_mm_data", load_mm_data),
            patch.object(processor, "_preprocess_videos", AsyncMock()) as decode,
            patch.object(
                processor, "process_and_combine_mm_data_async", process_and_combine
            ),
            self.assertRaises(Stop),
        ):
            asyncio.run(
                processor.process_mm_data_async(
                    [],
                    "",
                    SimpleNamespace(video_data=[precomputed], audio_data=None, rid="r"),
                )
            )

        decode.assert_not_called()
        self.assertEqual(seen, {"videos": [precomputed], "slot_held": False})

    def test_a_request_mixing_precomputed_and_raw_videos_decodes_the_raw_ones(self):
        """Whatever their order, the raw videos decode under one slot and the
        precomputed ones reach the processor untouched, as on the parent commit."""
        precomputed = {"format": "processor_output"}

        class Stop(Exception):
            pass

        for processor_cls in (QwenVLImageProcessor, InternS1_1ImageProcessor):
            for videos in ([precomputed, "raw"], ["raw", precomputed]):
                with self.subTest(
                    processor=processor_cls.__name__,
                    precomputed_first=videos[0] is precomputed,
                ):
                    processor = self._legacy_processor(processor_cls, mm_decode_slots=1)
                    seen = {}

                    async def load_mm_data(*, video_data, **kwargs):
                        return SimpleNamespace(videos=list(video_data), input_ids=None)

                    async def preprocess_videos(videos):
                        seen["decoded"] = list(videos)
                        seen["slot_held"] = processor.media_decode_slots.locked()
                        return [(video, None) for video in videos]

                    async def process_and_combine(base_output, mm_tokens, **kwargs):
                        seen["videos"] = base_output.videos
                        raise Stop

                    with (
                        patch.object(processor, "load_mm_data", load_mm_data),
                        patch.object(
                            processor, "_preprocess_videos", preprocess_videos
                        ),
                        patch.object(
                            processor,
                            "process_and_combine_mm_data_async",
                            process_and_combine,
                        ),
                        self.assertRaises(Stop),
                    ):
                        asyncio.run(
                            processor.process_mm_data_async(
                                [],
                                "",
                                SimpleNamespace(
                                    video_data=videos, audio_data=None, rid="r"
                                ),
                            )
                        )

                    # the whole list goes to the video thread; a precomputed item
                    # passes through preprocess_video_sync unchanged
                    self.assertEqual(seen["decoded"], videos)
                    self.assertTrue(seen["slot_held"])
                    self.assertEqual(seen["videos"], videos)
                    self.assertFalse(processor.media_decode_slots.locked())

    def assert_same_output(self, actual, expected):
        actual, expected = (msgspec.structs.asdict(o) for o in (actual, expected))
        actual_items, expected_items = actual.pop("mm_items"), expected.pop("mm_items")
        # Padded IDs are the final IDs with the cache identity's pad values.
        actual.pop("padded_input_ids"), expected.pop("padded_input_ids")
        self.assert_same_fields(actual, expected, "output")
        self.assertEqual(len(actual_items), len(expected_items))
        for index, (item, reference) in enumerate(zip(actual_items, expected_items)):
            item, reference = (msgspec.structs.asdict(i) for i in (item, reference))
            for name in _CACHE_IDENTITY_ITEM_FIELDS:
                item.pop(name), reference.pop(name)
            self.assert_same_fields(item, reference, f"mm_items[{index}]")

    def assert_same_fields(self, actual, expected, where):
        self.assertEqual(actual.keys(), expected.keys(), where)
        for name in actual:
            self.assert_same_value(actual[name], expected[name], f"{where}.{name}")

    def assert_same_value(self, actual, expected, where):
        if isinstance(expected, torch.Tensor):
            self.assertIsInstance(actual, torch.Tensor, where)
            self.assert_tensor_bytes_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assert_same_fields(actual, expected, where)
        elif isinstance(expected, (list, tuple)) and any(
            isinstance(v, torch.Tensor) for v in expected
        ):
            self.assertEqual(len(actual), len(expected), where)
            for index, (a, e) in enumerate(zip(actual, expected)):
                self.assert_same_value(a, e, f"{where}[{index}]")
        else:
            self.assertEqual(actual, expected, where)

    def assert_tensor_bytes_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            actual.contiguous().view(torch.uint8).numpy().tobytes()
            == expected.contiguous().view(torch.uint8).numpy().tobytes(),
            "Tensor bytes differ",
        )

    def test_token_space_batch_feature_matches_hf_processor(self):
        for model_type, hf_class, patch_size in (
            ("qwen2_vl", Qwen2VLProcessor, 14),
            ("qwen2_5_vl", Qwen2_5_VLProcessor, 14),
            ("qwen3_vl", Qwen3VLProcessor, 16),
            ("qwen3_5", Qwen3VLProcessor, 16),
        ):
            with self.subTest(model_type=model_type):
                processor = _make_hf_processor(
                    hf_class, patch_size, model_type=model_type
                )
                images = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 128))]
                reference = processor._processor(
                    text="<|vision_start|><|image_pad|><|vision_end|>" * 2,
                    images=images,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                with _ban_text_processing(processor):
                    batch = _process_loaded(
                        processor,
                        images=images,
                        input_ids=[START, IMAGE, END] * 2,
                        compute_mrope_positions=True,
                    )
                # Serving also asks the core for M-RoPE, and every core output locates
                # its media, neither of which HF returns; HF's all-ones attention_mask
                # carries nothing for one unpadded request.
                reference.pop("attention_mask")
                self.assertEqual(
                    set(batch),
                    set(reference)
                    | {
                        "mrope_positions",
                        "mrope_position_delta",
                        "mm_modalities",
                        "mm_spans",
                    },
                )
                for key in reference:
                    self.assert_tensor_bytes_equal(batch[key], reference[key])

    def test_real_images_partial_expansion_and_source_views(self):
        for model_type, hf_class, patch_size in (
            ("qwen2_vl", Qwen2VLProcessor, 14),
            ("qwen2_5_vl", Qwen2_5_VLProcessor, 14),
            ("qwen3_vl", Qwen3VLProcessor, 16),
            ("qwen3_5", Qwen3VLProcessor, 16),
            ("qwen3_5_moe", Qwen3VLProcessor, 16),
        ):
            with self.subTest(model_type=model_type):
                processor = _make_hf_processor(
                    hf_class, patch_size, model_type=model_type
                )
                images = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 128))]
                hf = processor._processor
                reference = hf(
                    text="<|vision_start|><|image_pad|><|vision_end|>" * 2,
                    images=images,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                original = [3, 4, EOS, EOS, START, IMAGE, END, START, IMAGE, END]
                with _ban_text_processing(processor):
                    media = _process_media(
                        processor, images=[images[0], np.asarray(images[1])]
                    )
                    expanded = expand_token_placeholders(
                        original,
                        _expansion_spec(processor, media),
                    )
                    serving = _post_process(processor, expanded, media)
                    first_end = serving.mm_items[0].offsets[0][1] + 2
                    history = expanded[:first_end]
                    partial = expand_token_placeholders(
                        history + [START, IMAGE, END],
                        _expansion_spec(processor, media),
                        len(history),
                    )
                    partial_serving = _post_process(processor, partial, media)
                self.assertEqual(
                    [expanded],
                    [original[:4] + reference["input_ids"][0].tolist()],
                )
                self.assertEqual(partial, expanded)
                self.assertEqual(
                    [item.offsets for item in partial_serving.mm_items],
                    [item.offsets for item in serving.mm_items],
                )
                torch.testing.assert_close(
                    media["pixel_values"], reference["pixel_values"]
                )
                self.assertEqual(serving.mrope_positions.shape, (3, len(expanded)))
                for item in serving.mm_items:
                    self.assertEqual(
                        item.feature.untyped_storage().data_ptr(),
                        media["pixel_values"].untyped_storage().data_ptr(),
                    )

    def _video_inputs(self, processor):
        processor._core.strategy.video_config = {
            "do_sample_frames": False,
            "fps": 2.0,
        }
        videos = [
            torch.arange(4 * 3 * 112 * 168)
            .remainder(251)
            .to(torch.uint8)
            .reshape(4, 3, 112, 168),
            torch.ones(2, 3, 64, 128, dtype=torch.uint8),
        ]
        metadata = [
            {"fps": 8.0, "total_num_frames": 8, "frames_indices": [0, 2, 4, 6]},
            {"fps": 6.0, "total_num_frames": 6, "frames_indices": [0, 3]},
        ]
        kwargs = {
            "video_metadata": metadata,
            "do_sample_frames": False,
            "return_metadata": True,
            "fps": 2.0,
        }
        return videos, metadata, kwargs

    def test_real_video_features_timestamps_and_sampling_intervals(self):
        for model_type, hf_class in (
            ("qwen2_vl", Qwen2VLProcessor),
            ("qwen2_5_vl", Qwen2_5_VLProcessor),
            ("qwen3_vl", Qwen3VLProcessor),
            ("qwen3_5", Qwen3VLProcessor),
            ("qwen4_exp", Qwen3VLProcessor),
            ("qwen3_omni_moe", Qwen3OmniMoeProcessor),
        ):
            with self.subTest(model_type=model_type):
                processor = _make_hf_processor(
                    hf_class,
                    16 if hf_class is Qwen3VLProcessor else 14,
                    model_type=model_type,
                )
                videos, metadata, kwargs = self._video_inputs(processor)
                reference = processor._processor(
                    text="<|video_pad|><|im_end|><|video_pad|>",
                    videos=videos,
                    add_special_tokens=False,
                    return_tensors="pt",
                    **kwargs,
                )
                with _ban_text_processing(processor):
                    media = _process_media(
                        processor, videos=videos, video_metadata=metadata
                    )
                    expanded = expand_token_placeholders(
                        [VIDEO, EOS, VIDEO],
                        _expansion_spec(processor, media),
                    )
                self.assertEqual(expanded, reference["input_ids"][0].tolist())
                for key in ("pixel_values_videos", "video_grid_thw"):
                    self.assert_tensor_bytes_equal(media[key], reference[key])
                for key in ("second_per_grid_ts", "video_second_per_grid"):
                    if key in reference:
                        torch.testing.assert_close(
                            torch.as_tensor(media[key]), reference[key]
                        )
                with patch.object(
                    processor._core.strategy,
                    "compute_mrope_positions",
                    return_value=(None, None),
                ):
                    serving = _post_process(processor, expanded + [EOS], media)
                if hf_class is Qwen3VLProcessor:
                    self.assertEqual(
                        [len(item.offsets) for item in serving.mm_items], [2, 1]
                    )
                else:
                    self.assertEqual(len(serving.mm_items), 1)
                    self.assertEqual(len(serving.mm_items[0].offsets), 2)
                self.assert_tensor_bytes_equal(
                    torch.cat([item.feature for item in serving.mm_items]),
                    media["pixel_values_videos"],
                )
                self.assert_tensor_bytes_equal(
                    torch.cat([item.video_grid_thw for item in serving.mm_items]),
                    media["video_grid_thw"],
                )
                for item in serving.mm_items:
                    self.assertNotIn("video_metadata", item.model_specific_data)
                    self.assertIsInstance(item.video_grid_thw, torch.Tensor)

    def test_worker_threads_encode_timestamps_with_their_own_tokenizer(self):
        """Worker threads expand video timestamps with their own tokenizer clone.

        The processor's original tokenizer is shared by every thread, and a Rust
        tokenizer raises "Already borrowed" under concurrent mutable use.
        """
        processor = _make_hf_processor(Qwen3VLProcessor, 16)
        processor._core.mm_processor_executor = MultimodalProcessorExecutor(
            lambda: processor._processor, max_workers=2
        )
        self.addCleanup(processor._core.mm_processor_executor.shutdown)
        videos, _, kwargs = self._video_inputs(processor)
        reference = processor._processor(
            text="<|video_pad|><|im_end|><|video_pad|>",
            videos=videos,
            add_special_tokens=False,
            return_tensors="pt",
            **kwargs,
        )
        original_tokenizer = processor._tokenizer
        encode = PreTrainedTokenizerFast.encode
        encode_calls = []

        def recording_encode(tokenizer, *args, **encode_kwargs):
            encode_calls.append(
                (
                    tokenizer is original_tokenizer,
                    threading.current_thread() is threading.main_thread(),
                )
            )
            return encode(tokenizer, *args, **encode_kwargs)

        with (
            patch.object(PreTrainedTokenizerFast, "encode", recording_encode),
            patch.object(
                processor._core.strategy,
                "compute_mrope_positions",
                return_value=(None, None),
            ),
        ):
            output = _process_loaded(
                processor,
                videos=videos,
                input_ids=[VIDEO, EOS, VIDEO],
                video_metadata=kwargs["video_metadata"],
            )
        self.assertEqual(
            output["input_ids"][0].tolist(), reference["input_ids"][0].tolist()
        )
        self.assertTrue(encode_calls)
        self.assertEqual(set(encode_calls), {(False, False)})

    def test_video_preprocess_kwargs_apply_per_item_and_keep_serving_views(self):
        processor = _make_hf_processor(Qwen3VLProcessor, 16)
        strategy = processor._core.strategy
        videos = [
            torch.full((frames, 3, 64, 64), value, dtype=torch.uint8)
            for frames, value in ((2, 31), (4, 127), (2, 223))
        ]
        references = [
            strategy.process_item(
                Modality.VIDEO,
                video,
                processor._processor,
                {},
                do_resize=False,
                do_sample_frames=False,
                do_normalize=normalize,
                return_tensors="pt",
            )
            for video, normalize in zip(videos, (True, False, True))
        ]
        strategy.video_config = {"do_resize": False, "do_sample_frames": False}
        media_features = _process_media(
            processor,
            videos=videos,
            preprocess_kwargs={
                "videos": [{"do_normalize": value} for value in (True, False, True)]
            },
        )
        for name in ("pixel_values_videos", "video_grid_thw"):
            self.assert_tensor_bytes_equal(
                media_features[name],
                torch.cat([source[name] for source in references]),
            )
        expanded = expand_token_placeholders(
            [VIDEO, EOS, VIDEO, EOS, VIDEO],
            _expansion_spec(processor, media_features),
        )
        with patch.object(
            processor._core.strategy,
            "compute_mrope_positions",
            return_value=(None, None),
        ):
            serving = _post_process(processor, expanded, media_features)
        self.assertEqual([len(item.offsets) for item in serving.mm_items], [1, 2, 1])
        for item, source in zip(serving.mm_items, references):
            self.assert_tensor_bytes_equal(item.feature, source["pixel_values_videos"])
            self.assert_tensor_bytes_equal(
                item.video_grid_thw, source["video_grid_thw"]
            )
            self.assertEqual(
                item.feature.untyped_storage().data_ptr(),
                media_features["pixel_values_videos"].untyped_storage().data_ptr(),
            )

    def test_video_url_options_of_other_models_do_not_reach_hf(self):
        video_data = []
        process_content_for_template_format(
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": "video.mp4",
                            "max_frames": 4,
                            "max_dynamic_patch": 2,
                            "max_tokens_per_frame": 64,
                            "max_image_tokens": 128,
                        },
                    }
                ],
            },
            "openai",
            [],
            video_data,
            [],
            [],
        )
        frames = (
            torch.arange(8 * 64 * 64 * 3)
            .remainder(251)
            .to(torch.uint8)
            .reshape(8, 64, 64, 3)
        )
        for processor_class, patch_size, model_type in (
            (Qwen2_5_VLProcessor, 14, "qwen2_5_vl"),
            (Qwen3VLProcessor, 16, "qwen3_vl"),
        ):
            with self.subTest(model_type=model_type):
                processor = _make_hf_processor(
                    processor_class, patch_size, model_type=model_type
                )
                processor._core.strategy.video_config = {"fps": 8.0}
                decoder = _VideoDecoder(frames, fps=8)
                from_request = _process_media(
                    processor,
                    videos=[decoder],
                    preprocess_kwargs={"videos": [video_data[0].preprocess_kwargs]},
                )
                qwen_options_only = _process_media(
                    processor,
                    videos=[_VideoDecoder(frames, fps=8)],
                    preprocess_kwargs={"videos": [{"max_frames": 4}]},
                )
                self.assertEqual(len(decoder.decode_requests[0]), 4)
                for key in ("pixel_values_videos", "video_grid_thw"):
                    self.assert_tensor_bytes_equal(
                        from_request[key], qwen_options_only[key]
                    )

    def test_frame_tensor_items_keep_their_own_qwen_options(self):
        for processor_class, patch_size, model_type, frames, item_options in (
            (
                Qwen2_5_VLProcessor,
                14,
                "qwen2_5_vl",
                torch.full((4, 3, 112, 112), 127, dtype=torch.uint8),
                {"max_pixels": 56 * 56},
            ),
            (
                Qwen3VLProcessor,
                16,
                "qwen3_vl",
                torch.full((16, 3, 64, 64), 127, dtype=torch.uint8),
                {"fps": 12.0},
            ),
        ):
            with self.subTest(model_type=model_type):
                processor = _make_hf_processor(
                    processor_class, patch_size, model_type=model_type
                )
                strategy = processor._core.strategy
                strategy.video_config = {}
                default = _process_media(processor, videos=[frames])
                per_item = _process_media(
                    processor,
                    videos=[frames],
                    preprocess_kwargs={"videos": [item_options]},
                )
                strategy.video_config = dict(item_options)
                configured = _process_media(processor, videos=[frames])
                for key in ("pixel_values_videos", "video_grid_thw"):
                    self.assert_tensor_bytes_equal(per_item[key], configured[key])
                self.assertNotEqual(
                    per_item["video_grid_thw"].tolist(),
                    default["video_grid_thw"].tolist(),
                )

    def test_scheduler_mrope_fallback_rebuilds_omni_audio_lengths(self):
        processor = _make_hf_processor(
            Qwen3OmniMoeProcessor, 16, model_type="qwen3_omni_moe"
        )
        strategy = processor._core.strategy
        strategy.audio_config = {"return_attention_mask": True, "truncation": False}
        audios = [np.zeros(3200, dtype=np.float32), np.zeros(19200, dtype=np.float32)]
        with _ban_text_processing(processor):
            media = _process_media(processor, audios=audios)
            expanded = expand_token_placeholders(
                [AUDIO, EOS, AUDIO], _expansion_spec(processor, media)
            )
        with patch.object(
            strategy, "compute_mrope_positions", return_value=(None, None)
        ) as compute_mrope_positions:
            serving = _post_process(processor, expanded, media)
            processor.compute_mrope_positions(expanded, serving.mm_items)
        rebuilt = compute_mrope_positions.call_args.args[0]
        self.assertNotIn("input_features", rebuilt)
        self.assert_tensor_bytes_equal(
            rebuilt["feature_attention_mask"], media["feature_attention_mask"]
        )

    def test_omni_seconds_per_grid_follow_the_item_fps(self):
        """A video_url fps sets both the frames sampled and the M-RoPE seconds per grid.

        Two 4 s videos at 8 fps (32 frames), temporal_patch_size 2:
            fps 4 from the item  -> 16 frames, 2 / 4.0 = 0.5 s per grid
            no fps anywhere      ->  8 frames (sampled at 2 fps),
                                     2 / 1.0 = 2.0 s per grid, as HF Omni
        """
        processor = _make_hf_processor(
            Qwen3OmniMoeProcessor, 16, model_type="qwen3_omni_moe"
        )
        frames = torch.zeros(32, 64, 64, 3, dtype=torch.uint8)
        decoders = [_VideoDecoder(frames, fps=8), _VideoDecoder(frames, fps=8)]
        output = _process_media(
            processor,
            videos=decoders,
            preprocess_kwargs={"videos": [{"fps": 4.0}, {}]},
        )
        self.assertEqual(
            [len(decoder.decode_requests[0]) for decoder in decoders], [16, 8]
        )
        self.assertEqual(output["video_second_per_grid"].tolist(), [0.5, 2.0])

    def test_omni_videos_with_equal_frames_but_different_fps_hash_apart(self):
        """Equal frames at different seconds per grid must not share a KV cache key.

        Their M-RoPE positions differ, temporal_patch_size 2:
            4 s at 8 fps, item fps 4 -> 16 frames, 2 / 4.0 = 0.5 s per grid
            2 s at 8 fps, item fps 8 -> 16 frames, 2 / 8.0 = 0.25 s per grid
        """
        processor = _make_hf_processor(
            Qwen3OmniMoeProcessor, 16, model_type="qwen3_omni_moe"
        )
        items = []
        for num_frames, fps in ((32, 4.0), (16, 8.0)):
            frames = torch.zeros(num_frames, 64, 64, 3, dtype=torch.uint8)
            media = _process_media(
                processor,
                videos=[_VideoDecoder(frames, fps=8)],
                preprocess_kwargs={"videos": [{"fps": fps}]},
            )
            expanded = expand_token_placeholders(
                [VIDEO], _expansion_spec(processor, media)
            )
            with patch.object(
                processor._core.strategy,
                "compute_mrope_positions",
                return_value=(None, None),
            ):
                items.append(_post_process(processor, expanded, media).mm_items[0])
        self.assert_tensor_bytes_equal(items[0].feature, items[1].feature)
        self.assertEqual(
            items[0].video_grid_thw.tolist(), items[1].video_grid_thw.tolist()
        )
        self.assertNotEqual(items[0].hash, items[1].hash)

    def test_omni_audio_in_video_is_not_implicitly_enabled(self):
        processor = _make_hf_processor(
            Qwen3OmniMoeProcessor, 16, model_type="qwen3_omni_moe"
        )
        processor._core.strategy.video_config = {"use_audio_in_video": True}
        with self.assertRaisesRegex(ValueError, "use_audio_in_video"):
            _process_media(processor, videos=[object()])
        processor._core.strategy.video_config = {}
        with self.assertRaisesRegex(ValueError, "use_audio_in_video"):
            _process_media(
                processor,
                videos=[object()],
                preprocess_kwargs={"videos": [{"use_audio_in_video": True}]},
            )


if __name__ == "__main__":
    unittest.main()
