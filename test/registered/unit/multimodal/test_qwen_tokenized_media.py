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
from array import array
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

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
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
from sglang.srt.sampling.sampling_params import SamplingParams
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

    def test_legacy_omni_video_first_processor_output_binds_timing_and_isolates_external_mrope(
        self,
    ):
        omni_holder = _make_hf_processor(
            Qwen3OmniMoeProcessor, 16, model_type="qwen3_omni_moe"
        )
        hf_processor = omni_holder._processor
        omni_holder._core.strategy._position_id_per_seconds = 25
        omni_holder._core.strategy._audio_start_token_id = EOS + 1
        thinker_config = SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"],
            model_type="qwen3_omni_moe",
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            audio_token_id=AUDIO,
            audio_start_token_id=EOS + 1,
            vision_start_token_id=START,
            vision_end_token_id=END,
            position_id_per_seconds=25,
            vision_config=SimpleNamespace(
                spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=25
            ),
            to_dict=lambda: {"model_type": "qwen3_omni_moe"},
        )
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        legacy = QwenVLImageProcessor(
            SimpleNamespace(model_type="qwen3_omni_moe", thinker_config=thinker_config),
            server_args,
            hf_processor,
            None,
        )
        self.addCleanup(legacy.shutdown)

        input_ids = (
            [10] * 16
            + [START]
            + [VIDEO] * 8
            + [END]
            + [11] * 8
            + [START]
            + [IMAGE] * 4
            + [END]
        )
        video_pixels = torch.ones((32, 16), dtype=torch.float32)
        video_grid, image_grid = torch.tensor([[2, 4, 4]]), torch.tensor([[1, 4, 4]])

        def run_request(
            image_val,
            sec_per_grid,
            *,
            combined=False,
            external_mrope=None,
            external_len=None,
            img_extra=None,
            omit_video_timing=False,
        ):
            img_dict = {
                "format": "processor_output",
                "pixel_values": torch.full((16, 16), image_val, dtype=torch.float32),
                "image_grid_thw": image_grid,
                **(img_extra or {}),
            }
            vid_fields = {
                "pixel_values_videos": video_pixels,
                "video_grid_thw": video_grid,
            }
            if not omit_video_timing:
                vid_fields["video_second_per_grid"] = torch.tensor(
                    [sec_per_grid], dtype=torch.float32
                )
            if external_mrope is not None:
                pos_len = len(input_ids) if external_len is None else external_len
                vid_fields["mrope_positions"] = torch.full(
                    (3, pos_len), external_mrope, dtype=torch.long
                )
                vid_fields["mrope_position_delta"] = torch.tensor(
                    [[0]], dtype=torch.long
                )
            if combined:
                img_data, vid_data = [{**img_dict, **vid_fields}], None
            else:
                img_data, vid_data = (
                    [img_dict],
                    [{"format": "processor_output", **vid_fields}],
                )
            output = asyncio.run(
                legacy.process_mm_data_async(
                    image_data=img_data,
                    input_text=input_ids,
                    request_obj=GenerateReqInput(
                        input_ids=input_ids, image_data=img_data, video_data=vid_data
                    ),
                )
            )
            legacy.finalize_cache_identities(output)
            req = Req(
                "r",
                None,
                array("q", output.padded_input_ids),
                SamplingParams(),
                cache_salt="tenant",
            )
            req.extend_image_inputs(
                MultimodalInputs.from_processor_output(output), cache_page_size=16
            )
            return output, req

        for combined in (False, True):
            with self.subTest(combined=combined):
                out_a, req_a = run_request(1.0, 0.5, combined=combined)
                out_b, req_b = run_request(2.0, 2.0, combined=combined)
                _, req_same_timing = run_request(3.0, 0.5, combined=combined)

                self.assertEqual(
                    [i.modality for i in out_a.mm_items],
                    [Modality.IMAGE, Modality.VIDEO],
                )
                self.assertFalse(
                    torch.equal(out_a.mrope_positions, out_b.mrope_positions)
                )
                self.assertEqual(
                    (req_a.cache_salt, req_b.cache_salt), ("tenant", "tenant")
                )
                self.assertEqual(
                    list(req_a.origin_input_ids[:17]), list(req_b.origin_input_ids[:17])
                )
                self.assertNotEqual(
                    req_a.origin_input_ids[17], req_b.origin_input_ids[17]
                )
                self.assertEqual(
                    list(req_a.origin_input_ids[:34]),
                    list(req_same_timing.origin_input_ids[:34]),
                )

                # Scheduler fallback reconstructs identical M-RoPE from sentinel-padded IDs on both legacy and token-space processors.
                for proc in (legacy, omni_holder):
                    sched_req = Req(
                        "s",
                        None,
                        array("q", req_a.origin_input_ids),
                        SamplingParams(),
                    )
                    sched_mm = MultimodalInputs.from_processor_output(out_a)
                    sched_mm.mrope_positions = None
                    sched_mm.mrope_position_delta = None
                    sched_req.extend_image_inputs(sched_mm, cache_page_size=16)
                    Scheduler._maybe_compute_mrope_positions(
                        SimpleNamespace(_mm_processor=proc), sched_req
                    )
                    self.assertTrue(
                        torch.equal(
                            sched_req.multimodal_inputs.mrope_positions,
                            out_a.mrope_positions,
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            sched_req.multimodal_inputs.mrope_position_delta,
                            out_a.mrope_position_delta,
                        )
                    )

                ext_1, req_ext_1 = run_request(
                    1.0, 0.5, combined=combined, external_mrope=7
                )
                _, req_ext_other_img = run_request(
                    2.0, 0.5, combined=combined, external_mrope=7
                )
                _, req_ext_other_pos = run_request(
                    1.0, 0.5, combined=combined, external_mrope=9
                )
                _, req_ext_repeat = run_request(
                    1.0, 0.5, combined=combined, external_mrope=7
                )
                self.assertFalse(ext_1.has_causal_image_positions)
                self.assertTrue(ext_1.has_independent_positions)
                self.assertTrue(req_ext_1.cache_salt.startswith("sglang-mm-v1:"))
                self.assertNotEqual(req_ext_1.cache_salt, req_ext_other_img.cache_salt)
                self.assertNotEqual(req_ext_1.cache_salt, req_ext_other_pos.cache_salt)
                self.assertEqual(req_ext_1.cache_salt, req_ext_repeat.cache_salt)

        # Split-record ownership (both unlabelled and explicit modality="image"):
        # conflicting video timing or grid on the image record is ignored, while a sole timing
        # on the image record moves to the video item before canonical identity hashing.
        out_clean, req_clean = run_request(1.0, 0.5)
        for extra_mod in ({}, {"modality": "image"}):
            with self.subTest(img_record_modality=extra_mod):
                out_rogue, _ = run_request(
                    1.0,
                    0.5,
                    img_extra={
                        **extra_mod,
                        "video_second_per_grid": torch.tensor(
                            [9.0], dtype=torch.float32
                        ),
                        "video_grid_thw": torch.tensor([[2, 2, 8]]),
                    },
                )
                self.assertEqual(len(out_rogue.mm_items), 2)
                self.assertTrue(
                    torch.equal(out_rogue.mrope_positions, out_clean.mrope_positions)
                )

                out_sole_05, req_sole_05 = run_request(
                    1.0,
                    0.5,
                    omit_video_timing=True,
                    img_extra={
                        **extra_mod,
                        "video_second_per_grid": torch.tensor(
                            [0.5], dtype=torch.float32
                        ),
                    },
                )
                out_sole_20, req_sole_20 = run_request(
                    2.0,
                    2.0,
                    omit_video_timing=True,
                    img_extra={
                        **extra_mod,
                        "video_second_per_grid": torch.tensor(
                            [2.0], dtype=torch.float32
                        ),
                    },
                )
                self.assertEqual(len(out_sole_05.mm_items), 2)
                self.assertTrue(
                    torch.equal(out_sole_05.mrope_positions, out_clean.mrope_positions)
                )
                self.assertEqual(
                    list(req_sole_05.origin_input_ids[:34]),
                    list(req_clean.origin_input_ids[:34]),
                )
                self.assertFalse(
                    torch.equal(
                        out_sole_05.mrope_positions, out_sole_20.mrope_positions
                    )
                )
                self.assertNotEqual(
                    req_sole_05.origin_input_ids[17], req_sole_20.origin_input_ids[17]
                )

        out_partial_pos, req_partial_pos = run_request(
            1.0, 0.5, external_mrope=7, external_len=5
        )
        self.assertFalse(out_partial_pos.has_independent_positions)
        self.assertTrue(out_partial_pos.has_causal_image_positions)
        self.assertTrue(
            torch.equal(out_partial_pos.mrope_positions, out_clean.mrope_positions)
        )
        self.assertEqual(req_partial_pos.cache_salt, "tenant")

        # Vision + two separately expanded audio clips through both processors' scheduler fallback.
        audio_ids = (
            [10] * 4
            + [START]
            + [IMAGE] * 4
            + [END]
            + [EOS + 1]
            + [AUDIO] * 2
            + [END]
            + [EOS + 1]
            + [AUDIO] * 4
            + [END]
        )
        audio_img = [
            {
                "format": "processor_output",
                "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                "image_grid_thw": image_grid,
            }
        ]
        audio_clips = [
            {
                "format": "processor_output",
                "input_features": torch.ones((2, 128, 26), dtype=torch.float32),
                "feature_attention_mask": torch.tensor(
                    [[1] * 10 + [0] * 16, [1] * 26], dtype=torch.long
                ),
            }
        ]
        audio_out = asyncio.run(
            legacy.process_mm_data_async(
                image_data=audio_img,
                input_text=audio_ids,
                request_obj=GenerateReqInput(
                    input_ids=audio_ids, image_data=audio_img, audio_data=audio_clips
                ),
            )
        )
        legacy.finalize_cache_identities(audio_out)
        self.assertEqual(sum(i.is_audio() for i in audio_out.mm_items), 2)
        for proc in (legacy, omni_holder):
            sched_audio_req = Req(
                "sa",
                None,
                array("q", audio_out.padded_input_ids),
                SamplingParams(),
            )
            sched_audio_mm = MultimodalInputs.from_processor_output(audio_out)
            sched_audio_mm.mrope_positions = None
            sched_audio_mm.mrope_position_delta = None
            sched_audio_req.extend_image_inputs(sched_audio_mm, cache_page_size=16)
            Scheduler._maybe_compute_mrope_positions(
                SimpleNamespace(_mm_processor=proc), sched_audio_req
            )
            self.assertTrue(
                torch.equal(
                    sched_audio_req.multimodal_inputs.mrope_positions,
                    audio_out.mrope_positions,
                )
            )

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

    def test_qwen3_vl_two_frame_video_with_single_timing_computes_mrope(self):
        token_space = _make_hf_processor(Qwen3VLProcessor, 16)
        hf_processor = token_space._processor
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        legacy = QwenVLImageProcessor(
            _qwen3_vl_config(), server_args, hf_processor, None
        )
        self.addCleanup(legacy.shutdown)

        input_ids = (
            [10, START]
            + [IMAGE] * 4
            + [END, START]
            + [VIDEO] * 4
            + [END, START]
            + [VIDEO] * 4
            + [END]
        )
        image_data = [
            {
                "format": "processor_output",
                "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
            }
        ]
        video_base = {
            "format": "processor_output",
            "pixel_values_videos": torch.ones((32, 16), dtype=torch.float32),
            "video_grid_thw": torch.tensor([[2, 4, 4]]),
        }
        video_timed = [{**video_base, "video_second_per_grid": torch.tensor([0.5])}]
        out_timed = asyncio.run(
            legacy.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids, image_data=image_data, video_data=video_timed
                ),
            )
        )
        out_plain = asyncio.run(
            legacy.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids, image_data=image_data, video_data=[video_base]
                ),
            )
        )
        self.assertTrue(
            torch.equal(out_timed.mrope_positions, out_plain.mrope_positions)
        )
        for proc in (legacy, token_space):
            recomputed, _ = proc.compute_mrope_positions(
                out_timed.padded_input_ids, out_timed.mm_items
            )
            self.assertTrue(torch.equal(recomputed, out_plain.mrope_positions))
        direct_pos, _ = get_rope_index(
            spatial_merge_size=2,
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            vision_start_token_id=START,
            model_type="qwen3_vl",
            input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
            image_grid_thw=torch.tensor([[1, 4, 4]]),
            video_grid_thw=torch.tensor([[2, 4, 4]]),
            second_per_grid_ts=torch.tensor([0.5]),
        )
        self.assertTrue(torch.equal(direct_pos.squeeze(1), out_plain.mrope_positions))

    def test_image_record_with_offsets_and_video_timing_keeps_explicit_span(self):
        hf_processor = _make_hf_processor(
            Qwen2_5_VLProcessor, 14, model_type="qwen2_5_vl"
        )._processor
        config = SimpleNamespace(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            model_type="qwen2_5_vl",
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            vision_start_token_id=START,
            vision_end_token_id=END,
            vision_config=SimpleNamespace(
                spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=2
            ),
            to_dict=lambda: {"model_type": "qwen2_5_vl"},
        )
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        legacy = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(legacy.shutdown)

        # Index 7 is a literal image-pad token outside the declared [(2, 5)] image span.
        input_ids = (
            [10, START] + [IMAGE] * 4 + [END, IMAGE, START] + [VIDEO] * 8 + [END]
        )
        image_data = [
            {
                "format": "processor_output",
                "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
                "offsets": [(2, 5)],
                "video_second_per_grid": torch.tensor([0.5], dtype=torch.float32),
            }
        ]
        video_data = [
            {
                "format": "processor_output",
                "pixel_values_videos": torch.ones((32, 16), dtype=torch.float32),
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
            }
        ]
        out = asyncio.run(
            legacy.process_mm_data_async(
                image_data=image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids, image_data=image_data, video_data=video_data
                ),
            )
        )
        image_item = next(item for item in out.mm_items if item.is_image())
        video_item = next(item for item in out.mm_items if item.is_video())
        self.assertEqual(image_item.offsets, [(2, 5)])
        self.assertEqual(out.padded_input_ids[7], IMAGE)
        self.assertTrue(
            torch.equal(
                torch.as_tensor(
                    video_item.model_specific_data["video_second_per_grid"]
                ),
                torch.tensor([0.5], dtype=torch.float32),
            )
        )

        img_only_ids = [10, START] + [IMAGE] * 4 + [END, IMAGE]
        out_img_only = asyncio.run(
            legacy.process_mm_data_async(
                image_data=image_data,
                input_text=img_only_ids,
                request_obj=GenerateReqInput(
                    input_ids=img_only_ids, image_data=image_data
                ),
            )
        )
        self.assertEqual(len(out_img_only.mm_items), 1)
        self.assertEqual(out_img_only.mm_items[0].offsets, [(2, 5)])
        self.assertEqual(out_img_only.padded_input_ids[7], IMAGE)

    def test_reconciled_timing_invalidates_stale_identity_and_unbound_grid_isolates_namespace(
        self,
    ):
        hf_processor = _make_hf_processor(
            Qwen2_5_VLProcessor, 14, model_type="qwen2_5_vl"
        )._processor
        config = SimpleNamespace(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            model_type="qwen2_5_vl",
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            vision_start_token_id=START,
            vision_end_token_id=END,
            vision_config=SimpleNamespace(
                spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=2
            ),
            to_dict=lambda: {"model_type": "qwen2_5_vl"},
        )
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        legacy = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(legacy.shutdown)

        # Negative caller hash freezes identity in __post_init__ before reconciliation;
        # merging video_second_per_grid must invalidate that stale identity without losing hash.
        single_ids = [10, START] + [IMAGE] * 4 + [END, START] + [VIDEO] * 8 + [END]
        video_emb = torch.ones((8, 16), dtype=torch.float32)

        def run_neg_hash(sec_per_grid):
            img_data = [
                {
                    "format": "processor_output",
                    "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    "video_second_per_grid": torch.tensor(
                        [sec_per_grid], dtype=torch.float32
                    ),
                }
            ]
            vid_data = [
                {
                    "format": "precomputed_embedding",
                    "feature": video_emb,
                    "video_grid_thw": torch.tensor([[2, 4, 4]]),
                    "hash": -2,
                }
            ]
            out = asyncio.run(
                legacy.process_mm_data_async(
                    image_data=img_data,
                    input_text=single_ids,
                    request_obj=GenerateReqInput(
                        input_ids=single_ids, image_data=img_data, video_data=vid_data
                    ),
                )
            )
            legacy.finalize_cache_identities(out)
            return out

        out_a, out_b = run_neg_hash(0.5), run_neg_hash(2.0)
        vid_a = next(i for i in out_a.mm_items if i.is_video())
        vid_b = next(i for i in out_b.mm_items if i.is_video())
        self.assertFalse(torch.equal(out_a.mrope_positions, out_b.mrope_positions))
        self.assertNotEqual(vid_a.identity, vid_b.identity)
        self.assertEqual(vid_a.hash, vid_b.hash)
        self.assertIsNotNone(vid_a.hash)
        self.assertNotEqual(out_a.padded_input_ids, out_b.padded_input_ids)

        # Unbound video_grid_thw on image record across 2 precomputed videos (same token
        # count, different H/W M-RoPE) must isolate requests via has_independent_positions.
        two_vid_ids = (
            [10, START]
            + [IMAGE] * 4
            + [END, START]
            + [VIDEO] * 8
            + [END, START]
            + [VIDEO] * 8
            + [END]
        )

        def run_unbound_grid(grid):
            img_data = [
                {
                    "format": "processor_output",
                    "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    "video_grid_thw": grid,
                }
            ]
            vid_data = [
                {
                    "format": "precomputed_embedding",
                    "feature": video_emb,
                    "offsets": [(8, 15)],
                }
            ]
            # Second video item carried via a separate slot keeps len(video_items) == 2
            # so video_grid_thw on image_data[0] cannot merge and hits the unbound ret fallback.
            extra_vid_data = [
                {
                    "format": "processor_output",
                    "modality": "video",
                    "pixel_values_videos": torch.ones((32, 16), dtype=torch.float32),
                    "offsets": [(18, 25)],
                }
            ]
            out = asyncio.run(
                legacy.process_mm_data_async(
                    image_data=img_data,
                    input_text=two_vid_ids,
                    request_obj=GenerateReqInput(
                        input_ids=two_vid_ids,
                        image_data=img_data,
                        video_data=vid_data,
                        audio_data=extra_vid_data,
                    ),
                )
            )
            legacy.finalize_cache_identities(out)
            req = Req(
                "r",
                None,
                array("q", out.padded_input_ids),
                SamplingParams(),
                cache_salt="tenant",
            )
            req.extend_image_inputs(
                MultimodalInputs.from_processor_output(out), cache_page_size=16
            )
            return out, req

        out_g1, req_g1 = run_unbound_grid(torch.tensor([[2, 4, 4], [2, 4, 4]]))
        out_g2, req_g2 = run_unbound_grid(torch.tensor([[2, 2, 8], [2, 2, 8]]))
        self.assertTrue(out_g1.has_independent_positions)
        self.assertFalse(out_g1.has_causal_image_positions)
        self.assertFalse(torch.equal(out_g1.mrope_positions, out_g2.mrope_positions))
        self.assertTrue(req_g1.cache_salt.startswith("sglang-mm-v1:"))
        self.assertNotEqual(req_g1.cache_salt, req_g2.cache_salt)

        # Orphan video_grid_thw on an image-only request must be ignored, not fed to M-RoPE.
        img_only_ids = [10, START] + [IMAGE] * 4 + [END]
        img_only_stray = [
            {
                "format": "processor_output",
                "pixel_values": torch.ones((16, 16), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
            }
        ]
        out_stray = asyncio.run(
            legacy.process_mm_data_async(
                image_data=img_only_stray,
                input_text=img_only_ids,
                request_obj=GenerateReqInput(
                    input_ids=img_only_ids, image_data=img_only_stray
                ),
            )
        )
        self.assertFalse(out_stray.has_independent_positions)
        self.assertTrue(out_stray.has_causal_image_positions)

    def test_image_labeled_timing_only_stub_routes_to_video_and_preserves_float64(self):
        token_space = _make_hf_processor(
            Qwen2_5_VLProcessor, 14, model_type="qwen2_5_vl"
        )
        hf_processor = token_space._processor
        config = SimpleNamespace(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            model_type="qwen2_5_vl",
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            vision_start_token_id=START,
            vision_end_token_id=END,
            vision_config=SimpleNamespace(
                spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=25
            ),
            to_dict=lambda: {"model_type": "qwen2_5_vl"},
        )
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        legacy = QwenVLImageProcessor(config, server_args, hf_processor, None)
        self.addCleanup(legacy.shutdown)

        input_ids = [10, START] + [VIDEO] * 8 + [END]
        video_data = [
            {
                "format": "processor_output",
                "pixel_values_videos": torch.ones((32, 16), dtype=torch.float32),
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
            }
        ]
        # Image-labeled timing-only record with no image payload must route timing
        # to the sole video before dropping the stub.
        stub_image_data = [
            {
                "format": "processor_output",
                "modality": "image",
                "video_second_per_grid": 0.5,
            }
        ]
        out_stub = asyncio.run(
            legacy.process_mm_data_async(
                image_data=stub_image_data,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids,
                    image_data=stub_image_data,
                    video_data=video_data,
                ),
            )
        )
        self.assertEqual(len(out_stub.mm_items), 1)
        self.assertTrue(out_stub.mm_items[0].is_video())
        self.assertEqual(
            out_stub.mm_items[0].model_specific_data["video_second_per_grid"], 0.5
        )
        # First temporal cell is at t=2; second cell at 0.5 * 25 = 12 -> t=14 (not 27).
        self.assertEqual(int(out_stub.mrope_positions[0, 6]), 14)

        # Supplied float64 timing 0.99999999 must not round to 1.0 (24 vs 25 at 25 tok/s).
        f64_stub = [
            {
                "format": "processor_output",
                "modality": "image",
                "video_second_per_grid": torch.tensor(
                    [0.99999999], dtype=torch.float64
                ),
            }
        ]
        out_f64 = asyncio.run(
            legacy.process_mm_data_async(
                image_data=f64_stub,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids,
                    image_data=f64_stub,
                    video_data=video_data,
                ),
            )
        )
        self.assertEqual(int(out_f64.mrope_positions[0, 6]), 26)

        # Scheduler fallback must agree between legacy and token-space across plain
        # Python lists ([0.58] -> float32, cell 2 = 29), np.float64 scalars (which
        # share structured_digest's float tag with Python float), Python ints
        # ([671089] -> int64), and explicit float64 tensors/ndarrays.
        three_cell_ids = [10, START] + [VIDEO] * 12 + [END]
        timing_identities = {}
        for label, timing, expected_rel_cells in (
            ("py_list_float32", [0.58], [0, 14, 29]),
            ("np_float64_scalar_list", [np.float64(0.58)], [0, 14, 29]),
            ("py_int_exact_int64", [671089], [0, 16777225, 33554450]),
            (
                "explicit_float64_tensor",
                torch.tensor([0.99999999], dtype=torch.float64),
                [0, 24, 49],
            ),
            (
                "explicit_float64_ndarray_058",
                np.array([0.58], dtype=np.float64),
                [0, 14, 28],
            ),
            (
                "explicit_float64_ndarray",
                np.array([0.99999999], dtype=np.float64),
                [0, 24, 49],
            ),
        ):
            with self.subTest(fallback_timing=label):
                results = {}
                for path_name, proc in (
                    ("legacy", legacy),
                    ("token_space", token_space),
                ):
                    item = MultimodalDataItem(
                        modality=Modality.VIDEO,
                        feature=torch.ones((48, 16), dtype=torch.float32),
                        offsets=[(2, 13)],
                        model_specific_data={
                            "video_grid_thw": torch.tensor([[3, 4, 4]]),
                            "second_per_grid_ts": timing,
                        },
                    )
                    item.set_pad_value()
                    timing_identities[(label, path_name)] = item.identity
                    sched_req = Req(
                        f"sched-{label}-{path_name}",
                        None,
                        array("q", three_cell_ids),
                        SamplingParams(),
                    )
                    sched_req.extend_image_inputs(
                        MultimodalInputs(mm_items=[item]), cache_page_size=16
                    )
                    Scheduler._maybe_compute_mrope_positions(
                        SimpleNamespace(_mm_processor=proc), sched_req
                    )
                    pos = sched_req.multimodal_inputs.mrope_positions
                    delta = sched_req.multimodal_inputs.mrope_position_delta
                    t_pos = pos[0, 2:14].tolist()
                    self.assertEqual(
                        [t_pos[0] - 2, t_pos[4] - 2, t_pos[8] - 2],
                        expected_rel_cells,
                    )
                    results[path_name] = (pos, delta)
                self.assertTrue(
                    torch.equal(results["legacy"][0], results["token_space"][0])
                )
                self.assertTrue(
                    torch.equal(results["legacy"][1], results["token_space"][1])
                )

        # Shared float digest between Python float and np.float64 must correspond to
        # identical M-RoPE positions; same-value float64 ndarray stays distinct.
        self.assertEqual(
            timing_identities[("py_list_float32", "legacy")],
            timing_identities[("np_float64_scalar_list", "legacy")],
        )
        self.assertNotEqual(
            timing_identities[("py_list_float32", "legacy")],
            timing_identities[("explicit_float64_ndarray_058", "legacy")],
        )

        # Mixed-precision multi-video scheduler fallback must keep each video's
        # precision isolated on both legacy and token-space (video 2's float64
        # must not promote video 1's float32 0.58 and shift cell 2 from 29 to 28).
        two_vid_ids = [10, START] + [VIDEO] * 12 + [END, START] + [VIDEO] * 8 + [END]
        mixed_results = {}
        for path_name, proc in (("legacy", legacy), ("token_space", token_space)):
            v1_item = MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=torch.ones((48, 16), dtype=torch.float32),
                offsets=[(2, 13)],
                model_specific_data={
                    "video_grid_thw": torch.tensor([[3, 4, 4]]),
                    "second_per_grid_ts": [0.58],
                },
            )
            v2_item = MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=torch.ones((32, 16), dtype=torch.float32),
                offsets=[(16, 23)],
                model_specific_data={
                    "video_grid_thw": torch.tensor([[2, 4, 4]]),
                    "second_per_grid_ts": torch.tensor(
                        [0.99999999], dtype=torch.float64
                    ),
                },
            )
            sched_req = Req(
                f"sched-mixed-{path_name}",
                None,
                array("q", two_vid_ids),
                SamplingParams(),
            )
            sched_req.extend_image_inputs(
                MultimodalInputs(mm_items=[v1_item, v2_item]), cache_page_size=16
            )
            Scheduler._maybe_compute_mrope_positions(
                SimpleNamespace(_mm_processor=proc), sched_req
            )
            pos = sched_req.multimodal_inputs.mrope_positions
            delta = sched_req.multimodal_inputs.mrope_position_delta
            v1_t = pos[0, 2:14].tolist()
            v2_t = pos[0, 16:24].tolist()
            self.assertEqual([v1_t[0] - 2, v1_t[4] - 2, v1_t[8] - 2], [0, 14, 29])
            self.assertEqual([v2_t[0] - v2_t[0], v2_t[4] - v2_t[0]], [0, 24])
            mixed_results[path_name] = (pos, delta)
        self.assertTrue(
            torch.equal(mixed_results["legacy"][0], mixed_results["token_space"][0])
        )
        self.assertTrue(
            torch.equal(mixed_results["legacy"][1], mixed_results["token_space"][1])
        )

        # Per-video timing precision must stay isolated across multiple videos and
        # low-precision inputs (bf16/fp16) must promote to at least float32.
        v1_f32 = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.ones((32, 16), dtype=torch.float32),
            model_specific_data={
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
                "video_second_per_grid": np.float32(0.04),
            },
        )
        v2_f64 = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.ones((32, 16), dtype=torch.float32),
            model_specific_data={
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
                "video_second_per_grid": torch.tensor(
                    [0.99999999], dtype=torch.float64
                ),
            },
        )
        v3_py = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.ones((32, 16), dtype=torch.float32),
            model_specific_data={
                "video_grid_thw": torch.tensor([[2, 4, 4]]),
                "video_second_per_grid": [0.58],
            },
        )
        solo_ts = QwenVLImageProcessor._concat_mm_item_second_per_grid([v1_f32])
        pair_ts = QwenVLImageProcessor._concat_mm_item_second_per_grid(
            [v1_f32, v2_f64, v3_py]
        )
        bundled = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.ones((64, 16), dtype=torch.float32),
            model_specific_data={
                "video_grid_thw": torch.tensor([[2, 4, 4], [2, 4, 4]]),
                "video_second_per_grid": [
                    np.float32(0.04),
                    torch.tensor(0.99999999, dtype=torch.float64),
                ],
            },
        )
        bundled_ts = QwenVLImageProcessor._concat_mm_item_second_per_grid([bundled])
        self.assertEqual(solo_ts[0].dtype, torch.float32)
        self.assertEqual(
            [t.dtype for t in pair_ts], [torch.float32, torch.float64, torch.float32]
        )
        self.assertEqual([t.dtype for t in bundled_ts], [torch.float32, torch.float64])
        self.assertEqual(int((1 * pair_ts[0] * 25).long()), 1)
        self.assertEqual(int((1 * pair_ts[1] * 25).long()), 24)
        self.assertEqual(int((2 * pair_ts[2] * 25).long()), 29)
        self.assertEqual(int((1 * bundled_ts[0] * 25).long()), 1)
        self.assertEqual(int((1 * bundled_ts[1] * 25).long()), 24)

        v_bf16 = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.ones((32, 16), dtype=torch.float32),
            model_specific_data={
                "video_grid_thw": torch.tensor([[12, 4, 4]]),
                "video_second_per_grid": torch.tensor([1.0], dtype=torch.bfloat16),
            },
        )
        bf16_ts = QwenVLImageProcessor._concat_mm_item_second_per_grid([v_bf16])
        self.assertEqual(bf16_ts[0].dtype, torch.float32)
        self.assertEqual(int((11 * bf16_ts[0] * 25).long()), 275)


if __name__ == "__main__":
    unittest.main()
