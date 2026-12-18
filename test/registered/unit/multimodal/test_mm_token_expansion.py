"""CPU contracts for token-space expansion and per-item media processing.

expand_token_placeholders(IDs, spec, start_len)
  [P 80 Q P], spec for P, Q -> each replaced once, insertions not rescanned
  [history | P], start_len = len(history) -> only the last expansion used
  start_len < 0, > len(IDs) or not int -> ValueError before matching
  placeholder count != media count -> ValueError

strategy.locate_media(expanded IDs, media, spec) -> tower output spans per media
  [t I I t V V ts V V t I] -> each modality in list order; the video splits at ts
  [I I I] for two images -> one run divided by their counts
  [V ts V V] for two videos -> the split video ends at its count, inside the run
  placeholder tokens without media (prefix media not sent) -> ValueError

TokenSpaceProcessor.process(media, IDs)
  tokenizer + strategy, no HF processor -> expanded BatchFeature + mm_spans
  one item of a modality -> still merged by its merge_*_features hook
  image ok + video fails -> request fails, loaded decoder still closed
  processor_output / precomputed_embedding source -> ValueError
  bare source instead of a list -> TypeError
  strategy loading options -> load kwargs
  worker_thread_device d -> IO and processor threads start on device d
  worker_thread_device d, no processor pool -> inline processing on device d
  item feature cache, [B A] after [A] with another prompt -> only B loaded, same output
  item feature cache, same image on another device -> loaded again
  item feature cache, same image on another GPU (serving vs a trainer rank) -> reused
  one map, processors of another checkpoint, mm_process_config or library version -> loaded again
  item feature cache, check rate 1 -> a hit is computed again, equal to the cache, not rewritten;
      the global random stream is untouched
  item feature cache, a sampled hit computes to other features -> RuntimeError
  item feature cache, a slow or failing write -> the request returns first; a failure is logged

get_mm_processor -> TokenSpaceSGLangProcessor
  each strategy and serving spec keep the legacy processor's loader and worker defaults
  registered serving spec -> mm_tokens, IO and processor threads, item split; none -> the defaults
  tokenizer + strategy -> served output; caller IDs never decoded
  --allowed-media-domains / max file size / timeout / local files -> the core's media URL policy
  budget or trusted URLs without --enable-token-space-preprocess-cache -> the core caches nothing
  --token-space-preprocess-cache-dir -> the core caches on disk; the check rate reaches the core
  adjacent images -> two offsets from mm_spans, not one scanned run
  M-RoPE fallback -> none for a spec without M-RoPE, also for int item fields; else the strategy's
  equal features, different grids -> different item hashes
  finalize_cache_identities -> items already bound; identity unchanged
  equal feature bytes, different feature shapes -> different item hashes
  chat turns' media + partially expanded IDs -> prefix kept, new turn expanded
"""

import asyncio
import base64
import contextlib
import io
import random
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch
from PIL import Image, UnidentifiedImageError
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import _collect_message_media
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.multimodal_processor import (
    PROCESSOR_MAPPING,
    get_mm_processor,
    import_processors,
)
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.cache import DiskPreprocessCache, MultimodalPreprocessCache
from sglang.srt.multimodal.media_io import (
    configure_media_url_security,
    media_url_security_config,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.token_space_mm_process import processor as processor_module
from sglang.srt.multimodal.token_space_mm_process.expansion import (
    expand_token_placeholders,
)
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.processor import (
    TokenSpaceProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    TOKEN_SPACE_SERVING_SPEC_MAPPING,
    TOKEN_SPACE_STRATEGY_MAPPING,
    register_token_space_models,
    serving_spec_for,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMMTokenExpansion(CustomTestCase):
    def test_preserves_non_media_ids_and_does_not_expand_insertions_again(self):
        original_input_ids = [71, 72, 99, 80, 98, 99, 81]
        expanded_input_ids = expand_token_placeholders(
            original_input_ids,
            {99: [[99, 99], [99]], 98: [[98, 99, 98]]},
        )
        self.assertEqual(expanded_input_ids, [71, 72, 99, 99, 80, 98, 99, 98, 99, 81])
        self.assertEqual(original_input_ids, [71, 72, 99, 80, 98, 99, 81])
        self.assertEqual(
            expand_token_placeholders(original_input_ids, {}), original_input_ids
        )

    def test_suffix_takes_trailing_expansions_and_keeps_the_prefix(self):
        # [history, already expanded | PAD text] -> [history | last expansion text]
        history = [70, 99, 99, 71]
        original = history + [99, 72]
        self.assertEqual(
            expand_token_placeholders(
                original,
                {99: [[99, 99], [88, 99, 77]]},
                mm_token_expansion_start_len=len(history),
            ),
            history + [88, 99, 77, 72],
        )
        self.assertEqual(original, history + [99, 72])

    def test_validates_expansion_boundary_before_matching(self):
        input_ids = [10, 99]
        mm_token_expansion_spec = {99: [[99, 99]]}
        for start in (-1, 3, 0.5):
            with (
                self.subTest(start=start),
                self.assertRaisesRegex(ValueError, "mm_token_expansion_start_len"),
            ):
                expand_token_placeholders(input_ids, mm_token_expansion_spec, start)
        self.assertEqual(
            expand_token_placeholders(
                input_ids, mm_token_expansion_spec, len(input_ids)
            ),
            input_ids,
        )

    def test_rejects_missing_or_surplus_media(self):
        for input_ids, mm_token_expansion_spec in [
            ([], {99: [[99]]}),
            ([99], {99: []}),
            ([99, 99], {99: [[99]]}),
        ]:
            with self.subTest(input_ids=input_ids), self.assertRaises(ValueError):
                expand_token_placeholders(input_ids, mm_token_expansion_spec)


class _ClosableVideoDecoder(VideoDecoderWrapper):
    def __init__(self):
        self.close_count = 0

    def close(self):
        self.close_count += 1


IMAGE, VIDEO, TEXT = 3, 4, 8


class _ImageWidthStrategy(TokenSpaceProcessStrategy):
    """A day-0 model: only the required hooks, no HF processor anywhere."""

    models = ("ImageWidthForConditionalGeneration",)
    mm_item_fields = {"pixel_values": Modality.IMAGE}
    mm_feature_fields = frozenset({"pixel_values"})

    def __init__(self, hf_config, processor, **kwargs):
        super().__init__(hf_config, processor, **kwargs)
        self.mm_token_expansion_params = {"image_token_id": IMAGE}

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        pixels = torch.full((image.width, 1), float(image.width))
        return {"pixel_values": pixels, "num_image_tokens": [image.width]}

    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        return {
            IMAGE: [[IMAGE] * count for count in media_features["num_image_tokens"]]
        }


def _bare_tokenizer():
    vocab = {"[UNK]": 0, "a": 1, "b": 2, "<img>": IMAGE}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", additional_special_tokens=["<img>"]
    )


class _ImageVideoStrategy(TokenSpaceProcessStrategy):
    def __init__(self, hf_config, processor, **kwargs):
        super().__init__(hf_config, processor, **kwargs)
        self.mm_token_expansion_params = {
            "image_token_id": IMAGE,
            "video_token_id": VIDEO,
        }


_CHECKPOINT = PretrainedConfig(name_or_path="ckpt")

_IMAGES_THEN_VIDEO = [(Modality.IMAGE,), (Modality.IMAGE,), (Modality.VIDEO,)]


class TestLocateMedia(CustomTestCase):
    def test_each_modality_takes_its_placeholder_tokens_in_list_order(self):
        strategy = _ImageVideoStrategy(None, None)
        spans = strategy.locate_media(
            [0, IMAGE, IMAGE, 9, VIDEO, VIDEO, TEXT, VIDEO, VIDEO, 9, IMAGE],
            _IMAGES_THEN_VIDEO,
            {
                IMAGE: [[IMAGE, IMAGE], [IMAGE]],
                VIDEO: [[VIDEO, VIDEO, TEXT, VIDEO, VIDEO]],
            },
        )
        self.assertEqual(spans, [[(1, 3)], [(10, 11)], [(4, 6), (7, 9)]])
        # Adjacent images form one run; their expansions' counts divide it.
        self.assertEqual(
            strategy.locate_media(
                [IMAGE] * 3, _IMAGES_THEN_VIDEO[:2], {IMAGE: [[IMAGE, IMAGE], [IMAGE]]}
            ),
            [[(0, 2)], [(2, 3)]],
        )
        # A video split by a timestamp stops at its count even where the next one's
        # tokens continue its last run.
        self.assertEqual(
            strategy.locate_media(
                [VIDEO, TEXT, VIDEO, VIDEO],
                [(Modality.VIDEO,), (Modality.VIDEO,)],
                {VIDEO: [[VIDEO, TEXT, VIDEO], [VIDEO]]},
            ),
            [[(0, 1), (2, 3)], [(3, 4)]],
        )

    def test_rejects_placeholder_tokens_the_request_has_no_media_for(self):
        # A partial expansion whose prefix image was not sent: [history IMG | new IMG].
        with self.assertRaisesRegex(ValueError, "every media of its prefix"):
            _ImageVideoStrategy(None, None).locate_media(
                [IMAGE, 9, IMAGE], [(Modality.IMAGE,)], {IMAGE: [[IMAGE]]}
            )


class TestTokenSpaceProcessor(CustomTestCase):
    def _processor(
        self,
        strategy_class=_ImageWidthStrategy,
        hf_config=None,
        mm_process_config=None,
        item_feature_cache=None,
        keep_mm_features_on_device=False,
        item_feature_cache_check_rate=None,
    ):
        processor = TokenSpaceProcessor.for_strategy(strategy_class)(
            hf_config,
            _bare_tokenizer(),
            processor_config=MultimodalProcessorConfig(
                mm_process_config=mm_process_config or {},
                mm_processor_worker_num=1,
                keep_mm_features_on_device=keep_mm_features_on_device,
            ),
            item_feature_cache=item_feature_cache,
            item_feature_cache_check_rate=item_feature_cache_check_rate,
        )
        self.addCleanup(processor.shutdown)
        return processor

    def test_strategy_and_tokenizer_alone_process_a_request(self):
        """A day-0 strategy needs no HF processor: a tokenizer is enough."""
        output = asyncio.run(
            self._processor().process(
                [Image.new("RGB", (2, 1))], input_ids=[1, IMAGE, 2]
            )
        )
        self.assertEqual(output["input_ids"].tolist(), [[1, IMAGE, IMAGE, 2]])
        self.assertEqual(output["pixel_values"].tolist(), [[2.0], [2.0]])
        self.assertEqual(output["mm_modalities"], [Modality.IMAGE])
        self.assertEqual(output["mm_spans"], [[(1, 3)]])

    def test_merge_hook_runs_for_a_single_item(self):
        """A one-image request must still go through merge_image_features."""

        class _TaggedMerge(_ImageWidthStrategy):
            def merge_image_features(self, item_features):
                return {**super().merge_image_features(item_features), "merged": True}

        strategy = _TaggedMerge(None, None)
        for count in (1, 2):
            with self.subTest(count=count):
                merged = strategy.merge_media(
                    [(Modality.IMAGE,)] * count,
                    [{"pixel_values": torch.ones(1, 2)}] * count,
                )
                self.assertTrue(merged["merged"])

    def test_failure_still_closes_every_loaded_decoder(self):
        # [image | decoder (unsupported video, fails)] -> the request fails after
        # both tasks finish, and the decoder opened by loading is closed.
        processor = self._processor()
        decoder = _ClosableVideoDecoder()
        loaded = ([Image.new("RGB", (2, 1))], [decoder], [])
        with (
            patch.object(
                processor, "_load_media_lists", AsyncMock(return_value=loaded)
            ),
            self.assertRaises(NotImplementedError),
        ):
            asyncio.run(processor.process(["image"], ["video"], input_ids=[1]))
        self.assertEqual(decoder.close_count, 1)

    def test_preprocessed_inputs_are_rejected(self):
        # These carry IDs an HF processor already expanded; expanding them again is wrong.
        for media_format in ("processor_output", "precomputed_embedding"):
            with (
                self.subTest(media_format=media_format),
                self.assertRaisesRegex(ValueError, "does not accept"),
            ):
                asyncio.run(
                    self._processor().process(
                        [{"format": media_format}], input_ids=[1, IMAGE]
                    )
                )

    def test_worker_threads_start_on_the_device_the_caller_passes(self):
        """A new thread starts on cuda:0, not on the device the caller's rank selected."""
        self.assertIsNone(self._processor().io_executor._initializer)
        processor = TokenSpaceProcessor.for_strategy(_ImageWidthStrategy)(
            None,
            _bare_tokenizer(),
            processor_config=MultimodalProcessorConfig(mm_processor_worker_num=2),
            worker_thread_device=3,
        )
        self.addCleanup(processor.shutdown)
        for executor in (
            processor.io_executor,
            processor.mm_processor_executor._executor,
        ):
            self.assertIs(executor._initializer.func, torch.cuda.set_device)
            self.assertEqual(executor._initializer.args, (3,))

    def test_inline_processing_runs_on_the_device_the_caller_passes(self):
        """With one processor worker there is no pool, so the caller's thread decodes on cuda:0."""
        with (
            patch("torch.cuda.set_device"),  # bound into the IO threads' initializer
            patch("torch.cuda.device") as device,
        ):
            processor = TokenSpaceProcessor.for_strategy(_ImageWidthStrategy)(
                None,
                _bare_tokenizer(),
                processor_config=MultimodalProcessorConfig(mm_processor_worker_num=1),
                worker_thread_device=3,
            )
            self.addCleanup(processor.shutdown)
            asyncio.run(
                processor.process([Image.new("RGB", (2, 1))], input_ids=[1, IMAGE])
            )
        self.assertEqual(device.call_count, 2)  # the item, then the output
        device.assert_called_with(3)

    def test_item_feature_cache_reuses_an_image_across_prompts(self):
        """Keys leave out the prompt, and a partial hit keeps every item in its place."""
        two, three = Image.new("RGB", (2, 1)), Image.new("RGB", (3, 1))
        processor = self._processor(hf_config=_CHECKPOINT, item_feature_cache={})
        load = AsyncMock(wraps=processor._load_media_lists)
        with patch.object(processor, "_load_media_lists", load):
            asyncio.run(processor.process([two], input_ids=[1, IMAGE]))
            output = asyncio.run(
                processor.process([three, two], input_ids=[IMAGE, 2, IMAGE])
            )
        self.assertEqual(load.await_args.args[0], [three])
        expected = asyncio.run(
            self._processor().process([three, two], input_ids=[IMAGE, 2, IMAGE])
        )
        self.assertEqual(output.keys(), expected.keys())
        for name in ("input_ids", "pixel_values"):
            self.assertTrue(torch.equal(output[name], expected[name]))
        self.assertEqual(output["mm_spans"], expected["mm_spans"])

    def test_item_feature_cache_misses_when_the_device_changes(self):
        """The preprocessing device can change pixels, so it is part of every key."""
        image = Image.new("RGB", (2, 1))
        processor = self._processor(hf_config=_CHECKPOINT, item_feature_cache={})
        load = AsyncMock(wraps=processor._load_media_lists)
        with patch.object(processor, "_load_media_lists", load):
            for image_device in (None, None, "cpu"):
                asyncio.run(
                    processor.process(
                        [image], input_ids=[1, IMAGE], image_device=image_device
                    )
                )
        self.assertEqual(
            [call.args[0] for call in load.await_args_list], [[image], None, [image]]
        )

    def test_item_feature_cache_reuses_features_from_another_gpu(self):
        """Serving on cuda:0 without a video device, then a trainer rank on cuda:3 with one."""
        image = Image.new("RGB", (2, 1))
        processor = self._processor(hf_config=_CHECKPOINT, item_feature_cache={})
        load = AsyncMock(wraps=processor._load_media_lists)
        with (
            patch.object(processor, "_load_media_lists", load),
            patch.object(
                processor,
                "_temporary_fast_processor_cuda_pool",
                lambda device: contextlib.nullcontext(),
            ),
        ):
            asyncio.run(
                processor.process([image], input_ids=[1, IMAGE], image_device="cuda:0")
            )
            asyncio.run(
                processor.process(
                    [image],
                    input_ids=[1, IMAGE],
                    image_device="cuda:3",
                    video_device="cuda:3",
                )
            )
        self.assertEqual(
            [call.args[0] for call in load.await_args_list], [[image], None]
        )

    def test_item_feature_cache_hit_joins_the_misses_on_their_device(self):
        """With features kept on the device, a hit loaded on the CPU must not meet a miss in torch.cat."""
        image = Image.new("RGB", (2, 1))
        item_feature_cache = {}
        asyncio.run(
            self._processor(
                hf_config=_CHECKPOINT, item_feature_cache=item_feature_cache
            ).process([image], input_ids=[1, IMAGE], image_device="meta")
        )
        (cached,) = item_feature_cache.values()
        self.assertEqual(cached["pixel_values"].device.type, "cpu")

        processor = self._processor(
            hf_config=_CHECKPOINT,
            item_feature_cache=item_feature_cache,
            keep_mm_features_on_device=True,
        )
        output = asyncio.run(
            processor.process([image], input_ids=[1, IMAGE], image_device="meta")
        )
        self.assertEqual(output["pixel_values"].device.type, "meta")

    def test_item_feature_cache_sampled_hit_is_computed_again_and_checked(self):
        """A checked hit is loaded like a miss, must equal the cache, and is not rewritten."""
        image = Image.new("RGB", (2, 1))
        item_feature_cache = {}
        processor = self._processor(
            hf_config=_CHECKPOINT, item_feature_cache=item_feature_cache
        )
        expected = asyncio.run(processor.process([image], input_ids=[1, IMAGE]))
        ((key, cached),) = item_feature_cache.items()

        processor = self._processor(
            hf_config=_CHECKPOINT,
            item_feature_cache=item_feature_cache,
            item_feature_cache_check_rate=1,
        )
        load = AsyncMock(wraps=processor._load_media_lists)
        global_random_state = random.getstate()
        with patch.object(processor, "_load_media_lists", load):
            output = asyncio.run(processor.process([image], input_ids=[1, IMAGE]))
        # A trainer seeds the global stream; sampling must not draw from it.
        self.assertEqual(random.getstate(), global_random_state)
        self.assertEqual(load.await_args.args[0], [image])
        self.assertTrue(torch.equal(output["pixel_values"], expected["pixel_values"]))
        self.assertIs(item_feature_cache[key], cached)

        cached["pixel_values"] = cached["pixel_values"] + 1
        with self.assertRaisesRegex(RuntimeError, "other pixel_values"):
            asyncio.run(processor.process([image], input_ids=[1, IMAGE]))

    def test_item_feature_cache_writes_behind_the_request(self):
        """A request returns with its features while the cache write is still running."""
        image = Image.new("RGB", (2, 1))
        written = {}
        release = threading.Event()

        class _SlowCache(dict):
            def __setitem__(self, key, value):
                release.wait(timeout=10)
                written[key] = value

        processor = self._processor(
            hf_config=_CHECKPOINT, item_feature_cache=_SlowCache()
        )

        async def run():
            output = await processor.process([image], input_ids=[1, IMAGE])
            self.assertEqual(written, {})
            release.set()
            return output

        output = asyncio.run(run())
        self.assertEqual(len(written), 1)
        (cached,) = written.values()
        self.assertTrue(torch.equal(cached["pixel_values"], output["pixel_values"]))

        class _FailingCache(dict):
            def __setitem__(self, key, value):
                raise OSError("disk full")

        processor = self._processor(
            hf_config=_CHECKPOINT, item_feature_cache=_FailingCache()
        )
        with self.assertLogs(processor_module.logger, level="WARNING") as logs:
            asyncio.run(processor.process([image], input_ids=[1, IMAGE]))
        self.assertIn("disk full", "\n".join(logs.output))

    def test_item_feature_cache_is_shared_only_by_matching_processors(self):
        """A trainer and serving may share one map; another checkpoint, config or upgrade must miss."""
        image = Image.new("RGB", (2, 1))
        item_feature_cache = {}
        loaded = []
        for name_or_path, mm_process_config, transformers_version in (
            ("ckpt", {}, "5.0"),
            ("ckpt", {}, "5.0"),
            ("other", {}, "5.0"),
            ("ckpt", {"image": {"max_pixels": 4}}, "5.0"),
            ("ckpt", {}, "5.1"),
        ):
            processor = self._processor(
                hf_config=PretrainedConfig(name_or_path=name_or_path),
                mm_process_config=mm_process_config,
                item_feature_cache=item_feature_cache,
            )
            load = AsyncMock(wraps=processor._load_media_lists)
            with (
                patch.object(processor, "_load_media_lists", load),
                patch("transformers.__version__", transformers_version),
            ):
                asyncio.run(processor.process([image], input_ids=[1, IMAGE]))
            loaded.append(load.await_args.args[0])
        self.assertEqual(loaded, [[image], None, [image], [image], [image]])

    def test_media_sources_must_be_lists(self):
        # A bare source would otherwise be iterated item by item, e.g. a URL per character.
        with self.assertRaisesRegex(TypeError, "must be a list or None"):
            asyncio.run(self._processor().process("image.png", input_ids=[1, IMAGE]))

    def test_strategy_loader_options_reach_the_decoded_media(self):
        """The strategy's loader options act on the IO path itself: what `process_image` receives
        is decided by the strategy's attributes and the server's config, not by kwargs the core forwards."""
        seen = []

        class _RecordingStrategy(_ImageWidthStrategy):
            audio_sample_rate = 24000

            def process_image(self, image, processor, preprocess_kwargs, **kwargs):
                seen.append((image.mode, image.getpixel((0, 0))))
                return super().process_image(
                    image, processor, preprocess_kwargs, **kwargs
                )

        class _KeepAlphaStrategy(_RecordingStrategy):
            discard_alpha_channel = False

        rgba = io.BytesIO()
        Image.new("RGBA", (2, 1), (10, 20, 30, 0)).save(rgba, format="PNG")
        for strategy_class, mm_process_config, expected in (
            (_RecordingStrategy, None, ("RGB", (10, 20, 30))),
            (
                _RecordingStrategy,
                {"image_rgb_conversion": "white"},
                ("RGB", (255, 255, 255)),
            ),
            (_KeepAlphaStrategy, None, ("RGBA", (10, 20, 30, 0))),
        ):
            seen.clear()
            processor = self._processor(
                strategy_class, mm_process_config=mm_process_config
            )
            asyncio.run(processor.process([rgba.getvalue()], input_ids=[1, IMAGE]))
            self.assertEqual(seen, [expected])
        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_audio"
        ) as load_audio:
            _RecordingStrategy(None, None).load_audio("clip.wav")
        load_audio.assert_called_once_with("clip.wav", 24000)


# Class attributes the media loader and worker pools read.
_LOADER_ATTRIBUTES = (
    "gpu_image_decode",
    "rgb_conversion",
    "video_preprocessing_device",
    "supports_mm_processor_concurrency",
)
# Loader and worker defaults a token-space model sets apart from its legacy processor,
# keyed by its strategy; a worker count comes from the serving spec of the same model.
_STRATEGY_LOADER_OVERRIDES = {
    # Composites alpha as the model's reference pipeline does; legacy only drops it.
    "QwenTokenSpaceProcessStrategy": {"rgb_conversion": "white"},
    # Images only: a video request fails before any video is preprocessed.
    "Glm5NextTokenSpaceProcessStrategy": {"video_preprocessing_device": None},
    # Legacy patchifies on asyncio's default threads and leaves its 2-thread pool idle.
    "DeepseekV41TokenSpaceProcessStrategy": {"auto_mm_processor_worker_num": 8},
}


class _StopInit(Exception):
    pass


def _legacy_defaults(processor_cls, hf_config):
    # Stops at the shared base, after a processor has applied its model defaults.
    processor = processor_cls.__new__(processor_cls)
    with (
        patch.object(BaseMultimodalProcessor, "__init__", side_effect=_StopInit),
        contextlib.suppress(_StopInit),
    ):
        processor_cls.__init__(processor, hf_config, None, None)
    defaults = {
        name: getattr(processor, name)
        for name in _LOADER_ATTRIBUTES
        if name != "rgb_conversion"
    }
    defaults["rgb_conversion"] = (
        "smart" if processor.smart_rgb_conversion else "convert"
    )
    # None and an unset worker default both mean the base's own choice.
    defaults["auto_mm_processor_worker_num"] = (
        processor.auto_mm_processor_worker_num or 2
    )
    defaults["auto_mm_io_worker_num"] = processor.auto_mm_io_worker_num
    return defaults


def _token_space_defaults(strategy_class, hf_config):
    core_cls = TokenSpaceProcessor.for_strategy(strategy_class)
    defaults = {
        "supports_mm_processor_concurrency": core_cls.supports_mm_processor_concurrency
    }
    # Serving takes the worker defaults from the serving spec, not the core.
    serving_spec = serving_spec_for(hf_config)(hf_config)
    defaults["auto_mm_processor_worker_num"] = (
        serving_spec.auto_mm_processor_worker_num or 2
    )
    defaults["auto_mm_io_worker_num"] = serving_spec.auto_mm_io_worker_num
    # The strategy's loader defaults apply per instance; the core class keeps the mixin's.
    for name in ("gpu_image_decode", "rgb_conversion", "video_preprocessing_device"):
        defaults[name] = getattr(strategy_class, name)
    return defaults


# The model types each registered architecture is served with.
_MODEL_TYPES_BY_ARCH = {
    "Qwen2VLForConditionalGeneration": ("qwen2_vl",),
    "Qwen2_5_VLForConditionalGeneration": ("qwen2_5_vl",),
    "Qwen3VLForConditionalGeneration": ("qwen3_vl",),
    "Qwen3VLMoeForConditionalGeneration": ("qwen3_vl_moe",),
    "Qwen3_5ForConditionalGeneration": ("qwen3_5",),
    "Qwen3_5MoeForConditionalGeneration": ("qwen3_5_moe",),
    "Qwen3_5ForCausalLMMTP": ("qwen3_5",),
    "Qwen3OmniMoeForConditionalGeneration": ("qwen3_omni_moe",),
    "Qwen4ExpForConditionalGeneration": ("qwen4_exp",),
    "Glm5NextForConditionalGeneration": ("glm5_next",),
    "InklingForConditionalGeneration": ("inkling_mm_model",),
    "DeepseekV4ForCausalLM": ("deepseek_v41",),
}


class TestTokenSpaceSGLangProcessor(CustomTestCase):
    def test_strategies_keep_the_legacy_processor_defaults(self):
        """A token-space model loads and schedules media like the legacy processor it replaces,
        except the defaults `_STRATEGY_LOADER_OVERRIDES` records for it."""
        reset_context()
        self.addCleanup(reset_context)
        # Legacy V4.1 reads the image backend before the shared base; pil keeps it off
        # the Rust extension.
        publish(
            ServerArgs(
                model_path="dummy", model_impl="sglang", image_processor_backend="pil"
            ),
            role="test",
        )
        import_processors("sglang.srt.multimodal.processors")
        register_token_space_models()
        legacy = {
            model_cls.__name__: cls for model_cls, cls in PROCESSOR_MAPPING.items()
        }
        for arch, strategy_class in TOKEN_SPACE_STRATEGY_MAPPING.items():
            if arch not in legacy:
                continue
            for model_type in _MODEL_TYPES_BY_ARCH[arch]:
                hf_config = SimpleNamespace(model_type=model_type, architectures=[arch])
                hf_config.thinker_config = hf_config
                expected = _legacy_defaults(legacy[arch], hf_config)
                expected.update(
                    _STRATEGY_LOADER_OVERRIDES.get(strategy_class.__name__, {})
                )
                with self.subTest(arch=arch, model_type=model_type):
                    self.assertEqual(
                        _token_space_defaults(strategy_class, hf_config), expected
                    )

    def test_strategy_alone_serves_a_model_without_an_hf_processor(self):
        """A strategy plus a tokenizer is enough to register, build, and serve."""
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        config = SimpleNamespace(
            architectures=list(_ImageWidthStrategy.models),
            model_type="image_width",
            to_dict=lambda: {"model_type": "image_width"},
        )
        tokenizer = _bare_tokenizer()
        with patch.dict(
            TOKEN_SPACE_STRATEGY_MAPPING,
            {_ImageWidthStrategy.models[0]: _ImageWidthStrategy},
            clear=True,
        ):
            processor = get_mm_processor(config, server_args, tokenizer, None)
        self.addCleanup(processor.shutdown)
        self.assertIsInstance(processor, TokenSpaceSGLangProcessor)
        with patch.object(
            tokenizer,
            "decode",
            side_effect=AssertionError("Caller IDs must never decode"),
        ):
            output = asyncio.run(
                processor.process_mm_data_async(
                    image_data=[Image.new("RGB", (2, 1))], input_ids=[1, IMAGE, 2]
                )
            )
        self.assertEqual(output.input_ids, [1, IMAGE, IMAGE, 2])
        self.assertEqual([item.offsets for item in output.mm_items], [[(1, 2)]])
        self.assertEqual(output.im_token_id, IMAGE)

    def test_serving_spec_is_selected_apart_from_the_strategy(self):
        """The wrapper reads the spec registered for the architecture, else the defaults."""
        mm_tokens = object()
        split_calls = []

        class _MarkerSpec(TokenSpaceServingSpec):
            models = _ImageWidthStrategy.models
            auto_mm_io_worker_num = 7
            auto_mm_processor_worker_num = 3

            def build_mm_tokens(self, processor):
                return mm_tokens

            def split_mm_items(self, mm_items):
                split_calls.append(len(mm_items))
                return super().split_mm_items(mm_items)

        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
        )
        publish(server_args, role="test")
        config = SimpleNamespace(
            architectures=list(_ImageWidthStrategy.models),
            model_type="image_width",
            to_dict=lambda: {"model_type": "image_width"},
        )
        strategies = {_ImageWidthStrategy.models[0]: _ImageWidthStrategy}
        for specs, expected_tokens, expected_io, expected_workers in (
            ({_ImageWidthStrategy.models[0]: _MarkerSpec}, mm_tokens, 7, 3),
            ({}, None, TokenSpaceServingSpec.auto_mm_io_worker_num, 2),
        ):
            with (
                self.subTest(spec_registered=bool(specs)),
                patch.dict(TOKEN_SPACE_STRATEGY_MAPPING, strategies, clear=True),
                patch.dict(TOKEN_SPACE_SERVING_SPEC_MAPPING, specs, clear=True),
            ):
                processor = get_mm_processor(
                    config, server_args, _bare_tokenizer(), None
                )
                self.addCleanup(processor.shutdown)
                self.assertIs(processor.mm_tokens, expected_tokens)
                self.assertEqual(processor._core.mm_io_worker_num, expected_io)
                self.assertEqual(
                    processor._core.mm_processor_worker_num, expected_workers
                )
                split_calls.clear()
                asyncio.run(
                    processor.process_mm_data_async(
                        image_data=[Image.new("RGB", (2, 1))], input_ids=[1, IMAGE, 2]
                    )
                )
                self.assertEqual(split_calls, [1] if specs else [])

    def test_served_core_applies_the_server_media_url_policy(self):
        """Building a core resets the process-wide URL policy to its config's.

        Serving must pass the server's allowlist, or every media domain is allowed.
        """
        reset_context()
        self.addCleanup(reset_context)
        self.addCleanup(configure_media_url_security, [], 64)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
            allowed_media_domains=["media.example.com"],
            media_url_max_file_size_mb=7,
            media_url_timeout=3.0,
            allow_local_media_files=False,
        )
        publish(server_args, role="test")
        configure_media_url_security([], 64)
        processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            _ImageWidthStrategy, TokenSpaceServingSpec
        )(None, server_args, _bare_tokenizer(), None)
        self.addCleanup(processor.shutdown)
        self.assertEqual(
            media_url_security_config(), (["media.example.com"], 7, 3.0, False)
        )

    def test_served_core_caches_only_when_enabled(self):
        """The switch picks the cache: a budget or trusted URLs alone must not turn it on."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for cache_args, cache_type in (
            (
                dict(
                    mm_preprocess_cache_size_mb=8,
                    token_space_preprocess_cache_trust_url=True,
                ),
                type(None),
            ),
            (
                dict(
                    mm_preprocess_cache_size_mb=8,
                    token_space_preprocess_cache_trust_url=True,
                    enable_token_space_preprocess_cache=True,
                ),
                MultimodalPreprocessCache,
            ),
            (
                dict(
                    token_space_preprocess_cache_trust_url=True,
                    enable_token_space_preprocess_cache=True,
                    token_space_preprocess_cache_dir=directory.name,
                    token_space_preprocess_cache_check_rate=0.5,
                ),
                DiskPreprocessCache,
            ),
        ):
            with self.subTest(**cache_args):
                reset_context()
                self.addCleanup(reset_context)
                server_args = ServerArgs(
                    model_path="dummy",
                    model_impl="sglang",
                    mm_process_config={},
                    enable_token_space_processor=True,
                    mm_processor_worker_num=1,
                    **cache_args,
                )
                publish(server_args, role="test")
                processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                    _ImageWidthStrategy, TokenSpaceServingSpec
                )(None, server_args, _bare_tokenizer(), None)
                self.addCleanup(processor.shutdown)
                self.assertIsInstance(processor._core._item_feature_cache, cache_type)
                self.assertEqual(
                    processor._core._item_feature_cache_check_rate,
                    cache_args.get("token_space_preprocess_cache_check_rate"),
                )

    def test_chat_media_reach_a_partially_expanded_request(self):
        """Chat sends every turn's image; only the new turn's placeholder expands."""
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            _ImageWidthStrategy, TokenSpaceServingSpec
        )(SimpleNamespace(to_dict=dict), server_args, _bare_tokenizer(), None)
        self.addCleanup(processor.shutdown)

        def image_part(width):
            buffer = io.BytesIO()
            Image.new("RGB", (width, 1)).save(buffer, format="PNG")
            data = base64.b64encode(buffer.getvalue()).decode()
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{data}"},
            }

        # Turn 1's image (width 2) is already expanded; turn 2's (width 3) is not.
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": [image_part(2)]},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": [image_part(3)]},
            ],
            input_ids=[1, IMAGE, IMAGE, 2, IMAGE],
            mm_token_expansion_start_len=4,
        )
        image_data, _, _, _ = _collect_message_media(request.messages)
        obj = GenerateReqInput(
            input_ids=request.input_ids,
            image_data=image_data,
            mm_token_expansion_start_len=request.mm_token_expansion_start_len,
        )
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=obj.image_data, input_text=obj.input_ids, request_obj=obj
            )
        )
        self.assertEqual(output.input_ids, [1, IMAGE, IMAGE, 2, IMAGE, IMAGE, IMAGE])
        self.assertEqual([item.offsets for item in output.mm_items], [[(1, 2), (4, 6)]])

    def test_serving_offsets_come_from_mm_spans(self):
        """Adjacent images form one placeholder run; only mm_spans can divide it."""
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            _ImageWidthStrategy, TokenSpaceServingSpec
        )(SimpleNamespace(to_dict=dict), server_args, _bare_tokenizer(), None)
        self.addCleanup(processor.shutdown)
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=[Image.new("RGB", (2, 1)), Image.new("RGB", (3, 1))],
                input_ids=[1, IMAGE, IMAGE, 2],
            )
        )
        self.assertEqual(output.input_ids, [1] + [IMAGE] * 5 + [2])
        self.assertEqual([item.offsets for item in output.mm_items], [[(1, 2), (3, 5)]])

    def _item_hash(self, strategy_class, size):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            strategy_class, TokenSpaceServingSpec
        )(SimpleNamespace(to_dict=dict), server_args, _bare_tokenizer(), None)
        self.addCleanup(processor.shutdown)
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=[Image.new("RGB", size)], input_ids=[1, IMAGE, 2]
            )
        )
        return output.mm_items[0].hash

    def test_items_with_equal_features_but_different_grids_hash_apart(self):
        """Equal patches with different grids must not share an embedding or KV cache key."""

        class _GridStrategy(_ImageWidthStrategy):
            mm_item_fields = {
                "pixel_values": Modality.IMAGE,
                "image_grid_thw": Modality.IMAGE,
            }

            def process_image(self, image, processor, preprocess_kwargs, **kwargs):
                # Two patches whatever the size, as a solid image gives.
                return {
                    "pixel_values": torch.zeros(2, 1),
                    "image_grid_thw": torch.tensor([[1, image.height, image.width]]),
                    "num_image_tokens": [2],
                }

        self.assertNotEqual(
            self._item_hash(_GridStrategy, (1, 2)),
            self._item_hash(_GridStrategy, (2, 1)),
        )
        self.assertEqual(
            self._item_hash(_GridStrategy, (1, 2)),
            self._item_hash(_GridStrategy, (1, 2)),
        )

    def test_features_laid_out_by_their_own_shape_hash_apart(self):
        """Transposed solid images, e.g. Muse Spark's [3, H, W], must not share a cache key."""

        class _PixelShapeStrategy(_ImageWidthStrategy):
            def process_image(self, image, processor, preprocess_kwargs, **kwargs):
                # Equal bytes for transposed sizes; only the shape tells them apart.
                return {
                    "pixel_values": torch.zeros(image.height, image.width),
                    "num_image_tokens": [2],
                }

        self.assertNotEqual(
            self._item_hash(_PixelShapeStrategy, (1, 2)),
            self._item_hash(_PixelShapeStrategy, (2, 1)),
        )

    def test_mrope_fallback_rebuilds_fields_unless_the_spec_has_no_mrope(self):
        """A spec without M-RoPE answers the fallback with none, also for int item fields
        a rebuild could not concatenate; by default the strategy gets the rebuilt fields."""

        class _MropeStrategy(_ImageWidthStrategy):
            mm_item_fields = {"pixel_values": Modality.IMAGE, "width": Modality.IMAGE}

            def compute_mrope_positions(self, output):
                return output["width"].tolist(), None

        class _NoMropeSpec(TokenSpaceServingSpec):
            uses_mrope_positions = False

        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")

        def items(width_of):
            return [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.ones(width, 1),
                    offsets=[(start, start + width - 1)],
                    model_specific_data={"width": width_of(width)},
                )
                for start, width in ((1, 2), (4, 3))
            ]

        input_ids = [1, IMAGE, IMAGE, 2, IMAGE, IMAGE, IMAGE]
        # Int grids as legacy DeepSeek-V4.1 keeps n_vit_h and n_vit_w; tensors for M-RoPE.
        for spec_class, width_of, positions in (
            (_NoMropeSpec, int, (None, None)),
            (
                TokenSpaceServingSpec,
                lambda width: torch.tensor([width]),
                ([2, 3], None),
            ),
        ):
            processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                _MropeStrategy, spec_class
            )(None, server_args, _bare_tokenizer(), None)
            self.addCleanup(processor.shutdown)
            with self.subTest(spec=spec_class.__name__):
                self.assertEqual(
                    processor.compute_mrope_positions(input_ids, items(width_of)),
                    positions,
                )

    def test_finalizing_cache_identities_keeps_the_served_identity(self):
        """The tokenizer manager calls it on every multimodal request; bound items keep their identity."""
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        processor = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            _ImageWidthStrategy, TokenSpaceServingSpec
        )(SimpleNamespace(to_dict=dict), server_args, _bare_tokenizer(), None)
        self.addCleanup(processor.shutdown)
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=[Image.new("RGB", (2, 1))], input_ids=[1, IMAGE, 2]
            )
        )
        (item,) = output.mm_items
        identity = item.identity
        self.assertIsNotNone(identity)
        self.assertIsNotNone(item.processor_fingerprint)

        processor.finalize_cache_identities(output)

        self.assertEqual(item.identity, identity)
        self.assertIsNone(output.padded_input_ids)


class TestStrategyLoaders(CustomTestCase):
    """The IO path decodes every source with the strategy's loaders, the shared ones by default."""

    def _processor(self, strategy_class):
        processor = TokenSpaceProcessor.for_strategy(strategy_class)(
            None,
            _bare_tokenizer(),
            processor_config=MultimodalProcessorConfig(mm_processor_worker_num=1),
        )
        self.addCleanup(processor.shutdown)
        return processor

    def test_sources_go_through_the_strategy_loaders(self):
        png = io.BytesIO()
        Image.new("RGB", (3, 1)).save(png, format="PNG")

        class _ReversedImageStrategy(_ImageWidthStrategy):
            def load_image(self, source):
                return Image.open(io.BytesIO(source)).transpose(Image.ROTATE_90)

        # Default: the shared loader decodes the bytes; override: the strategy's own decode.
        for strategy_class, width in (
            (_ImageWidthStrategy, 3),
            (_ReversedImageStrategy, 1),
        ):
            output = asyncio.run(
                self._processor(strategy_class).process(
                    [png.getvalue()], input_ids=[1, IMAGE]
                )
            )
            self.assertEqual(output["input_ids"].tolist(), [[1] + [IMAGE] * width])

    def test_loader_failures_classify_as_the_mixins(self):
        """A client media error becomes a ValueError; anything else a RuntimeError, as legacy loading.

        An undecodable image is an OSError subclass that the mixin lists as a client error, so the
        classification must come from `media_load_errors`, not from the core's own except clauses.
        """

        class _FailingStrategy(_ImageWidthStrategy):
            def load_image(self, source):
                raise {"bad": UnidentifiedImageError, "io": OSError}[source](
                    "cannot decode"
                )

        processor = self._processor(_FailingStrategy)
        with self.assertRaises(ValueError):
            asyncio.run(processor.process(["bad"], input_ids=[1, IMAGE]))
        with self.assertRaises(RuntimeError):
            asyncio.run(processor.process(["io"], input_ids=[1, IMAGE]))


if __name__ == "__main__":
    unittest.main()
