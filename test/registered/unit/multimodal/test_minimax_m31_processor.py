"""M3.1 media resize, per-request limits, and token expansion."""

import asyncio
import base64
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps
from transformers import MiniMaxM3VLImageProcessor, ProcessorMixin

from sglang.srt.models.minimax_vl_common import _stack_pixel_values
from sglang.srt.multimodal.cache import snapshot_media
from sglang.srt.multimodal.media_budget import MediaThreadPool
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.multimodal_processor_mixin import MultimodalProcessorMixin
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    is_decode_mm_metadata_enabled,
    processor_supports_decode_mm_metadata,
    should_skip_decode_mm_receiver,
)
from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.minimax_m3_vl import (
    MiniMaxM3VLProcessor,
    _compute_sampled_frame_indices,
    preprocess_for_encoder,
)
from sglang.srt.multimodal.processors.minimax_m31_media import (
    MiniMaxM31ImageProcessor,
    MiniMaxM31VideoProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

FACTOR = 28
# From the MiniMax-M3.1 checkpoint's preprocessor_config.json.
M3_VL_PREPROCESSOR = {
    "patch_size": 14,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "max_pixels": 451584,
    "size": {"height": 672, "width": 672},
}


def _image(width, height, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


class FakeDecoder:
    def __init__(self, num_frames, fps, height, width):
        self.num_frames = num_frames
        self.avg_fps = fps
        self.frame_shape = (height, width)
        self.get_frames_as_tensor = Mock(
            side_effect=lambda indices: torch.zeros(
                len(indices), height, width, 3, dtype=torch.uint8
            )
        )

    def __len__(self):
        return self.num_frames


class TestMiniMaxM31Resize(CustomTestCase):
    def test_rectangular_image_matches_checkpoint_resize(self):
        image = _image(500, 900, seed=42)
        processor = MiniMaxM31ImageProcessor(max_size=(672, 672))
        actual = processor(images=[image], return_tensors="pt")
        expected = MiniMaxM3VLImageProcessor()(
            images=[image.resize((392, 672), Image.Resampling.BICUBIC)],
            do_resize=False,
            return_tensors="pt",
        )
        self.assertEqual(actual.image_grid_thw.tolist(), [[1, 48, 28]])
        self.assertEqual(processor.get_number_of_image_patches(900, 500), 48 * 28)
        torch.testing.assert_close(actual.pixel_values, expected.pixel_values)


class _ProcessorCase(CustomTestCase):
    def setUp(self):
        self.image_processor = MiniMaxM31ImageProcessor(max_size=(672, 672))
        processor = object.__new__(MiniMaxM3VLProcessor)
        processor._tokenizer = None
        processor.IM_TOKEN_ID = 10
        processor.VIDEO_TOKEN_ID = 11
        processor.IM_START_TOKEN_ID = 12
        processor.IM_END_TOKEN_ID = 13
        processor.mm_tokens = None
        processor.image_config = {}
        processor.video_config = {}
        processor.video_fps = 1.0
        processor.video_frame_max_size = None
        processor.video_max_frames = None
        processor._requests_in_flight = 0
        processor._processor = SimpleNamespace(
            image_processor=self.image_processor,
            video_processor=SimpleNamespace(
                patch_size=14, merge_size=2, max_size=(672, 672)
            ),
        )

        async def process_and_combine(*, base_output, **kwargs):
            # the processor drops its decoded frames once this returns
            self.processor_input = SimpleNamespace(
                images=base_output.images, videos=base_output.videos
            )
            return [], [1, 2, 3], {}

        processor.process_and_combine_mm_data_async = AsyncMock(
            side_effect=process_and_combine
        )
        processor.io_executor = MediaThreadPool(max_workers=1)
        self.addCleanup(processor.io_executor.shutdown)
        processor.video_preprocess_executor = MediaThreadPool(
            max_workers=1, thread_name_prefix="sglang-mm-video"
        )
        self.addCleanup(processor.video_preprocess_executor.shutdown)
        # the auto count for MiniMax: one processor worker, HF on the CPU
        processor.media_decode_slots = asyncio.Semaphore(1)
        self.processor = processor

    def request(self, images=(), image_data=None, videos=(), video_data=None):
        self.processor.load_mm_data = AsyncMock(
            return_value=SimpleNamespace(images=list(images), videos=list(videos))
        )
        return self.processor.process_mm_data_async(
            image_data=image_data,
            audio_data=None,
            input_text="prompt",
            request_obj=SimpleNamespace(video_data=video_data),
        )

    def run_processor(self, images=(), image_data=None, videos=(), video_data=None):
        asyncio.run(self.request(images, image_data, videos, video_data))
        call = self.processor.process_and_combine_mm_data_async.call_args
        return self.processor_input, call.kwargs


class TestImageLimits(_ProcessorCase):
    def test_image_is_resized_the_same_alone_or_mixed(self):
        """An image without max_long_side_pixel gets the same pixels whether or not
        another image in the request sets it."""
        plain = _image(1920, 1080, seed=1)
        alone, _ = self.run_processor([plain], [ImageData(url="a")])
        mixed, _ = self.run_processor(
            [plain, _image(1500, 1000)],
            [ImageData(url="a"), ImageData(url="b", max_long_side_pixel=252)],
        )
        self.assertTrue(np.array_equal(mixed.images[0], alone.images[0]))

    def test_server_max_pixels_keeps_hf_resize(self):
        """With a server image max_pixels, an image without max_long_side_pixel gets
        the HF processor's pixels; one with the option still follows the size spec."""
        # Built the way get_processor loads this checkpoint: its stored size never
        # drove the resize and is dropped there.
        image_processor = MiniMaxM3VLImageProcessor(
            **{**M3_VL_PREPROCESSOR, "size": None}
        )
        self.processor._processor.image_processor = image_processor
        self.processor.image_config = {"max_pixels": 200704}
        plain = _image(1920, 1080, seed=1)
        output, _ = self.run_processor(
            [plain, _image(1500, 1000)],
            [ImageData(url="a"), ImageData(url="b", max_long_side_pixel=252)],
        )
        # A per-call pixel cap goes through size; max_pixels only applies at init.
        expected = image_processor(
            images=[plain],
            return_tensors="pt",
            size={
                "shortest_edge": image_processor.size["shortest_edge"],
                "longest_edge": 200704,
            },
        )
        actual = image_processor(
            images=[output.images[0]], return_tensors="pt", do_resize=False
        )
        self.assertTrue(torch.equal(actual.pixel_values, expected.pixel_values))
        self.assertEqual(output.images[1].size, (252, 168))


class TestVideoLimits(_ProcessorCase):
    def test_video_options(self):
        for item, fps, size in (
            ("v", 1.0, (308, 448)),
            (VideoData(url="v", preprocess_kwargs={"fps": 0.2}), 0.2, (308, 448)),
            (
                VideoData(
                    url="v", preprocess_kwargs={"fps": 5}, max_long_side_pixel=252
                ),
                5.0,
                (168, 252),
            ),
        ):
            with self.subTest(item=item):
                output, kwargs = self.run_processor(
                    videos=[FakeDecoder(30, 10.0, 300, 450)], video_data=[item]
                )
                expected = _compute_sampled_frame_indices(30, 10.0, fps)
                self.assertEqual(
                    kwargs["video_metadata"][0]["frames_indices"], expected
                )
                self.assertEqual(
                    tuple(output.videos[0].shape), (len(expected), 3, *size)
                )
        for item in (
            VideoData(url="v", preprocess_kwargs={"fps": 0.1}),
            VideoData(url="v", preprocess_kwargs={"fps": 5.5}),
            VideoData(url="v", preprocess_kwargs={"fps": 0}),
            VideoData(url="v", preprocess_kwargs={"fps": True}),
            VideoData(url="v", max_long_side_pixel=0),
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.run_processor(
                    videos=[FakeDecoder(30, 10.0, 56, 56)], video_data=[item]
                )

    def test_video_pixel_limit_rejects_before_decode(self):
        # 60 s at fps=5 -> 301 frames of 1008x1008 > MAX_VIDEO_PIXELS.
        decoder = FakeDecoder(num_frames=1800, fps=30.0, height=1008, width=1008)
        decoder.get_frames_as_tensor.side_effect = AssertionError(
            "Frames must not be decoded"
        )
        with self.assertRaises(ValueError):
            self.run_processor(
                videos=[decoder],
                video_data=[
                    VideoData(
                        url="v", preprocess_kwargs={"fps": 5}, max_long_side_pixel=1008
                    )
                ],
            )


class TestMediaWorkOffTheEventLoop(_ProcessorCase):
    def test_resize_and_frame_decode_leave_the_event_loop_free(self):
        """With another request in flight, resizing images and decoding video
        frames must not hold the tokenizer's event loop."""
        self.processor._requests_in_flight = 1
        resize = self.processor._resize_images_for_request
        decoder = FakeDecoder(30, 10.0, 56, 56)
        decode = decoder.get_frames_as_tensor.side_effect

        def image_request(blocking):
            self.processor._resize_images_for_request = blocking
            return self.request([_image(64, 48)], [ImageData(url="a")])

        def video_request(blocking):
            decoder.get_frames_as_tensor.side_effect = blocking
            return self.request(videos=[decoder], video_data=["v"])

        for name, media_work, request in (
            ("image", resize, image_request),
            ("video", decode, video_request),
        ):
            with self.subTest(name):
                loop_ran = threading.Event()

                async def main():
                    loop = asyncio.get_running_loop()
                    started = asyncio.Event()

                    def blocking(*args):
                        loop.call_soon_threadsafe(started.set)
                        if not loop_ran.wait(timeout=10):
                            raise AssertionError("media work blocked the event loop")
                        return media_work(*args)

                    async def other_request():
                        await started.wait()
                        loop_ran.set()

                    await asyncio.gather(request(blocking), other_request())

                asyncio.run(main())

    def test_lone_request_does_its_media_work_on_the_loop(self):
        """Alone, a request keeps the media work on the loop thread: a worker round
        trip only adds to its latency."""
        loop_thread = threading.get_ident()
        threads = []
        resize = self.processor._resize_images_for_request
        decoder = FakeDecoder(30, 10.0, 56, 56)
        decode = decoder.get_frames_as_tensor.side_effect

        def record_resize(*args):
            threads.append(threading.get_ident())
            return resize(*args)

        def record_decode(*args):
            threads.append(threading.get_ident())
            return decode(*args)

        self.processor._resize_images_for_request = record_resize
        decoder.get_frames_as_tensor.side_effect = record_decode
        self.run_processor([_image(64, 48)], [ImageData(url="a")])
        self.run_processor(videos=[decoder], video_data=["v"])
        self.assertTrue(threads)
        self.assertEqual(set(threads), {loop_thread})
        self.assertEqual(self.processor._requests_in_flight, 0)

    def test_video_requests_take_turns_on_the_video_thread(self):
        """A video request holds the decode slot from its decode until its processor
        call returns and drops its frames, so with one slot the next video waits for
        it; image-only requests stay on the I/O pool."""
        self.processor._requests_in_flight = 1
        events, threads, outputs = [], {}, {}
        decoders = {name: FakeDecoder(30, 10.0, 56, 56) for name in ("a", "b")}
        for name, decoder in decoders.items():
            decode = decoder.get_frames_as_tensor.side_effect

            def record_decode(indices, name=name, decode=decode):
                events.append(("decode", name))
                threads[name] = threading.current_thread().name
                return decode(indices)

            decoder.get_frames_as_tensor.side_effect = record_decode
        resize = self.processor._resize_images_for_request

        def record_resize(*args):
            threads["image"] = threading.current_thread().name
            return resize(*args)

        self.processor._resize_images_for_request = record_resize

        async def load_mm_data(*, video_data, **kwargs):
            name = video_data[0] if video_data else "image"
            outputs[name] = SimpleNamespace(
                images=[] if video_data else [_image(64, 48)],
                videos=[decoders[name]] if video_data else [],
            )
            return outputs[name]

        async def process_and_combine(*, base_output, **kwargs):
            name = next(n for n, o in outputs.items() if o is base_output)
            await asyncio.sleep(0.1)
            events.append(("processed", name))
            return [], [1, 2, 3], {}

        self.processor.load_mm_data = load_mm_data
        self.processor.process_and_combine_mm_data_async = process_and_combine

        def request(image_data, video_data):
            return self.processor.process_mm_data_async(
                image_data=image_data,
                audio_data=None,
                input_text="prompt",
                request_obj=SimpleNamespace(video_data=video_data),
            )

        async def main():
            await asyncio.gather(
                request(None, ["a"]),
                request(None, ["b"]),
                request([ImageData(url="i")], None),
            )

        asyncio.run(main())
        self.assertGreater(
            events.index(("decode", "b")), events.index(("processed", "a"))
        )
        self.assertTrue(threads["a"].startswith("sglang-mm-video"))
        self.assertTrue(threads["b"].startswith("sglang-mm-video"))
        self.assertFalse(threads["image"].startswith("sglang-mm-video"))
        self.assertNotEqual(threads["image"], threading.main_thread().name)
        self.assertIsNone(outputs["a"].videos)
        self.assertIsNone(outputs["b"].videos)

    def test_a_video_request_that_waited_for_the_slot_decodes_off_the_loop(self):
        """Two video requests in flight with one slot: the second waits for the first
        and still decodes on the video thread, though it is alone once it runs."""
        threads, outputs = {}, {}
        decoders = {name: FakeDecoder(30, 10.0, 56, 56) for name in ("a", "b")}
        for name, decoder in decoders.items():
            decode = decoder.get_frames_as_tensor.side_effect

            def record_decode(indices, name=name, decode=decode):
                threads[name] = threading.current_thread().name
                return decode(indices)

            decoder.get_frames_as_tensor.side_effect = record_decode

        async def load_mm_data(*, video_data, **kwargs):
            # both requests are in flight once they have loaded
            await asyncio.sleep(0)
            name = video_data[0]
            outputs[name] = SimpleNamespace(images=[], videos=[decoders[name]])
            return outputs[name]

        async def process_and_combine(*, base_output, **kwargs):
            await asyncio.sleep(0.05)
            return [], [1, 2, 3], {}

        self.processor.load_mm_data = load_mm_data
        self.processor.process_and_combine_mm_data_async = process_and_combine

        def request(name):
            return self.processor.process_mm_data_async(
                image_data=None,
                audio_data=None,
                input_text="prompt",
                request_obj=SimpleNamespace(video_data=[name]),
            )

        async def main():
            await asyncio.gather(request("a"), request("b"))

        asyncio.run(main())
        self.assertTrue(threads["a"].startswith("sglang-mm-video"), threads)
        self.assertTrue(threads["b"].startswith("sglang-mm-video"), threads)
        self.assertEqual(self.processor._requests_in_flight, 0)

    def test_a_cancelled_video_request_keeps_its_slot_until_its_processor_call_returns(
        self,
    ):
        """A video request cancelled during its processor call keeps the decode slot
        until that call returns, so the next video does not decode beside its frames."""
        self.processor._requests_in_flight = 2
        workers = MultimodalProcessorExecutor(lambda: None, max_workers=2)
        self.addCleanup(workers.shutdown)
        events, outputs = [], {}
        started, release = threading.Event(), threading.Event()
        decoders = {name: FakeDecoder(30, 10.0, 56, 56) for name in ("a", "b")}
        for name, decoder in decoders.items():
            decode = decoder.get_frames_as_tensor.side_effect

            def record_decode(indices, name=name, decode=decode):
                events.append(("decode", name))
                return decode(indices)

            decoder.get_frames_as_tensor.side_effect = record_decode

        async def load_mm_data(*, video_data, **kwargs):
            name = video_data[0]
            outputs[name] = SimpleNamespace(images=[], videos=[decoders[name]])
            return outputs[name]

        def processor_call(name, processor):
            if name == "a":
                started.set()
                release.wait(5)
            events.append(("processed", name))
            return [], [1, 2, 3], {}

        async def process_and_combine(*, base_output, **kwargs):
            name = next(n for n, o in outputs.items() if o is base_output)
            # through the processor workers, as with --mm-processor-worker-num
            return await workers.run(processor_call, name)

        self.processor.load_mm_data = load_mm_data
        self.processor.process_and_combine_mm_data_async = process_and_combine

        def request(name):
            return self.processor.process_mm_data_async(
                image_data=None,
                audio_data=None,
                input_text="prompt",
                request_obj=SimpleNamespace(video_data=[name]),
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

        results = asyncio.run(cancel_a_during_its_processor_call())
        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertNotIsInstance(results[1], BaseException)
        # b decodes once a's processor call returns, not once a is cancelled
        self.assertLess(events.index(("release", "a")), events.index(("decode", "b")))
        self.assertLess(events.index(("processed", "a")), events.index(("decode", "b")))
        self.assertIsNone(outputs["a"].videos)


class TestMiniMaxM31Processor(CustomTestCase):
    def setUp(self):
        self.processor = object.__new__(MiniMaxM3VLProcessor)
        self.processor._tokenizer = None
        self.processor.IM_TOKEN_ID = 10
        self.processor.VIDEO_TOKEN_ID = 11
        self.processor.IM_START_TOKEN_ID = 12
        self.processor.IM_END_TOKEN_ID = 13
        self.processor.image_config = {}
        self.processor.video_config = {}
        self.image = [12, 10, 10, 13]
        self.video = [20, 12, 11, 11, 13, 21, 12, 11, 11, 13]
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text, **kw: {
            "image": self.image,
            "video": self.video,
        }[text]
        tokenizer.decode.side_effect = AssertionError("Text must not be decoded")
        self.processor._processor = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=Mock(return_value={"image_grid_thw": [[1, 2, 4]]}),
            video_processor=Mock(return_value={"video_grid_thw": [[2, 2, 4]]}),
        )
        self.processor._image_placeholder_text = lambda grid: "image"
        self.processor._video_placeholder_text = lambda grid, timestamps: "video"

    def process(self, ids, **kwargs):
        return self.processor.process_mm_data(None, input_ids=ids, **kwargs)[
            "input_ids"
        ][0].tolist()

    def test_processor_without_replace_hooks_expands_token_ids(self):
        """A checkpoint processor that defines its own __call__ but not the optional
        replace_image_token hook must still expand token-ID image prompts."""
        del self.processor._image_placeholder_text
        hf_processor = object.__new__(ProcessorMixin)
        hf_processor.tokenizer = Mock(encode=Mock(return_value=self.image))
        hf_processor.image_processor = Mock(
            return_value={"image_grid_thw": [[1, 2, 4]]}, merge_size=2
        )
        self.processor._processor = hf_processor
        self.assertEqual(
            self.process([101, 10, 103], images=[object()]),
            [101] + self.image + [103],
        )

    def test_resized_images_are_not_resized_again(self):
        """An image already resized for the request keeps its size; the processor's
        672 cap would otherwise shrink 1008x672 to 672x448."""
        self.processor._processor.image_processor = MiniMaxM31ImageProcessor(
            max_size=(672, 672)
        )
        result = self.processor.process_mm_data(
            None, images=[_image(1008, 672)], input_ids=[10], images_resized=True
        )
        self.assertEqual(result["image_grid_thw"].tolist(), [[1, 48, 72]])

    def test_epd_rebuild_matches_colocated_expansion(self):
        """EPD prompts expand like colocated ones, and encoder rows split per item and video frame."""
        self.processor._video_placeholder_text = lambda grid, timestamps: "video"
        ids = [101, 10, 102, 11, 103]
        output = self.processor.get_validated_mm_data(
            ids,
            {
                Modality.IMAGE: torch.zeros(2, 1),
                Modality.VIDEO: torch.zeros(4, 1),
            },
            img_grid_thw=torch.tensor([[1, 2, 4]]),
            video_grid_thw=torch.tensor([[2, 2, 4]]),
        )
        self.assertEqual(
            output.input_ids, self.process(ids, images=[object()], videos=[object()])
        )
        self.assertEqual(
            [item.offsets for item in output.mm_items],
            [[(2, 3)], [(8, 9), (13, 14)]],
        )


class TestMiniMaxM31FeatureTransportDtype(CustomTestCase):
    def test_model_dtype_transport_keeps_encoder_input(self):
        """Features cast to the model dtype before transport must reach the vision
        encoder bit for bit as the fp32 features did, at half the bytes."""
        processor = object.__new__(MiniMaxM3VLProcessor)
        processor._tokenizer = None
        processor.feature_dtype = torch.bfloat16
        pixel_values = torch.randn(
            256, 1176, generator=torch.Generator().manual_seed(0)
        )
        item = SimpleNamespace(feature=pixel_values.clone())
        processor._postprocess_mm_items_before_transport([item], images=None)

        self.assertEqual(item.feature.dtype, torch.bfloat16)
        weight = torch.empty(1, dtype=torch.bfloat16)
        vision_tower = SimpleNamespace(
            vision_model=SimpleNamespace(
                embeddings=SimpleNamespace(
                    patch_embedding=SimpleNamespace(weight=weight)
                )
            ),
            dtype=torch.bfloat16,
        )
        self.assertTrue(
            torch.equal(
                _stack_pixel_values(vision_tower, [item]),
                _stack_pixel_values(
                    vision_tower, [SimpleNamespace(feature=pixel_values)]
                ),
            )
        )


class TestMiniMaxM31EncoderPreprocessing(CustomTestCase):
    def test_encoder_images_keep_per_item_resize(self):
        """The encoder must honor each image's max_long_side_pixel like the colocated path."""
        image = _image(500, 900)
        output = preprocess_for_encoder(
            [{"type": "image", "image": image, "max_long_side_pixel": 448}, image],
            Modality.IMAGE,
            processor=SimpleNamespace(
                image_processor=MiniMaxM31ImageProcessor(max_size=(672, 672))
            ),
            mm_process_config={},
        )
        self.assertEqual(output["image_grid_thw"].tolist(), [[1, 32, 18], [1, 64, 36]])


class TestMiniMaxM31Placeholders(CustomTestCase):
    def test_only_m3_media_tokens_are_placeholders(self):
        """User text such as "<image>" must not count as a media placeholder."""

        def fake_base_init(self, *args, **kwargs):
            self.image_config = {}
            self.video_config = {}
            self.requested_mm_decode_slots = 1

        tokenizer = Mock(convert_tokens_to_ids=Mock(return_value=1))
        with patch.object(BaseMultimodalProcessor, "__init__", fake_base_init):
            processor = MiniMaxM3VLProcessor(
                None, None, SimpleNamespace(tokenizer=tokenizer)
            )
        prompt = (
            "<image> <|image|> <|image_pad|> <video> <|video|> ]<]image[>[ ]<]video[>["
        )
        self.assertEqual(
            processor.mm_tokens.get_combined_regex().findall(prompt),
            ["]<]image[>[", "]<]video[>["],
        )


def _asymmetric_quadrant_image(width: int = 96, height: int = 48) -> Image.Image:
    """Non-square image with distinct quadrants and gradient breaking all D4 symmetries."""
    ys, xs = np.meshgrid(
        np.linspace(0, 31, height, dtype=np.uint8),
        np.linspace(0, 47, width, dtype=np.uint8),
        indexing="ij",
    )
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    mid_h, mid_w = height // 2, width // 2
    arr[:mid_h, :mid_w] = np.stack(
        [
            200 + (ys[:mid_h, :mid_w] % 40),
            20 + xs[:mid_h, :mid_w],
            np.full((mid_h, mid_w), 30, dtype=np.uint8),
        ],
        axis=-1,
    )
    arr[:mid_h, mid_w:] = np.stack(
        [
            np.full((mid_h, width - mid_w), 25, dtype=np.uint8),
            190 + (ys[:mid_h, mid_w:] % 50),
            40 + xs[:mid_h, mid_w:],
        ],
        axis=-1,
    )
    arr[mid_h:, :mid_w] = np.stack(
        [
            35 + ys[mid_h:, :mid_w],
            np.full((height - mid_h, mid_w), 45, dtype=np.uint8),
            180 + (xs[mid_h:, :mid_w] % 60),
        ],
        axis=-1,
    )
    arr[mid_h:, mid_w:] = np.stack(
        [
            180 + (ys[mid_h:, mid_w:] % 50),
            170 + (xs[mid_h:, mid_w:] % 60),
            np.full((height - mid_h, width - mid_w), 20, dtype=np.uint8),
        ],
        axis=-1,
    )
    return Image.fromarray(arr, mode="RGB")


def _jpeg_with_exif_orientation(image: Image.Image, orientation: int | None) -> bytes:
    buf = io.BytesIO()
    if orientation is None:
        image.save(buf, format="JPEG", quality=95)
    else:
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        image.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


class _TokenizerStub:
    def __init__(self, tok_map: dict[str, int]):
        self.tok_map = dict(tok_map)
        self.id_to_tok = {v: k for k, v in tok_map.items()}
        self.bos_token = None
        self.chat_template = None

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.tok_map.get(token, 999)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        idx = 0
        ordered = sorted(self.tok_map.items(), key=lambda kv: -len(kv[0]))
        while idx < len(text):
            for tok_str, tok_id in ordered:
                if text.startswith(tok_str, idx):
                    tokens.append(tok_id)
                    idx += len(tok_str)
                    break
            else:
                tokens.append(200 + (ord(text[idx]) % 50))
                idx += 1
        return tokens

    def decode(self, ids) -> str:
        out = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid in self.id_to_tok:
                out.append(self.id_to_tok[tid])
            elif 200 <= tid < 250:
                out.append(chr(ord("a") + (tid % 26)))
            else:
                out.append("x")
        return "".join(out)

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        encoded = self.encode(text, add_special_tokens=add_special_tokens)
        return SimpleNamespace(input_ids=torch.tensor([encoded], dtype=torch.long))


def _build_real_m31_processor(
    testcase: CustomTestCase,
    *,
    hf_config=None,
    image_config=None,
    video_config=None,
    max_size=(672, 672),
    processor_cls=MiniMaxM3VLProcessor,
) -> MiniMaxM3VLProcessor:
    image_processor = MiniMaxM31ImageProcessor(max_size=max_size)
    tok_map = {
        MiniMaxM3VLProcessor.IMAGE_TOKEN: 10,
        MiniMaxM3VLProcessor.VIDEO_TOKEN: 11,
        MiniMaxM3VLProcessor.IMAGE_START_TOKEN: 12,
        MiniMaxM3VLProcessor.IMAGE_END_TOKEN: 13,
    }
    tokenizer = _TokenizerStub(tok_map)

    class _HFProcessorStub:
        def __init__(self, tok, img_proc, vid_proc):
            self.tokenizer = tok
            self.image_processor = img_proc
            self.video_processor = vid_proc

        def __call__(
            self,
            text=None,
            images=None,
            videos=None,
            return_tensors="pt",
            images_kwargs=None,
            **kwargs,
        ):
            out = {}
            if text is not None:
                raw_text = text[0] if isinstance(text, list) else text
                ids = self.tokenizer.encode(raw_text, add_special_tokens=False)
                out["input_ids"] = torch.tensor([ids], dtype=torch.long)
            if images is not None:
                img_out = self.image_processor(
                    images=images,
                    return_tensors=return_tensors,
                    **(images_kwargs or {}),
                )
                out.update(img_out)
                if text is not None:
                    grids = img_out["image_grid_thw"].tolist()
                    expanded = []
                    g_idx = 0
                    for tid in out["input_ids"][0].tolist():
                        if tid == 10 and g_idx < len(grids):
                            t, h, w = grids[g_idx]
                            g_idx += 1
                            n = (t * h * w) // (self.image_processor.merge_size**2)
                            expanded.extend([12] + [10] * n + [13])
                        else:
                            expanded.append(tid)
                    out["input_ids"] = torch.tensor([expanded], dtype=torch.long)
            return out

    hf_processor = _HFProcessorStub(
        tokenizer, image_processor, MiniMaxM31VideoProcessor(max_size=max_size)
    )

    def fake_base_init(proc, _hf_cfg, _srv_args, hf_proc, *args, **kwargs):
        proc.hf_config = _hf_cfg
        proc.server_args = _srv_args
        proc._processor = hf_proc
        proc._tokenizer = hf_proc.tokenizer
        proc._tokenizer_auto_adds_specials = False
        proc.skip_tokenizer_init = False
        proc.image_config = dict(image_config or {})
        proc.video_config = dict(video_config or {})
        proc.audio_config = {}
        proc.requested_mm_decode_slots = 1
        proc.mm_processor_worker_num = 1
        proc.mm_processor_executor = None
        proc.mm_preprocess_cache = None
        proc._video_decode_device = "cpu"
        proc._gpu_image_decode_override = False
        proc.disable_fast_image_processor = True
        proc._pixel_values_dtype = None
        proc.FEATURE_NAMES = [
            "pixel_values",
            "pixel_values_videos",
            "audio_features",
            "input_features",
        ]
        proc.ATTR_NAME_TO_MODALITY = {
            "pixel_values": Modality.IMAGE,
            "image_grid_thw": Modality.IMAGE,
            "pixel_values_videos": Modality.VIDEO,
            "video_grid_thw": Modality.VIDEO,
        }
        proc._feature_transport = SimpleNamespace(
            keep_mm_features_on_device=False,
            mm_feature_transport="default",
            prepare_mm_items_for_transport=lambda items: items,
        )
        proc.io_executor = MediaThreadPool(max_workers=2)
        testcase.addCleanup(proc.io_executor.shutdown)
        proc.video_preprocess_executor = MediaThreadPool(max_workers=1)
        testcase.addCleanup(proc.video_preprocess_executor.shutdown)
        proc.hash_executor = MultimodalHashExecutor()
        testcase.addCleanup(proc.hash_executor.shutdown)

    with patch.object(BaseMultimodalProcessor, "__init__", fake_base_init):
        processor = processor_cls(hf_config, None, hf_processor)
    processor.feature_dtype = torch.bfloat16
    return processor


class TestMiniMaxM31HeaderIdentityAndExifParity(CustomTestCase):
    @staticmethod
    def _png_bytes(width: int, height: int, seed: int = 0) -> bytes:
        img = _image(width, height, seed=seed)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @classmethod
    def _png_data_url(cls, width: int, height: int, seed: int = 0) -> str:
        raw = cls._png_bytes(width, height, seed=seed)
        return "data:image/png;base64," + base64.b64encode(raw).decode()

    def test_colocated_decode_metadata_and_epd_share_exact_hash_and_tokens(self):
        class _RoleHfConfig:
            def __init__(self, *, encoder_only=False, language_only=False):
                self._payload = {
                    "model_type": "minimax_m3_vl",
                    "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
                    "vision_config": {"patch_size": 14},
                    "encoder_only": encoder_only,
                    "language_only": language_only,
                    "language_model_only": False,
                }

            def to_dict(self):
                return dict(self._payload)

        colocated = _build_real_m31_processor(
            self, hf_config=_RoleHfConfig(language_only=True)
        )
        decode_meta = _build_real_m31_processor(
            self,
            hf_config=_RoleHfConfig(language_only=False),
            video_config={"fps": 2.0, "max_frames": 64},
        )
        epd_enc = _build_real_m31_processor(
            self, hf_config=_RoleHfConfig(encoder_only=True)
        )

        img_a = self._png_data_url(500, 900, seed=7)
        img_b = ImageData(
            url=self._png_data_url(1500, 1000, seed=11), max_long_side_pixel=252
        )
        sources = [img_a, img_b]
        digests = [snapshot_media(s).content_digest for s in sources]
        prompt_ids = [101, 10, 102, 10, 103]

        full_out = asyncio.run(
            colocated.process_mm_data_async(
                image_data=sources,
                audio_data=None,
                input_text=list(prompt_ids),
                request_obj=SimpleNamespace(mm_content_hashes=digests, video_data=None),
            )
        )

        # Decode metadata path must never decode pixels or invoke image_processor.__call__
        decode_meta.load_mm_data = AsyncMock(
            side_effect=AssertionError("decode metadata must not load pixels")
        )
        decode_meta._processor.image_processor = Mock(
            wraps=decode_meta._processor.image_processor,
            side_effect=AssertionError("decode metadata must not run image_processor"),
        )
        decode_meta._processor.image_processor.patch_size = 14
        decode_meta._processor.image_processor.merge_size = 2
        decode_meta._processor.image_processor.max_size = (672, 672)
        decode_meta._processor.image_processor.size = {"height": 672, "width": 672}
        meta_out = asyncio.run(
            decode_meta.process_mm_metadata_async(
                image_data=sources,
                audio_data=None,
                input_text=list(prompt_ids),
                request_obj=SimpleNamespace(mm_content_hashes=digests, video_data=None),
            )
        )
        self.assertIsNotNone(meta_out)
        self.assertEqual(
            colocated._ensure_processor_fingerprint(),
            decode_meta._ensure_processor_fingerprint(),
        )
        self.assertEqual(meta_out.input_ids, full_out.input_ids)
        self.assertEqual(meta_out.padded_input_ids, full_out.padded_input_ids)

        epd_grids = []
        epd_hashes = []
        epd_keys = []
        for idx, (src, dig) in enumerate(zip(sources, digests)):
            snap, plan, grid, item_hash = epd_enc.epd_image_identity(src, dig)
            epd_grids.append(grid)
            epd_hashes.append(item_hash)
            epd_keys.append(plan.key)
            pix, grid_thw = epd_enc.epd_preprocess_image(snap, plan)
            self.assertEqual(grid_thw.tolist(), [grid])
            torch.testing.assert_close(pix, full_out.mm_items[idx].feature)

        epd_out = epd_enc.build_epd_image_output(
            prompt_ids,
            torch.tensor(epd_grids, dtype=torch.long),
            epd_hashes,
            artifact_keys=epd_keys,
        )
        colocated.finalize_cache_identities(full_out)
        decode_meta.finalize_cache_identities(meta_out)
        epd_enc.finalize_cache_identities(epd_out)
        self.assertEqual(
            colocated._ensure_processor_fingerprint(),
            epd_enc._ensure_processor_fingerprint(),
        )
        self.assertEqual(epd_out.input_ids, full_out.input_ids)
        self.assertEqual(epd_out.padded_input_ids, full_out.padded_input_ids)
        self.assertEqual(meta_out.padded_input_ids, full_out.padded_input_ids)
        for full_it, meta_it, epd_it in zip(
            full_out.mm_items, meta_out.mm_items, epd_out.mm_items
        ):
            self.assertEqual(len(full_it.identity), 32)
            self.assertEqual(full_it.identity, meta_it.identity)
            self.assertEqual(full_it.identity, epd_it.identity)
            self.assertEqual(full_it.cache_key, meta_it.cache_key)
            self.assertEqual(full_it.cache_key, epd_it.cache_key)
            self.assertEqual(full_it.hash, meta_it.hash)
            self.assertEqual(full_it.hash, epd_it.hash)
            self.assertEqual(full_it.pad_value, meta_it.pad_value)
            self.assertEqual(full_it.pad_value, epd_it.pad_value)
            self.assertEqual(full_it.offsets, meta_it.offsets)
            self.assertEqual(full_it.offsets, epd_it.offsets)
            self.assertIsNone(meta_it.feature)

        epd_arr_out = epd_enc.build_epd_image_output(
            prompt_ids,
            torch.tensor(epd_grids, dtype=torch.long),
            epd_hashes,
            artifact_keys=epd_keys,
            as_array=True,
        )
        epd_enc.finalize_cache_identities(epd_arr_out)
        self.assertEqual(list(epd_arr_out.input_ids), full_out.input_ids)
        self.assertEqual(list(epd_arr_out.padded_input_ids), full_out.padded_input_ids)

        with self.assertRaisesRegex(ValueError, "content hash"):
            epd_enc.epd_image_identity(img_a, digests[1])
        with self.assertRaisesRegex(ValueError, "content hash"):
            asyncio.run(
                decode_meta.process_mm_metadata_async(
                    image_data=[img_a],
                    audio_data=None,
                    input_text=[101, 10, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=[digests[1]], video_data=None
                    ),
                )
            )

    def test_dynamic_resolution_header_planning_parity_and_validation(self):
        raw_png = self._png_bytes(500, 900, seed=19)
        bicubic_src = ImageData(url=raw_png, max_long_side_pixel=448)
        smart_src = ImageData(url=raw_png, preprocess_kwargs={"max_pixels": 448 * 252})
        dict_src = {
            "type": "image",
            "image": raw_png,
            "max_long_side_pixel": 448,
        }
        proc = _build_real_m31_processor(self)
        snap_bi, plan_bi, grid_bi, hash_bi = proc.epd_image_identity(bicubic_src)
        snap_sm_item, plan_sm_item, grid_sm_item, hash_sm_item = (
            proc.epd_image_identity(smart_src)
        )
        _, _, grid_dict, hash_dict = proc.epd_image_identity(dict_src)
        self.assertEqual(grid_bi, [1, 32, 18])
        self.assertEqual(grid_sm_item, [1, 32, 16])
        self.assertEqual(grid_dict, [1, 32, 18])
        self.assertEqual(hash_bi, hash_dict)
        self.assertNotEqual(hash_bi, hash_sm_item)

        pix_bi, _ = proc.epd_preprocess_image(snap_bi, plan_bi)
        pix_sm_item, _ = proc.epd_preprocess_image(snap_sm_item, plan_sm_item)
        self.assertFalse(torch.equal(pix_bi, pix_sm_item))

        smart_proc = _build_real_m31_processor(
            self, image_config={"max_pixels": 200704}
        )
        wide_png = self._png_bytes(1500, 1000, seed=23)
        snap_sm, plan_sm, grid_sm, hash_sm = smart_proc.epd_image_identity(wide_png)
        pix_sm, thw_sm = smart_proc.epd_preprocess_image(snap_sm, plan_sm)
        full_sm = asyncio.run(
            smart_proc.process_mm_data_async(
                image_data=[wide_png],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(thw_sm.tolist(), [grid_sm])
        self.assertEqual(full_sm.mm_items[0].hash, hash_sm)
        torch.testing.assert_close(pix_sm, full_sm.mm_items[0].feature)

        no_resize_proc = _build_real_m31_processor(
            self, image_config={"do_resize": False}
        )
        aligned_png = self._png_bytes(112, 84, seed=29)
        _, _, aligned_grid, _ = no_resize_proc.epd_image_identity(aligned_png)
        self.assertEqual(aligned_grid, [1, 6, 8])

        unaligned_png = self._png_bytes(100, 84, seed=31)
        with self.assertRaisesRegex(ValueError, "do_resize=false"):
            no_resize_proc.epd_image_identity(unaligned_png)

        self.assertIsNone(
            asyncio.run(
                proc.process_mm_metadata_async(
                    image_data=[raw_png],
                    audio_data=None,
                    input_text=[101, 10, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=["v.mp4"]
                    ),
                )
            )
        )

    def test_exif_orientation_parity_across_jpeg_and_pil_inputs(self):
        base_img = _asymmetric_quadrant_image(96, 48)
        proc = _build_real_m31_processor(self)
        prompt_ids = [101, 10, 103]
        orientations = (1, 3, 5, 6, 7, 8)

        jpeg_hashes: dict[int, int] = {}
        pil_hashes: dict[int, int] = {}
        pil_pixels: dict[int, torch.Tensor] = {}

        for orientation in orientations:
            jpeg_bytes = _jpeg_with_exif_orientation(base_img, orientation)
            jpeg_data_url = (
                "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
            )
            pil_from_jpeg = Image.open(io.BytesIO(jpeg_bytes))
            pil_in_memory = base_img.copy()
            pil_in_memory.getexif()[ExifTags.Base.Orientation] = orientation

            expected_grid = [1, 16, 8] if orientation in (5, 6, 7, 8) else [1, 8, 16]

            for label, src in (
                ("jpeg_bytes", jpeg_bytes),
                ("jpeg_data_url", jpeg_data_url),
                ("pil_from_jpeg", pil_from_jpeg),
                ("pil_in_memory", pil_in_memory),
            ):
                with self.subTest(orientation=orientation, source=label):
                    snap, plan, grid, item_hash = proc.epd_image_identity(src)
                    self.assertEqual(grid, expected_grid)

                    epd_pix, epd_thw = proc.epd_preprocess_image(snap, plan)
                    self.assertEqual(epd_thw.tolist(), [expected_grid])

                    meta_out = asyncio.run(
                        proc.process_mm_metadata_async(
                            image_data=[src],
                            audio_data=None,
                            input_text=list(prompt_ids),
                            request_obj=SimpleNamespace(
                                mm_content_hashes=None, video_data=None
                            ),
                        )
                    )
                    self.assertIsNotNone(meta_out)

                    full_out = asyncio.run(
                        proc.process_mm_data_async(
                            image_data=[src],
                            audio_data=None,
                            input_text=list(prompt_ids),
                            request_obj=SimpleNamespace(
                                mm_content_hashes=None, video_data=None
                            ),
                        )
                    )

                    self.assertEqual(meta_out.input_ids, full_out.input_ids)
                    self.assertEqual(
                        meta_out.padded_input_ids, full_out.padded_input_ids
                    )
                    self.assertEqual(meta_out.mm_items[0].hash, item_hash)
                    self.assertEqual(full_out.mm_items[0].hash, item_hash)
                    self.assertEqual(
                        meta_out.mm_items[0].offsets, full_out.mm_items[0].offsets
                    )
                    self.assertEqual(
                        meta_out.mm_items[0]
                        .model_specific_data["image_grid_thw"]
                        .tolist(),
                        [expected_grid],
                    )
                    self.assertEqual(
                        full_out.mm_items[0]
                        .model_specific_data["image_grid_thw"]
                        .tolist(),
                        [expected_grid],
                    )
                    torch.testing.assert_close(epd_pix, full_out.mm_items[0].feature)

                    # Verify orientation was applied once against PIL reference
                    raw_for_ref = (
                        Image.open(io.BytesIO(jpeg_bytes))
                        if label.startswith("jpeg")
                        else (
                            Image.open(io.BytesIO(jpeg_bytes))
                            if label == "pil_from_jpeg"
                            else pil_in_memory
                        )
                    )
                    ref_oriented = (
                        ImageOps.exif_transpose(raw_for_ref).convert("RGB")
                        if orientation != 1
                        else raw_for_ref.convert("RGB")
                    )
                    expected_hw = (
                        (224, 112) if orientation in (5, 6, 7, 8) else (112, 224)
                    )
                    ref_resized = ref_oriented.resize(
                        (expected_hw[1], expected_hw[0]), Image.Resampling.BICUBIC
                    )
                    ref_pix = proc._processor.image_processor(
                        images=[ref_resized], return_tensors="pt", do_resize=False
                    )["pixel_values"].to(proc.feature_dtype)
                    torch.testing.assert_close(epd_pix, ref_pix)

                    if label == "jpeg_bytes":
                        jpeg_hashes[orientation] = item_hash
                    elif label == "pil_in_memory":
                        pil_hashes[orientation] = item_hash
                        pil_pixels[orientation] = epd_pix

            # Caller PIL objects must not be mutated in place
            self.assertEqual(pil_from_jpeg.size, (96, 48))
            self.assertEqual(
                pil_from_jpeg.getexif()[ExifTags.Base.Orientation], orientation
            )
            self.assertEqual(pil_in_memory.size, (96, 48))
            self.assertEqual(
                pil_in_memory.getexif()[ExifTags.Base.Orientation], orientation
            )

        # Effective orientation is reflected in cache identity hashes and pixels
        self.assertEqual(len(set(jpeg_hashes.values())), len(orientations))
        self.assertEqual(len(set(pil_hashes.values())), len(orientations))
        for idx, o1 in enumerate(orientations):
            for o2 in orientations[idx + 1 :]:
                self.assertFalse(torch.equal(pil_pixels[o1], pil_pixels[o2]))

    def test_disabled_exif_orientation_and_malformed_exif_or_headers(self):
        class _NoExifMiniMaxProcessor(MiniMaxM3VLProcessor):
            apply_exif_orientation = False

        base_img = _asymmetric_quadrant_image(96, 48)
        jpeg_rot6 = _jpeg_with_exif_orientation(base_img, 6)
        pil_rot6 = base_img.copy()
        pil_rot6.getexif()[ExifTags.Base.Orientation] = 6
        pil_rot1 = base_img.copy()
        pil_rot1.getexif()[ExifTags.Base.Orientation] = 1
        prompt_ids = [101, 10, 103]

        default_proc = _build_real_m31_processor(self)
        inst_no_exif_proc = _build_real_m31_processor(self)
        inst_no_exif_proc.apply_exif_orientation = False
        cls_no_exif_proc = _build_real_m31_processor(
            self, processor_cls=_NoExifMiniMaxProcessor
        )

        _, _, grid_on, hash_jpeg_on = default_proc.epd_image_identity(jpeg_rot6)
        self.assertEqual(grid_on, [1, 16, 8])

        for mode_label, proc in (
            ("instance_false", inst_no_exif_proc),
            ("subclass_false", cls_no_exif_proc),
        ):
            for src_label, src in (("jpeg", jpeg_rot6), ("pil", pil_rot6)):
                with self.subTest(mode=mode_label, source=src_label):
                    snap, plan, grid_off, hash_off = proc.epd_image_identity(src)
                    # Stored 96x48 orientation is preserved without W/H swap
                    self.assertEqual(grid_off, [1, 8, 16])
                    self.assertNotEqual(hash_off, hash_jpeg_on)

                    epd_pix, epd_thw = proc.epd_preprocess_image(snap, plan)
                    self.assertEqual(epd_thw.tolist(), [[1, 8, 16]])

                    meta_out = asyncio.run(
                        proc.process_mm_metadata_async(
                            image_data=[src],
                            audio_data=None,
                            input_text=list(prompt_ids),
                            request_obj=SimpleNamespace(
                                mm_content_hashes=None, video_data=None
                            ),
                        )
                    )
                    full_out = asyncio.run(
                        proc.process_mm_data_async(
                            image_data=[src],
                            audio_data=None,
                            input_text=list(prompt_ids),
                            request_obj=SimpleNamespace(
                                mm_content_hashes=None, video_data=None
                            ),
                        )
                    )
                    self.assertEqual(meta_out.input_ids, full_out.input_ids)
                    self.assertEqual(
                        meta_out.padded_input_ids, full_out.padded_input_ids
                    )
                    self.assertEqual(meta_out.mm_items[0].hash, hash_off)
                    self.assertEqual(full_out.mm_items[0].hash, hash_off)
                    torch.testing.assert_close(epd_pix, full_out.mm_items[0].feature)

            # With apply_exif_orientation=False, PIL orientation=6 and orientation=1
            # produce identical unrotated pixels and share the same identity hash.
            _, _, _, hash_pil_rot6_off = proc.epd_image_identity(pil_rot6)
            _, _, _, hash_pil_rot1_off = proc.epd_image_identity(pil_rot1)
            self.assertEqual(hash_pil_rot6_off, hash_pil_rot1_off)
            if proc is inst_no_exif_proc:
                _, _, _, hash_pil_rot1_on = default_proc.epd_image_identity(pil_rot1)
                self.assertEqual(hash_pil_rot1_off, hash_pil_rot1_on)

        # Out-of-range EXIF orientation tag (99) and SyntaxError from getexif()
        # fall back to unrotated orientation 1 across header planning and pixel decode.
        jpeg_invalid_tag = _jpeg_with_exif_orientation(base_img, 99)
        snap_inv, plan_inv, grid_inv, hash_inv = default_proc.epd_image_identity(
            jpeg_invalid_tag
        )
        self.assertEqual(grid_inv, [1, 8, 16])
        pix_inv, _ = default_proc.epd_preprocess_image(snap_inv, plan_inv)
        full_inv = asyncio.run(
            default_proc.process_mm_data_async(
                image_data=[jpeg_invalid_tag],
                audio_data=None,
                input_text=list(prompt_ids),
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(full_inv.mm_items[0].hash, hash_inv)
        torch.testing.assert_close(pix_inv, full_inv.mm_items[0].feature)

        plain_jpeg = _jpeg_with_exif_orientation(base_img, None)
        with patch.object(
            Image.Image, "getexif", side_effect=SyntaxError("corrupt EXIF")
        ):
            snap_corrupt, plan_corrupt, grid_corrupt, hash_corrupt = (
                default_proc.epd_image_identity(plain_jpeg)
            )
            pix_corrupt, _ = default_proc.epd_preprocess_image(
                snap_corrupt, plan_corrupt
            )
            meta_corrupt = asyncio.run(
                default_proc.process_mm_metadata_async(
                    image_data=[plain_jpeg],
                    audio_data=None,
                    input_text=list(prompt_ids),
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
            full_corrupt = asyncio.run(
                default_proc.process_mm_data_async(
                    image_data=[plain_jpeg],
                    audio_data=None,
                    input_text=list(prompt_ids),
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        self.assertEqual(grid_corrupt, [1, 8, 16])
        self.assertEqual(meta_corrupt.padded_input_ids, full_corrupt.padded_input_ids)
        self.assertEqual(full_corrupt.mm_items[0].hash, hash_corrupt)
        torch.testing.assert_close(pix_corrupt, full_corrupt.mm_items[0].feature)

        # Malformed image container header returns None cleanly (or raises ValueError on mismatched hash).
        corrupt_header = b"not-a-valid-image-header"
        self.assertIsNone(default_proc.epd_image_identity(corrupt_header))
        self.assertIsNone(
            asyncio.run(
                default_proc.process_mm_metadata_async(
                    image_data=[corrupt_header],
                    audio_data=None,
                    input_text=list(prompt_ids),
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "content hash"):
            default_proc.epd_image_identity(
                corrupt_header, snapshot_media(plain_jpeg).content_digest
            )

    def test_snapshot_pil_clears_stale_exif_xmp_and_failed_serialization(self):
        """In-place EXIF clearing, XMP orientation suppression, and failed EXIF
        serialization must not leave stale orientation bytes in PIL snapshots."""
        proc = _build_real_m31_processor(self)
        base_img = _asymmetric_quadrant_image(96, 48)
        xmp = (
            b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
            b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" '
            b'tiff:Orientation="6"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        ex_in = Image.Exif()
        ex_in[ExifTags.Base.Orientation] = 6
        buf = io.BytesIO()
        base_img.save(buf, format="JPEG", exif=ex_in.tobytes(), xmp=xmp)
        raw_jpeg_xmp = buf.getvalue()

        with Image.open(io.BytesIO(raw_jpeg_xmp)) as opened:
            opened.load()
            _, _, grid_before, hash_before = proc.epd_image_identity(opened)
            self.assertEqual(grid_before, [1, 16, 8])

            opened.getexif().clear()
            snap = snapshot_media(opened)
            self.assertNotIn("exif", snap.data.info)
            self.assertNotIn("xmp", snap.data.info)
            self.assertIsNone(snap.data.getexif().get(ExifTags.Base.Orientation))

            id_snap, plan, grid, item_hash = proc.epd_image_identity(opened)
            self.assertEqual(grid, [1, 8, 16])
            self.assertNotEqual(item_hash, hash_before)
            epd_pix, epd_thw = proc.epd_preprocess_image(id_snap, plan)
            self.assertEqual(epd_thw.tolist(), [[1, 8, 16]])

            prompt_ids = [101, 10, 103]
            out_meta = asyncio.run(
                proc.process_mm_metadata_async(
                    image_data=[opened],
                    audio_data=None,
                    input_text=list(prompt_ids),
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
            out_full = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[opened],
                    audio_data=None,
                    input_text=list(prompt_ids),
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
            self.assertEqual(out_meta.input_ids, out_full.input_ids)
            self.assertEqual(out_meta.padded_input_ids, out_full.padded_input_ids)
            self.assertEqual(
                out_meta.mm_items[0].identity, out_full.mm_items[0].identity
            )
            self.assertEqual(out_meta.mm_items[0].hash, item_hash)
            self.assertEqual(out_full.mm_items[0].hash, item_hash)
            torch.testing.assert_close(
                epd_pix, out_full.mm_items[0].feature, atol=0.0, rtol=0.0
            )

        with Image.open(io.BytesIO(raw_jpeg_xmp)) as opened_err:
            opened_err.load()
            opened_err.getexif()[ExifTags.Base.Orientation] = 1
            with patch.object(
                Image.Exif, "tobytes", side_effect=RuntimeError("corrupt exif")
            ):
                snap_err = snapshot_media(opened_err)
            self.assertNotIn("exif", snap_err.data.info)
            self.assertIsNone(snap_err.data.getexif().get(ExifTags.Base.Orientation))

    def test_encoder_hook_and_string_prompt_preserve_server_do_resize_false(self):
        """Production preprocess_for_encoder, full string/token paths, and header
        metadata must produce identical grids and pixels when do_resize=False."""
        from sglang.srt.multimodal.processors.minimax_m3_vl import (
            preprocess_for_encoder,
        )

        proc = _build_real_m31_processor(self, image_config={"do_resize": False})
        raw_png = self._png_bytes(112, 84, seed=41)
        pil_img = Image.open(io.BytesIO(raw_png)).convert("RGB")

        snap, plan, header_grid, header_hash = proc.epd_image_identity(raw_png)
        self.assertEqual(header_grid, [1, 6, 8])

        enc_out = preprocess_for_encoder(
            [pil_img],
            Modality.IMAGE,
            processor=proc._processor,
            mm_process_config={"image": {"do_resize": False}},
        )
        self.assertEqual(enc_out["image_grid_thw"].tolist(), [[1, 6, 8]])

        full_tok = asyncio.run(
            proc.process_mm_data_async(
                image_data=[raw_png],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        full_str = asyncio.run(
            proc.process_mm_data_async(
                image_data=[raw_png],
                audio_data=None,
                input_text="hi ]<]image[>[ bye",
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        meta_out = asyncio.run(
            proc.process_mm_metadata_async(
                image_data=[raw_png],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            full_tok.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 6, 8]],
        )
        self.assertEqual(
            full_str.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 6, 8]],
        )
        self.assertEqual(meta_out.input_ids, full_tok.input_ids)
        self.assertEqual(full_tok.mm_items[0].hash, header_hash)
        self.assertEqual(full_str.mm_items[0].hash, header_hash)
        torch.testing.assert_close(
            enc_out["pixel_values"].to(proc.feature_dtype),
            full_tok.mm_items[0].feature,
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            full_str.mm_items[0].feature,
            full_tok.mm_items[0].feature,
            atol=0.0,
            rtol=0.0,
        )

        # Discriminating conflicting server config: an aligned 840x420 image
        # shrinks to 224x112 ([1, 8, 16]) or 672x336 ([1, 24, 48]) if resizing is
        # re-enabled, so native [1, 30, 60] + exact pixel parity proves per-item
        # do_resize=False survives super().process_mm_data on the string path.
        large_png = self._png_bytes(840, 420, seed=43)
        conflict_proc = _build_real_m31_processor(
            self, image_config={"do_resize": True, "max_size": (224, 224)}
        )
        per_item_no_resize = {"image": large_png, "do_resize": False}
        conflict_tok = asyncio.run(
            conflict_proc.process_mm_data_async(
                image_data=[per_item_no_resize],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        conflict_str = asyncio.run(
            conflict_proc.process_mm_data_async(
                image_data=[per_item_no_resize],
                audio_data=None,
                input_text="hi ]<]image[>[ bye",
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            conflict_str.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 30, 60]],
        )
        torch.testing.assert_close(
            conflict_str.mm_items[0].feature,
            conflict_tok.mm_items[0].feature,
            atol=0.0,
            rtol=0.0,
        )

    def test_png_header_planning_skips_pixel_decode_and_tiff_falls_back(self):
        """Header planning must avoid decoding PNG pixels (plain and post-IDAT eXIf)
        and conservatively fall back on orientation-6 TIFF instead of double-swapping."""
        import struct
        import zlib

        proc = _build_real_m31_processor(self)
        base_img = _asymmetric_quadrant_image(96, 48)
        plain_buf = io.BytesIO()
        base_img.save(plain_buf, format="PNG")
        plain_png = plain_buf.getvalue()

        ex_in = Image.Exif()
        ex_in[ExifTags.Base.Orientation] = 6
        exif_bytes = ex_in.tobytes()
        exif_payload = (
            exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes
        )
        chunk = (
            struct.pack(">I", len(exif_payload))
            + b"eXIf"
            + exif_payload
            + struct.pack(">I", zlib.crc32(b"eXIf" + exif_payload) & 0xFFFFFFFF)
        )
        post_idat_png = plain_png[:-12] + chunk + plain_png[-12:]

        with patch.object(
            Image.Image,
            "load",
            side_effect=AssertionError("PNG header planning must not decode pixels"),
        ):
            _, plan_plain, grid_plain, _ = proc.epd_image_identity(plain_png)
            _, plan_exif, grid_exif, _ = proc.epd_image_identity(post_idat_png)
        self.assertEqual(grid_plain, [1, 8, 16])
        self.assertEqual(grid_exif, [1, 16, 8])
        self.assertNotEqual(plan_plain.key, plan_exif.key)

        full_exif = asyncio.run(
            proc.process_mm_data_async(
                image_data=[post_idat_png],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            full_exif.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 16, 8]],
        )

        tiff_buf = io.BytesIO()
        base_img.save(tiff_buf, format="TIFF", tiffinfo={ExifTags.Base.Orientation: 6})
        tiff_bytes = tiff_buf.getvalue()
        self.assertIsNone(proc.epd_image_identity(tiff_bytes))
        full_tiff = asyncio.run(
            proc.process_mm_data_async(
                image_data=[tiff_bytes],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            full_tiff.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 16, 8]],
        )

        # PNG with eXIf lacking Orientation + XMP Orientation=6, and PNG with
        # compressed Raw profile type exif Orientation=6 must both fall back
        # conservatively from header planning and decode to [1, 16, 8].
        from PIL import PngImagePlugin

        ex_sw = Image.Exif()
        ex_sw[ExifTags.Base.Software] = "TestSoft"
        xmp_xml = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" '
            'tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
        )
        info_xmp = PngImagePlugin.PngInfo()
        info_xmp.add_itxt("XML:com.adobe.xmp", xmp_xml)
        buf_sw_xmp = io.BytesIO()
        base_img.save(buf_sw_xmp, format="PNG", exif=ex_sw.tobytes(), pnginfo=info_xmp)
        png_sw_xmp = buf_sw_xmp.getvalue()
        self.assertIsNone(proc.epd_image_identity(png_sw_xmp))
        out_sw_xmp = asyncio.run(
            proc.process_mm_data_async(
                image_data=[png_sw_xmp],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            out_sw_xmp.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 16, 8]],
        )

        raw_prof_hex = exif_bytes.hex()
        info_raw = PngImagePlugin.PngInfo()
        info_raw.add_text(
            "Raw profile type exif",
            f"\nexif\n{len(exif_bytes):8d}\n{raw_prof_hex}\n",
            zip=True,
        )
        buf_raw_prof = io.BytesIO()
        base_img.save(buf_raw_prof, format="PNG", pnginfo=info_raw)
        png_raw_prof = buf_raw_prof.getvalue()
        self.assertIsNone(proc.epd_image_identity(png_raw_prof))
        out_raw_prof = asyncio.run(
            proc.process_mm_data_async(
                image_data=[png_raw_prof],
                audio_data=None,
                input_text=[101, 10, 103],
                request_obj=SimpleNamespace(mm_content_hashes=None, video_data=None),
            )
        )
        self.assertEqual(
            out_raw_prof.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 16, 8]],
        )

    def test_full_256bit_identity_budget_expansion_and_resize_validation(self):
        """Full 256-bit artifact keys distinguish colliding 64-bit hashes, admitted
        snapshots avoid media-budget double-charging, metadata checks wrapper/length
        strictly, and resize/audio bounds are validated."""
        from sglang.srt.multimodal.media_budget import media_budget

        proc = _build_real_m31_processor(self)
        key_a = "sha256:" + "aa" * 8 + "11" * 24
        key_b = "sha256:" + "aa" * 8 + "22" * 24
        out_a = proc.build_epd_image_output(
            [101, 10, 103],
            torch.tensor([[1, 2, 2]], dtype=torch.long),
            [0xAAAAAAAAAAAAAAAA],
            artifact_keys=[key_a],
        )
        out_b = proc.build_epd_image_output(
            [101, 10, 103],
            torch.tensor([[1, 2, 2]], dtype=torch.long),
            [0xAAAAAAAAAAAAAAAA],
            artifact_keys=[key_b],
        )
        self.assertEqual(out_a.mm_items[0].hash, out_b.mm_items[0].hash)
        self.assertNotEqual(out_a.mm_items[0].identity, out_b.mm_items[0].identity)

        # Without artifact_keys, metadata-only items get unique uncached identities
        # and tensor-backed items hash actual tensor contents (no scalar collision).
        uncached_1 = proc.build_epd_image_output(
            [101, 10, 103], torch.tensor([[1, 2, 2]], dtype=torch.long), [None]
        )
        uncached_2 = proc.build_epd_image_output(
            [101, 10, 103], torch.tensor([[1, 2, 2]], dtype=torch.long), [None]
        )
        self.assertNotEqual(
            uncached_1.mm_items[0].identity, uncached_2.mm_items[0].identity
        )
        emb_1 = proc.build_epd_image_output(
            [101, 10, 103],
            torch.tensor([[1, 2, 2]], dtype=torch.long),
            [42],
            embeddings=[torch.zeros((1, 8))],
        )
        emb_2 = proc.build_epd_image_output(
            [101, 10, 103],
            torch.tensor([[1, 2, 2]], dtype=torch.long),
            [42],
            embeddings=[torch.ones((1, 8))],
        )
        self.assertNotEqual(emb_1.mm_items[0].identity, emb_2.mm_items[0].identity)

        raw_png = self._png_bytes(96, 48, seed=53)
        with media_budget(len(raw_png) + 64):
            budget_out = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[raw_png],
                    audio_data=None,
                    input_text=[101, 10, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        self.assertEqual(len(budget_out.mm_items), 1)

        # Fallback snapshots (orientation-6 TIFF alone and mixed PNG + TIFF) must
        # also reuse their already-charged buffers without double-charging.
        tiff_buf = io.BytesIO()
        _asymmetric_quadrant_image(96, 48).save(
            tiff_buf, format="TIFF", tiffinfo={ExifTags.Base.Orientation: 6}
        )
        raw_tiff = tiff_buf.getvalue()
        with media_budget(len(raw_tiff) + 64):
            tiff_out = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[raw_tiff],
                    audio_data=None,
                    input_text=[101, 10, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        self.assertEqual(len(tiff_out.mm_items), 1)
        with media_budget(len(raw_png) + len(raw_tiff) + 64):
            mixed_out = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[raw_png, raw_tiff],
                    audio_data=None,
                    input_text=[101, 10, 102, 10, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        self.assertEqual(len(mixed_out.mm_items), 2)

        # Complete _tm_process_mm_data metadata->full fallback on static PD decode
        # (language_only=False) must also stay within a single-copy media budget.
        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.managers import tokenizer_manager as tm_mod

        tm_stub = SimpleNamespace(
            mm_processor=proc,
            max_req_input_len=None,
            _skip_decode_mm_receiver=False,
        )
        with rc_mod.get_context().override_server_args(
            disaggregation_mode="decode",
            enable_pd_role_switch=False,
            language_only=False,
            decode_mm_metadata_only=True,
        ):
            tiff_req = SimpleNamespace(
                image_data=[raw_tiff],
                audio_data=None,
                video_data=None,
                mm_content_hashes=None,
            )
            with media_budget(len(raw_tiff) + 64):
                fb_tiff = asyncio.run(
                    tm_mod._tm_process_mm_data(tm_stub, tiff_req, [101, 10, 103])
                )
            self.assertEqual(len(fb_tiff.mm_items), 1)

            mixed_req = SimpleNamespace(
                image_data=[raw_png, raw_tiff],
                audio_data=None,
                video_data=None,
                mm_content_hashes=None,
            )
            with media_budget(len(raw_png) + len(raw_tiff) + 64):
                fb_mixed = asyncio.run(
                    tm_mod._tm_process_mm_data(
                        tm_stub, mixed_req, [101, 10, 102, 10, 103]
                    )
                )
            self.assertEqual(len(fb_mixed.mm_items), 2)

        with self.assertRaisesRegex(ValueError, "Expanded media tokens"):
            proc.build_epd_image_output(
                [101, 10, 10, 103],
                torch.tensor([[1, 2, 4]], dtype=torch.long),
                [1],
            )
        with self.assertRaisesRegex(ValueError, "context length"):
            proc.build_epd_image_output(
                [101, 10, 103],
                torch.tensor([[1, 8, 16]], dtype=torch.long),
                [1],
                max_req_input_len=10,
            )

        with self.assertRaisesRegex(ValueError, "does not accept audio"):
            asyncio.run(
                proc.process_mm_data_async(
                    image_data=None,
                    audio_data=[b"fake-audio"],
                    input_text=[101, 103],
                    request_obj=SimpleNamespace(
                        mm_content_hashes=None, video_data=None
                    ),
                )
            )
        bad_zero_proc = _build_real_m31_processor(self, image_config={"max_pixels": 0})
        with self.assertRaisesRegex(ValueError, "positive integer"):
            bad_zero_proc.epd_image_identity(raw_png)
        min_pix_proc = _build_real_m31_processor(
            self, image_config={"min_pixels": 62720, "max_pixels": 200704}
        )
        _, _, grid_min, _ = min_pix_proc.epd_image_identity(raw_png)
        self.assertGreaterEqual(grid_min[1] * grid_min[2] * 14 * 14, 62720)


class TestProcessorBypassAndBaseCleanup(CustomTestCase):
    def test_base_processor_does_not_redeclare_precompute_hash_default(self):
        self.assertIn(
            "precompute_hash_before_cpu_transfer", MultimodalProcessorMixin.__dict__
        )
        self.assertNotIn(
            "precompute_hash_before_cpu_transfer", BaseMultimodalProcessor.__dict__
        )
        self.assertFalse(BaseMultimodalProcessor.precompute_hash_before_cpu_transfer)

    def test_apply_image_processor_backend_preserves_multiple_sglang_processors(self):
        from transformers import PreTrainedTokenizerFast

        from sglang.srt.configs.janus_pro import VLMImageProcessor
        from sglang.srt.hf_transformers import processor as proc_mod
        from sglang.srt.multimodal.exact_gpu_image_preprocess import (
            ExactGpuQwen2VLImageProcessor,
        )

        sglang_image_processors = [
            MiniMaxM31ImageProcessor(max_size=(672, 672)),
            ExactGpuQwen2VLImageProcessor(),
            VLMImageProcessor(image_size=384),
        ]
        for img_proc in sglang_image_processors:
            self.assertTrue(type(img_proc).__module__.startswith("sglang."))
            for backend in ("pil", "torchvision"):
                with self.subTest(cls=type(img_proc).__name__, backend=backend):
                    wrapper = SimpleNamespace(image_processor=img_proc)
                    with patch.object(
                        proc_mod.AutoImageProcessor, "from_pretrained"
                    ) as auto_img_mock:
                        out = proc_mod._apply_image_processor_backend(
                            wrapper,
                            "dummy-model",
                            (),
                            False,
                            None,
                            backend,
                            {},
                        )
                    auto_img_mock.assert_not_called()
                    self.assertIs(out.image_processor, img_proc)

        # Non-sglang image processor with mismatched backend still reloads via AutoImageProcessor
        hf_img_proc = MiniMaxM3VLImageProcessor()
        self.assertFalse(type(hf_img_proc).__module__.startswith("sglang."))
        hf_wrapper = SimpleNamespace(image_processor=hf_img_proc)
        replacement = SimpleNamespace(backend="pil")
        with patch.object(
            proc_mod.AutoImageProcessor, "from_pretrained", return_value=replacement
        ) as auto_img_mock:
            out = proc_mod._apply_image_processor_backend(
                hf_wrapper,
                "dummy-model",
                (),
                False,
                None,
                "pil",
                {},
            )
        self.assertEqual(auto_img_mock.call_count, 1)
        self.assertIs(out.image_processor, replacement)

        # End-to-end get_processor preserves MiniMaxM31ImageProcessor under backend="pil"
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "preprocessor_config.json").write_text(
                json.dumps(
                    {
                        "processor_class": "AbabProcessor",
                        "auto_map": {
                            "AutoImageProcessor": "image_processor.ImageProcessor",
                            "AutoProcessor": "processing_abab.LlavaProcessor",
                        },
                        "size": [672, 672],
                        "patch_size": 14,
                        "img_token_compression_config": {
                            "spatial_merge_size": 2,
                            "temporal_patch_size": 2,
                        },
                    }
                )
            )
            fake_cfg = SimpleNamespace(model_type="minimax_m3_vl")
            fake_tok = Mock(spec=PreTrainedTokenizerFast)
            fake_tok.chat_template = None
            fake_tok.get_added_vocab.return_value = {}
            with (
                patch.object(
                    proc_mod.AutoConfig, "from_pretrained", return_value=fake_cfg
                ),
                patch.object(proc_mod, "get_tokenizer", return_value=fake_tok),
                patch.object(
                    proc_mod.AutoImageProcessor, "from_pretrained"
                ) as auto_img_mock,
            ):
                loaded = proc_mod.get_processor(
                    tmpdir,
                    trust_remote_code=True,
                    image_processor_backend="pil",
                )
            auto_img_mock.assert_not_called()
            self.assertIsInstance(loaded.image_processor, MiniMaxM31ImageProcessor)
            self.assertEqual(loaded.image_processor.merge_size, 2)


class TestDecodeMmMetadataActivationAndFallbacks(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        maybe_stub_sgl_kernel()

    @staticmethod
    def _make_unsupported_processor():
        class _UnsupportedProcessor(BaseMultimodalProcessor):
            def __init__(self):
                self.processor_fingerprint = "sha256:" + "ab" * 32
                self.mm_preprocess_cache = None
                self.prefer_tokenized_input = False
                self.generates_input_ids_from_raw_prompt = False
                self.mm_tokens = SimpleNamespace(audio_token="<|audio|>")
                self._tokenizer = _TokenizerStub({"<image>": 10, "<|audio|>": 14})
                self.hash_executor = MultimodalHashExecutor()
                self.full_calls = 0

            async def process_mm_data_async(
                self, image_data, audio_data, input_text, request_obj, **kwargs
            ):
                self.full_calls += 1
                from sglang.srt.managers.req_types import (
                    MultimodalDataItem,
                    MultimodalProcessorOutput,
                )

                item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.ones((2, 4)),
                    offsets=[(1, 2)],
                )
                return MultimodalProcessorOutput(
                    input_ids=[101, 10, 10, 103],
                    mm_items=[item],
                    im_token_id=10,
                )

        return _UnsupportedProcessor()

    def _init_tm_and_scheduler(
        self,
        *,
        mm_processor,
        architectures=("MiniMaxM3SparseForConditionalGeneration",),
        mode="decode",
        language_only=True,
        decode_mm_metadata_only=False,
        enable_pd_role_switch=False,
        enable_adaptive_dispatch_to_encoder=False,
        encoder_transfer_backend="mooncake",
        encoder_urls=("http://127.0.0.1:30000",),
    ):
        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.disaggregation.encoder import receiver as er_mod
        from sglang.srt.managers import scheduler as sched_mod
        from sglang.srt.managers import tokenizer_manager as tm_mod
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        class _TokenizerHarness(tm_mod.TokenizerManager):
            def __init__(self, proc):
                self.server_args = SimpleNamespace(
                    attn_dp_size=1,
                    dp_size=1,
                    tp_size=1,
                    attn_cp_size=1,
                    enable_dp_attention=False,
                )
                self.model_config = SimpleNamespace(
                    is_multimodal=True,
                    is_generation=True,
                    dtype=torch.bfloat16,
                    context_len=4096,
                    token_id_vocab_size=1024,
                    quantization=None,
                    hf_config=SimpleNamespace(
                        architectures=list(architectures),
                        model_type="minimax_m3_vl",
                    ),
                )
                self.served_model_name = "test-vlm"
                self.mm_processor = proc
                self.tokenizer = SimpleNamespace()
                self.tokenizer_ipc_name = None
                self._mm_shm_sender_cache = None
                self.max_req_input_len = 4096
                self.enable_trace = False
                self.encoder_dispatch_ready = {}
                self._pd_decode_metadata_only_mm_inputs = False
                self.preferred_sampling_params = None
                self.sampling_params_class = SamplingParams
                self.rid_to_state = {}
                self.cuda_vmm_feature_transport = SimpleNamespace(
                    prepare_for_dispatch_async=AsyncMock(return_value=[]),
                    cancel_for_dispatch=Mock(),
                )
                self.positional_embeds_transport = SimpleNamespace(
                    prepare_for_dispatch=Mock(return_value=[])
                )
                self._validate_mm_limits = Mock()
                self._validate_one_request = Mock()
                self._truncate_embedding_input = (
                    lambda obj, input_ids, token_type_ids, mm_inputs=None, special_tokens_mask=None: (
                        input_ids,
                        token_type_ids,
                        mm_inputs,
                    )
                )

            async def _tokenize_texts(self, texts, is_cross_encoder=False):
                tok = self.mm_processor._tokenizer
                if isinstance(texts, str):
                    return tok.encode(texts), None, None
                return [tok.encode(t) for t in texts], None, None

        class _SchedulerHarness(sched_mod.Scheduler):
            def __init__(self, proc):
                self.server_args = SimpleNamespace(sampling_mask_max_tokens=0)
                self.model_config = SimpleNamespace(
                    is_multimodal=True,
                    dtype=torch.bfloat16,
                    hf_config=SimpleNamespace(
                        architectures=list(architectures),
                        model_type="minimax_m3_vl",
                    ),
                )
                self._mm_processor = proc
                self.mm_receiver = None
                self.spec_worker = None
                self.spec_algorithm = SpeculativeAlgorithm.NONE
                self.req_to_token_pool = SimpleNamespace(size=4)
                self.token_to_kv_pool_allocator = SimpleNamespace(
                    get_kvcache=lambda: SimpleNamespace(
                        maybe_get_custom_mem_pool=lambda: None
                    )
                )
                self.request_retirer = SimpleNamespace()
                self.tree_cache = SimpleNamespace()
                self.max_total_num_tokens = 128
                self.max_running_requests = 4
                self.attn_tp_cpu_group = None
                self.attn_cp_cpu_group = None
                self.scheduler_stage_metrics = None

        disagg_fields = dict(
            disaggregation_mode=mode,
            disaggregation_transfer_backend="mooncake",
            disaggregation_bootstrap_port=8998,
            disaggregation_max_top_logprobs_num=8,
            disaggregation_enable_kv_checksum=False,
            disaggregation_decode_admission_cap=0,
            disaggregation_decode_admission_max_wait_ms=None,
            num_reserved_decode_tokens=16,
            enable_pd_role_switch=enable_pd_role_switch,
            language_only=language_only,
            language_model_only=False,
            encoder_only=False,
            decode_mm_metadata_only=decode_mm_metadata_only,
            enable_adaptive_dispatch_to_encoder=enable_adaptive_dispatch_to_encoder,
            encoder_urls=list(encoder_urls),
            encoder_bootstrap_port=30100,
            encoder_transfer_backend=encoder_transfer_backend,
            host="127.0.0.1",
            allow_auto_truncate=False,
        )
        fake_tm_recv = SimpleNamespace(
            send_encode_request=Mock(
                side_effect=lambda obj, **kw: setattr(
                    obj, "need_wait_for_mm_inputs", True
                )
            ),
            recv_mm_data=AsyncMock(return_value=None),
        )
        fake_sched_recv = SimpleNamespace(waiting_list=[])
        tm_boot_mock = Mock(return_value="encoder_bootstrap_srv")
        tm_recv_mock = Mock(return_value=fake_tm_recv)
        sched_recv_mock = Mock(return_value=fake_sched_recv)

        mgr = _TokenizerHarness(mm_processor)
        sched = _SchedulerHarness(mm_processor)

        with (
            rc_mod.get_context().override_server_args(**disagg_fields),
            patch.object(
                sched_mod, "get_device", return_value=SimpleNamespace(gpu_id=0)
            ),
            patch.object(
                sched_mod, "get_parallel", return_value=SimpleNamespace(tp_rank=0)
            ),
            patch.object(tm_mod, "start_disagg_service", return_value="pd_kv_boot"),
            patch.object(er_mod, "EncoderBootstrapServer", tm_boot_mock),
            patch.object(tm_mod, "create_mm_receiver", tm_recv_mock),
            patch.object(sched_mod, "create_mm_receiver", sched_recv_mock),
            patch.object(
                sched_mod, "ReqToMetadataIdxAllocator", Mock(return_value="idx_alloc")
            ),
            patch.object(sched_mod, "MetadataBuffers", Mock(return_value="meta_bufs")),
            patch.object(
                sched_mod, "DecodeTransferQueue", Mock(return_value="pd_transfer_q")
            ),
            patch.object(
                sched_mod, "DecodePreallocQueue", Mock(return_value="pd_prealloc_q")
            ),
            patch.object(
                sched_mod, "PrefillBootstrapQueue", Mock(return_value="pd_prefill_q")
            ),
        ):
            mgr.init_disaggregation(start_pd_bootstrap_service=True)
            sched.init_disaggregation()
        return mgr, sched, disagg_fields, tm_boot_mock, tm_recv_mock, sched_recv_mock

    def _run_tm_request(self, mgr, disagg_fields, req):
        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats

        req.normalize_batch_and_arguments()
        mgr.rid_to_state[req.rid] = SimpleNamespace(
            time_stats=APIServerReqTimeStats(), abort_sent=False
        )
        with rc_mod.get_context().override_server_args(**disagg_fields):
            mgr._handle_epd_disaggregation_encode_request(req)
            return asyncio.run(mgr._tokenize_one_request(req))

    def test_server_args_and_vision_tower_skip_policy(self):
        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.models import minimax_m3_vl as m3_model_mod
        from sglang.srt.server_args import ServerArgs

        default_args = ServerArgs(model_path="dummy")
        self.assertFalse(default_args.decode_mm_metadata_only)
        explicit_args = ServerArgs(model_path="dummy", decode_mm_metadata_only=True)
        self.assertTrue(explicit_args.decode_mm_metadata_only)

        fake_cfg = SimpleNamespace(
            vision_config={"hidden_size": 64, "image_size": 56, "patch_size": 14},
            text_config=SimpleNamespace(hidden_size=128, vocab_size=256),
            projector_hidden_size=128,
            encoder_only=False,
            language_only=True,
            language_model_only=False,
        )
        with (
            patch.object(
                m3_model_mod,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_group=SimpleNamespace(is_last_rank=False),
                    enable_dp_lm_head=False,
                ),
            ),
            patch.object(
                m3_model_mod,
                "get_mm",
                return_value=SimpleNamespace(mm_enable_dp_encoder=False),
            ),
            patch.object(m3_model_mod, "get_num_fused_shared_experts", return_value=0),
            patch.object(
                m3_model_mod.CLIPVisionConfig,
                "from_dict",
                return_value=SimpleNamespace(hidden_size=64),
            ),
            patch.object(
                m3_model_mod, "MiniMaxM3Model", return_value=torch.nn.Identity()
            ),
            patch.object(
                m3_model_mod,
                "MiniMaxVLVisionModel",
                side_effect=lambda *a, **kw: torch.nn.Linear(4, 4),
            ),
            patch.object(m3_model_mod, "get_rope_config", return_value=(None, None)),
            patch.object(
                m3_model_mod, "LogitsProcessor", return_value=torch.nn.Identity()
            ),
        ):
            with rc_mod.get_context().override_server_args(
                enable_adaptive_dispatch_to_encoder=False
            ):
                lang_only_model = m3_model_mod.MiniMaxM3SparseForConditionalGeneration(
                    fake_cfg, quant_config=None
                )
                self.assertIsNone(lang_only_model.vision_tower)
                with self.assertRaisesRegex(
                    RuntimeError, "no vision tower loaded.*language-only"
                ):
                    lang_only_model.get_image_feature([])

            with rc_mod.get_context().override_server_args(
                enable_adaptive_dispatch_to_encoder=True
            ):
                adaptive_model = m3_model_mod.MiniMaxM3SparseForConditionalGeneration(
                    fake_cfg, quant_config=None
                )
                self.assertIsNotNone(adaptive_model.vision_tower)

            bare_cfg = SimpleNamespace(
                vision_config={"hidden_size": 64, "image_size": 56, "patch_size": 14},
                text_config=SimpleNamespace(
                    hidden_size=128,
                    vocab_size=256,
                    sparse_attention_config=None,
                    num_local_experts=0,
                ),
                projector_hidden_size=128,
                language_only=True,
            )
            with rc_mod.get_context().override_server_args(
                enable_adaptive_dispatch_to_encoder=False
            ):
                bare_model = m3_model_mod.MiniMaxM3SparseForConditionalGeneration(
                    bare_cfg, quant_config=None
                )
                inner = torch.nn.Module()
                inner.embed_tokens = torch.nn.Module()
                inner.embed_tokens.weight = torch.nn.Parameter(
                    torch.zeros(2, 2), requires_grad=False
                )
                inner.start_layer = 0
                inner.end_layer = 1
                bare_model.model = inner
                expected_embed = torch.full((2, 2), 7.0)
                bare_model.load_weights(
                    [("language_model.model.embed_tokens.weight", expected_embed)]
                )
                self.assertTrue(
                    torch.equal(bare_model.model.embed_tokens.weight, expected_embed)
                )

    def test_minimax_m3_static_decode_with_and_without_language_only_or_flag(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        raw_jpeg = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(96, 48), 6)
        digest = snapshot_media(raw_jpeg).content_digest

        for language_only in (False, True):
            for flag_set in (False, True):
                with self.subTest(language_only=language_only, flag_set=flag_set):
                    proc = _build_real_m31_processor(self)
                    proc.load_mm_data = AsyncMock(
                        side_effect=AssertionError(
                            "static PD decode image request must not decode pixels"
                        )
                    )
                    (
                        mgr,
                        sched,
                        disagg_cfg,
                        tm_boot_mock,
                        tm_recv_mock,
                        sched_recv_mock,
                    ) = self._init_tm_and_scheduler(
                        mm_processor=proc,
                        language_only=language_only,
                        decode_mm_metadata_only=flag_set,
                    )
                    # PD KV transfer remains initialized on Decode
                    self.assertEqual(mgr.bootstrap_server, "pd_kv_boot")
                    self.assertEqual(
                        sched.disagg_decode_transfer_queue, "pd_transfer_q"
                    )
                    self.assertEqual(
                        sched.disagg_decode_prealloc_queue, "pd_prealloc_q"
                    )
                    # Encoder bootstrap & mm_receiver skipped on both TM and Scheduler
                    self.assertTrue(mgr._skip_decode_mm_receiver)
                    self.assertIsNone(mgr.encoder_bootstrap_server)
                    self.assertIsNone(mgr.mm_receiver)
                    self.assertIsNone(sched.mm_receiver)
                    tm_boot_mock.assert_not_called()
                    tm_recv_mock.assert_not_called()
                    sched_recv_mock.assert_not_called()

                    req = GenerateReqInput(
                        text="hi ]<]image[>[ bye",
                        image_data=[raw_jpeg],
                        mm_content_hashes=[digest],
                    )
                    tokenized = self._run_tm_request(mgr, disagg_cfg, req)
                    self.assertFalse(req.need_wait_for_mm_inputs)
                    self.assertIsNotNone(tokenized.mm_inputs)
                    self.assertEqual(len(tokenized.mm_inputs.mm_items), 1)
                    self.assertIsNone(tokenized.mm_inputs.mm_items[0].feature)
                    self.assertEqual(
                        tokenized.mm_inputs.mm_items[0]
                        .model_specific_data["image_grid_thw"]
                        .tolist(),
                        [[1, 16, 8]],
                    )

                    # Invalid supplied content hashes raise controlled ValueError (400)
                    for bad_hashes in (
                        ["not-a-sha256-digest"],
                        [digest, digest],
                        ["sha256:" + "00" * 32],
                    ):
                        bad_req = GenerateReqInput(
                            text="hi ]<]image[>[ bye",
                            image_data=[raw_jpeg],
                            mm_content_hashes=bad_hashes,
                        )
                        with self.assertRaises(ValueError):
                            self._run_tm_request(mgr, disagg_cfg, bad_req)

    def test_non_image_mixed_media_and_precomputed_inputs_on_static_decode(self):
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )

        raw_jpeg = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(96, 48), 1)

        # 1) Under --language-only static pure-PD decode (no receiver, no vision tower):
        #    video, audio, mixed image+video/audio, corrupt headers, and raw processor_output
        #    all raise controlled ValueError (400); precomputed_embedding succeeds cleanly.
        proc_lo = _build_real_m31_processor(self)
        mgr_lo, _, cfg_lo, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=proc_lo,
            language_only=True,
            decode_mm_metadata_only=False,
        )
        for label, bad_req in (
            (
                "video_only",
                GenerateReqInput(text="hi ]<]video[>[ bye", video_data=["clip.mp4"]),
            ),
            (
                "audio_only",
                GenerateReqInput(text="hi", audio_data=["clip.wav"]),
            ),
            (
                "mixed_image_video",
                GenerateReqInput(
                    text="hi ]<]image[>[ ]<]video[>[ bye",
                    image_data=[raw_jpeg],
                    video_data=["clip.mp4"],
                ),
            ),
            (
                "mixed_image_audio",
                GenerateReqInput(
                    text="hi ]<]image[>[ bye",
                    image_data=[raw_jpeg],
                    audio_data=["clip.wav"],
                ),
            ),
            (
                "corrupt_image_header",
                GenerateReqInput(
                    text="hi ]<]image[>[ bye",
                    image_data=[b"not-an-image"],
                ),
            ),
            (
                "raw_processor_output_without_tower",
                GenerateReqInput(
                    text="hi ]<]image[>[ bye",
                    image_data=[
                        {
                            "format": "processor_output",
                            "pixel_values": torch.ones((4, 16)),
                            "image_grid_thw": torch.tensor([[1, 2, 2]]),
                        }
                    ],
                ),
            ),
        ):
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    self._run_tm_request(mgr_lo, cfg_lo, bad_req)

        precomp_req = GenerateReqInput(
            input_ids=[101, 12, 10, 10, 13, 103],
            image_data=[
                {
                    "format": "precomputed_embedding",
                    "feature": torch.ones((2, 32), dtype=torch.bfloat16),
                }
            ],
        )
        precomp_out = self._run_tm_request(mgr_lo, cfg_lo, precomp_req)
        self.assertEqual(len(precomp_out.mm_inputs.mm_items), 1)
        self.assertEqual(
            precomp_out.mm_inputs.mm_items[0].format,
            MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
        )

        # 2) Without --language-only: video and mixed image+video fall back to process_mm_data_async.
        proc_coloc = _build_real_m31_processor(self)
        fallback_out = MultimodalProcessorOutput(
            input_ids=[101, 12, 11, 11, 13, 103],
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.VIDEO,
                    feature=torch.ones((2, 8)),
                    offsets=[(2, 3)],
                )
            ],
            video_token_id=11,
        )
        proc_coloc.process_mm_data_async = AsyncMock(return_value=fallback_out)
        mgr_coloc, _, cfg_coloc, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=proc_coloc,
            language_only=False,
            decode_mm_metadata_only=True,
        )
        vid_out = self._run_tm_request(
            mgr_coloc,
            cfg_coloc,
            GenerateReqInput(text="hi ]<]video[>[ bye", video_data=["clip.mp4"]),
        )
        self.assertEqual(proc_coloc.process_mm_data_async.await_count, 1)
        self.assertEqual(list(vid_out.input_ids), [101, 12, 11, 11, 13, 103])

    def test_unsupported_processor_adaptive_dispatch_and_role_switch_fallbacks(self):
        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )

        raw_jpeg = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(96, 48), 1)

        # 1) Unsupported processor:
        #    - processor_supports_decode_mm_metadata is False
        #    - non-language_only falls back to full preprocessing
        #    - language_only keeps EncoderBootstrapServer & mm_receiver on TM and Scheduler
        #    - language_only with mm_receiver=None fails cleanly with ValueError
        unsupported = self._make_unsupported_processor()
        self.addCleanup(unsupported.hash_executor.shutdown)
        self.assertFalse(processor_supports_decode_mm_metadata(unsupported))

        mgr_u_local, _, cfg_u_local, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=unsupported,
            architectures=("Qwen2VLForConditionalGeneration",),
            language_only=False,
            decode_mm_metadata_only=True,
        )
        self.assertFalse(mgr_u_local._use_decode_mm_metadata())
        out_u_local = self._run_tm_request(
            mgr_u_local,
            cfg_u_local,
            GenerateReqInput(text="hi <image> bye", image_data=[raw_jpeg]),
        )
        self.assertEqual(unsupported.full_calls, 1)
        self.assertEqual(list(out_u_local.input_ids), [101, 10, 10, 103])

        (
            mgr_u_epd,
            sched_u_epd,
            cfg_u_epd,
            u_boot_mock,
            u_tm_recv_mock,
            u_sched_recv_mock,
        ) = self._init_tm_and_scheduler(
            mm_processor=unsupported,
            architectures=("Qwen2VLForConditionalGeneration",),
            language_only=True,
            decode_mm_metadata_only=True,
        )
        self.assertFalse(mgr_u_epd._skip_decode_mm_receiver)
        self.assertIsNotNone(mgr_u_epd.encoder_bootstrap_server)
        self.assertIsNotNone(mgr_u_epd.mm_receiver)
        self.assertIsNotNone(sched_u_epd.mm_receiver)
        self.assertEqual(u_boot_mock.call_count, 1)
        self.assertEqual(u_tm_recv_mock.call_count, 1)
        self.assertEqual(u_sched_recv_mock.call_count, 1)

        epd_req = GenerateReqInput(text="hi <image> bye", image_data=[raw_jpeg])
        self._run_tm_request(mgr_u_epd, cfg_u_epd, epd_req)
        self.assertTrue(epd_req.need_wait_for_mm_inputs)
        self.assertEqual(mgr_u_epd.mm_receiver.send_encode_request.call_count, 1)

        # Unsupported processor on --language-only static Decode without encoder receiver
        mgr_u_epd.mm_receiver = None
        no_recv_req = GenerateReqInput(text="hi <image> bye", image_data=[raw_jpeg])
        with self.assertRaises(ValueError):
            self._run_tm_request(mgr_u_epd, cfg_u_epd, no_recv_req)
        self.assertFalse(no_recv_req.need_wait_for_mm_inputs)

        # 2) --enable-adaptive-dispatch-to-encoder on --language-only static PD decode:
        #    keeps receiver & bootstrap, uses metadata-only for image-only requests,
        #    and preserves adaptive local/remote fallback for video requests.
        proc_adapt = _build_real_m31_processor(self)
        proc_adapt.process_mm_data_async = AsyncMock(
            return_value=MultimodalProcessorOutput(
                input_ids=[101, 12, 11, 11, 13, 103],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.VIDEO,
                        feature=torch.ones((2, 8)),
                        offsets=[(2, 3)],
                    )
                ],
                video_token_id=11,
            )
        )
        (
            mgr_adapt,
            sched_adapt,
            cfg_adapt,
            adapt_boot,
            adapt_tm_recv,
            adapt_sched_recv,
        ) = self._init_tm_and_scheduler(
            mm_processor=proc_adapt,
            language_only=True,
            decode_mm_metadata_only=False,
            enable_adaptive_dispatch_to_encoder=True,
        )
        self.assertFalse(mgr_adapt._skip_decode_mm_receiver)
        self.assertIsNotNone(mgr_adapt.encoder_bootstrap_server)
        self.assertIsNotNone(mgr_adapt.mm_receiver)
        self.assertIsNotNone(sched_adapt.mm_receiver)
        self.assertEqual(adapt_boot.call_count, 1)
        self.assertEqual(adapt_tm_recv.call_count, 1)
        self.assertEqual(adapt_sched_recv.call_count, 1)

        img_adapt_req = GenerateReqInput(
            text="hi ]<]image[>[ bye", image_data=[raw_jpeg]
        )
        img_adapt_out = self._run_tm_request(mgr_adapt, cfg_adapt, img_adapt_req)
        self.assertFalse(img_adapt_req.need_wait_for_mm_inputs)
        self.assertEqual(mgr_adapt.mm_receiver.send_encode_request.call_count, 0)
        self.assertEqual(proc_adapt.process_mm_data_async.await_count, 0)
        self.assertIsNone(img_adapt_out.mm_inputs.mm_items[0].feature)

        # Adaptive threshold=2: 1 video falls back locally; 2 videos dispatch to encoder.
        from sglang.srt.environ import envs

        with envs.SGLANG_ENCODER_DISPATCH_MIN_ITEMS.override(2):
            one_vid_req = GenerateReqInput(
                text="hi ]<]video[>[ bye", video_data=["v1.mp4"]
            )
            self._run_tm_request(mgr_adapt, cfg_adapt, one_vid_req)
            self.assertFalse(one_vid_req.need_wait_for_mm_inputs)
            self.assertEqual(proc_adapt.process_mm_data_async.await_count, 1)

            two_vid_req = GenerateReqInput(
                text="hi ]<]video[>[ ]<]video[>[ bye",
                video_data=["v1.mp4", "v2.mp4"],
            )
            self._run_tm_request(mgr_adapt, cfg_adapt, two_vid_req)
            self.assertTrue(two_vid_req.need_wait_for_mm_inputs)
            self.assertEqual(mgr_adapt.mm_receiver.send_encode_request.call_count, 1)

        # 3) --enable-pd-role-switch on decode: disables header-only decode metadata
        #    and keeps receiver/bootstrap and full EPD dispatch / local preprocessing.
        proc_rs = _build_real_m31_processor(self)
        (
            mgr_rs,
            sched_rs,
            cfg_rs,
            rs_boot,
            rs_tm_recv,
            rs_sched_recv,
        ) = self._init_tm_and_scheduler(
            mm_processor=proc_rs,
            language_only=True,
            decode_mm_metadata_only=True,
            enable_pd_role_switch=True,
        )
        with rc_mod.get_context().override_server_args(**cfg_rs):
            self.assertFalse(is_decode_mm_metadata_enabled(proc_rs))
            self.assertFalse(should_skip_decode_mm_receiver(proc_rs))
        self.assertFalse(mgr_rs._skip_decode_mm_receiver)
        self.assertIsNotNone(mgr_rs.encoder_bootstrap_server)
        self.assertIsNotNone(mgr_rs.mm_receiver)
        self.assertIsNotNone(sched_rs.mm_receiver)
        self.assertEqual(rs_boot.call_count, 1)
        self.assertEqual(rs_tm_recv.call_count, 1)
        self.assertEqual(rs_sched_recv.call_count, 1)

        rs_img_req = GenerateReqInput(text="hi ]<]image[>[ bye", image_data=[raw_jpeg])
        self._run_tm_request(mgr_rs, cfg_rs, rs_img_req)
        self.assertTrue(rs_img_req.need_wait_for_mm_inputs)
        self.assertEqual(mgr_rs.mm_receiver.send_encode_request.call_count, 1)

        # 4) SchedulerMetricsReporter.report_decode_stats tolerates mm_receiver=None
        #    when --language-only --decode-mm-metadata-only skips receiver creation
        #    even though encoder_transfer_backend defaults to "zmq_to_scheduler".
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.metrics_reporter import (
            SchedulerMetricsReporter,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.test.test_utils import published_topology

        with (
            published_topology(),
            rc_mod.get_context().override_server_args(
                language_only=True,
                decode_mm_metadata_only=True,
                encoder_transfer_backend="zmq_to_scheduler",
                disaggregation_mode="decode",
                decode_log_interval=1,
                enable_metrics=False,
                disaggregation_decode_host_receive_threshold=1,
            ),
        ):
            sched_stub = SimpleNamespace(
                device="cpu",
                mm_receiver=None,
                tp_worker=SimpleNamespace(model_runner=SimpleNamespace()),
                draft_worker=None,
                spec_worker=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                disaggregation_mode=DisaggregationMode.DECODE,
                enable_priority_scheduling=False,
                max_total_num_tokens=128,
                forward_ct=1,
                waiting_queue=[],
                kv_events_publisher=SimpleNamespace(publish_kv_events=lambda: None),
                disagg_decode_prealloc_queue=SimpleNamespace(
                    num_tokens_pre_allocated=0,
                    num_tokens_pending_prealloc=0,
                    queue=[],
                    retracted_queue=[],
                    pre_allocated_token_counts=lambda _windows: (0, {}),
                ),
                disagg_decode_transfer_queue=SimpleNamespace(
                    queue=[],
                    num_pending_deferred_releases=lambda: 0,
                ),
                disagg_decode_host_receive_queue=None,
                pool_stats_observer=SimpleNamespace(
                    get_pool_stats=lambda: SimpleNamespace(
                        get_decode_usage_msg_parts=lambda: ["token usage: 0.00"],
                        windows=(),
                        full_capacity=128,
                        target_window_stats=lambda: None,
                    )
                ),
            )
            reporter = SchedulerMetricsReporter(
                scheduler=sched_stub,
                metrics_collector_context=SimpleNamespace(
                    enable_metrics=False,
                    is_stats_logging_rank=True,
                    current_scheduler_metrics_enabled=False,
                ),
                metrics_collector=None,
            )
            reporter.scheduler_status_logger = None
            batch_stub = SimpleNamespace(
                reqs=[],
                forward_iter=1,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                batch_size=lambda: 0,
            )
            with self.assertLogs(
                "sglang.srt.managers.scheduler_components.metrics_reporter",
                level="INFO",
            ) as cm:
                reporter.report_decode_stats(
                    can_run_cuda_graph=False,
                    running_batch=batch_stub,
                    num_generated_tokens=1,
                )
            self.assertTrue(any("Decode batch" in line for line in cm.output))
            self.assertFalse(any("waiting-image-req" in line for line in cm.output))

    def test_segmented_epd_image_output_and_get_mm_data_item_hashes_parity(self):
        import hashlib
        from array import array

        from sglang.srt.disaggregation.encoder.effective_mode import (
            EPD_SEG_CACHE_KEY,
            EPD_SEG_DTYPE_KEY,
            EPD_SEG_HIDDEN_KEY,
            EPD_SEG_MC_CFG_KEY,
            EPD_SEG_OWNER_KEY,
            EPD_SEG_WEIGHT_VERSION_KEY,
            is_epd_segmented_item,
        )
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import MultimodalInputs
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.sampling.sampling_params import SamplingParams

        proc = _build_real_m31_processor(self)
        img1 = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(96, 48), 1)
        img2 = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(48, 96), 6)
        d1 = f"sha256:{hashlib.sha256(img1).hexdigest()}"
        d2 = f"sha256:{hashlib.sha256(img2).hexdigest()}"

        # 1) epd_image_identity & get_mm_data(item_hashes=...) match build_epd_image_output(embeddings=...).
        snap1, _, grid1, h1 = proc.epd_image_identity(img1)
        snap2, _, grid2, h2 = proc.epd_image_identity(img2, content_hash=d2)
        self.assertEqual([snap1.content_digest, snap2.content_digest], [d1, d2])
        with self.assertRaisesRegex(ValueError, "content hash does not match"):
            proc.epd_image_identity(img1, content_hash=d2)
        grids_fast = [grid1, grid2]
        hashes_fast = [h1, h2]
        grids_tensor = torch.tensor(grids_fast, dtype=torch.long)

        prompt_ids = proc._tokenizer.encode("a ]<]image[>[ b ]<]image[>[ c")
        merge_sq = int(proc.spatial_merge_size) ** 2
        rows1 = (grid1[0] * grid1[1] * grid1[2]) // merge_sq
        rows2 = (grid2[0] * grid2[1] * grid2[2]) // merge_sq
        emb1 = torch.randn(rows1, 16, dtype=torch.bfloat16)
        emb2 = torch.randn(rows2, 16, dtype=torch.bfloat16)
        cat_emb = torch.cat([emb1, emb2], dim=0)

        via_get_mm = proc.get_mm_data(
            prompt_ids,
            {Modality.IMAGE: cat_emb},
            img_grid_thw=grids_tensor,
            item_hashes=hashes_fast,
        )
        via_epd_direct = proc.build_epd_image_output(
            prompt_ids,
            grids=grids_tensor,
            item_hashes=hashes_fast,
            embeddings=[emb1, emb2],
        )
        self.assertEqual(list(via_get_mm.input_ids), list(via_epd_direct.input_ids))
        self.assertEqual(
            list(via_get_mm.padded_input_ids), list(via_epd_direct.padded_input_ids)
        )
        for it_get, it_dir in zip(via_get_mm.mm_items, via_epd_direct.mm_items):
            self.assertEqual(it_get.offsets, it_dir.offsets)
            self.assertEqual(it_get.hash, it_dir.hash)
            self.assertEqual(it_get.pad_value, it_dir.pad_value)
            self.assertTrue(
                torch.equal(
                    it_get.precomputed_embeddings, it_dir.precomputed_embeddings
                )
            )
        with self.assertRaisesRegex(ValueError, "do not match the image grids"):
            proc.get_mm_data(
                prompt_ids,
                {Modality.IMAGE: cat_emb[:-1]},
                img_grid_thw=grids_tensor,
                item_hashes=hashes_fast,
            )

        mc_cfg = {
            "master_server_address": "127.0.0.1:50051",
            "protocol": "tcp",
            "metadata_server": "P2PHANDSHAKE",
            "tenant_id": "t1",
        }

        # 2) build_epd_image_output populates EPD_SEG_* metadata and reconstructs padded IDs identically.
        full_out = proc.build_epd_image_output(
            prompt_ids,
            grids=grids_tensor,
            item_hashes=hashes_fast,
            owners=[1, 0],
            hidden_size=4096,
            dtype=torch.bfloat16,
            cache_keys=["ns:k1", "ns:k2"],
            mooncake_store_config=mc_cfg,
            weight_version="wv-7",
            build_padded_ids=True,
            as_array=False,
        )
        deferred_out = proc.build_epd_image_output(
            prompt_ids,
            grids=grids_tensor,
            item_hashes=hashes_fast,
            owners=[1, 0],
            hidden_size=4096,
            dtype="bfloat16",
            cache_keys=["ns:k1", "ns:k2"],
            mooncake_store_config=mc_cfg,
            weight_version="wv-7",
            build_padded_ids=False,
            as_array=True,
        )
        self.assertIsInstance(deferred_out.input_ids, array)
        self.assertEqual(list(deferred_out.input_ids), list(full_out.input_ids))
        self.assertIsNone(deferred_out.padded_input_ids)
        self.assertIsNotNone(full_out.padded_input_ids)
        self.assertEqual(len(deferred_out.mm_items), 2)

        for idx, (it_def, it_full, owner, ckey) in enumerate(
            zip(deferred_out.mm_items, full_out.mm_items, [1, 0], ["ns:k1", "ns:k2"])
        ):
            self.assertTrue(is_epd_segmented_item(it_def))
            self.assertEqual(it_def.offsets, it_full.offsets)
            self.assertEqual(it_def.pad_value, it_full.pad_value)
            msd = it_def.model_specific_data
            self.assertEqual(msd[EPD_SEG_OWNER_KEY], owner)
            self.assertEqual(msd[EPD_SEG_HIDDEN_KEY], 4096)
            self.assertEqual(msd[EPD_SEG_DTYPE_KEY], "bfloat16")
            self.assertEqual(
                it_full.model_specific_data[EPD_SEG_DTYPE_KEY], "torch.bfloat16"
            )
            self.assertEqual(msd[EPD_SEG_CACHE_KEY], ckey)
            if idx == 0:
                self.assertEqual(msd[EPD_SEG_MC_CFG_KEY], mc_cfg)
                self.assertEqual(msd[EPD_SEG_WEIGHT_VERSION_KEY], "wv-7")
            else:
                self.assertNotIn(EPD_SEG_MC_CFG_KEY, msd)
                self.assertNotIn(EPD_SEG_WEIGHT_VERSION_KEY, msd)

        # Scheduler._try_apply_padded_mm_input_ids reconstructs identical padded origin_input_ids.
        mm_in = MultimodalInputs.from_processor_output(deferred_out)
        recv_req = TokenizedGenerateReqInput(
            rid="seg-parity",
            input_text="a ]<]image[>[ b ]<]image[>[ c",
            input_ids=array("q", deferred_out.input_ids),
            input_embeds=None,
            mm_inputs=mm_in,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        req = Req(
            rid="seg-parity",
            origin_input_text=recv_req.input_text,
            origin_input_ids=array("q", deferred_out.input_ids),
            sampling_params=recv_req.sampling_params,
            vocab_size=200000,
        )
        self.assertTrue(Scheduler._try_apply_padded_mm_input_ids(recv_req, req, mm_in))
        self.assertEqual(list(req.origin_input_ids), list(full_out.padded_input_ids))

    def test_language_only_rejects_local_fallback_when_vision_tower_skipped(self):
        """Non-adaptive language-only workers reject local fallback with 503 when
        the architecture skips its tower, preserve Qwen2-Audio/adaptive/static-decode
        paths, normalize MiniMax precomputed embeddings across scheduler selection,
        and handle EmbeddingReqInput and stale wait flags safely."""
        import fastapi

        from sglang.srt import runtime_context as rc_mod
        from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
        from sglang.srt.managers.mm_schedule import _get_precomputed_embedding
        from sglang.srt.multimodal.modality import MultimodalInputFormat

        raw_jpeg = _jpeg_with_exif_orientation(_asymmetric_quadrant_image(96, 48), 1)

        for label, mode, role_switch, arch, backend in (
            (
                "prefill_m3_zmq_sched",
                "prefill",
                False,
                "MiniMaxM3SparseForConditionalGeneration",
                "zmq_to_scheduler",
            ),
            (
                "prefill_qwen_zmq_sched",
                "prefill",
                False,
                "Qwen2VLForConditionalGeneration",
                "zmq_to_scheduler",
            ),
            (
                "prefill_m3_zmq_tok",
                "prefill",
                False,
                "MiniMaxM3SparseForConditionalGeneration",
                "zmq_to_tokenizer",
            ),
            (
                "role_switch_decode_m3",
                "decode",
                True,
                "MiniMaxM3SparseForConditionalGeneration",
                "zmq_to_scheduler",
            ),
            (
                "prefill_dots3_zmq_sched",
                "prefill",
                False,
                "Dots3NoteForCausalLM",
                "zmq_to_scheduler",
            ),
            (
                "prefill_kimi_vl_zmq_sched",
                "prefill",
                False,
                "KimiVLForConditionalGeneration",
                "zmq_to_scheduler",
            ),
        ):
            with self.subTest(case=label):
                proc = (
                    _build_real_m31_processor(self)
                    if "MiniMax" in arch
                    else self._make_unsupported_processor()
                )
                if "MiniMax" not in arch:
                    self.addCleanup(proc.hash_executor.shutdown)
                mgr, _, cfg, _, _, _ = self._init_tm_and_scheduler(
                    mm_processor=proc,
                    mode=mode,
                    architectures=(arch,),
                    language_only=True,
                    enable_pd_role_switch=role_switch,
                    enable_adaptive_dispatch_to_encoder=False,
                    encoder_urls=(),
                    encoder_transfer_backend=backend,
                )
                self.assertTrue(mgr.mm_needs_remote_encoder)
                if backend == "zmq_to_scheduler":
                    mgr.mm_receiver.send_encode_request.side_effect = lambda obj, **kw: (
                        setattr(obj, "need_wait_for_mm_inputs", False)
                    )
                img_req = GenerateReqInput(
                    text="hi ]<]image[>[ bye"
                    if "MiniMax" in arch
                    else "hi <image> bye",
                    image_data=[raw_jpeg],
                )
                with self.assertRaises(fastapi.HTTPException) as ctx:
                    self._run_tm_request(mgr, cfg, img_req)
                self.assertEqual(ctx.exception.status_code, 503)

                emb_req = EmbeddingReqInput(
                    text="hi ]<]image[>[ bye"
                    if "MiniMax" in arch
                    else "hi <image> bye",
                    image_data=[raw_jpeg],
                )
                with rc_mod.get_context().override_server_args(**cfg):
                    with self.assertRaises(fastapi.HTTPException) as emb_ctx:
                        asyncio.run(mgr._tokenize_one_request(emb_req))
                self.assertEqual(emb_ctx.exception.status_code, 503)

                if "MiniMax" in arch:
                    supplied = torch.arange(64, dtype=torch.float32).reshape(2, 32)
                    precomp_req = GenerateReqInput(
                        input_ids=[101, 12, 10, 10, 13, 103],
                        image_data=[
                            {
                                "format": "precomputed_embedding",
                                "feature": supplied,
                            }
                        ],
                        need_wait_for_mm_inputs=True,
                    )
                    precomp_out = self._run_tm_request(mgr, cfg, precomp_req)
                    self.assertFalse(precomp_req.need_wait_for_mm_inputs)
                    item = precomp_out.mm_inputs.mm_items[0]
                    self.assertEqual(
                        item.format, MultimodalInputFormat.PRECOMPUTED_EMBEDDING
                    )
                    self.assertIsNone(item.feature)
                    self.assertIsNotNone(item.precomputed_embeddings)
                    selected = _get_precomputed_embedding(
                        items=[item],
                        items_size=[0, 1],
                        items_offset_list=[0, 1],
                        prefix_length=[0],
                        extend_length=[len(precomp_out.input_ids)],
                    )
                    self.assertIsNotNone(selected)
                    torch.testing.assert_close(
                        selected, supplied.to(torch.bfloat16), atol=0.0, rtol=0.0
                    )

                    bad_rows_req = GenerateReqInput(
                        input_ids=[101, 12, 10, 10, 13, 103],
                        image_data=[
                            {
                                "format": "precomputed_embedding",
                                "feature": torch.ones((3, 32), dtype=torch.bfloat16),
                            }
                        ],
                    )
                    with self.assertRaisesRegex(ValueError, "expected 2"):
                        self._run_tm_request(mgr, cfg, bad_rows_req)

                    mixed_req = GenerateReqInput(
                        text="hi ]<]image[>[ ]<]image[>[ bye",
                        image_data=[
                            raw_jpeg,
                            {
                                "format": "precomputed_embedding",
                                "feature": torch.ones((2, 32), dtype=torch.bfloat16),
                            },
                        ],
                    )
                    with self.assertRaisesRegex(ValueError, "Cannot mix precomputed"):
                        self._run_tm_request(mgr, cfg, mixed_req)

        # Dispatch-policy eligibility: Qwen2-Audio keeps its local audio encoder
        # under --language-only, so mm_needs_remote_encoder stays False.
        audio_proc = self._make_unsupported_processor()
        self.addCleanup(audio_proc.hash_executor.shutdown)
        mgr_audio, _, cfg_audio, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=audio_proc,
            mode="prefill",
            architectures=("Qwen2AudioForConditionalGeneration",),
            language_only=True,
            enable_adaptive_dispatch_to_encoder=False,
            encoder_urls=(),
        )
        self.assertFalse(mgr_audio.mm_needs_remote_encoder)
        mgr_audio.mm_receiver.send_encode_request.side_effect = lambda obj, **kw: (
            setattr(obj, "need_wait_for_mm_inputs", False)
        )
        audio_out = self._run_tm_request(
            mgr_audio,
            cfg_audio,
            GenerateReqInput(text="hi <image> bye", image_data=[raw_jpeg]),
        )
        self.assertEqual(audio_proc.full_calls, 1)
        self.assertEqual(list(audio_out.input_ids), [101, 10, 10, 103])

        # Adaptive dispatch loads local vision tower -> local fallback runs end-to-end.
        proc_adapt = _build_real_m31_processor(self)
        mgr_adapt, _, cfg_adapt, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=proc_adapt,
            mode="prefill",
            language_only=True,
            enable_adaptive_dispatch_to_encoder=True,
            encoder_urls=(),
        )
        self.assertFalse(mgr_adapt.mm_needs_remote_encoder)
        mgr_adapt.mm_receiver.send_encode_request.side_effect = lambda obj, **kw: (
            setattr(obj, "need_wait_for_mm_inputs", False)
        )
        adapt_out = self._run_tm_request(
            mgr_adapt,
            cfg_adapt,
            GenerateReqInput(text="hi ]<]image[>[ bye", image_data=[raw_jpeg]),
        )
        self.assertEqual(len(adapt_out.mm_inputs.mm_items), 1)
        self.assertIsNotNone(adapt_out.mm_inputs.mm_items[0].feature)

        # Static pure-PD Decode with non-MiniMax processor only needs CPU token
        # expansion (never runs ViT) -> mm_needs_remote_encoder stays False.
        unsupported = self._make_unsupported_processor()
        self.addCleanup(unsupported.hash_executor.shutdown)
        mgr_dec, _, cfg_dec, _, _, _ = self._init_tm_and_scheduler(
            mm_processor=unsupported,
            mode="decode",
            architectures=("Qwen2VLForConditionalGeneration",),
            language_only=True,
            enable_pd_role_switch=False,
            encoder_urls=(),
        )
        self.assertFalse(mgr_dec.mm_needs_remote_encoder)
        mgr_dec.mm_receiver.send_encode_request.side_effect = lambda obj, **kw: setattr(
            obj, "need_wait_for_mm_inputs", False
        )
        dec_out = self._run_tm_request(
            mgr_dec,
            cfg_dec,
            GenerateReqInput(text="hi <image> bye", image_data=[raw_jpeg]),
        )
        self.assertEqual(unsupported.full_calls, 1)
        self.assertEqual(list(dec_out.input_ids), [101, 10, 10, 103])


if __name__ == "__main__":
    unittest.main()
