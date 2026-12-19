"""Unit tests for bad-input classification in ``BaseMultimodalProcessor`` media loading.

Media the client supplied but that cannot be fetched or decoded must raise
``ValueError``; anything else must stay a ``RuntimeError``.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

import asyncio
import base64
import binascii
import io
import re
import threading
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import requests
from PIL import Image

from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.test.test_utils import CustomTestCase

MODALITIES = (Modality.IMAGE, Modality.AUDIO, Modality.VIDEO)


class _StubProcessor(BaseMultimodalProcessor):
    # gpu_image_decode=False keeps the decode on PIL so the test needs no GPU. The
    # abstract methods are never called: only the _load_single_item classmethod is.
    gpu_image_decode = False


def _session_raising(exc):
    session = MagicMock()
    session.get.side_effect = exc
    return session


class TestBadInputIsClientError(CustomTestCase):
    def _assert_client_error(self, data, modality):
        with self.assertRaises(ValueError):
            _StubProcessor._load_single_item(data, modality)

    def test_unfetchable_url_every_modality(self):
        # All three loaders fetch through get_mm_http_session(); HTTPError,
        # ConnectionError and Timeout all subclass RequestException.
        for exc in (
            requests.exceptions.HTTPError("404 from media host"),
            requests.exceptions.ConnectionError("dns failure"),
            requests.exceptions.Timeout("read timed out"),
        ):
            for modality in MODALITIES:
                with self.subTest(exc=type(exc).__name__, modality=modality):
                    with patch(
                        "sglang.srt.multimodal.media_io.get_mm_http_session",
                        return_value=_session_raising(exc),
                    ):
                        self._assert_client_error("https://media.host/clip", modality)

    def test_invalid_base64(self):
        self._assert_client_error("!!!not-base64!!!", Modality.IMAGE)

    def test_undecodable_image_bytes(self):
        # PIL raises UnidentifiedImageError, an OSError -- not a ValueError.
        self._assert_client_error(b"definitely not an image", Modality.IMAGE)

    def test_lazy_pil_decode_failure(self):
        malformed_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLJSwAAAABJRU5ErkJggg=="
        )
        for media in (malformed_png, Image.open(io.BytesIO(malformed_png))):
            with self.subTest(media_type=type(media).__name__):
                with self.assertRaisesRegex(
                    ValueError, "Could not decode image"
                ) as ctx:
                    _StubProcessor._load_single_item(media, Modality.IMAGE)
                self.assertIsInstance(ctx.exception.__cause__.__cause__, OSError)

    def test_decompression_bomb_image(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        with (
            patch.object(Image, "MAX_IMAGE_PIXELS", 16),
            self.assertRaisesRegex(ValueError, "decompression bomb") as ctx,
        ):
            _StubProcessor._load_single_item(buf.getvalue(), Modality.IMAGE)
        self.assertIsInstance(ctx.exception.__cause__, Image.DecompressionBombError)

    def test_undecodable_audio_bytes(self):
        # soundfile raises LibsndfileError, a RuntimeError -- not a ValueError.
        self._assert_client_error(b"definitely not audio", Modality.AUDIO)

    def test_undecodable_video_bytes(self):
        # Decoder is patched so no codec backend needs to be installed.
        with patch(
            "sglang.srt.multimodal.media_io.VideoDecoderWrapper",
            side_effect=RuntimeError("invalid data found when processing input"),
        ):
            self._assert_client_error(b"definitely not a video", Modality.VIDEO)


class TestBadInputDoesNotLeakMedia(CustomTestCase):
    """Loader failures must not expose request media in formatted exceptions."""

    def test_malformed_url_preserves_sanitized_client_error(self):
        url = "https://[invalid"

        with self.assertRaises(ValueError) as ctx:
            _StubProcessor._load_single_item(url, Modality.IMAGE)

        formatted = "".join(traceback.format_exception(ctx.exception))
        self.assertNotIn(url, formatted)
        self.assertIn("Error while loading image data <url scheme=https>", formatted)
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertIsNone(ctx.exception.__context__)

    def test_authenticated_url_is_redacted_from_client_error(self):
        url = (
            "https://media-user:media-password@example.com/private.jpg"
            "?token=MOCK_PRIVATE_TOKEN"
        )
        response = requests.Response()
        response.status_code = 404
        loader_error = requests.HTTPError("fixture detail", response=response)

        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_image",
            side_effect=loader_error,
        ):
            with self.assertRaises(ValueError) as ctx:
                _StubProcessor._load_single_item(ImageData(url=url), Modality.IMAGE)

        formatted = "".join(traceback.format_exception(ctx.exception))
        self.assertNotIn(url, formatted)
        self.assertNotIn("media-password", formatted)
        self.assertNotIn("MOCK_PRIVATE_TOKEN", formatted)
        self.assertIn("<url scheme=https>", formatted)
        self.assertIn("HTTP 404", formatted)
        self.assertIsInstance(ctx.exception.__cause__, requests.HTTPError)
        self.assertIsNone(ctx.exception.__context__)

    def test_encoder_redacts_decoder_details(self):
        from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
        from sglang.srt.disaggregation.encoder.server import BadRequestError
        from sglang.srt.multimodal.encoder_preprocessing import (
            EncoderMediaProcessorConfig,
        )

        processor = object.__new__(EncoderPreprocessor)
        processor.use_image_processor_gpu = False
        processor.encoder_media_processor_config = EncoderMediaProcessorConfig()
        with (
            patch(
                "sglang.srt.disaggregation.encoder.preprocessor.load_image",
                side_effect=ValueError("fixture-private-caption"),
            ),
            self.assertRaises(BadRequestError) as ctx,
        ):
            processor._load_single_item(b"fixture", Modality.IMAGE)
        formatted = "".join(traceback.format_exception(ctx.exception))
        self.assertNotIn("fixture-private-caption", formatted)
        self.assertIn("<bytes length=7>", formatted)

    def test_data_uri_is_redacted_from_client_error(self):
        encoded = base64.b64encode(b"MOCK_PRIVATE_MEDIA").decode()
        data_uri = f"data:image/jpeg;base64,{encoded}"
        loader_error = binascii.Error(f"Non-base64 digit found in {data_uri}")

        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_image",
            side_effect=loader_error,
        ):
            with self.assertRaises(ValueError) as ctx:
                _StubProcessor._load_single_item(data_uri, Modality.IMAGE)

        formatted = "".join(traceback.format_exception(ctx.exception))
        self.assertNotIn(data_uri, formatted)
        self.assertNotIn(encoded, formatted)
        self.assertNotIn("data:image/jpeg;base64", formatted)
        self.assertIn(f"<data-uri length={len(encoded)}>", formatted)
        self.assertIn("Invalid base64 media", formatted)
        self.assertIsInstance(ctx.exception.__cause__, binascii.Error)
        self.assertIsNone(ctx.exception.__context__)


class _LoaderStub(_StubProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError


class TestPlaceholderMismatchIsClientError(CustomTestCase):
    def test_more_placeholders_than_images(self):
        """A prompt with more image placeholders than images must be a 400, not a 500."""
        processor = object.__new__(_LoaderStub)
        tokens = MultimodalSpecialTokens(image_token="<img>").build(None)
        with ThreadPoolExecutor(max_workers=1) as processor.io_executor:
            with self.assertRaisesRegex(
                ValueError, "2 image placeholders but 1 image inputs"
            ):
                asyncio.run(
                    processor.legacy_load_mm_data(
                        prompt="a <img> b <img> c",
                        multimodal_tokens=tokens,
                        image_data=[Image.new("RGB", (8, 8))],
                    )
                )

    def test_glm_v_requires_placeholders_only_for_real_images(self):
        """Reject dropped images while accepting video-only batch items."""
        import torch

        from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor

        processor = object.__new__(Glm4vImageProcessor)
        processor.hf_config = SimpleNamespace()
        processor.IMAGE_TOKEN = "<|image|>"
        processor._processor = SimpleNamespace()
        processor.video_config = {}
        processor.skip_tokenizer_init = False
        processor.mm_tokens = MultimodalSpecialTokens(
            image_token="<|image|>",
            image_token_id=99,
            video_token="<|video|>",
            video_token_id=100,
        ).build(None)
        image = Image.new("RGB", (8, 8))

        with (
            ThreadPoolExecutor(max_workers=1) as processor.io_executor,
            patch.object(
                processor,
                "process_and_combine_mm_data_async",
                new=AsyncMock(
                    return_value=([], torch.tensor([100]), SimpleNamespace())
                ),
            ),
            patch(
                "sglang.srt.multimodal.processors.glm4v.MRotaryEmbedding.get_rope_index_glm4v",
                return_value=(torch.zeros(3, 1, 1), torch.zeros(1)),
            ),
        ):
            with self.subTest("real image without a placeholder"):
                with self.assertRaisesRegex(
                    ValueError,
                    r"Received 1 image\(s\), but the prompt has no <\|image\|>",
                ):
                    asyncio.run(
                        processor.process_mm_data_async(
                            image_data=[image, None],
                            input_text="Describe this image.",
                            request_obj=SimpleNamespace(video_data=None),
                        )
                    )

            with self.subTest("video-only batch item"):
                output = asyncio.run(
                    processor.process_mm_data_async(
                        image_data=[None],
                        input_text="Describe this video: <|video|>",
                        request_obj=SimpleNamespace(
                            video_data=[{"format": "processor_output"}]
                        ),
                    )
                )
                self.assertEqual(output.input_ids, [100])


class TestFailedInputIsReportedWithoutWaiting(CustomTestCase):
    """An invalid input fails the request without waiting for a slow one."""

    def _load(self, load_mm_data):
        release = threading.Event()

        def load_single_item(cls, data, modality, *args, **kwargs):
            if data == "bad":
                raise ValueError("bad image")
            release.wait(30)
            return Image.new("RGB", (8, 8))

        processor = object.__new__(_LoaderStub)
        tokens = MultimodalSpecialTokens(image_token="<img>").build(None)

        async def load():
            return await asyncio.wait_for(
                load_mm_data(
                    processor,
                    prompt="a <img> b <img> c",
                    multimodal_tokens=tokens,
                    image_data=["bad", "slow"],
                ),
                timeout=5,
            )

        with (
            patch.object(
                _LoaderStub, "_load_single_item", classmethod(load_single_item)
            ),
            ThreadPoolExecutor(max_workers=2) as processor.io_executor,
        ):
            # Release the slow worker before the pool joins it.
            try:
                with self.assertRaisesRegex(ValueError, "bad image"):
                    asyncio.run(load())
            finally:
                release.set()

    def test_placeholder_scanning_loader(self):
        self._load(_LoaderStub.legacy_load_mm_data)

    def test_fast_loader(self):
        self._load(_LoaderStub.fast_load_mm_data)


class TestCancelledLoadCancelsQueuedInputs(CustomTestCase):
    """A request cancelled while it reads results after an early wake does not
    leave its queued inputs to occupy the shared loader pool."""

    def _cancel_while_reading(self, load_mm_data):
        release = threading.Event()
        loaded = []

        def load_single_item(cls, data, modality, *args, **kwargs):
            if data == "bad":
                raise ValueError("bad image")
            loaded.append(data)
            release.wait(30)
            return Image.new("RGB", (8, 8))

        processor = object.__new__(_LoaderStub)
        tokens = MultimodalSpecialTokens(image_token="<img>").build(None)

        async def cancel_while_reading():
            task = asyncio.create_task(
                load_mm_data(
                    processor,
                    prompt="a <img> b <img> c <img> d <img>",
                    multimodal_tokens=tokens,
                    image_data=["slow", "bad", "slow", "queued"],
                )
            )

            # Both workers are busy once "bad" has failed and the second "slow"
            # started; the loader then reads the first "slow", still running.
            async def both_slow_inputs_started():
                while len(loaded) < 2 and not task.done():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(both_slow_inputs_started(), timeout=10)
            if task.done():
                await task  # Raise the loader's own error.
                self.fail("The load finished before both slow inputs started")
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with (
            patch.object(
                _LoaderStub, "_load_single_item", classmethod(load_single_item)
            ),
            ThreadPoolExecutor(max_workers=2) as processor.io_executor,
        ):
            try:
                asyncio.run(cancel_while_reading())
            finally:
                release.set()
        self.assertEqual(loaded, ["slow", "slow"])

    def test_placeholder_scanning_loader(self):
        self._cancel_while_reading(_LoaderStub.legacy_load_mm_data)

    def test_fast_loader(self):
        self._cancel_while_reading(_LoaderStub.fast_load_mm_data)


class TestImageTokenAlias(CustomTestCase):
    def _load(self, prompt, *, num_images):
        processor = object.__new__(_LoaderStub)
        processor.skip_tokenizer_init = False
        tokens = MultimodalSpecialTokens(
            image_token="<img>", image_token_alias_regex=re.compile(r"<image>")
        ).build(None)
        with ThreadPoolExecutor(max_workers=1) as processor.io_executor:
            return asyncio.run(
                processor.load_mm_data(
                    prompt=prompt,
                    multimodal_tokens=tokens,
                    image_data=[Image.new("RGB", (8, 8)) for _ in range(num_images)],
                )
            )

    def test_alias_text_stays_text_when_placeholders_match(self):
        """Alias text in the prompt must not take an image when the real
        placeholders already account for every image."""
        output = self._load('quoted "<image>" then <img>', num_images=1)
        self.assertEqual(len(output.images), 1)
        self.assertIn('quoted "<image>"', output.input_text)

    def test_alias_marks_an_image_when_placeholders_fall_short(self):
        """A prompt that marks its image only with the alias must still load it."""
        output = self._load("<image> describe", num_images=1)
        self.assertEqual(len(output.images), 1)

    def test_alias_text_does_not_hide_a_real_mismatch(self):
        """Extra real placeholders must still be a client error when alias text is present."""
        with self.assertRaisesRegex(
            ValueError, "image placeholders but 1 image inputs"
        ):
            self._load('quoted "<image>" <img> <img>', num_images=1)


if __name__ == "__main__":
    unittest.main()
