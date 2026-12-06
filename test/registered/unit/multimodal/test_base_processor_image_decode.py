"""Unit tests for ``BaseMultimodalProcessor._load_single_item`` image decoding.

Regression test for the change that forces the (otherwise lazy) PIL decode inside
``_load_single_item`` — which runs in the ``io_executor`` worker thread — instead of
letting it fire lazily on the main event-loop thread later (inside
``pil_to_tensor``/``tobytes`` during processing). The behavior of the returned image
(mode, pixels) must be unchanged; only *when/where* the decode happens differs.

No server, no model loading — pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import asyncio
import concurrent.futures
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests
import torch
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.test_utils import CustomTestCase


class _StubProcessor(BaseMultimodalProcessor):
    # gpu_image_decode=False forces the PIL (CPU) path so the test needs no GPU and
    # exercises exactly the lazy-decode branch the fix targets. The abstract methods
    # are never called: we only invoke the _load_single_item classmethod.
    gpu_image_decode = False

    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError


def _png_bytes(mode: str = "RGB", size=(8, 8)) -> bytes:
    arr = (np.random.RandomState(0).rand(size[1], size[0], 3) * 255).astype("uint8")
    img = Image.fromarray(arr, "RGB").convert(mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(size=(8, 8)) -> bytes:
    arr = (np.random.RandomState(0).rand(size[1], size[0], 3) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=90, subsampling=2)
    return buf.getvalue()


def _is_decoded(img: Image.Image) -> bool:
    """A lazily-opened PIL image has no decoded core yet; ``load()`` populates it.
    PIL's ``.im`` property requires a completed load and raises otherwise."""
    try:
        return img.im is not None
    except Exception:
        return False


class TestGetMmItemsOffset(CustomTestCase):
    def test_boundary_spans_do_not_wrap_around(self):
        """Spans touching both ends of input_ids must not merge across the boundary."""
        for ids, expected in (
            ([], []),
            ([1, 2, 4], []),
            ([3], [(0, 0)]),
            ([3, 3, 3], [(0, 2)]),
            ([3, 3, 1, 2, 3, 3], [(0, 1), (4, 5)]),
            ([3, 1, 3], [(0, 0), (2, 2)]),
            ([1, 2, 3, 3, 3, 4, 3, 3], [(2, 4), (6, 7)]),
            ([3, 3, 1, 3, 2], [(0, 1), (3, 3)]),
        ):
            with self.subTest(ids=ids):
                tensor_ids = torch.tensor(ids, dtype=torch.long)
                self.assertEqual(
                    BaseMultimodalProcessor.get_mm_items_offset(
                        input_ids=tensor_ids, mm_token_id=3
                    ),
                    expected,
                )


class TestLoadSingleItemImageDecode(CustomTestCase):
    def test_rgba_converted_to_rgb_and_decoded(self):
        img = _StubProcessor._load_single_item(_png_bytes("RGBA"), Modality.IMAGE)
        # Existing alpha-discard behavior preserved.
        self.assertEqual(img.mode, "RGB")
        self.assertTrue(_is_decoded(img))

    def test_pixels_match_reference(self):
        # Output must be bit-identical to the pre-fix path (open -> [convert]).
        data = _png_bytes("RGB")
        img = _StubProcessor._load_single_item(data, Modality.IMAGE)
        ref = Image.open(io.BytesIO(data)).convert("RGB")
        np.testing.assert_array_equal(np.asarray(img), np.asarray(ref))

    def test_fast_loader_preserves_invalid_input_as_value_error(self):
        processor = object.__new__(_StubProcessor)
        future = concurrent.futures.Future()
        future.set_exception(ValueError("invalid base64 image"))
        processor._submit_mm_data_loading_tasks_simple = Mock(
            side_effect=[[(Modality.IMAGE, 0, future)], [], []]
        )

        with self.assertRaisesRegex(ValueError, "invalid base64 image"):
            asyncio.run(
                processor.fast_load_mm_data(
                    prompt="<image>",
                    multimodal_tokens=Mock(),
                    image_data=["bad-image"],
                )
            )

    def test_unreachable_image_url_is_a_client_error(self):
        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_image",
            side_effect=requests.ConnectionError("connection refused"),
        ):
            with self.assertRaisesRegex(ValueError, "ConnectionError") as ctx:
                _StubProcessor._load_single_item(
                    "https://example.com/fixture.png", Modality.IMAGE
                )

        self.assertNotIn("connection refused", str(ctx.exception))

    def test_invalid_image_bytes_are_a_client_error(self):
        with self.assertRaisesRegex(ValueError, "cannot identify image file"):
            _StubProcessor._load_single_item(b"not an image", Modality.IMAGE)

    def test_unexpected_loader_bug_remains_a_server_error(self):
        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_image",
            side_effect=TypeError("unexpected loader bug"),
        ):
            with self.assertRaisesRegex(RuntimeError, "TypeError") as ctx:
                _StubProcessor._load_single_item(b"image", Modality.IMAGE)

        self.assertNotIn("unexpected loader bug", str(ctx.exception))

    def test_gpu_jpeg_path_returns_rgb_for_mixed_grayscale_and_rgb(self):
        """#26751: a mixed JPEG batch must reach the processor as 3 channels.

        Execute torchvision's real decoder on CPU at the CUDA boundary, so
        CPU CI checks the selected color mode and resulting pixels together.
        """
        from torchvision.io import ImageReadMode, decode_jpeg

        def decode_on_cpu(data, **kwargs):
            self.assertEqual(kwargs.pop("device"), "cuda")
            return decode_jpeg(data, **kwargs)

        outputs = []
        for mode in ("L", "RGB"):
            image = Image.open(io.BytesIO(_jpeg_bytes())).convert(mode)
            buf = io.BytesIO()
            image.save(buf, format="JPEG")
            data = buf.getvalue()
            expected = decode_jpeg(
                torch.frombuffer(bytearray(data), dtype=torch.uint8),
                mode=ImageReadMode.RGB,
            )
            with (
                patch.object(media_io, "is_jpeg_with_cuda", return_value=True),
                patch("torchvision.io.decode_jpeg", side_effect=decode_on_cpu),
            ):
                actual = media_io._load_image(data, gpu_image_decode=True)
            self.assertIsInstance(actual, torch.Tensor)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            outputs.append(actual)
        self.assertEqual(torch.stack(outputs).shape, (2, 3, 8, 8))


class TestTransformersAutoImageLoad(CustomTestCase):
    def test_jpeg_on_cuda_host_is_loaded_as_rgb_pil(self):
        """The generic Transformers-backend processor feeds PIL images to the
        HF processor: a JPEG on a CUDA host must not come back as a device
        tensor from the nvJPEG path."""
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        with (
            patch.object(media_io, "is_cuda", return_value=True),
            patch(
                "torchvision.io.decode_jpeg",
                return_value=torch.zeros((3, 8, 8), dtype=torch.uint8),
            ),
        ):
            images = processor._load_images([_jpeg_bytes()])

        self.assertEqual(len(images), 1)
        self.assertIsInstance(images[0], Image.Image)
        self.assertEqual(images[0].mode, "RGB")


if __name__ == "__main__":
    unittest.main()
