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
import importlib.util
import io
import struct
import sys
import types
import unittest
import zlib
from unittest.mock import Mock, patch

import numpy as np
import requests
import torch
from PIL import ExifTags, Image, ImageFile, ImageOps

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


def _encode_with_orientation(fmt: str, orientation: int, size=(16, 8)) -> bytes:
    arr = (np.random.RandomState(0).rand(size[1], size[0], 3) * 255).astype("uint8")
    img = Image.fromarray(arr, "RGB")
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    buf = io.BytesIO()
    img.save(buf, format=fmt, exif=exif)
    return buf.getvalue()


def _fake_torchcodec(decode_jpeg):
    decoders = types.ModuleType("torchcodec.decoders")
    decoders.decode_jpeg = decode_jpeg
    torchcodec = types.ModuleType("torchcodec")
    torchcodec.decoders = decoders
    return {"torchcodec": torchcodec, "torchcodec.decoders": decoders}


def _is_decoded(img: Image.Image) -> bool:
    """A lazily-opened PIL image has no decoded core yet; ``load()`` populates it.
    PIL's ``.im`` property requires a completed load and raises otherwise."""
    try:
        return img.im is not None
    except Exception:
        return False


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

        Stand in torchvision's CPU decoder for torchcodec's CUDA one, so CPU
        CI checks the selected color mode and resulting pixels together.
        """
        from torchvision.io import ImageReadMode, decode_jpeg

        def decode_on_cpu(data, *, mode, device):
            self.assertEqual(device, "cuda")
            self.assertEqual(mode, "RGB")
            encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            return decode_jpeg(encoded, mode=ImageReadMode.RGB)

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
                patch.dict(sys.modules, _fake_torchcodec(decode_on_cpu)),
            ):
                actual = media_io._load_image(data, gpu_image_decode=True)
            self.assertIsInstance(actual, torch.Tensor)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            outputs.append(actual)
        self.assertEqual(torch.stack(outputs).shape, (2, 3, 8, 8))

    def test_gpu_jpeg_decode_failure_falls_back_to_pil(self):
        data = _jpeg_bytes()
        media_io._warn_gpu_jpeg_fallback.cache_clear()
        decode = Mock(side_effect=RuntimeError("nvJPEG failed"))
        with (
            patch.object(media_io, "is_cuda", return_value=True),
            patch.dict(sys.modules, _fake_torchcodec(decode)),
        ):
            image, _ = media_io.load_image(data, gpu_image_decode=True)

        self.assertIsInstance(image, Image.Image)
        reference = Image.open(io.BytesIO(data))
        np.testing.assert_array_equal(np.asarray(image), np.asarray(reference))

    def test_gpu_jpeg_decode_without_torchcodec_falls_back_to_pil(self):
        """Hosts where torchcodec is missing or fails to load still serve JPEGs."""
        data = _jpeg_bytes()
        media_io._warn_gpu_jpeg_fallback.cache_clear()
        with (
            patch.object(media_io, "is_cuda", return_value=True),
            patch.dict(sys.modules, {"torchcodec": None, "torchcodec.decoders": None}),
        ):
            image, _ = media_io.load_image(data, gpu_image_decode=True)

        self.assertIsInstance(image, Image.Image)


class TestTransformersAutoImageLoad(CustomTestCase):
    def test_jpeg_on_cuda_host_is_loaded_as_rgb_pil(self):
        """The generic Transformers-backend processor feeds PIL images to the
        HF processor: a JPEG on a CUDA host must not come back as a device
        tensor from the nvJPEG path."""
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        with (
            patch.object(media_io, "is_cuda", return_value=True),
            patch.dict(
                sys.modules,
                _fake_torchcodec(
                    Mock(return_value=torch.zeros((3, 8, 8), dtype=torch.uint8))
                ),
            ),
        ):
            images = processor._load_images([_jpeg_bytes()])

        self.assertEqual(len(images), 1)
        self.assertIsInstance(images[0], Image.Image)
        self.assertEqual(images[0].mode, "RGB")


class TestExifOrientation(CustomTestCase):
    def test_pil_decode_applies_exif_orientation(self):
        """Non-regression test for https://github.com/sgl-project/sglang/issues/33464 (PIL path).

        Phone photos store landscape pixels plus an Orientation tag; the model
        must see the upright image a viewer shows, not the raw stored pixels.
        """
        for fmt in ("JPEG", "PNG", "WEBP"):
            for orientation in range(1, 9):
                with self.subTest(fmt=fmt, orientation=orientation):
                    data = _encode_with_orientation(fmt, orientation)
                    image = _StubProcessor._load_single_item(data, Modality.IMAGE)
                    reference = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
                    self.assertEqual(image.size, reference.size)
                    np.testing.assert_array_equal(
                        np.asarray(image), np.asarray(reference.convert("RGB"))
                    )

    def test_pil_input_is_oriented_without_mutating_caller_image(self):
        """Engine callers pass PIL images they still own; orientation must not
        rotate their object in place."""
        data = _encode_with_orientation("JPEG", 6, size=(16, 8))
        caller_image = Image.open(io.BytesIO(data))
        image, image_size = media_io.load_image(caller_image, gpu_image_decode=False)

        self.assertEqual(image.size, (8, 16))
        self.assertEqual(image_size, (8, 16))
        self.assertEqual(caller_image.size, (16, 8))
        self.assertEqual(caller_image.getexif()[ExifTags.Base.Orientation], 6)

    def test_unrotated_image_is_not_copied(self):
        """Pillow's exif_transpose copies even when there is nothing to undo."""
        data = _encode_with_orientation("JPEG", 1)
        image = Image.open(io.BytesIO(data))
        image.load()
        self.assertIs(media_io._apply_exif_orientation(image), image)

    def test_opted_out_processor_keeps_stored_orientation(self):
        """Processors whose GPU decoder ignores EXIF (nvImageCodec) opt out, so
        every decode path, torchcodec included, must leave the pixels as stored."""

        class _NoExifProcessor(_StubProcessor):
            gpu_image_decode = True
            apply_exif_orientation = False

        data = _encode_with_orientation("JPEG", 6, size=(16, 8))
        decode = Mock()
        with (
            patch.object(media_io, "is_cuda", return_value=True),
            patch.dict(sys.modules, _fake_torchcodec(decode)),
        ):
            image = _NoExifProcessor._load_single_item(data, Modality.IMAGE)

        decode.assert_not_called()
        self.assertEqual(image.size, (16, 8))

    def test_malformed_exif_is_treated_as_no_rotation(self):
        data = _jpeg_bytes(size=(16, 8))
        with patch.object(
            Image.Image, "getexif", side_effect=SyntaxError("corrupt EXIF")
        ):
            image, _ = media_io.load_image(data, gpu_image_decode=False)
        self.assertEqual(image.size, (16, 8))


class _TensorStubProcessor(_StubProcessor):
    gpu_image_decode = True


def _encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _rgb_16_bit_png(size=(8, 8)) -> bytes:
    """Pillow cannot write 16-bit RGB PNGs, but opens them as mode "RGB"."""
    width, height = size

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload).to_bytes(4, "big")
        return len(payload).to_bytes(4, "big") + kind + payload + crc

    # Random samples: Pillow and torchcodec round some 16-bit values to
    # different 8-bit ones, but not all of them.
    rng = np.random.RandomState(0)
    rows = b"".join(b"\0" + rng.bytes(width * 6) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _random_rgb(size=(16, 8)) -> Image.Image:
    arr = (np.random.RandomState(0).rand(size[1], size[0], 3) * 255).astype("uint8")
    return Image.fromarray(arr, "RGB")


@unittest.skipIf(importlib.util.find_spec("torchcodec") is None, "needs torchcodec")
class TestTorchCodecImageBackend(CustomTestCase):
    def setUp(self):
        # Keep JPEGs off the nvJPEG path on GPU hosts.
        patcher = patch.object(media_io, "is_cuda", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _load(self, data, processor=_TensorStubProcessor, backend="torchcodec"):
        return processor._load_single_item(
            data, Modality.IMAGE, image_decode_backend=backend
        )

    def test_pixels_match_pil(self):
        """The backend is opt-in on the promise of Pillow's pixels, EXIF
        orientation included, and must actually decode the images it accepts."""
        for fmt in ("JPEG", "PNG", "WEBP"):
            for mode in ("RGB", "L"):
                for orientation in range(1, 9):
                    with self.subTest(fmt=fmt, mode=mode, orientation=orientation):
                        exif = Image.Exif()
                        exif[ExifTags.Base.Orientation] = orientation
                        img = _random_rgb().convert(mode)
                        data = _encode(img, fmt, exif=exif)
                        actual = self._load(data)
                        expected = self._load(data, backend="pil")
                        self.assertIsInstance(actual, torch.Tensor)
                        self.assertIsInstance(expected, Image.Image)
                        np.testing.assert_array_equal(
                            actual.permute(1, 2, 0).numpy(), np.asarray(expected)
                        )

    def test_pillow_does_not_decode_the_pixels(self):
        """Pillow only parses headers on the torchcodec path. Its PNG getexif()
        decodes the whole image, which doubled the decode time of PNGs."""
        for fmt in ("JPEG", "PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                data = _encode(_random_rgb(), fmt)
                with patch.object(
                    ImageFile.ImageFile, "load", side_effect=AssertionError
                ):
                    self.assertIsInstance(self._load(data), torch.Tensor)

    def test_images_torchcodec_decodes_differently_stay_on_pil(self):
        rgba = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
        cases = {
            "alpha": _encode(rgba, "PNG"),
            # Pillow opens it as mode "RGB", with the color key in its info.
            "trns": _encode(_random_rgb(), "PNG", transparency=(10, 20, 30)),
            "16-bit": _rgb_16_bit_png(),
            "cmyk": _encode(_random_rgb().convert("CMYK"), "JPEG"),
            "animated": _encode(
                _random_rgb(),
                "WEBP",
                save_all=True,
                append_images=[_random_rgb().rotate(90)],
            ),
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.assertIsInstance(self._load(data), Image.Image)

    def test_only_tensor_processors_get_torchcodec_tensors(self):
        """Processors that need Pillow images, and the ones that need stored
        orientation torchcodec would undo, keep getting Pillow images."""

        class _PilProcessor(_StubProcessor):
            gpu_image_decode = False

        class _FancyJpegProcessor(_StubProcessor):
            gpu_image_decode = "nvjpeg_fancy"

        class _NoExifProcessor(_TensorStubProcessor):
            apply_exif_orientation = False

        png = _encode(_random_rgb(), "PNG")
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        rotated = _encode(_random_rgb(), "JPEG", exif=exif)
        for processor, data in (
            (_PilProcessor, png),
            (_FancyJpegProcessor, png),
            (_NoExifProcessor, rotated),
        ):
            with self.subTest(processor.__name__):
                self.assertIsInstance(self._load(data, processor), Image.Image)
        self.assertIsInstance(self._load(png, backend="pil"), Image.Image)
        self.assertIsInstance(self._load(png, _NoExifProcessor), torch.Tensor)

    def test_processor_backend_reaches_the_loader(self):
        processor = object.__new__(_TensorStubProcessor)
        processor.image_decode_backend = "torchcodec"
        processor.io_executor = concurrent.futures.ThreadPoolExecutor(1)
        self.addCleanup(processor.io_executor.shutdown)

        [(_, _, future)] = processor._submit_mm_data_loading_tasks_simple(
            [_encode(_random_rgb(), "PNG")],
            Modality.IMAGE,
            audio_sample_rate=None,
            discard_alpha_channel=True,
        )
        self.assertIsInstance(future.result(), torch.Tensor)

    def test_legacy_loader_overrides_still_load_other_modalities(self):
        """Overrides without **kwargs must not get image-only loader kwargs."""

        class _LegacyProcessor(_TensorStubProcessor):
            @classmethod
            def _load_single_item(
                cls,
                data,
                modality,
                frame_count_limit=None,
                audio_sample_rate=None,
                discard_alpha_channel=True,
            ):
                return modality

        processor = object.__new__(_LegacyProcessor)
        processor.image_decode_backend = "torchcodec"
        processor.io_executor = concurrent.futures.ThreadPoolExecutor(1)
        self.addCleanup(processor.io_executor.shutdown)

        for modality in (Modality.VIDEO, Modality.AUDIO):
            with self.subTest(modality.name):
                [(_, _, future)] = processor._submit_mm_data_loading_tasks_simple(
                    [b"data"],
                    modality,
                    audio_sample_rate=None,
                    discard_alpha_channel=True,
                )
                self.assertEqual(future.result(), modality)


if __name__ == "__main__":
    unittest.main()
