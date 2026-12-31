import io
import os
import struct
import tempfile
import threading
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import patch

import pybase64
from PIL import ExifTags, Image
from PIL.PngImagePlugin import PngImageFile

from sglang.srt.arg_groups.fields.mm import Mm
from sglang.srt.multimodal.cache.identity import snapshot_media
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactCacheMixin
from sglang.srt.multimodal.media_io import (
    configure_media_url_security,
    get_image_bytes,
    get_video_bytes,
    load_audio,
    load_image,
    load_video,
    local_media_decoder_source,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.kimi_common import KimiGridMMDataMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _image_bytes(fmt: str, size=(8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 10, 10)).save(buf, format=fmt)
    return buf.getvalue()


def _png_with_wide_header(width: int) -> bytes:
    png = bytearray(_image_bytes("PNG"))
    png[16:24] = struct.pack(">II", width, 1)
    png[29:33] = struct.pack(">I", zlib.crc32(png[12:29]))
    return bytes(png)


def _ico(png: bytes) -> bytes:
    entry = struct.pack("<BBBBHHII", 16, 16, 0, 0, 1, 32, len(png), 22)
    return struct.pack("<HHH", 0, 1, 1) + entry + png


def _icns(png: bytes) -> bytes:
    block = b"ic09" + struct.pack(">I", 8 + len(png)) + png
    return b"icns" + struct.pack(">I", 8 + len(block)) + block


def _iptc(png: bytes) -> bytes:
    size = struct.pack(">H", 16)
    fields = [
        (3, 60, b"\x01\x00"),  # one layer, one component
        (3, 20, size),
        (3, 30, size),
        (3, 120, b"\x05"),  # compressed: the content is an image file
        (8, 10, png),
        (9, 10, b""),
    ]
    return b"".join(
        struct.pack(">BBBH", 0x1C, record, dataset, len(value)) + value
        for record, dataset, value in fields
    )


class _KimiStub(KimiGridMMDataMixin, BaseMultimodalProcessor):
    gpu_image_decode = False
    uses_wide_image_identity = True


class _PolicyTestCase(CustomTestCase):
    def setUp(self):
        self.addCleanup(configure_media_url_security, [], max_file_size_mb=64)


class TestLocalMediaFiles(_PolicyTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(self.dir, "a.png")
        with open(self.path, "wb") as f:
            f.write(_image_bytes("PNG"))
        self.missing = os.path.join(self.dir, "missing.png")
        self.fifo = os.path.join(self.dir, "fifo.png")
        os.mkfifo(self.fifo)
        self.addCleanup(self._release_fifo_readers)

    def _release_fifo_readers(self):
        # A regression blocks a reader in open(); a writer lets it finish.
        try:
            os.close(os.open(self.fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass

    def _call(self, fn, *args, timeout=5):
        outcome = {}

        def run():
            try:
                outcome["value"] = fn(*args)
            except BaseException as e:
                outcome["error"] = e

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout)
        self.assertFalse(thread.is_alive(), f"{fn} did not return in {timeout}s")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    def test_fifo_is_rejected_without_blocking(self):
        image, _ = load_image("file://" + self.path, gpu_image_decode=False)
        self.assertEqual(image.size, (8, 8))
        for fn, value in (
            (get_image_bytes, self.fifo),
            (load_image, "file://" + self.fifo),
            (snapshot_media, self.fifo),
            (load_video, self.fifo),
            (load_audio, "file://" + self.fifo),
        ):
            with (
                self.subTest(fn=fn, value=value),
                self.assertRaisesRegex(ValueError, "not a regular file"),
            ):
                self._call(fn, value)

    @unittest.skipUnless(os.path.exists("/dev/zero"), "needs /dev/zero")
    def test_device_and_directory_are_rejected(self):
        for fn, value in (
            (get_video_bytes, "file:///dev/zero"),
            (load_audio, "/dev/zero"),
            (load_video, self.dir),
            (load_audio, self.dir),
            (lambda v: _KimiStub._load_single_item(v, Modality.IMAGE), self.dir),
        ):
            with (
                self.subTest(fn=fn, value=value),
                self.assertRaisesRegex(ValueError, "not a regular file|Is a directory"),
            ):
                self._call(fn, value)

    def test_size_is_capped(self):
        configure_media_url_security([], max_file_size_mb=1)
        large = os.path.join(self.dir, "large.mp4")
        with open(large, "wb") as f:
            f.write(b"\0" * (1024 * 1024 + 1))
        for fn in (get_image_bytes, load_video):
            with (
                self.subTest(fn=fn),
                self.assertRaisesRegex(ValueError, "byte limit"),
            ):
                fn(large)

    def test_missing_absolute_path_says_not_found(self):
        for fn in (get_image_bytes, load_video, load_audio):
            with (
                self.subTest(fn=fn),
                self.assertRaisesRegex(ValueError, "(?i)no such file"),
            ):
                fn(self.missing)

    def test_disallowed_rejects_every_path_alike(self):
        configure_media_url_security([], allow_local_files=False)
        cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, cwd)
        loaders = (
            get_image_bytes,
            snapshot_media,
            lambda v: _KimiStub._load_single_item(v, Modality.IMAGE),
            load_video,
            get_video_bytes,
            load_audio,
        )
        # Existing and missing files fail alike, so the error is no oracle.
        for value in (
            self.path,
            self.missing,
            "file://" + self.path,
            "file://" + self.missing,
            "a.png",
            "missing.png",
        ):
            for fn in loaders:
                if fn in (get_image_bytes, get_video_bytes, load_video) and (
                    value in ("a.png", "missing.png")
                ):
                    continue  # relative names without file:// are base64 here
                with (
                    self.subTest(fn=fn, value=value),
                    self.assertRaisesRegex(ValueError, "not allowed"),
                ):
                    fn(value)

    def test_decoder_uses_authorized_file_contents(self):
        self.assertEqual(local_media_decoder_source(self.path), self.path)
        configure_media_url_security([], allowed_local_media_paths=[self.dir])
        source = local_media_decoder_source(self.path)
        with open(self.path, "wb") as f:
            f.write(b"replacement fixture")
        self.assertEqual(source, _image_bytes("PNG"))

    def test_processor_initialization_preserves_local_path_allowlist(self):
        blocked_path = os.path.join(self.dir, "blocked.png")
        with open(blocked_path, "wb") as f:
            f.write(_image_bytes("PNG"))
        mm = Mm(
            mm_feature_transport="cpu",
            mm_process_config={},
            mm_preprocess_cache_size_mb=0,
            allowed_media_domains=["example.com"],
            allowed_local_media_paths=[self.path],
        )
        serving = SimpleNamespace(skip_tokenizer_init=True, tokenizer_worker_num=1)
        target = "sglang.srt.multimodal.processors.base_processor"
        with (
            patch(f"{target}.get_mm", return_value=mm),
            patch(f"{target}.get_serving", return_value=serving),
            patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()),
        ):
            processor = BaseMultimodalProcessor(
                None, SimpleNamespace(base_gpu_id=0), None, "cpu", skip_mm_pool=True
            )
        self.addCleanup(processor.shutdown)

        self.assertEqual(get_image_bytes(self.path), _image_bytes("PNG"))
        with self.assertRaisesRegex(ValueError, "not within allowed paths"):
            get_image_bytes(blocked_path)

    def test_raw_base64_starting_with_slash_is_not_a_path(self):
        jpeg = _image_bytes("JPEG")
        encoded = pybase64.b64encode(jpeg).decode()
        self.assertTrue(encoded.startswith("/9j/"))
        self.assertEqual(get_image_bytes(encoded), jpeg)


class TestImageDecodeErrors(CustomTestCase):
    def test_decompression_bomb_on_the_artifact_path(self):
        processor = MediaArtifactCacheMixin()
        processor.gpu_image_decode = False
        processor.apply_exif_orientation = True
        snapshot = snapshot_media(_image_bytes("PNG", size=(64, 64)))
        with (
            patch.object(Image, "MAX_IMAGE_PIXELS", 100),
            self.assertRaises(ValueError) as ctx,
        ):
            processor.decode_media_snapshot(snapshot, Modality.IMAGE)
        self.assertIsInstance(ctx.exception.__cause__, Image.DecompressionBombError)

    def test_image_row_too_long_for_pillow(self):
        # Only the header is wide: the width must be refused before the decode.
        png = _png_with_wide_header(90_000_000)
        with self.assertRaisesRegex(ValueError, "90000000 pixels wide"):
            _KimiStub._load_single_item(png, Modality.IMAGE)

    def test_wide_image_inside_a_wrapper_format(self):
        # The outer header gives a small size, so only the decode finds the width.
        for wrap in (_ico, _icns, _iptc):
            with self.subTest(wrap=wrap.__name__):
                _KimiStub._load_single_item(wrap(_image_bytes("PNG")), Modality.IMAGE)
                wide = wrap(_png_with_wide_header(90_000_000))
                with self.assertRaisesRegex(ValueError, "Could not decode image"):
                    _KimiStub._load_single_item(wide, Modality.IMAGE)

    def test_out_of_memory_stays_a_server_error(self):
        with patch.object(PngImageFile, "load", side_effect=MemoryError):
            with self.assertRaisesRegex(RuntimeError, "MemoryError"):
                _KimiStub._load_single_item(_image_bytes("PNG"), Modality.IMAGE)

    def test_width_limit_applies_after_exif_rotation(self):
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        buf = io.BytesIO()
        Image.new("RGB", (8, 32)).save(buf, format="PNG", exif=exif)
        with patch("sglang.srt.multimodal.media_io._MAX_IMAGE_WIDTH", 16):
            with self.assertRaisesRegex(ValueError, "32 pixels wide"):
                _KimiStub._load_single_item(buf.getvalue(), Modality.IMAGE)
            image, _ = load_image(
                buf.getvalue(), gpu_image_decode=False, apply_exif_orientation=False
            )
        self.assertEqual(image.size, (8, 32))


if __name__ == "__main__":
    unittest.main()
