import io
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pybase64
from PIL import Image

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


class TestDataUrlEncoding(_PolicyTestCase):
    """Media data: URLs must declare ;base64 (RFC 2397); dropping the header
    check silently base64-decodes payloads of non-base64 data URLs."""

    def test_non_base64_data_url_is_rejected(self):
        payload = pybase64.b64encode(_image_bytes("PNG")).decode()
        for fn in (get_image_bytes, load_audio, get_video_bytes):
            with (
                self.subTest(fn=fn),
                self.assertRaisesRegex(ValueError, "base64"),
            ):
                fn(f"data:image/png;charset=utf-8,{payload}")

    def test_base64_data_url_decodes(self):
        png = _image_bytes("PNG")
        encoded = pybase64.b64encode(png).decode()
        for header in (
            "data:image/png;base64,",
            "data:image/png;BASE64,",
            "data:;base64,",
        ):
            with self.subTest(header=header):
                self.assertEqual(get_image_bytes(header + encoded), png)
        self.assertEqual(get_video_bytes("data:video/mp4;base64," + encoded), png)

    def test_data_url_without_comma_is_rejected(self):
        for fn in (get_image_bytes, load_audio, get_video_bytes):
            with (
                self.subTest(fn=fn),
                self.assertRaisesRegex(ValueError, "comma"),
            ):
                fn("data:image/png;base64")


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


if __name__ == "__main__":
    unittest.main()
