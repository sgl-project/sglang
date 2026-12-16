import io
import os
import struct
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pybase64
import soundfile as sf
from PIL import Image

from sglang.srt.arg_groups.fields.mm import Mm
from sglang.srt.multimodal import media_io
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


class TestTruncatedWav(_PolicyTestCase):
    def setUp(self):
        super().setUp()
        buf = io.BytesIO()
        samples = np.linspace(-1, 1, 16000, dtype="float32")
        sf.write(buf, samples, 16000, format="WAV", subtype="PCM_16")
        self.wav = buf.getvalue()
        self.size_field = self.wav.index(b"data") + 4

    def _with_data_size(self, wav, size):
        return (
            wav[: self.size_field]
            + struct.pack("<I", size)
            + wav[self.size_field + 4 :]
        )

    def test_truncated_wav_is_rejected_before_decoding(self):
        """A WAV cut short must be a client error rather than audio missing its
        tail: every decoder loads whatever samples arrived, without an error."""
        cut = self.wav[: len(self.wav) // 2]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "cut.wav")
        with open(path, "wb") as f:
            f.write(cut)
        sources = {
            "bytes": cut,
            "data url": "data:audio/wav;base64," + pybase64.b64encode(cut).decode(),
            "local file": path,
        }
        for backend in ("soundfile", "torchcodec"):
            for name, source in sources.items():
                with (
                    self.subTest(backend=backend, source=name),
                    patch.object(media_io, "_BACKEND", backend),
                    self.assertRaisesRegex(ValueError, "Audio data is truncated"),
                ):
                    load_audio(source, sr=16000)

    def test_complete_or_unknown_length_wav_still_loads(self):
        """WAVs whose samples all arrived, or whose writer left the size
        unknown, must keep loading."""
        cases = {
            "complete": (self.wav, 16000),
            "trailing chunk": (self.wav + b"LIST\x04\x00\x00\x00INFO", 16000),
            # Less than one 2-byte frame short; the decoder drops the partial frame.
            "partial last frame": (self.wav[:-1], 15999),
            "unknown size": (self._with_data_size(self.wav[:-4000], 0xFFFFFFFF), 14000),
        }
        with patch.object(media_io, "_BACKEND", "soundfile"):
            for name, (wav, frames) in cases.items():
                with self.subTest(name):
                    self.assertEqual(load_audio(wav, sr=16000).shape, (frames,))
        # soundfile reads a zero data size as empty audio, so only the check is run.
        media_io._reject_truncated_wav(self._with_data_size(self.wav[:-4000], 0))


if __name__ == "__main__":
    unittest.main()
