import base64
import binascii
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


class TestInlineBase64Media(CustomTestCase):
    def setUp(self):
        self.raw = _image_bytes("WEBP", size=(256, 256))
        self.encoded = pybase64.b64encode(self.raw).decode()

    def test_wrapped_or_unpadded_base64_decodes(self):
        """Line-wrapped, whitespace-padded, unpadded or partially padded base64
        media must decode to the original bytes instead of failing as invalid base64."""
        self.assertTrue(self.encoded.endswith("="))
        lf_wrapped = base64.encodebytes(self.raw).decode()
        crlf_wrapped = "".join(
            self.encoded[i : i + 64] + "\r\n" for i in range(0, len(self.encoded), 64)
        )
        variants = {
            "lf": lf_wrapped,
            "crlf": crlf_wrapped,
            "spaces": f"  {self.encoded}\t ",
            "unpadded": self.encoded.rstrip("="),
        }
        for name, variant in variants.items():
            for fn, prefix in (
                (get_image_bytes, "data:image/webp;base64,"),
                (get_image_bytes, ""),
                (get_video_bytes, "data:video/mp4;base64,"),
            ):
                with self.subTest(variant=name, fn=fn, prefix=prefix):
                    self.assertEqual(fn(prefix + variant), self.raw)
        # One "=" of a two-"=" padding ("QQ="), which the Rust fetch path also accepts.
        data = self.raw + b"\0" * ((1 - len(self.raw)) % 3)
        partial = pybase64.b64encode(data).decode()[:-1]
        self.assertTrue(partial.endswith("=") and not partial.endswith("=="))
        with self.subTest(variant="partial padding"):
            self.assertEqual(get_image_bytes("data:image/webp;base64," + partial), data)
        image, _ = load_image(
            "data:image/webp;base64," + lf_wrapped, gpu_image_decode=False
        )
        self.assertEqual(image.size, (256, 256))

    def test_other_non_base64_characters_stay_invalid(self):
        """Only ASCII whitespace and missing padding are forgiven; any other
        character, inserted or in place of data, must still be invalid base64."""
        # Past the first line break, so the whitespace retry reaches the character.
        mid = 87
        lf_wrapped = base64.encodebytes(self.raw).decode()
        for name, base in (("unwrapped", self.encoded), ("lf", lf_wrapped)):
            for junk in ("*", "-", "_", "%2B", "\x0b", "\xa0"):
                for mode, rest in (("inserted", mid), ("replacing", mid + len(junk))):
                    payload = base[:mid] + junk + base[rest:]
                    with (
                        self.subTest(base=name, junk=junk, mode=mode),
                        self.assertRaises(binascii.Error),
                    ):
                        get_image_bytes("data:image/webp;base64," + payload)

    def test_whitespace_joined_payloads_stay_invalid(self):
        """Two padded payloads joined by whitespace leave "=" mid-string once the
        whitespace is removed, and must still be rejected as invalid base64."""
        self.assertTrue(self.encoded.endswith("="))
        joined = {
            "short": "QQ== QQ==",
            "two images": f"{self.encoded}\n{self.encoded}",
        }
        for name, payload in joined.items():
            for prefix in ("data:image/webp;base64,", ""):
                with (
                    self.subTest(payload=name, prefix=prefix),
                    self.assertRaises(binascii.Error),
                ):
                    get_image_bytes(prefix + payload)

    def test_cut_off_payloads_stay_invalid(self):
        """A payload cut off inside a group of 4 characters usually leaves unused
        bits set in its last character, which encoders leave zero. Like on the Rust
        fetch path, it must stay invalid instead of decoding the part that arrived,
        which an audio decoder would load."""
        data = self.raw + b"\0" * (-len(self.raw) % 3) + b"\xff" * 3
        encoded = pybase64.b64encode(data).decode()
        self.assertTrue(encoded.endswith("////"))
        cuts = {"2 mod 4": encoded[:-2], "3 mod 4": encoded[:-1], "partial pad": "QU="}
        for name, cut in list(cuts.items()):
            lines = (cut[i : i + 76] + "\n" for i in range(0, len(cut), 76))
            cuts[name + ", lf"] = "".join(lines)
        for name, payload in cuts.items():
            for fn, prefix in (
                (get_image_bytes, "data:image/webp;base64,"),
                (get_image_bytes, ""),
                (load_audio, "data:audio/wav;base64,"),
            ):
                with (
                    self.subTest(cut=name, fn=fn, prefix=prefix),
                    self.assertRaises(binascii.Error),
                ):
                    fn(prefix + payload)
        # Complete unpadded payloads of both lengths have no bits set and decode.
        for payload, raw in (("QQ", b"A"), ("QUI", b"AB"), ("QQ\n", b"A")):
            with self.subTest(payload=payload):
                self.assertEqual(get_image_bytes(payload), raw)


if __name__ == "__main__":
    unittest.main()
