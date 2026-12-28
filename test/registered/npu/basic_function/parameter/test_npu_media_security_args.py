"""Cover the new client-media security args on Ascend.

Args under test (all consumed by ``sglang/srt/multimodal/media_io.py``):

* ``--allow-private-media-hosts``
* ``--allowed-local-media-paths``
* ``--media-url-timeout``
* ``--allow-local-media-files`` / ``--no-allow-local-media-files``

Rejected requests answer HTTP 400 with a sanitized body, so the assertions only
look at the status code and the presence of an ``error`` field.
"""

import os
import pathlib
import shutil
import tempfile
import time
import unittest

from sglang.test.ascend.npu_new_args_test_utils import (
    NPU_SERVER_ENV,
    NPU_VLM_ARGS,
    QWEN2_5_VL_3B,
    LocalMediaServer,
    chat_with_image,
    png_bytes,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_npu_ci(est_time=1200, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=1200, suite="nightly-acc-test-4-npu-a5", nightly=True)

CLOUD_METADATA_URL = "http://169.254.169.254/latest/meta-data/"


class _MediaCase(DefaultServerBase):
    """VLM server plus a loopback HTTP server and two local PNG files."""

    model = QWEN2_5_VL_3B
    server_env = NPU_SERVER_ENV

    @classmethod
    def build_media_args(cls):
        return []

    @classmethod
    def setUpClass(cls):
        cls.media_server = LocalMediaServer()
        cls.media_base_url = cls.media_server.start()
        cls.allowed_dir = tempfile.mkdtemp(prefix="sglang-media-allowed-")
        cls.outside_dir = tempfile.mkdtemp(prefix="sglang-media-outside-")
        cls.allowed_png = os.path.join(cls.allowed_dir, "inside.png")
        cls.outside_png = os.path.join(cls.outside_dir, "outside.png")
        for path in (cls.allowed_png, cls.outside_png):
            with open(path, "wb") as handle:
                handle.write(png_bytes())
        cls.other_args = NPU_VLM_ARGS + cls.build_media_args()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls.media_server.stop()
        shutil.rmtree(cls.allowed_dir, ignore_errors=True)
        shutil.rmtree(cls.outside_dir, ignore_errors=True)

    def _ask(self, url):
        return chat_with_image(self.base_url, self.model, url)

    def _assert_rejected(self, response):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("error", response.text.lower())

    def _assert_accepted(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["choices"][0]["message"]["content"])


class TestNpuMediaDefaultPolicy(_MediaCase):
    """Defaults: private hosts blocked, local files allowed."""

    def test_private_host_url_rejected(self):
        self._assert_rejected(self._ask(f"{self.media_base_url}/fast.png"))

    def test_cloud_metadata_url_rejected(self):
        start = time.monotonic()
        self._assert_rejected(self._ask(CLOUD_METADATA_URL))
        # The URL is blocked by policy, so the rejection must be immediate;
        # only an accidental network timeout would take as long as one.
        self.assertLess(time.monotonic() - start, 30)

    def test_local_file_allowed_by_default(self):
        self._assert_accepted(self._ask(pathlib.Path(self.allowed_png).as_uri()))


class TestNpuMediaPrivateHostsAndTimeout(_MediaCase):
    """One server covers both args that need loopback access to be reachable."""

    @classmethod
    def build_media_args(cls):
        return ["--allow-private-media-hosts", "--media-url-timeout", "1"]

    def test_private_host_url_allowed(self):
        self._assert_accepted(self._ask(f"{self.media_base_url}/fast.png"))

    def test_slow_download_times_out(self):
        start = time.monotonic()
        response = self._ask(f"{self.media_base_url}/slow.png")
        elapsed = time.monotonic() - start
        self._assert_rejected(response)
        # The 1 s budget must cut the download off well before the handler
        # finishes dripping its body.
        self.assertLess(elapsed, 30)


class TestNpuMediaDisallowLocalFiles(_MediaCase):
    @classmethod
    def build_media_args(cls):
        return ["--no-allow-local-media-files"]

    def test_file_uri_rejected(self):
        self._assert_rejected(self._ask(pathlib.Path(self.allowed_png).as_uri()))

    def test_bare_path_rejected(self):
        self._assert_rejected(self._ask(self.allowed_png))


class TestNpuMediaAllowedLocalPaths(_MediaCase):
    @classmethod
    def build_media_args(cls):
        return ["--allowed-local-media-paths", cls.allowed_dir]

    def test_allowed_path_accepted(self):
        self._assert_accepted(self._ask(pathlib.Path(self.allowed_png).as_uri()))

    def test_outside_path_rejected(self):
        self._assert_rejected(self._ask(pathlib.Path(self.outside_png).as_uri()))

    def test_symlink_escape_rejected(self):
        link = os.path.join(self.allowed_dir, "escape.png")
        os.symlink(self.outside_png, link)
        try:
            self._assert_rejected(self._ask(pathlib.Path(link).as_uri()))
        finally:
            os.remove(link)


if __name__ == "__main__":
    unittest.main()
