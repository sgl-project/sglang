import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.utils import download_and_cache_file

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDownloadCache(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.target = self.root / "dataset.jsonl"
        self.url = "https://example.com/dataset.jsonl"

    def response(self, chunks):
        response = MagicMock()
        response.__enter__.return_value = response
        response.headers = {"content-length": "12"}
        response.iter_content.side_effect = lambda **kwargs: iter(chunks)
        return response

    def test_interrupted_download_is_retried(self):
        """An interrupted transfer must not become a cache hit on the next call."""

        def interrupted():
            yield b"partial"
            raise requests.exceptions.ConnectionError("transfer interrupted")

        failed = self.response([])
        failed.iter_content.side_effect = lambda **kwargs: interrupted()
        complete = self.response([b"complete", b"data"])
        with patch("sglang.utils.requests.get", side_effect=[failed, complete]) as get:
            with self.assertRaises(requests.exceptions.ConnectionError):
                download_and_cache_file(self.url, str(self.target))
            self.assertEqual(list(self.root.iterdir()), [])
            self.assertEqual(
                download_and_cache_file(self.url, str(self.target)), str(self.target)
            )
        self.assertEqual(get.call_count, 2)
        self.assertEqual(self.target.read_bytes(), b"completedata")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_destination_is_published_only_after_download(self):
        def chunks():
            yield b"complete"
            self.assertFalse(self.target.exists())
            yield b"data"

        response = self.response([])
        response.iter_content.side_effect = lambda **kwargs: chunks()
        with patch("sglang.utils.requests.get", return_value=response):
            download_and_cache_file(self.url, str(self.target))
        self.assertEqual(self.target.read_bytes(), b"completedata")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_existing_file_is_reused_unchanged(self):
        self.target.write_bytes(b"existing cache")
        with patch("sglang.utils.requests.get") as get:
            self.assertEqual(
                download_and_cache_file(self.url, str(self.target)), str(self.target)
            )
        get.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"existing cache")

    def test_long_destination_name(self):
        """Temporary names must not overflow when the destination name is valid."""
        self.target = self.root / ("a" * 220 + ".jsonl")
        response = self.response([b"completedata"])
        with patch("sglang.utils.requests.get", return_value=response):
            self.assertEqual(
                download_and_cache_file(self.url, str(self.target)), str(self.target)
            )
        self.assertEqual(self.target.read_bytes(), b"completedata")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_http_error_leaves_no_cache(self):
        response = self.response([])
        response.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
        with patch("sglang.utils.requests.get", return_value=response):
            with self.assertRaises(requests.exceptions.HTTPError):
                download_and_cache_file(self.url, str(self.target))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_publish_error_removes_temporary_file(self):
        response = self.response([b"completedata"])
        with (
            patch("sglang.utils.requests.get", return_value=response),
            patch("sglang.utils.os.replace", side_effect=OSError("publish failed")),
        ):
            with self.assertRaisesRegex(OSError, "publish failed"):
                download_and_cache_file(self.url, str(self.target))
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
