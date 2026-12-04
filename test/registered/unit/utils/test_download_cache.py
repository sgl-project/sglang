import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from sglang.benchmark.datasets.mooncake import MooncakeDataset
from sglang.benchmark.utils import download_and_cache_file as download_benchmark_file
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.utils import download_and_cache_file

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDownloadCache(CustomTestCase):
    download = staticmethod(download_and_cache_file)
    cached_bytes = b"existing cache"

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
                self.download(self.url, str(self.target))
            self.assertEqual(list(self.root.iterdir()), [])
            self.assertEqual(
                self.download(self.url, str(self.target)), str(self.target)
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
            self.download(self.url, str(self.target))
        self.assertEqual(self.target.read_bytes(), b"completedata")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_existing_file_is_reused_unchanged(self):
        self.target.write_bytes(self.cached_bytes)
        with patch("sglang.utils.requests.get") as get:
            self.assertEqual(
                self.download(self.url, str(self.target)), str(self.target)
            )
        get.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.cached_bytes)

    def test_long_destination_name(self):
        """Temporary names must not overflow when the destination name is valid."""
        self.target = self.root / ("a" * 220 + ".jsonl")
        response = self.response([b"completedata"])
        with patch("sglang.utils.requests.get", return_value=response):
            self.assertEqual(
                self.download(self.url, str(self.target)), str(self.target)
            )
        self.assertEqual(self.target.read_bytes(), b"completedata")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_http_error_leaves_no_cache(self):
        response = self.response([])
        response.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
        with patch("sglang.utils.requests.get", return_value=response):
            with self.assertRaises(requests.exceptions.HTTPError):
                self.download(self.url, str(self.target))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_publish_error_removes_temporary_file(self):
        response = self.response([b"completedata"])
        with (
            patch("sglang.utils.requests.get", return_value=response),
            patch("sglang.utils.os.replace", side_effect=OSError("publish failed")),
        ):
            with self.assertRaisesRegex(OSError, "publish failed"):
                self.download(self.url, str(self.target))
        self.assertEqual(list(self.root.iterdir()), [])


class TestBenchmarkDownloadCache(TestDownloadCache):
    download = staticmethod(download_benchmark_file)
    cached_bytes = b'{"cached": true}'

    def test_invalid_json_cache_is_refreshed(self):
        """Sharing the downloader must preserve the benchmark JSON cache policy."""
        self.target.write_bytes(b'{"incomplete":')
        response = self.response([self.cached_bytes])
        with patch("sglang.utils.requests.get", return_value=response):
            self.assertEqual(
                self.download(self.url, str(self.target)), str(self.target)
            )
        self.assertEqual(self.target.read_bytes(), self.cached_bytes)
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_failed_refresh_preserves_existing_file(self):
        """A failed refresh must neither overwrite the old cache nor leave parts."""
        original = b'{"incomplete":'
        for failure in ("transfer", "publication"):
            with self.subTest(failure=failure):
                self.target.write_bytes(original)

                def chunks():
                    yield self.cached_bytes
                    self.assertEqual(self.target.read_bytes(), original)
                    if failure == "transfer":
                        raise requests.exceptions.ConnectionError(
                            "transfer interrupted"
                        )

                response = self.response([])
                response.iter_content.side_effect = lambda **kwargs: chunks()
                with patch("sglang.utils.requests.get", return_value=response):
                    if failure == "transfer":
                        with self.assertRaises(requests.exceptions.ConnectionError):
                            self.download(self.url, str(self.target))
                    else:
                        with (
                            patch(
                                "sglang.utils.os.replace",
                                side_effect=OSError("publish failed"),
                            ),
                            self.assertRaisesRegex(OSError, "publish failed"),
                        ):
                            self.download(self.url, str(self.target))
                self.assertEqual(self.target.read_bytes(), original)
                self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_mooncake_load_retries_after_interruption(self):
        """Mooncake's existence check must not reuse a partially downloaded trace."""
        records = [{"timestamp": 0}, {"timestamp": 1}]
        first_line = b'{"timestamp": 0}\n'

        def interrupted():
            yield first_line
            raise requests.exceptions.ConnectionError("transfer interrupted")

        failed = self.response([])
        failed.iter_content.side_effect = lambda **kwargs: interrupted()
        complete = self.response([first_line, b'{"timestamp": 1}\n'])
        dataset = MooncakeDataset(
            dataset_path=str(self.target),
            mooncake_workload="conversation",
            num_requests=2,
        )
        with patch("sglang.utils.requests.get", side_effect=[failed, complete]) as get:
            with self.assertRaises(requests.exceptions.ConnectionError):
                dataset.load()
            self.assertFalse(self.target.exists())
            self.assertEqual(dataset.load(), records)
            self.assertEqual(dataset.load(), records)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(list(self.root.iterdir()), [self.target])


if __name__ == "__main__":
    unittest.main()
