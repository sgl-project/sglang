import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.state_capturer.indexer_topk import create_indexer_capturer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CAPTURER = "sglang.srt.state_capturer.indexer_topk"


class TestIndexerTopkCaptureGuards(CustomTestCase):
    """Configurations whose capture would return wrong rows fail at startup."""

    def _create(self, *, index_kpool: int, chunked_prefill_size: int):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                index_topk=4, num_indexer_layers=2, index_kpool=index_kpool
            )
        )
        features = SimpleNamespace(enable_return_indexer_topk=True)
        with (
            patch(
                f"{_CAPTURER}.get_exec", return_value=SimpleNamespace(features=features)
            ),
            patch(
                f"{_CAPTURER}.get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=chunked_prefill_size),
            ),
        ):
            return create_indexer_capturer(
                model_config=model_config,
                num_tokens=8,
                max_running_requests=2,
                device="cuda",
            )

    def test_kpool_indexer_is_rejected(self):
        # IndexerKPool never feeds the capturer, so its rows would come back zero.
        with self.assertRaisesRegex(ValueError, "IndexerKPool"):
            self._create(index_kpool=2, chunked_prefill_size=8)

    def test_unchunked_prefill_is_rejected(self):
        # Without a chunk size a long prefill overruns the capture buffer.
        with self.assertRaisesRegex(ValueError, "chunked prefill"):
            self._create(index_kpool=1, chunked_prefill_size=-1)


if __name__ == "__main__":
    unittest.main()
