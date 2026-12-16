import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.state_capturer.indexer_topk import (
    IndexerTopkCapturer,
    create_indexer_capturer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CAPTURER = "sglang.srt.state_capturer.indexer_topk"


class TestIndexerTopkCaptureGuards(CustomTestCase):
    """Configurations whose capture would return wrong rows fail at startup."""

    def _create(
        self, *, index_kpool: int, chunked_prefill_size: int, num_layers: int = 2
    ):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                index_topk=4, num_indexer_layers=num_layers, index_kpool=index_kpool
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

    def test_no_indexer_skips_buffer_checks(self):
        self.assertIsNone(
            self._create(index_kpool=1, chunked_prefill_size=-1, num_layers=0)
        )

    def test_kpool_indexer_is_rejected(self):
        # IndexerKPool never feeds the capturer, so its rows would come back zero.
        with self.assertRaisesRegex(ValueError, "IndexerKPool"):
            self._create(index_kpool=2, chunked_prefill_size=8)

    def test_unchunked_prefill_is_rejected(self):
        # Without a chunk size a long prefill overruns the capture buffer.
        with self.assertRaisesRegex(ValueError, "chunked prefill"):
            self._create(index_kpool=1, chunked_prefill_size=-1)


class TestIndexerTopkPrefix(CustomTestCase):
    def test_cache_hit_keeps_the_prefix_and_reads_only_its_own_suffix(self):
        # The two requests share slots 6 and 0. Only the new suffix runs again.
        with (
            patch.dict(
                ALLOC_MEMORY_FUNCS,
                {"cpu": lambda dims, dtype, **_: torch.empty(dims, dtype=dtype)},
            ),
            patch(
                f"{_CAPTURER}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
            patch(
                f"{_CAPTURER}.get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=4, launches_before_result=False
                ),
            ),
        ):
            cap = IndexerTopkCapturer(
                num_tokens=8,
                num_indexer_layers=1,
                index_topk=1,
                max_running_requests=2,
                device="cpu",
            )
        pool = SimpleNamespace(req_to_token=torch.tensor([[6, 0, 3, 1], [6, 0, 7, 4]]))
        for slots, rows in (
            (pool.req_to_token[0], [10, 11, 12, 13]),
            (pool.req_to_token[1, 2:], [22, 23]),
        ):
            cap.capture(
                layer_id=0, topk_indices=torch.tensor(rows, dtype=torch.int32)[:, None]
            )
            cap.on_forward_end(
                SimpleNamespace(out_cache_loc=slots, out_cache_loc_virtual=None),
                can_run_graph=False,
                cuda_graph_batch=None,
            )
        for i, expected in enumerate(([10, 11, 12, 13], [10, 11, 22, 23])):
            result = cap.get_topk(req_pool_idx=i, seqlen=5, req_to_token_pool=pool)
            self.assertEqual(result.flatten().tolist(), expected)


if __name__ == "__main__":
    unittest.main()
