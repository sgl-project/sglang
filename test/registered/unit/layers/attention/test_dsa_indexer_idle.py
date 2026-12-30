import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _make_eager_idle_topk_result,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


class TestDSAIndexerIdle(CustomTestCase):
    def test_builds_invalid_topk_rows_for_padded_idle_tokens(self):
        result = _make_eager_idle_topk_result(
            torch.empty((8, 16)),
            index_topk=4,
            return_indices=True,
        )

        self.assertEqual(result.shape, (8, 4))
        self.assertEqual(result.dtype, torch.int32)
        self.assertTrue(torch.all(result == -1))

    def test_returns_none_when_indices_are_not_consumed(self):
        self.assertIsNone(
            _make_eager_idle_topk_result(
                torch.empty((8, 16)),
                index_topk=4,
                return_indices=False,
            )
        )

    def test_padded_verify_refreshes_indexer_metadata_before_zero_output(self):
        """KPool reads the verify plan before the hybrid backend skips idle rows."""

        class Metadata:
            token_to_kv_pool = req_to_token_pool = runner_ids = None
            needs_cpu_seq_lens = False

            def supports_prefill_graph_extend(self):
                return False

            def init_forward_metadata(self, batch):
                self.mode = batch.forward_mode

        full, linear = Metadata(), Metadata()
        backend = HybridLinearAttnBackend(full, linear, [0])
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(3),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            out_cache_loc=torch.arange(3),
            seq_lens_sum=3,
        )
        backend.init_forward_metadata(batch)

        batch._original_forward_mode = ForwardMode.IDLE
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        backend.init_forward_metadata(batch)
        self.assertEqual(full.mode, ForwardMode.TARGET_VERIFY)
        self.assertEqual(linear.mode, ForwardMode.TARGET_VERIFY)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=2, v_head_dim=4)
        q = torch.full((3, 2, 4), float("nan"))
        output = backend.forward(q=q, layer=layer, forward_batch=batch)
        torch.testing.assert_close(output, torch.zeros(3, 8))

    def test_eager_idle_short_circuits_before_paged_mqa(self):
        indexer = SimpleNamespace(index_topk=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)

        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(f"{_INDEXER}._is_hip", False),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda result: result,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _layer_id, result: result,
            ),
        ):
            result = Indexer.forward_cuda(
                indexer,
                x=torch.empty((8, 16)),
                q_lora=torch.empty((8, 16)),
                positions=torch.empty((8,), dtype=torch.int64),
                forward_batch=batch,
                layer_id=3,
            )

        self.assertEqual(result.shape, (8, 4))
        self.assertTrue(torch.all(result == -1))

    def test_kpool_active_idle_active_preserves_cache_and_output_address(self):
        from sglang.srt.layers.attention.dsa import kpool_prefill_cuda_graph as bridge

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            _original_forward_mode=ForwardMode.EXTEND,
            extend_num_tokens=2,
            extend_seq_lens_cpu=[2],
            attn_cp_metadata=None,
        )
        cache = torch.zeros((4,), dtype=torch.int32)

        def write(**kwargs):
            count = kwargs["x"].shape[0]
            cache[:count] += 1
            return torch.full((count, 4), int(cache[0]), dtype=torch.int32)

        indexer = SimpleNamespace(_forward_cuda_impl=write)
        output = torch.empty((4, 4), dtype=torch.int32)
        address = output.data_ptr()
        args = (
            indexer,
            torch.empty((4, 8)),
            torch.empty((4, 8)),
            torch.arange(4),
            output,
            0,
        )
        with patch.object(
            bridge,
            "get_tc_piecewise_forward_context",
            return_value=SimpleNamespace(forward_batch=batch),
        ):
            bridge._kpool_indexer_prefill_with_output(*args)
            self.assertTrue(torch.all(output[:2] == 1))
            before = cache.clone()
            batch._original_forward_mode = ForwardMode.IDLE
            bridge._kpool_indexer_prefill_with_output(*args)
            self.assertTrue(torch.all(output == -1))
            torch.testing.assert_close(cache, before, rtol=0, atol=0)
            batch._original_forward_mode = ForwardMode.EXTEND
            bridge._kpool_indexer_prefill_with_output(*args)
        self.assertEqual(output.data_ptr(), address)
        self.assertTrue(torch.all(output[:2] == 2))
        self.assertTrue(torch.all(output[2:] == -1))


if __name__ == "__main__":
    unittest.main()
