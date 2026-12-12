"""BaseTopkCapturer / TopkCaptureOutput behavior with optional host and device caches."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler_components import batch_result_processor as brp_mod
from sglang.srt.state_capturer import base as base_mod
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBaseTopkCapturerOptionalCaches(CustomTestCase):
    NUM_TOKENS = 16
    MAX_BATCH = 8
    NUM_LAYERS = 2
    TOPK = 3

    def _make_capturer(
        self,
        *,
        no_copy_to_cpu: bool,
        allocate_host_cache: bool,
        allocate_device_cache: bool,
    ) -> BaseTopkCapturer:
        with mock.patch.dict(
            base_mod.ALLOC_MEMORY_FUNCS,
            {"cpu": lambda dims, dtype, **_: torch.empty(dims, dtype=dtype)},
        ):
            return BaseTopkCapturer(
                num_tokens=self.NUM_TOKENS,
                max_batch_size=self.MAX_BATCH,
                num_layers=self.NUM_LAYERS,
                topk_size=self.TOPK,
                device="cpu",
                name="test_topk",
                no_copy_to_cpu=no_copy_to_cpu,
                allocate_host_cache=allocate_host_cache,
                allocate_device_cache=allocate_device_cache,
            )

    def _forward_batch(self, slots):
        return SimpleNamespace(
            out_cache_loc=torch.tensor(slots, dtype=torch.int64),
            out_cache_loc_virtual=None,
        )

    def test_overlap_finalize_noop_when_host_cache_is_none(self):
        """With allocate_host_cache=False and no_copy_to_cpu=True, on_forward_end
        still returns TopkCaptureOutput (e.g., for PP relay) and finalize() is a no-op."""
        cap = self._make_capturer(
            no_copy_to_cpu=True,
            allocate_host_cache=False,
            allocate_device_cache=True,
        )
        self.assertFalse(cap.has_host_cache)
        topk = torch.arange(2 * self.NUM_LAYERS * self.TOPK, dtype=torch.int32).reshape(
            2, self.NUM_LAYERS, self.TOPK
        )
        for layer_id in range(self.NUM_LAYERS):
            cap.capture(layer_id, topk[:, layer_id])

        out = cap.on_forward_end(
            self._forward_batch([3, 7]), can_run_graph=False, cuda_graph_batch=None
        )
        self.assertIsNotNone(out)
        self.assertIsNone(out.host_cache)
        self.assertTrue(torch.equal(out.topk, topk))
        out.finalize()

    def test_overlap_finalize_noop_after_host_cache_destroyed(self):
        cap = self._make_capturer(
            no_copy_to_cpu=True,
            allocate_host_cache=True,
            allocate_device_cache=True,
        )
        topk = torch.ones((2, self.TOPK), dtype=torch.int32)
        cap.capture(0, topk)
        out = cap.on_forward_end(
            self._forward_batch([1, 2]), can_run_graph=False, cuda_graph_batch=None
        )
        cap.destroy()
        self.assertIsNone(cap.host_cache.buffer)
        out.finalize()

    def test_non_overlap_on_forward_end_noop_when_no_host_cache(self):
        cap = self._make_capturer(
            no_copy_to_cpu=False,
            allocate_host_cache=False,
            allocate_device_cache=True,
        )
        cap.capture(0, torch.ones((2, self.TOPK), dtype=torch.int32))
        out = cap.on_forward_end(
            self._forward_batch([0, 4]), can_run_graph=False, cuda_graph_batch=None
        )
        self.assertIsNone(out)

    def test_non_overlap_on_forward_end_noop_after_host_cache_destroyed(self):
        cap = self._make_capturer(
            no_copy_to_cpu=False,
            allocate_host_cache=True,
            allocate_device_cache=True,
        )
        cap.destroy()
        cap.capture(0, torch.ones((2, self.TOPK), dtype=torch.int32))
        out = cap.on_forward_end(
            self._forward_batch([0, 4]), can_run_graph=False, cuda_graph_batch=None
        )
        self.assertIsNone(out)

    def test_capture_and_on_forward_end_noop_when_device_cache_is_none(self):
        cap = self._make_capturer(
            no_copy_to_cpu=False,
            allocate_host_cache=False,
            allocate_device_cache=False,
        )
        self.assertIsNone(cap.device_cache)
        cap.capture(0, torch.ones((2, self.TOPK), dtype=torch.int32))
        out = cap.on_forward_end(
            self._forward_batch([0, 1]), can_run_graph=False, cuda_graph_batch=None
        )
        self.assertIsNone(out)

    def test_maybe_collect_indexer_topk_skips_when_no_host_cache(self):
        processor = object.__new__(brp_mod.SchedulerBatchResultProcessor)
        object.__setattr__(processor, "req_to_token_pool", SimpleNamespace())
        req = SimpleNamespace(
            origin_input_ids=[1, 2, 3],
            output_ids_through_stop=[4],
            kv=SimpleNamespace(req_pool_idx=0),
            indexer_topk=None,
        )
        capturer = SimpleNamespace(
            has_host_cache=False,
            get_topk=mock.Mock(side_effect=RuntimeError("no host cache")),
        )
        with mock.patch.object(
            brp_mod, "get_global_indexer_capturer", return_value=capturer
        ):
            processor._maybe_collect_indexer_topk(req)
        capturer.get_topk.assert_not_called()
        self.assertIsNone(req.indexer_topk)

    def test_maybe_collect_indexer_topk_collects_when_host_cache_present(self):
        processor = object.__new__(brp_mod.SchedulerBatchResultProcessor)
        pool = SimpleNamespace()
        object.__setattr__(processor, "req_to_token_pool", pool)
        req = SimpleNamespace(
            origin_input_ids=[1, 2, 3],
            output_ids_through_stop=[4],
            kv=SimpleNamespace(req_pool_idx=2),
            indexer_topk=None,
        )
        expected = torch.zeros((3, 2, 4), dtype=torch.int32)
        capturer = SimpleNamespace(
            has_host_cache=True,
            get_topk=mock.Mock(return_value=expected),
        )
        with mock.patch.object(
            brp_mod, "get_global_indexer_capturer", return_value=capturer
        ):
            processor._maybe_collect_indexer_topk(req)
        capturer.get_topk.assert_called_once_with(
            req_pool_idx=2,
            seqlen=4,
            req_to_token_pool=pool,
        )
        self.assertIs(req.indexer_topk, expected)


if __name__ == "__main__":
    unittest.main()
