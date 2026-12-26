import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH  # noqa: E402
from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_retirer import (  # noqa: E402
    RequestRetirer,
)
from sglang.srt.managers.utils import EmbeddingBatchResult  # noqa: E402
from sglang.srt.mem_cache.allocator.prefill import NoKVPrefillCapacity  # noqa: E402
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.capacity import create_prefill_budget  # noqa: E402
from sglang.srt.mem_cache.common import release_kv_cache  # noqa: E402
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator  # noqa: E402
from sglang.srt.mem_cache.memory_pool import (  # noqa: E402
    MHATokenToKVPool,
    NoOpMHATokenToKVPool,
)
from sglang.srt.mem_cache.radix_cache import RadixCache  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNoKVPrefill(CustomTestCase):
    def setUp(self):
        super().setUp()
        topology = published_topology(
            device="cpu",
            is_embedding=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
            prefill_only_disable_kv_cache=True,
            page_size=4,
        )
        self.enterContext(topology)
        self.configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
        self.configurator.is_draft_worker = False
        self.configurator.device = "cpu"
        self.configurator.model_config = SimpleNamespace(is_encoder_decoder=False)
        self.configurator.kv_cache_dtype = torch.bfloat16
        self.configurator.kv_shard_size = 1
        self.configurator.is_hybrid_swa = False
        self.rows = self.configurator._build_default_req_pool(
            max_num_reqs=2, req_to_token_row_width=32
        )
        self.kv_pool = self._make_kv_pool(NoOpMHATokenToKVPool, page_size=4)
        self.capacity = self._allocator(pool=self.kv_pool, rows=self.rows)
        self.tree = RadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=self.rows,
                token_to_kv_pool_allocator=self.capacity,
                page_size=4,
            )
        )

    @staticmethod
    def _make_kv_pool(pool_class, *, page_size):
        return pool_class(
            size=16,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )

    def _allocator(self, *, pool, rows):
        return self.configurator._build_token_to_kv_pool_allocator(
            sizes=SimpleNamespace(max_total_num_tokens=16),
            token_to_kv_pool=pool,
            is_compressed_kv_model=False,
            req_to_token_pool=rows,
            token_to_kv_pool_allocator=None,
        )

    def _req(self, length, rid="same-id", *, tree=None, **sampling):
        params = SamplingParams(max_new_tokens=0, **sampling)
        params.normalize(None)
        req = Req(rid, "", array("q", [1] * length), params)
        req.init_next_round_input(self.tree if tree is None else tree)
        req.extend_end = len(req.full_untruncated_fill_ids)
        return req

    def _batch(self, reqs, *, tree=None):
        tree = self.tree if tree is None else tree
        return ScheduleBatch.init_new(
            reqs,
            tree.req_to_token_pool,
            tree.token_to_kv_pool_allocator,
            tree,
            SimpleNamespace(
                is_encoder_decoder=False, vocab_size=128, token_id_vocab_size=128
            ),
            SpeculativeAlgorithm.NONE,
            device="cpu",
        )

    def test_page_rounded_admission_and_reservation_by_request(self):
        self.assertIsInstance(self.capacity, NoKVPrefillCapacity)
        budget = create_prefill_budget(self.capacity, self.tree)
        self.assertEqual(budget.remaining_current, 16)
        self.assertFalse(
            budget.check_prefill(
                extend_input_len=12,
                total_tokens=16,
                max_new_tokens=0,
                input_tokens=12,
                chunk_limit=None,
            )[0]
        )
        first, second = self._req(5), self._req(8)
        batch = self._batch([first, second])
        batch.prepare_for_extend()
        self.assertEqual(budget.remaining_current, 0)
        self.assertFalse(budget.has_capacity())
        self.assertIsNone(batch.out_cache_loc)
        self.assertIsNone(self.rows.req_to_token)
        self.assertIsNone(self.capacity.get_all_free_pages())
        with self.assertRaisesRegex(RuntimeError, "does not store keys"):
            self.capacity.get_kvcache().get_kv_buffer(0)
        with self.assertRaisesRegex(RuntimeError, "must never write"):
            self.capacity.get_kvcache().set_kv_buffer()
        self.assertEqual(batch.req_pool_indices.device.type, "cpu")
        self.assertCountEqual(batch.req_pool_indices.tolist(), [1, 2])
        self.assertTrue(self.capacity.release_request(first))
        self.assertEqual(budget.remaining_current, 8)

        replacement = self._req(8)
        self._batch([replacement]).prepare_for_extend()
        self.assertFalse(self.capacity.release_request(first))
        self.assertIsNotNone(replacement.kv.req_pool_idx)
        self.assertEqual(budget.remaining_current, 0)
        self.assertTrue(self.capacity.release_request(second))
        self.assertTrue(self.capacity.release_request(replacement))
        self.assertEqual(budget.remaining_current, 16)
        self.assertEqual(self.rows.available_size(), 2)

    def test_failed_preparation_leaves_capacity_and_rows_available(self):
        reqs = [self._req(9), self._req(5)]
        with self.assertRaisesRegex(RuntimeError, "needs 20 tokens"):
            self._batch(reqs).prepare_for_extend()
        self.assertEqual(self.capacity.available_size(), 16)
        self.assertEqual(self.rows.available_size(), 2)
        self.assertTrue(all(req.kv.req_pool_idx is None for req in reqs))

        reqs = [self._req(1) for _ in range(3)]
        with self.assertRaisesRegex(RuntimeError, "out of request rows"):
            self._batch(reqs).prepare_for_extend()
        self.assertEqual(self.capacity.available_size(), 16)
        self.assertEqual(self.rows.available_size(), 2)
        self.assertTrue(all(req.kv.req_pool_idx is None for req in reqs))

        reqs = reqs[:2]
        with (
            patch(
                "sglang.srt.mem_cache.allocation.is_pin_memory_available",
                side_effect=RuntimeError("row tensor failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "row tensor failed"),
        ):
            self._batch(reqs).prepare_for_extend()
        self.assertEqual(self.capacity.available_size(), 16)
        self.assertEqual(self.rows.available_size(), 2)
        self.assertTrue(all(req.kv.req_pool_idx is None for req in reqs))
        self._batch(reqs).prepare_for_extend()
        self.assertEqual(self.capacity.available_size(), 8)
        self.assertEqual([req.extend_batch_idx for req in reqs], [1, 1])
        self.assertEqual([req.cached_tokens for req in reqs], [0, 0])

    def _retirer(self, sampling_pool):
        return RequestRetirer(
            tree_cache=self.tree,
            beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=sampling_pool,
            send_abort_output=lambda *args: None,
            stream_output=lambda *args: None,
            prefill_capacity=self.capacity,
        )

    def test_sampling_admission_failure_returns_rows_and_capacity(self):
        req = self._req(5, presence_penalty=1.0)
        req.lock = self.tree.lock(req.last_node)
        scheduler = Scheduler.__new__(Scheduler)
        pool = SamplingParamsPool(num_rows=3, vocab_size=128, device="cpu")
        scheduler.sampling_params_pool = pool
        scheduler.request_retirer = self._retirer(pool)

        def fail_write(_reqs):
            self.assertEqual(self.capacity.available_size(), 8)
            self.assertEqual(pool.penalty_state_pool.num_indices, 1)
            raise RuntimeError("sampling table failed")

        with (
            patch.object(pool, "write", side_effect=fail_write),
            self.assertRaisesRegex(RuntimeError, "sampling table failed"),
        ):
            scheduler._prepare_admitted_prefill(self._batch([req]))
        self.assertEqual(pool.penalty_state_pool.num_indices, 0)
        self.assertEqual(self.capacity.available_size(), 16)
        self.assertEqual(self.rows.available_size(), 2)
        self.assertIsNone(req.kv.req_pool_idx)
        self.assertIsNone(req.lock)

    def test_rejects_encoder_and_kv_transfer(self):
        self.configurator.model_config.is_encoder_decoder = True
        with self.assertRaisesRegex(ValueError, "without KV transfer"):
            self._allocator(pool=self.kv_pool, rows=self.rows)
        self.configurator.model_config.is_encoder_decoder = False
        get_context().override("test.no_kv_prefill", disaggregation_mode="prefill")
        with self.assertRaisesRegex(ValueError, "without KV transfer"):
            self._allocator(pool=self.kv_pool, rows=self.rows)

    def test_kv_backed_prefill_still_writes_slots_and_reuses_a_prefix(self):
        get_context().override(
            "test.kv_backed_prefill",
            prefill_only_disable_kv_cache=False,
            page_size=1,
            attention_backend="torch_native",
        )
        rows = self.configurator._build_default_req_pool(
            max_num_reqs=2, req_to_token_row_width=32
        )
        pool = self._make_kv_pool(MHATokenToKVPool, page_size=1)
        allocator = self._allocator(pool=pool, rows=rows)
        self.assertIsInstance(allocator, TokenToKVPoolAllocator)
        tree = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=rows,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
            )
        )
        req = self._req(3, tree=tree)
        batch = self._batch([req], tree=tree)
        batch.prepare_for_extend()
        torch.testing.assert_close(
            rows.req_to_token[req.kv.req_pool_idx, :3].long(), batch.out_cache_loc
        )
        req.finish_outside_step(FINISH_LENGTH(length=0))
        release_kv_cache(req, tree, checkpoint=True)

        matching = self._req(3, tree=tree)
        self.assertEqual(matching.prefix_len, 2)
        next_batch = self._batch([matching], tree=tree)
        next_batch.prepare_for_extend()
        torch.testing.assert_close(
            rows.req_to_token[matching.kv.req_pool_idx, :2].long(),
            batch.out_cache_loc[:2],
        )
        self.assertEqual(next_batch.out_cache_loc.numel(), 1)

    def test_result_fence_keeps_aborted_and_overlapping_rows_reserved(self):
        aborted, finished, waiting = (
            self._req(5, "abort"),
            self._req(5, "ok"),
            self._req(1),
        )
        first, second = self._batch([aborted]), self._batch([finished])
        first.prepare_for_extend()
        first.add_inflight_step()
        second.prepare_for_extend()
        second.add_inflight_step()
        aborted.request_finish(FINISH_ABORT())

        retirer = self._retirer(SimpleNamespace(release=lambda req: None))
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.token_to_kv_pool_allocator = self.capacity
        scheduler.request_retirer = retirer
        scheduler.invariant_checker = SimpleNamespace(run=lambda *args: None)
        processor = SchedulerBatchResultProcessor(
            is_generation=False,
            model_config=None,
            token_to_kv_pool_allocator=self.capacity,
            tree_cache=self.tree,
            hisparse_coordinator=None,
            req_to_token_pool=self.rows,
            kv_weight_version_tracker=None,
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=None,
            draft_worker=None,
            model_worker=None,
            logprob_result_processor=None,
            output_streamer=SimpleNamespace(stream_output=lambda *args: None),
            beam_coordinator=None,
            request_retirer=retirer,
            abort_request=None,
            still_in_batch=lambda req: True,
            prefill_launched_reqs=None,
        )

        for batch, available_before, available_after in (
            (first, 0, 8),
            (second, 8, 16),
        ):
            self.assertFalse(self.capacity.release_request(waiting))
            result = EmbeddingBatchResult(
                embeddings=torch.tensor([[0.25]]),
                copy_done=SimpleNamespace(
                    synchronize=lambda: self.assertEqual(
                        self.capacity.available_size(), available_before
                    )
                ),
            )
            processor.process_batch_result_prefill(batch, result)
            self.assertEqual(self.capacity.available_size(), available_before)
            self.assertIsNotNone(batch.reqs[0].kv.req_pool_idx)
            scheduler._on_step_processed(batch, result)
            self.assertEqual(self.capacity.available_size(), available_after)
            self.assertIsNone(batch.reqs[0].kv.req_pool_idx)
        self.assertIsInstance(aborted.finished_reason, FINISH_ABORT)
        self.assertEqual(finished.embedding, [0.25])
        self.assertEqual(self.rows.available_size(), 2)


if __name__ == "__main__":
    unittest.main()
