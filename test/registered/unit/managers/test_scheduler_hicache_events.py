"""HiCache progress must not depend on whether a prefill batch is admitted."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.runtime_context import derive_attention_ranks

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSchedulerHiCacheEvents(unittest.TestCase):
    def test_prewarm_uses_node_local_ranks(self):
        _, attention_dp_rank = derive_attention_ranks(
            tp_rank=5, attn_tp_size=2, attn_cp_size=1
        )
        for layout, nnodes, node, dp_size, dp_rank, tp_size, tp_rank, rank, size in (
            ("attention DP", 2, 1, 1, attention_dp_rank, 8, 5, 1, 4),
            ("local replicas", 1, 0, 2, 1, 2, 1, 3, 4),
            ("synthetic cross-node replicas", 2, 1, 2, 1, 8, 4, 0, 4),
        ):
            with (
                self.subTest(layout=layout),
                patch.object(
                    scheduler,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        nnodes=nnodes,
                        node_rank=node,
                        dp_size=dp_size,
                        dp_rank=dp_rank,
                        tp_size=tp_size,
                        tp_rank=tp_rank,
                        pp_size=1,
                        pp_rank=0,
                    ),
                ) as parallel,
                patch("sglang.srt.entrypoints.engine.get_parallel", parallel),
                patch.object(
                    scheduler, "get_device", return_value=SimpleNamespace(gpu_id=0)
                ),
                patch.object(scheduler.JitPrewarm, "start") as start,
            ):
                self.scheduler.model_config = object()
                self.scheduler.init_jit_prewarm()
                self.assertEqual(start.call_args.kwargs["local_rank"], rank)
                self.assertEqual(start.call_args.kwargs["local_world_size"], size)

    def setUp(self):
        self.calls = Mock()
        self.scheduler = s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.enable_hierarchical_cache = True
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.enable_hicache_storage = True
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, check_hicache_events=self.calls.drain
        )
        s._process_storage_prefetch_retries = self.calls.retry
        s.process_pending_chunked_abort = Mock()
        s.process_prefill_chunk = Mock()
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.invariant_checker = Mock()
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.return_value = None
        self.running_batch = SimpleNamespace(
            batch_is_full=False,
            is_prefill_only=False,
            is_empty=lambda: True,
            batch_size=lambda: 0,
            filter_batch=lambda: None,
        )

    def _check_prewarm_wait_order(self, *, overlap, post_capture):
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(post_capture_active=post_capture)
            )
        )
        state = Mock(
            tp_worker=worker,
            draft_worker=None,
            enable_hierarchical_cache=True,
            enable_unified_memory=False,
        )
        state.init_tp_model_worker = self.calls.load
        worker.start_startup_weight_load = self.calls.start_overlap
        state.maybe_init_draft_worker = self.calls.load_draft
        state.jit_prewarm.wait = self.calls.wait
        state.init_memory_pools = self.calls.allocate
        state.init_all_attention_backends = self.calls.attention
        state.init_all_cuda_graphs = self.calls.capture
        state.init_streams = self.calls.streams

        class EndOfWorkerSetup(Exception):
            pass

        self.calls.streams.side_effect = EndOfWorkerSetup
        with (
            patch.object(
                scheduler,
                "get_memory",
                return_value=SimpleNamespace(hicache_mem_layout="page_unified"),
            ),
            patch.object(
                scheduler,
                "get_model",
                return_value=SimpleNamespace(is_startup_weight_load_overlap=overlap),
            ),
            patch.object(
                scheduler.kv_cache_builder, "prepare_hicache_staging", self.calls.stage
            ),
            self.assertRaises(EndOfWorkerSetup),
        ):
            Scheduler.init_model_worker(state)

        expected = [call.load()]
        if overlap:
            expected.append(call.start_overlap())
        expected += [
            call.load_draft(),
            call.wait(),
            call.allocate(),
            call.attention(),
            call.capture(),
        ]
        if post_capture:
            expected.append(call.stage(tp_worker=worker, draft_plan=None))
        expected.append(call.streams(worker.model_runner))
        self.assertEqual(self.calls.mock_calls, expected)

    def test_scheduler_waits_for_prewarm_before_staging(self):
        self._check_prewarm_wait_order(overlap=False, post_capture=True)

    def test_scheduler_waits_before_kv_allocation_with_weight_load_overlap(self):
        self._check_prewarm_wait_order(overlap=True, post_capture=False)

    def test_unified_drains_when_prefill_is_deferred(self):
        s = self.scheduler
        s.enable_fpm = False
        s._abort_on_waiting_timeout = Mock()
        s._abort_on_running_timeout = Mock()
        s.dllm_config = None
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.enable_hisparse = False
        s.require_mlp_sync = False
        s._should_defer_prefill = self.calls.defer
        s._should_defer_prefill.return_value = True
        s.get_new_batch_prefill = Mock()
        s.dp_attn_adapter.maybe_convert_decode_to_extend.return_value = None
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.return_value = None

        plan = s.get_next_batch_to_run(self.running_batch, None)

        self.assertIsNone(plan.batch_to_run)
        s.get_new_batch_prefill.assert_not_called()
        self.assertEqual(
            self.calls.mock_calls,
            [
                call.drain(),
                call.retry(),
                call.defer(self.running_batch),
            ],
        )


if __name__ == "__main__":
    unittest.main()
