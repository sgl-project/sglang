"""Adaptive PP prefill budgets, their relay and planner reservations."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_receiver
from sglang.srt.managers.scheduler_components.pp_chunk_budget import (
    PPChunkBudget,
    PPChunkRelay,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


def _owner(history, cached=0):
    prompt = range(32768)
    return SimpleNamespace(
        full_untruncated_fill_ids=prompt,
        origin_input_ids=prompt,
        prefix_len=history,
        extend_end=history,
        cached_tokens=cached,
        retracted_stain=False,
    )


class TestPPChunkBudget(CustomTestCase):
    def setUp(self):
        self.model = PPChunkBudget(stages=8, ceiling=8192, alignment=256)
        for _ in range(4):
            self.model.observe(1024, 45.48)
            self.model.observe(2048, 65.96)

    def test_fit_and_expiration(self):
        model = self.model
        self.assertAlmostEqual(model.fixed_tokens, 1250)
        for invalid in (0, -1, float("nan"), float("inf")):
            model.observe(1024, invalid)
        for i in range(32):
            model.observe(1024, 40 + i % 3)
        self.assertIsNone(model.fixed_tokens)
        self.assertEqual(model.choose([], 0, 1, None, None), 8192)

    def test_load_and_full_retry(self):
        full = SimpleNamespace(extend_num_tokens=8192)
        small = SimpleNamespace(extend_num_tokens=256)
        model = self.model
        self.assertEqual(model.choose([full], 0, 1, None, None), 1024)
        self.assertLess(model.choose([small] * 8, 0, 1, None, None), 8192)
        self.assertEqual(model.choose([full] * 8, 0, 1, None, None), 8192)
        self.assertEqual(model.choose([], 0, 8, None, None), 8192)
        model.retry_full = True
        self.assertEqual(model.choose([], 0, 1, None, None), 8192)

    def test_use_original_miss_even_near_the_end(self):
        predictor = Mock()
        for history in (2048, 24576, 30720):
            self.assertEqual(
                self.model.choose([], 0, 0, _owner(history), predictor), 2048
            )
        cached = _owner(24576, cached=24576)
        self.assertEqual(self.model.choose([], 0, 0, cached, predictor), 1024)
        predictor.predict.assert_not_called()

    def test_stage_load_prices_repeated_launches(self):
        light = SimpleNamespace(extend_num_tokens=1024)
        model = self.model
        single = model.choose([], 0, 1, None, None)
        busy = model.choose([light] * 8, 0, 1, None, None)
        self.assertGreater(busy, single)
        self.assertLess(busy, model.ceiling)

    def test_queued_continuation_uses_history_across_load_levels(self):
        predictor = Mock()
        owner = _owner(1024)
        predictor.predict.return_value = 6400
        self.assertEqual(self.model.choose([], 0, 0, owner, predictor), 2048)
        predictor.predict.assert_not_called()
        for waiting in (1, 7, 12):
            self.assertEqual(self.model.choose([], 0, waiting, owner, predictor), 6400)
        for invalid in (None, 10, 16384):
            predictor.predict.return_value = invalid
            self.assertEqual(self.model.choose([], 0, 1, owner, predictor), 8192)
        self.assertEqual(self.model.choose([], 0, 1, owner, None), 8192)

    def test_startup_prediction_and_alignment(self):
        model = PPChunkBudget(4, 4096, 512)
        predictor = Mock()
        predictor.predict.return_value = 2500
        self.assertEqual(model.choose([], 0, 0, _owner(4096), predictor), 2048)
        predictor.predict.assert_called_once_with(4096)
        self.assertEqual(model.choose([], 0, 0, _owner(30464), predictor), 2048)
        self.assertEqual(model.choose([], 0, 3, _owner(4096), predictor), 2048)

    def test_startup_agreement(self):
        stage = SchedulerPPMixin()
        stage.pp_group = SimpleNamespace(is_first_rank=True, cpu_group=None)
        stage._pp_pd_early_send_enabled = lambda: True
        stage.device_module = torch.cuda
        stage.page_size, stage.truncation_align_size = 128, 256
        stage.chunked_prefill_size = stage.max_prefill_tokens = 8192
        stage.is_mixed_chunk = stage.enable_staging = False
        stage.enable_unified_cache_external_linker = False
        stage.dllm_config = None
        parallel = SimpleNamespace(pp_size=2, tp_size=1, dp_size=1)
        flag = scheduler_pp_mixin.envs.SGLANG_ENABLE_PP_ADAPTIVE_CHUNKING

        def gather(votes, vote, group):
            votes[:] = [vote, False]

        with (
            patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
        ):
            with flag.override(False):
                self.assertFalse(stage._pp_init_prefill_options())
                self.assertIsNone(stage._pp_chunk_limit)
            with flag.override(True), self.assertRaisesRegex(ValueError, "agree"):
                stage._pp_init_prefill_options()

    def test_relay_with_no_new_requests_expires_after_one_pass(self):
        receiver = request_receiver.SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=None,
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        parallel = SimpleNamespace(
            pp_rank=1,
            tp_size=1,
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_tp_size=1,
            world_group=Mock(),
        )
        stage = SchedulerPPMixin()
        stage._pp_verdict_send_work = []
        stage._pp_send_pyobj_to_next_stage = Mock(return_value=[])
        stage.chunked_prefill_size = 8192
        with (
            patch.object(request_receiver, "get_parallel", return_value=parallel),
            patch.object(request_receiver, "point_to_point_pyobj") as recv,
        ):
            for limit in (2048, 8192, None):
                stage._pp_chunk_limit = limit
                stage._pp_send_reqs_to_next_stage([])
                data = stage._pp_send_pyobj_to_next_stage.call_args.args[0]
                self.assertEqual(data, PPChunkRelay([], 2048) if limit == 2048 else [])
                recv.return_value = data
                self.assertEqual(receiver._pull_raw_reqs(), [])
                self.assertEqual(
                    receiver.pp_chunk_inbox.take(), 2048 if limit == 2048 else None
                )

    def _scheduler(self):
        scheduler = MagicMock(
            chunked_prefill_size=8192,
            _pp_chunk_limit=2048,
            max_prefill_bs=1,
        )
        scheduler.chunked_req.pp_linker_verdict_pending = False
        scheduler.grammar_manager.has_waiting_grammars.return_value = False
        scheduler.get_num_allocatable_reqs.return_value = 1
        return scheduler

    def test_first_chunk_limit_is_opt_in(self):
        scheduler = self._scheduler()
        scheduler.chunked_req = None
        scheduler.waiting_queue.__len__.return_value = 1
        scheduler.min_free_slots_delayer = None
        adder = scheduler.get_prefill_adder_class.return_value
        adder.side_effect = StopIteration
        with get_context().override_server_args():
            for limit, expected in ((2048, 2048), (None, 8192)):
                scheduler._pp_chunk_limit = limit
                with self.assertRaises(StopIteration):
                    Scheduler._get_new_batch_prefill_raw(scheduler, None, MagicMock())
                self.assertEqual(adder.call_args.args[6], expected)

    def test_continuation_uses_same_budget_before_planning(self):
        scheduler = self._scheduler()
        adder = scheduler.get_prefill_adder_class.return_value
        adder.side_effect = StopIteration
        with get_context().override_server_args():
            with self.assertRaises(StopIteration):
                Scheduler._get_new_batch_prefill_raw(scheduler, None, MagicMock())
        self.assertEqual(adder.call_args.args[6], 2048)
        scheduler.dynamic_chunk_sizer.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
