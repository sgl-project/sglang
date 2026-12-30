"""Adaptive PP prefill budgets, their relay and planner reservations."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_frame, request_receiver
from sglang.srt.managers.scheduler_components.pp_chunk_budget import PPChunkBudget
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
        self.choose = partial(
            self.model.choose, batches=[], slot=0, owner=None, predictor=None
        )
        for _ in range(4):
            self.model.observe(tokens=1024, elapsed_ms=45.48)
            self.model.observe(tokens=2048, elapsed_ms=65.96)

    def test_fit_and_expiration(self):
        model = self.model
        self.assertAlmostEqual(model.fixed_tokens, 1250)
        for invalid in (0, -1, float("nan"), float("inf")):
            model.observe(tokens=1024, elapsed_ms=invalid)
        for i in range(32):
            model.observe(tokens=1024, elapsed_ms=40 + i % 3)
        self.assertIsNone(model.fixed_tokens)
        self.assertEqual(self.choose(waiting=1), 8192)

    def test_load_and_full_retry(self):
        full = SimpleNamespace(extend_num_tokens=8192)
        small = SimpleNamespace(extend_num_tokens=256)
        self.assertEqual(self.choose(batches=[full], waiting=1), 1024)
        self.assertLess(self.choose(batches=[small] * 8, waiting=1), 8192)
        self.assertEqual(self.choose(batches=[full] * 8, waiting=1), 8192)
        self.assertEqual(self.choose(waiting=8), 8192)
        self.model.retry_full = True
        self.assertEqual(self.choose(waiting=1), 8192)

    def test_use_original_miss_even_near_the_end(self):
        predictor = Mock()
        for history in (2048, 24576, 30720):
            self.assertEqual(
                self.choose(waiting=0, owner=_owner(history), predictor=predictor), 2048
            )
        cached = _owner(24576, cached=24576)
        self.assertEqual(
            self.choose(waiting=0, owner=cached, predictor=predictor), 1024
        )
        predictor.predict.assert_not_called()

    def test_stage_load_prices_repeated_launches(self):
        light = SimpleNamespace(extend_num_tokens=1024)
        single = self.choose(waiting=1)
        busy = self.choose(batches=[light] * 8, waiting=1)
        self.assertGreater(busy, single)
        self.assertLess(busy, self.model.ceiling)

    def test_queued_continuation_uses_history_across_load_levels(self):
        predictor = Mock()
        owner = _owner(1024)
        predictor.predict.return_value = 6400
        self.assertEqual(self.choose(waiting=0, owner=owner, predictor=predictor), 2048)
        predictor.predict.assert_not_called()
        for waiting in (1, 7, 12):
            self.assertEqual(
                self.choose(waiting=waiting, owner=owner, predictor=predictor), 6400
            )
        for invalid in (None, 10, 16384):
            predictor.predict.return_value = invalid
            self.assertEqual(
                self.choose(waiting=1, owner=owner, predictor=predictor), 8192
            )
        self.assertEqual(self.choose(waiting=1, owner=owner), 8192)

    def test_startup_prediction_and_alignment(self):
        model = PPChunkBudget(stages=4, ceiling=4096, alignment=512)
        predictor = Mock()
        predictor.predict.return_value = 2500
        choose = partial(model.choose, batches=[], slot=0, predictor=predictor)
        self.assertEqual(choose(waiting=0, owner=_owner(4096)), 2048)
        predictor.predict.assert_called_once_with(4096)
        self.assertEqual(choose(waiting=0, owner=_owner(30464)), 2048)
        self.assertEqual(choose(waiting=3, owner=_owner(4096)), 2048)

    def test_startup_agreement(self):
        stage = SchedulerPPMixin()
        stage.pp_group = SimpleNamespace(is_first_rank=True, cpu_group=None)
        stage._pp_pd_early_send_enabled = lambda: True
        stage._pp_pd_local_result_enabled = lambda: True
        stage.request_receiver = SimpleNamespace(pp_adaptive_chunking=False)
        stage.device_module = torch.cuda
        stage.page_size, stage.truncation_align_size = 128, 256
        stage.chunked_prefill_size = stage.max_prefill_tokens = 8192
        stage.is_mixed_chunk = stage.enable_staging = False
        stage.enable_unified_cache_external_linker = False
        stage.dllm_config = None
        parallel = SimpleNamespace(pp_size=2, tp_size=1, dp_size=1)
        flag = scheduler_pp_mixin.envs.SGLANG_ENABLE_PP_ADAPTIVE_CHUNKING

        def gather(votes, vote, group):
            votes[:] = [vote, (False, True, vote[2] if agree else None)]

        with (
            patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
        ):
            agree = False
            with flag.override(False):
                self.assertEqual(stage._pp_init_prefill_options(), (False, True))
                self.assertIsNone(stage._pp_chunk_limit)
                self.assertFalse(stage.request_receiver.pp_adaptive_chunking)
            with flag.override(True), self.assertRaisesRegex(ValueError, "agree"):
                stage._pp_init_prefill_options()
            agree = True
            with flag.override(True):
                self.assertEqual(stage._pp_init_prefill_options(), (False, True))
                self.assertEqual(stage._pp_chunk_limit, 8192)
                self.assertTrue(stage.request_receiver.pp_adaptive_chunking)
                self.assertIsInstance(stage._pp_chunk_model, PPChunkBudget)
            with flag.override(False):
                stage._pp_init_prefill_options()
                self.assertFalse(stage.request_receiver.pp_adaptive_chunking)
                self.assertIsNone(stage._pp_chunk_model)

    def test_relay_with_no_new_requests_expires_after_one_pass(self):
        """A full-budget frame replaces a reduced budget even with no payload."""
        receiver = request_receiver.SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            max_recv_per_poll=-1,
            get_last_batch=lambda: None,
            rust_server_mode=False,
            use_multimodal_ipc=False,
        )
        parallel = SimpleNamespace(
            pp_rank=0,
            pp_size=2,
            tp_size=1,
            num_dp_ranks=1,
            attn_dp_enabled=False,
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_tp_size=1,
            world_group=Mock(),
        )
        stage = SchedulerPPMixin()
        stage.request_receiver = receiver
        stage._pp_verdict_send_work = []

        def receive(tensor, src, group):
            tensor.copy_(sent.pop(0).payload)
            return Mock()

        with (
            patch.object(request_receiver, "get_parallel", return_value=parallel),
            patch.object(request_frame, "isend_outside_profiler"),
            patch.object(torch.distributed, "irecv", side_effect=receive),
        ):
            for limit, reqs in ((2048, []), (8192, []), (4096, ["req"]), (None, [])):
                parallel.pp_rank = 0
                receiver.last_header = request_frame.RequestHeader(clock_ns=123456)
                stage._pp_chunk_limit = limit
                stage._pp_chunk_model = self.model if limit is not None else None
                sent = stage._pp_send_reqs_to_next_stage(reqs)
                parallel.pp_rank = 1
                receiver.pp_adaptive_chunking = limit is not None
                self.assertEqual(receiver.recv_requests(), reqs)
                self.assertEqual(receiver.last_header.clock_ns, 123456)
                self.assertEqual(receiver.last_header.pp_chunk_limit, limit)
                self.assertFalse(sent)

    def test_first_chunk_and_continuation_share_the_pp_budget(self):
        """Only a continuation outside adaptive PP uses the local predictor."""
        scheduler = MagicMock(
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            max_prefill_bs=1,
            page_size=256,
            is_mixed_chunk=False,
        )
        scheduler.token_to_kv_pool_allocator.pools_share_memory = False
        scheduler.tree_cache.window_sub_pools.return_value = ()
        scheduler.tree_cache.supports_mamba.return_value = False
        scheduler.dynamic_chunk_sizer.predict.return_value = 6400
        with get_context().override_server_args():
            for owner, limit, expected in (
                (None, 2048, 2048),
                (_owner(1024), 2048, 2048),
                (None, None, 8192),
                (_owner(1024), None, 6400),
            ):
                scheduler.chunked_req = owner
                scheduler._pp_chunk_limit = limit
                adder = Scheduler._create_prefill_adder(
                    scheduler,
                    running_batch=SimpleNamespace(reqs=[]),
                    prefill_delayer_single_pass=None,
                )
                self.assertEqual(adder.rem_chunk_tokens, expected)
        scheduler.dynamic_chunk_sizer.predict.assert_called_once_with(1024)


if __name__ == "__main__":
    unittest.main()
