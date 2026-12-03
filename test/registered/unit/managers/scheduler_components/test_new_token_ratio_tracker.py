import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(max_new_tokens: int, output_len: int) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        output_ids=[1] * output_len,
    )


class TestNewTokenRatioTracker(CustomTestCase):
    def test_estimate_clips_denominator_to_estimation_clip(self):
        reqs = [_make_req(max_new_tokens=131072, output_len=500)]
        clip = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()
        retract_steps = envs.SGLANG_RETRACT_DECODE_STEPS.get()
        expected = min(1.0, (500 + retract_steps) / (clip + 1))

        self.assertAlmostEqual(
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract(reqs),
            expected,
        )

        with patch.object(
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION, "get", return_value=2048
        ):
            expected_override = min(1.0, (500 + retract_steps) / (2048 + 1))
            self.assertAlmostEqual(
                NewTokenRatioTracker.estimate_new_token_ratio_after_retract(reqs),
                expected_override,
            )

    def test_estimate_preserves_unclipped_short_max_new_tokens(self):
        reqs = [
            _make_req(max_new_tokens=512, output_len=100),
            _make_req(max_new_tokens=1024, output_len=200),
        ]
        retract_steps = envs.SGLANG_RETRACT_DECODE_STEPS.get()
        expected = min(1.0, (300 + retract_steps * 2) / (512 + 1024 + 1))

        self.assertAlmostEqual(
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract(reqs),
            expected,
        )

    def test_estimate_empty_reqs_returns_zero(self):
        self.assertEqual(
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract([]),
            0.0,
        )

    def test_update_on_retract_never_loosens_below_current_or_init(self):
        # Early retraction on long-prefix resume snaps up to init.
        tracker = NewTokenRatioTracker(init=0.7, min=0.098, decay=0.001, current=0.098)
        self.assertAlmostEqual(tracker.update_on_retract(0.017), 0.7)
        self.assertAlmostEqual(tracker.current, 0.7)

        # Subsequent retraction while already elevated preserves current.
        tracker.current = 0.85
        self.assertAlmostEqual(tracker.update_on_retract(0.40), 0.85)
        self.assertAlmostEqual(tracker.current, 0.85)

        # Higher estimate still tightens admission above init.
        tracker.current = 0.098
        self.assertAlmostEqual(tracker.update_on_retract(0.95), 0.95)
        self.assertAlmostEqual(tracker.current, 0.95)

        # Empty remaining batch (0.0 estimate) never collapses current to 0.
        tracker.current = 0.098
        self.assertAlmostEqual(tracker.update_on_retract(0.0), 0.7)
        self.assertAlmostEqual(tracker.current, 0.7)

    def test_scheduler_flush_cache_resets_tracker_when_idle(self):
        scheduler = object.__new__(Scheduler)
        scheduler.new_token_ratio_tracker = NewTokenRatioTracker(
            init=0.7, min=0.098, decay=0.001, current=0.098
        )
        scheduler.pause_state = SimpleNamespace(paused=True)
        scheduler.uocr_runtime = None
        scheduler.tree_cache = MagicMock()
        scheduler.req_to_token_pool = MagicMock()
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.grammar_manager = MagicMock()
        scheduler.metrics_reporter = MagicMock(is_stats_logging_rank=False)
        scheduler.draft_worker = None
        scheduler.invariant_checker = MagicMock()
        scheduler.gc_freezer = MagicMock()
        scheduler.waiting_queue = []
        scheduler.running_batch = SimpleNamespace(reqs=[])
        scheduler.is_fully_idle = MagicMock(return_value=False)

        self.assertFalse(Scheduler.flush_cache(scheduler, empty_cache=False))
        self.assertAlmostEqual(scheduler.new_token_ratio_tracker.current, 0.098)

        scheduler.is_fully_idle.return_value = True
        self.assertTrue(Scheduler.flush_cache(scheduler, empty_cache=False))
        self.assertAlmostEqual(scheduler.new_token_ratio_tracker.current, 0.7)

    def test_scheduler_retract_batches_resets_tracker(self):
        scheduler = SimpleNamespace(
            new_token_ratio_tracker=NewTokenRatioTracker(
                init=0.7, min=0.098, decay=0.001, current=0.098
            ),
            chunked_req=None,
            hisparse_coordinator=None,
            dllm_config=None,
            disaggregation_mode=None,
            decode_offload_manager=None,
            tree_cache=MagicMock(),
            request_retirer=MagicMock(),
            _add_request_to_queue=MagicMock(),
        )

        batch = MagicMock()
        batch.reqs = []
        Scheduler._retract_batches(scheduler, [(batch, None)])
        self.assertAlmostEqual(scheduler.new_token_ratio_tracker.current, 0.7)


if __name__ == "__main__":
    unittest.main()
