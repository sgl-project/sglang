"""Unit tests for flushing KV pools before pausing KV memory saver and guarding flush while released."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.managers import scheduler as scheduler_mod
from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import weight_updater as weight_updater_mod
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_scheduler(*, idle: bool = True, offload_tags=None, memory_saver_enabled: bool = True):
    scheduler = object.__new__(Scheduler)
    scheduler.pause_state = SimpleNamespace(paused=True)
    scheduler.is_fully_idle = MagicMock(return_value=idle)
    scheduler.cur_batch_for_debug = "stale"
    scheduler.last_batch = "stale"
    scheduler.uocr_runtime = None
    scheduler.tree_cache = MagicMock()
    scheduler.req_to_token_pool = MagicMock()
    scheduler.token_to_kv_pool_allocator = MagicMock()
    scheduler.grammar_manager = MagicMock()
    scheduler.metrics_reporter = SimpleNamespace(
        reset_metrics=MagicMock(), is_stats_logging_rank=False
    )
    scheduler.draft_worker = MagicMock()
    scheduler.invariant_checker = MagicMock()
    scheduler.gc_freezer = MagicMock()
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.disaggregation_mode = None
    scheduler.request_lists = MagicMock(return_value={})
    scheduler.weight_updater = SimpleNamespace(
        offload_tags=set(offload_tags) if offload_tags is not None else set(),
        memory_saver_adapter=SimpleNamespace(enabled=memory_saver_enabled),
    )
    return scheduler


class TestReleaseMemoryFlushOrder(unittest.TestCase):
    def test_release_kv_flushes_and_syncs_before_pause(self):
        events = []
        scheduler = _make_scheduler(idle=True)

        updater = object.__new__(SchedulerWeightUpdaterManager)
        updater.scheduler = scheduler
        updater.is_fully_idle = scheduler.is_fully_idle
        updater.offload_tags = set()
        scheduler.weight_updater = updater

        def record_flush():
            # KV must not be marked released yet during the pre-pause flush.
            self.assertNotIn(GPU_MEMORY_TYPE_KV_CACHE, updater.offload_tags)
            events.append("flush_cache")
            return True

        def record_pause(tag):
            events.append(f"pause:{tag}")

        updater.flush_cache = record_flush
        updater.memory_saver_adapter = SimpleNamespace(pause=record_pause)
        fake_device = SimpleNamespace(synchronize=lambda: events.append("synchronize"))

        with (
            patch.object(
                weight_updater_mod,
                "control_request_all_gather_object",
                side_effect=lambda x: [x],
            ),
            patch.object(weight_updater_mod, "control_request_barrier"),
            patch.object(weight_updater_mod, "assert_empty"),
            patch.object(
                weight_updater_mod.torch,
                "get_device_module",
                return_value=fake_device,
            ),
        ):
            output = updater.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )

        self.assertTrue(output.success)
        self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, updater.offload_tags)
        self.assertEqual(
            events[:3],
            ["flush_cache", "synchronize", f"pause:{GPU_MEMORY_TYPE_KV_CACHE}"],
        )

    def test_flush_cache_skips_kv_pools_when_kv_released_but_clears_mm(self):
        scheduler = _make_scheduler(
            idle=True, offload_tags={GPU_MEMORY_TYPE_KV_CACHE}
        )
        with (
            patch.object(scheduler_mod, "clear_mm_embedding_cache") as clear_mm,
            patch.object(scheduler_mod.current_platform, "empty_cache") as empty_cache,
        ):
            ok = scheduler.flush_cache(empty_cache=True)

        self.assertTrue(ok)
        scheduler.tree_cache.reset.assert_not_called()
        scheduler.req_to_token_pool.clear.assert_not_called()
        scheduler.token_to_kv_pool_allocator.clear.assert_not_called()
        scheduler.req_to_token_pool.reset_aux_cache_allocator.assert_not_called()
        scheduler.draft_worker.clear_cache_pool.assert_not_called()
        scheduler.invariant_checker.run.assert_not_called()
        clear_mm.assert_called_once()
        empty_cache.assert_called_once()
        scheduler.gc_freezer.on_cache_reset.assert_called_once()

    def test_flush_cache_when_kv_released_still_refuses_when_not_idle(self):
        scheduler = _make_scheduler(
            idle=False, offload_tags={GPU_MEMORY_TYPE_KV_CACHE}
        )
        with patch.object(scheduler_mod, "clear_mm_embedding_cache") as clear_mm:
            ok = scheduler.flush_cache(empty_cache=True)

        self.assertFalse(ok)
        clear_mm.assert_not_called()

    def test_flush_cache_runs_full_clear_when_only_weights_released(self):
        scheduler = _make_scheduler(
            idle=True, offload_tags={GPU_MEMORY_TYPE_WEIGHTS}
        )
        with (
            patch.object(scheduler_mod, "clear_mm_embedding_cache") as clear_mm,
            patch.object(scheduler_mod.current_platform, "empty_cache") as empty_cache,
        ):
            ok = scheduler.flush_cache(empty_cache=True)

        self.assertTrue(ok)
        scheduler.tree_cache.reset.assert_called_once()
        scheduler.req_to_token_pool.clear.assert_called_once()
        scheduler.token_to_kv_pool_allocator.clear.assert_called_once()
        scheduler.req_to_token_pool.reset_aux_cache_allocator.assert_called_once()
        scheduler.draft_worker.clear_cache_pool.assert_called_once()
        scheduler.invariant_checker.run.assert_called_once()
        clear_mm.assert_called_once()
        empty_cache.assert_called_once()

    def test_flush_cache_runs_full_clear_when_memory_saver_disabled(self):
        """With memory saver disabled, pause() is a no-op so flush_cache must
        still reset prefix cache and pools even if kv_cache is in offload_tags."""
        scheduler = _make_scheduler(idle=True)
        noop_adapter = TorchMemorySaverAdapter.create(enable=False)
        self.assertFalse(noop_adapter.enabled)

        updater = object.__new__(SchedulerWeightUpdaterManager)
        updater.scheduler = scheduler
        updater.is_fully_idle = scheduler.is_fully_idle
        updater.memory_saver_adapter = noop_adapter
        updater.flush_cache = scheduler.flush_cache
        updater.offload_tags = set()
        scheduler.weight_updater = updater
        fake_device = SimpleNamespace(synchronize=lambda: None)

        with (
            patch.object(
                weight_updater_mod,
                "control_request_all_gather_object",
                side_effect=lambda x: [x],
            ),
            patch.object(weight_updater_mod, "control_request_barrier"),
            patch.object(weight_updater_mod, "assert_empty"),
            patch.object(
                weight_updater_mod.torch,
                "get_device_module",
                return_value=fake_device,
            ),
            patch.object(scheduler_mod, "clear_mm_embedding_cache") as clear_mm,
            patch.object(scheduler_mod.current_platform, "empty_cache"),
        ):
            rel = updater.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertTrue(rel.success)
            self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, updater.offload_tags)
            scheduler.tree_cache.reset.reset_mock()
            scheduler.req_to_token_pool.clear.reset_mock()
            scheduler.token_to_kv_pool_allocator.clear.reset_mock()

            ok = scheduler.flush_cache(empty_cache=True)

        self.assertTrue(ok)
        scheduler.tree_cache.reset.assert_called_once()
        scheduler.req_to_token_pool.clear.assert_called_once()
        scheduler.token_to_kv_pool_allocator.clear.assert_called_once()
        self.assertEqual(clear_mm.call_count, 2)


if __name__ == "__main__":
    unittest.main()
