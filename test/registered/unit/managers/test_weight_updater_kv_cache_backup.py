"""How the weight updater keeps or drops the prefix cache around a KV
cache release, without a GPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.constants import (
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_KV_CACHE,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

UPDATER = "sglang.srt.managers.scheduler_components.weight_updater"
GB = 1024**3


class TestKVCacheCPUBackup(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())
        enter_scope(
            self,
            get_parallel().override(
                tp_group=SimpleNamespace(cpu_group=None), tp_rank=0, tp_size=1
            ),
        )
        self.events = []
        # No tree cache API is used: the tree stays as it is across the sleep.
        self.free_slots = 100
        self.scheduler = SimpleNamespace(
            server_args=SimpleNamespace(enable_kv_cache_cpu_backup=True),
            tree_cache=SimpleNamespace(),
            token_to_kv_pool_allocator=SimpleNamespace(
                available_size=lambda: self.free_slots
            ),
            pause_state=PauseState(),
            request_lists=Mock(return_value={}),
            disaggregation_mode=DisaggregationMode.NULL,
        )

    def _record(self, event: str):
        self.events.append(event)

    def _make_manager(
        self, *, kv_cache_gb: float = 2.0, available_gb: float = 64.0, replies=None
    ):
        """A manager whose rank is idle and can pin ``available_gb``.

        ``replies`` lists what the ranks answer to each all-gather in turn:
        idle, refusal, host memory, pinning, backup; then, at the resume,
        whether the cache came back, whether the free slots moved and, when
        the tree is flushed, whether the flush succeeded.
        """
        adapter = SimpleNamespace(
            enabled=False,
            pause=Mock(side_effect=lambda tag: self._record(f"pause {tag}")),
            resume=Mock(side_effect=lambda tag: self._record(f"resume {tag}")),
        )
        manager = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    token_to_kv_pool=SimpleNamespace(mem_usage=kv_cache_gb)
                ),
                weight_update_runners=Mock(return_value=[]),
            ),
            draft_worker=None,
            memory_saver_adapter=adapter,
            flush_cache=Mock(
                side_effect=lambda *args, **kwargs: self._record("flush") or True
            ),
            is_fully_idle=Mock(return_value=True),
            scheduler=self.scheduler,
        )
        answers = iter(replies) if replies else None
        patches = [
            patch(
                UPDATER + ".control_request_all_gather_object",
                side_effect=lambda value: [value] if answers is None else next(answers),
            ),
            patch(
                UPDATER + ".torch.get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
            patch(
                "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
                return_value=int(available_gb * GB),
            ),
            # The pool here has no cache buffers; the real backup is exercised
            # on a device by test_kv_cache_cpu_backup.py.
            patch(UPDATER + ".KVCacheHostBackup.reserve", return_value=True),
            patch(UPDATER + ".KVCacheHostBackup.save", return_value=True),
            patch(UPDATER + ".KVCacheHostBackup.restore"),
            patch(UPDATER + ".KVCacheHostBackup.release"),
            patch(UPDATER + ".KVCacheHostBackup.discard"),
        ]
        self.patched = {}
        for patched in patches:
            self.patched[patched.attribute] = patched.start()
            self.addCleanup(patched.stop)
        barrier = patch(UPDATER + ".control_request_barrier")
        self.barrier = barrier.start()
        self.addCleanup(barrier.stop)
        return manager

    def _release(self, manager):
        return manager.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )

    def _resumed(self, manager):
        manager.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

    def _resume(self, manager):
        return manager.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )

    # ---- release ----

    def test_release_keeps_the_tree_and_pauses(self):
        manager = self._make_manager()

        output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}"])
        self.assertTrue(manager.kv_cache_backup_kept)
        self.assertEqual(manager.kv_cache_free_slots, 100)
        # One turn per rank, each closed by a barrier.
        self.assertEqual(self.barrier.call_count, 2)
        self.patched["reserve"].assert_called_once()

    def test_release_holds_new_batches_until_the_resume(self):
        """A request arriving during the release must not reach the unmapped
        cache, so the scheduler launches nothing until the resume."""
        manager = self._make_manager()

        self._release(manager)
        self.assertTrue(self.scheduler.pause_state.paused)

        self._resume(manager)
        self.assertFalse(self.scheduler.pause_state.paused)

    def test_release_keeps_holding_while_another_tag_is_released(self):
        """Releasing another tag later must not let the batches go while the
        KV cache is still unmapped."""
        manager = self._make_manager()
        self._release(manager)
        output = manager.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
        )

        self.assertTrue(output.success)
        self.assertTrue(self.scheduler.pause_state.paused)
        self._resume(manager)
        # The CUDA graph is still released, so the batches keep waiting.
        self.assertTrue(self.scheduler.pause_state.paused)
        manager.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
        )
        self.assertFalse(self.scheduler.pause_state.paused)

    def test_release_flushes_with_a_draft_kv_cache(self):
        manager = self._make_manager()
        manager.draft_worker = SimpleNamespace()

        output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.assertFalse(manager.kv_cache_backup_kept)
        self.assertIn("draft", output.message)
        self.patched["reserve"].assert_not_called()

    def test_release_flushes_on_a_pd_instance(self):
        manager = self._make_manager()
        self.scheduler.disaggregation_mode = DisaggregationMode.DECODE

        self._release(manager)

        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def test_release_without_backup_flushes_as_before(self):
        self.scheduler.server_args.enable_kv_cache_cpu_backup = False
        manager = self._make_manager()

        output = self._release(manager)

        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.assertFalse(manager.kv_cache_backup_kept)
        self.patched["reserve"].assert_not_called()

    def test_startup_warns_when_the_backup_will_not_fit(self):
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=4.0)

        with self.assertLogs(UPDATER, level="WARNING") as logs:
            manager.warn_kv_cache_backup_host_memory()

        self.assertIn("host memory", "".join(logs.output))
        self.assertEqual(self.events, [])

    def test_startup_is_quiet_when_the_backup_fits(self):
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=64.0)

        with self.assertNoLogs(UPDATER, level="WARNING"):
            manager.warn_kv_cache_backup_host_memory()

    def test_startup_is_quiet_without_the_feature(self):
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=4.0)
        self.scheduler.server_args.enable_kv_cache_cpu_backup = False

        with self.assertNoLogs(UPDATER, level="WARNING"):
            manager.warn_kv_cache_backup_host_memory()

    def test_release_flushes_without_host_memory(self):
        """No room for the backup must not leave the memory unreleased: the
        trainer is waiting for it, so the release goes on without the backup."""
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=4.0)

        with self.assertLogs(UPDATER, level="WARNING"):
            output = self._release(manager)

        self.assertTrue(output.success)
        self.assertIn("host memory", output.message)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.assertFalse(manager.kv_cache_backup_kept)
        self.patched["reserve"].assert_not_called()

    def test_release_backs_up_again_when_the_buffer_is_already_pinned(self):
        """The buffer of an earlier pause is already paid for, so a host that
        only has room for one of them backs the second pause up as well."""
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=4.0)
        manager.kv_cache_host_backup._buffer = torch.empty(4 * GB, dtype=torch.uint8)

        self._release(manager)

        self.patched["reserve"].assert_called_once()

    def test_release_flushes_a_pool_the_backup_does_not_know(self):
        manager = self._make_manager()
        self.patched["save"].return_value = False

        output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.assertFalse(manager.kv_cache_backup_kept)
        self.assertIn("not backed up", output.message)
        self.patched["discard"].assert_called_once()

    def test_release_flushes_when_pinning_fails(self):
        manager = self._make_manager()
        self.patched["reserve"].side_effect = RuntimeError("cudaHostAlloc failed")

        with self.assertLogs(UPDATER, level="ERROR"):
            output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        # Every rank still reaches the barriers.
        self.assertEqual(self.barrier.call_count, 2)

    def test_release_flushes_when_copying_the_kv_cache_raises(self):
        manager = self._make_manager()
        self.patched["save"].side_effect = RuntimeError("boom")

        with self.assertLogs(UPDATER, level="ERROR"):
            output = self._release(manager)

        self.assertTrue(output.success)
        self.assertIn("not backed up", output.message)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        # The failed rank still closes its turn.
        self.assertEqual(self.barrier.call_count, 2)
        self.assertFalse(manager.kv_cache_backup_kept)

    def test_release_drops_the_tree_if_a_rank_cannot_back_it_up(self):
        manager = self._make_manager(
            replies=[[True], [""], [""], [True], [True, False]]
        )

        output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.assertFalse(manager.kv_cache_backup_kept)

    def test_release_drops_the_tree_if_a_rank_refuses_the_backup(self):
        # One rank sees a draft KV cache the others do not: every rank flushes
        # instead of that rank skipping the barriers the others wait in.
        self._two_ranks()
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", "a draft KV cache"],
                ["", ""],
                [True, True],
                [True, True],
            ]
        )

        output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def _two_ranks(self):
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(cpu_group=None), tp_rank=0, tp_size=2
        )
        patched = patch(UPDATER + ".get_parallel", return_value=parallel)
        patched.start()
        self.addCleanup(patched.stop)

    def test_release_copies_one_rank_at_a_time_when_told_to(self):
        self._two_ranks()
        self.scheduler.server_args.kv_cache_backup_copy_mode = "serial"
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [True, True],
                [True, True],
            ]
        )

        self._release(manager)

        # A turn for each rank, closed by a barrier, then the final one.
        self.assertEqual(self.barrier.call_count, 3)
        self.assertEqual(self.patched["save"].call_count, 1)

    def test_release_measures_the_orders_in_auto(self):
        self._two_ranks()
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [True, True],
                [True, True],
            ]
        )
        with patch(
            UPDATER + ".SchedulerWeightUpdaterManager._time_kv_cache_copy",
            side_effect=[1.0, 0.1],
        ) as timing:
            self._release(manager)

        # Together is ten times slower, so the ranks take turns.
        self.assertEqual(
            [call.kwargs for call in timing.call_args_list],
            [{"one_at_a_time": False}, {"one_at_a_time": True}],
        )
        self.assertEqual(self.barrier.call_count, 3)

    def test_release_keeps_the_ranks_together_when_measured_faster(self):
        self._two_ranks()
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [True, True],
                [True, True],
            ]
        )
        with patch(
            UPDATER + ".SchedulerWeightUpdaterManager._time_kv_cache_copy",
            side_effect=[0.1, 1.0],
        ):
            self._release(manager)

        self.assertEqual(self.barrier.call_count, 2)

    # ---- resume ----

    def _released_with_a_backup(self, manager):
        self._release(manager)
        self._resumed(manager)
        self.events.clear()

    def test_resume_restores_the_kv_cache_and_keeps_the_tree(self):
        manager = self._make_manager()
        self._released_with_a_backup(manager)

        manager.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}"])
        self.patched["restore"].assert_called_once()
        self.assertFalse(manager.kv_cache_backup_kept)
        self.assertNotIn(GPU_MEMORY_TYPE_KV_CACHE, manager.offload_tags)

    def test_resume_flushes_when_the_free_slots_changed(self):
        manager = self._make_manager()
        self._released_with_a_backup(manager)
        # Something gave out or took slots while the KV cache was released.
        self.free_slots = 90

        with self.assertLogs(UPDATER, level="WARNING"):
            self._resume(manager)

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def test_resume_flushes_every_rank_when_one_allocators_slots_moved(self):
        """One rank's allocator moving would leave it matching prefixes its
        peers recompute, so the ranks take the verdict together."""
        self._two_ranks()
        # A forced order keeps the auto probe's gathers out of the replies.
        self.scheduler.server_args.kv_cache_backup_copy_mode = "serial"
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [True, True],
                [True, True],
                [True, True],
                [False, True],
                [True, True],
            ]
        )
        self._released_with_a_backup(manager)

        with self.assertLogs(UPDATER, level="WARNING"):
            self._resume(manager)

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def test_resume_flushes_when_copying_the_kv_cache_back_raises(self):
        manager = self._make_manager()
        self._released_with_a_backup(manager)
        self.patched["restore"].side_effect = RuntimeError("boom")

        with self.assertLogs(UPDATER, level="ERROR"):
            self._resume(manager)

        # A cache copied back only in part is not referred to.
        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.patched["discard"].assert_called_once()

    def test_resume_flushes_when_a_rank_could_not_copy_back(self):
        # One rank's copy failed: every rank drops its tree, since that rank
        # recomputes what the others would match.
        manager = self._make_manager(
            replies=[[True], [""], [""], [True], [True], [False], [False], [True]]
        )
        self._released_with_a_backup(manager)

        self._resume(manager)

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def test_resume_flushes_a_cache_released_without_a_backup(self):
        manager = self._make_manager()
        self._resumed(manager)

        self._resume(manager)

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        self.patched["restore"].assert_not_called()

    def test_a_release_without_room_drops_the_copy_of_an_earlier_one(self):
        """A pause that skips the backup for want of host memory must not let
        the resume put an earlier copy back into a tree it flushes anyway."""
        manager = self._make_manager(kv_cache_gb=4.0, available_gb=4.0)

        with self.assertLogs(UPDATER, level="WARNING"):
            self._release(manager)
        self.patched["discard"].assert_called_once()
        manager.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)
        self.events.clear()

        self._resume(manager)

        self.patched["discard"].assert_called_once()
        self.patched["restore"].assert_not_called()
        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])

    def test_release_gathers_the_pin_verdict_before_deciding(self):
        """A rank that pinned nothing still gathers: a peer that did would
        otherwise wait in the gather for good."""
        self._two_ranks()
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [False, True],
                [False, False],
            ]
        )
        self.patched["reserve"].return_value = False

        with self.assertLogs(UPDATER, level="WARNING"):
            output = self._release(manager)

        self.assertTrue(output.success)
        self.assertEqual(self.events, [f"pause {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        gathers = self.patched["control_request_all_gather_object"]
        self.assertEqual(gathers.call_count, 5)
        # One turn, closed by a barrier, and the one before the release returns.
        self.assertEqual(self.barrier.call_count, 2)
        self.patched["save"].assert_not_called()

    def test_resume_gathers_the_verdict_without_a_backup_of_its_own(self):
        """A rank that released without a backup still gathers at the resume,
        so a peer that restored one is not left waiting."""
        self._two_ranks()
        manager = self._make_manager()
        manager.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

        self._resume(manager)

        self.assertEqual(self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"])
        gathers = self.patched["control_request_all_gather_object"]
        self.assertEqual(gathers.call_count, 2)
        self.patched["restore"].assert_not_called()

    def test_release_does_not_measure_the_copy_order_without_a_copy(self):
        """A rank with nothing to back up must not run the probe: its barriers
        and gathers cost time and the pool may not support a copy at all."""
        self._two_ranks()
        manager = self._make_manager(
            replies=[
                [True, True],
                ["", ""],
                ["", ""],
                [False, False],
                [False, False],
            ]
        )
        self.patched["reserve"].return_value = False
        with patch(
            UPDATER + ".SchedulerWeightUpdaterManager._kv_cache_copies_one_at_a_time"
        ) as measure:
            self._release(manager)

        measure.assert_not_called()
        # One turn, closed by a barrier, and the one before the release returns.
        self.assertEqual(self.barrier.call_count, 2)

    def test_resume_keeps_the_host_buffer_unless_asked_to_free_it(self):
        manager = self._make_manager()
        self._released_with_a_backup(manager)
        self.scheduler.server_args.kv_cache_backup_release_host_buffer = True

        self._resume(manager)

        self.patched["release"].assert_called_once()

    def test_resume_keeps_the_batches_held_while_the_tree_cannot_be_flushed(self):
        """A tree that keeps prefixes whose KV was not restored must not be
        served from: the resume reports it and a retry flushes the tree."""
        manager = self._make_manager()
        self._resumed(manager)
        manager._hold_batches_while_released()
        manager.flush_cache.side_effect = lambda *args, **kwargs: (
            self._record("flush") or False
        )

        with self.assertLogs(UPDATER, level="ERROR"):
            output = self._resume(manager)

        self.assertFalse(output.success)
        self.assertIn("retry", output.message)
        self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, manager.offload_tags)
        self.assertFalse(self.scheduler.pause_state.may_launch())

        manager.flush_cache.side_effect = lambda *args, **kwargs: (
            self._record("flush") or True
        )
        output = self._resume(manager)
        self.assertTrue(output.success)
        self.assertEqual(
            self.events, [f"resume {GPU_MEMORY_TYPE_KV_CACHE}", "flush"] * 2
        )
        self.assertNotIn(GPU_MEMORY_TYPE_KV_CACHE, manager.offload_tags)
        self.assertTrue(self.scheduler.pause_state.may_launch())
        self.assertFalse(manager._holds_batches_for_release)

    def test_resume_keeps_every_rank_held_while_one_tree_cannot_be_flushed(self):
        """A rank that flushed while a peer could not would serve what the
        peer cannot, so the ranks keep their batches held together."""
        self._two_ranks()
        manager = self._make_manager(replies=[[True, True], [True, False]])
        manager.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)
        manager._hold_batches_while_released()

        with self.assertLogs(UPDATER, level="ERROR"):
            output = self._resume(manager)

        self.assertFalse(output.success)
        self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, manager.offload_tags)
        self.assertFalse(self.scheduler.pause_state.may_launch())


if __name__ == "__main__":
    unittest.main()
