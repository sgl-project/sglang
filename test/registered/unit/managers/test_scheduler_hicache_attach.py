"""Runtime HiCache attach/detach lands on the config bags.

The attach RPC used to mutate the scheduler's ServerArgs so the readback would
show the change; the namespace readers never saw it. Both now go through
get_context().override, so get_memory() and the resolved-config readback agree
and the published instance stays as the launcher left it.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.managers.io_struct import (
    AttachHiCacheStorageReqInput,
    DetachHiCacheStorageReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context, get_memory
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestSchedulerHiCacheAttach(CustomTestCase):
    def _scheduler(self, **fields):
        override = get_context().override_server_args(
            enable_hierarchical_cache=True, **fields
        )
        self.server_args = override.install()
        self.addCleanup(override.restore)

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = self.server_args
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_hicache_storage = False
        scheduler.is_fully_idle = lambda: True
        scheduler.pp_group = SimpleNamespace(is_first_rank=True, world_size=1)
        scheduler.tp_group = SimpleNamespace(world_size=1)
        scheduler.tree_cache = SimpleNamespace(
            attach_storage_backend=lambda **kwargs: (True, "attached"),
            detach_storage_backend=lambda: (True, "detached"),
        )
        return scheduler

    def test_pp_attach_waits_for_relay_and_rejects_a_busy_peer(self):
        """PP0 must relay the request before it waits for an idle peer."""
        scheduler = self._scheduler(hicache_storage_backend=None)
        scheduler.pp_group = SimpleNamespace(is_first_rank=True, world_size=2)
        scheduler.send_control_output = Mock()
        scheduler._pp_flush_vote = Mock(return_value=[False])
        scheduler.waiting_queue = []
        scheduler.running_batch = SimpleNamespace(reqs=[])
        req = AttachHiCacheStorageReqInput(hicache_storage_backend="file")
        result = scheduler.handle_hicache_storage_change(req)
        self.assertIsNone(result)
        self.assertFalse(scheduler.enable_hicache_storage)
        scheduler._pp_flush_vote.assert_not_called()

        scheduler._pp_run_deferred_controls()
        output, answered = scheduler.send_control_output.call_args.args
        self.assertIs(answered, req)
        self.assertFalse(output.success)
        self.assertIn("not idle", output.message)
        self.assertFalse(scheduler.enable_hicache_storage)
        self.assertIsNone(get_memory().hicache_storage_backend)

    def test_attach_reaches_the_namespace_readers(self):
        scheduler = self._scheduler(hicache_storage_backend=None)
        out = scheduler.handle_hicache_storage_change(
            AttachHiCacheStorageReqInput(
                hicache_storage_backend="file",
                hicache_write_policy="write_through",
            )
        )

        self.assertTrue(out.success)
        self.assertEqual(get_memory().hicache_storage_backend, "file")
        self.assertEqual(get_memory().hicache_write_policy, "write_through")
        self.assertEqual(
            get_context().resolved_server_args_dict()["hicache_storage_backend"],
            "file",
        )
        self.assertIsNone(self.server_args.hicache_storage_backend)

    def test_detach_clears_the_backend_for_the_same_readers(self):
        scheduler = self._scheduler(hicache_storage_backend="file")
        scheduler.enable_hicache_storage = True

        out = scheduler.handle_hicache_storage_change(DetachHiCacheStorageReqInput())

        self.assertTrue(out.success)
        self.assertIsNone(get_memory().hicache_storage_backend)
        self.assertIsNone(
            get_context().resolved_server_args_dict()["hicache_storage_backend"]
        )
        # The record is not written any more: the attach is a declaration on
        # it and the detach is a bag override (asserted above), so the two are
        # meant to differ here.
        self.assertEqual(
            resolution_result(self.server_args, "hicache_storage_backend"), "file"
        )


if __name__ == "__main__":
    unittest.main()
