import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

from sglang.srt.distributed.device_communicators import pynccl_allocator
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    SymmetricMemoryContext,
    describe_registration_in_progress,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FAKE_CTX = SimpleNamespace(
    _comm_ptr=1,
    group_coordinator=SimpleNamespace(unique_name="tp:0"),
    is_graph_capture=False,
)
FAKE_DESCRIPTION = "comm=1 group=tp:0"


class TestSymmMemRegistrationWatchdog(CustomTestCase):
    def test_deferred_registration_is_visible_during_actual_registration(self):
        ctx = SimpleNamespace(
            _comm_ptr=FAKE_CTX._comm_ptr,
            group_coordinator=FAKE_CTX.group_coordinator,
            is_graph_capture=True,
        )
        # The deferred flush calls the stored context's own method.
        ctx._register_segments_for_comm = MethodType(
            SymmetricMemoryContext._register_segments_for_comm, ctx
        )
        seen = []

        def register(comm_ptr):
            seen.append(describe_registration_in_progress())
            return 0

        with (
            mock.patch.object(pynccl_allocator, "_register_func", register),
            mock.patch.object(
                pynccl_allocator, "is_symmetric_memory_enabled", return_value=True
            ),
        ):
            with pynccl_allocator.defer_symmetric_memory_graph_registration(
                SimpleNamespace(world_size=2), enabled=True
            ):
                ctx._register_segments_for_comm()
                self.assertEqual(seen, [])
                self.assertIsNone(describe_registration_in_progress())
        self.assertEqual(seen, [FAKE_DESCRIPTION])
        self.assertIsNone(describe_registration_in_progress())

    def test_registration_is_visible_only_while_in_flight(self):
        seen = []

        def register(comm_ptr):
            seen.append(describe_registration_in_progress())
            return 0

        with mock.patch.object(pynccl_allocator, "_register_func", register):
            SymmetricMemoryContext._register_segments_for_comm(FAKE_CTX)
        self.assertEqual(seen, [FAKE_DESCRIPTION])
        self.assertIsNone(describe_registration_in_progress())

        with mock.patch.object(
            pynccl_allocator, "_register_func", side_effect=RuntimeError
        ):
            with self.assertRaises(RuntimeError):
                SymmetricMemoryContext._register_segments_for_comm(FAKE_CTX)
        self.assertIsNone(describe_registration_in_progress())


if __name__ == "__main__":
    unittest.main()
