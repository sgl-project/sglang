"""Code under use_symmetric_memory must compile without a graph break, and eager
calls must keep allocating in symmetric memory."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed.device_communicators import pynccl_allocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

TP2_GROUP = SimpleNamespace(world_size=2)


class _StandInSymmetricMemoryContext:
    """Counts entries; when traced, calls the same untraceable allocator builtin
    as the real __enter__."""

    entered = 0

    def __init__(self, group_coordinator):
        pass

    def __enter__(self):
        type(self).entered += 1
        if torch.compiler.is_compiling():
            torch._C._cuda_beginAllocateCurrentThreadToPool(0, (0, 0))
        return self

    def __exit__(self, *exc):
        return False


def _embed_like(x):
    with pynccl_allocator.use_symmetric_memory(TP2_GROUP):
        out = x * 2 + 1
    return out.sum()


class TestSymmetricMemoryUnderTorchCompile(CustomTestCase):
    def setUp(self):
        torch._dynamo.reset()
        _StandInSymmetricMemoryContext.entered = 0
        for patch in (
            mock.patch.object(
                pynccl_allocator,
                "SymmetricMemoryContext",
                _StandInSymmetricMemoryContext,
            ),
            mock.patch.object(
                pynccl_allocator, "is_symmetric_memory_enabled", lambda: True
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_compiled_region_traces_without_graph_break(self):
        # fullgraph=True turns a graph break into an error.
        compiled = torch.compile(_embed_like, fullgraph=True, backend="eager")
        self.assertEqual(compiled(torch.ones(4)).item(), 12.0)
        self.assertEqual(_StandInSymmetricMemoryContext.entered, 0)

    def test_eager_still_uses_symmetric_memory(self):
        self.assertEqual(_embed_like(torch.ones(4)).item(), 12.0)
        self.assertEqual(_StandInSymmetricMemoryContext.entered, 1)


if __name__ == "__main__":
    unittest.main()
