"""The unified allocator's profiler ranges enter no `record_function` unless a profiler records them."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_swa_pool,
    build_tri_pool,
    setup_allocator_context,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_RANGE_PREFIXES = ("ChainAllocator.", "Band.", "FloatBand.", "UnitIds.")
_PAGE = 4

# The ranges that `_drive_token_paths` and `_drive_float_paths` pass through.
_EXPECTED_RANGES = frozenset(
    {
        "Band._bind_pages",
        "Band._commit_move_batch",
        "Band._flush",
        "Band._free_lazy",
        "Band._release_phys_pages_batch",
        "Band.acquire",
        "Band.alloc",
        "Band.flush_opportunistic",
        "Band.free",
        "Band.place_pages",
        "Band.take_physical_pages",
        "ChainAllocator.alloc",
        "ChainAllocator.alloc_decode",
        "ChainAllocator.alloc_decode.kernel",
        "ChainAllocator.alloc_extend",
        "ChainAllocator.alloc_extend.kernel",
        "ChainAllocator.alloc_extend_swa_tail",
        "ChainAllocator.flush_opportunistic",
        "ChainAllocator.free",
        "FloatBand.flush_opportunistic",
        "FloatBand.free",
        "UnitIds.translate",
        "UnitIds.translate_write",
    }
)


class _NoOpKernel:
    # The paging kernels are Triton; the ranges do not depend on the ids they write.
    def __getitem__(self, grid):
        return self

    def __call__(self, *args, **kwargs):
        pass


def _ids(*values):
    return torch.tensor(values, dtype=torch.int64)


@contextmanager
def _stub_paging_kernels():
    chain = "sglang.srt.mem_cache.kv.alloc.chain"
    with (
        patch(f"{chain}.alloc_extend_kernel", _NoOpKernel()),
        patch(f"{chain}.alloc_decode_kernel", _NoOpKernel()),
    ):
        yield


def _drive_token_paths(allocator):
    # Freeing a request leaves holes, so the next alloc binds into them.
    first = allocator.alloc(16)
    allocator.free(first)
    held = allocator.alloc(8)
    allocator.translate_kv_indices_for_transfer(held)
    allocator.translate_swa_indices_for_transfer(held)
    # Ids from the stubbed kernels are not valid, so none of them is freed.
    # Five tokens open a second page and the sixth decodes inside it.
    allocator.alloc_extend(_ids(0), _ids(0), _ids(5), _ids(5), _ids(-1), 5)
    allocator.alloc_decode(_ids(6), _ids(6), _ids(0))
    tail = dict.fromkeys(allocator.window_pool_names(), _PAGE)
    allocator.alloc_extend_swa_tail(
        _ids(0), _ids(0), _ids(13), _ids(13), _ids(-1), 13, tail
    )
    allocator.free(held)
    allocator.flush_opportunistic()


def _drive_float_paths(allocator):
    slots = allocator.alloc_state_slots(2)
    tokens = allocator.alloc(8)
    allocator.translate_write_loc(tokens)
    allocator.mamba_allocator.free(slots)
    allocator.free(tokens)
    allocator.flush_opportunistic()


class TestUnifiedAllocProfileRanges(CustomTestCase):
    def setUp(self):
        setup_allocator_context()
        self.token_pool = build_swa_pool(page_size=_PAGE)
        self.float_pool = build_tri_pool(page_size=_PAGE)[1]

    def _drive(self):
        with _stub_paging_kernels():
            _drive_token_paths(self.token_pool)
        _drive_float_paths(self.float_pool)

    def test_every_range_is_recorded_under_a_profiler(self):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            self._drive()
        seen = {
            event.name
            for event in prof.events()
            if event.name.startswith(_RANGE_PREFIXES)
        }
        self.assertEqual(sorted(_EXPECTED_RANGES - seen), [])

    def test_no_record_function_is_entered_without_a_profiler(self):
        entered = []
        enter = torch.profiler.record_function.__enter__

        def spy(record):
            entered.append(record.name)
            return enter(record)

        with patch.object(torch.profiler.record_function, "__enter__", spy):
            self._drive()
        self.assertEqual(entered, [])


if __name__ == "__main__":
    unittest.main()
