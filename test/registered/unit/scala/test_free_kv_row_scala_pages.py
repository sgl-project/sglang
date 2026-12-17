# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from test_unified_radix_scala_pages import (
    PAGE_SIZE,
    _make_cache,
    _RecordingScalaAllocator,
)

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _request_table():
    return SimpleNamespace(
        req_to_token=torch.arange(40, 56, dtype=torch.int64).unsqueeze(0)
    )


class _NativeRowCache(BasePrefixCache):
    """Just enough of a native prefix cache to exercise free_kv_row."""

    def __init__(self, allocator):
        self.token_to_kv_pool_allocator = allocator
        self.logical_page_size = allocator.page_size
        self.req_to_token_pool = _request_table()

    def reset(self):
        raise NotImplementedError

    def match_prefix(self, params):
        raise NotImplementedError

    def checkpoint(self, req, **kwargs):
        raise NotImplementedError

    def evict(self, params):
        raise NotImplementedError

    def inc_lock_ref(self, node):
        raise NotImplementedError

    def dec_lock_ref(self, node):
        raise NotImplementedError


class TestFreeKvRowScalaPages(CustomTestCase):
    @staticmethod
    def _kv(*, pages=()):
        return ReqKvInfo(req_pool_idx=0, scala_kv_pages=list(pages))

    def test_native_free_call_is_unchanged(self):
        allocator = SimpleNamespace(
            scala_ledger=None,
            page_size=PAGE_SIZE,
            target_window_pool=lambda: None,
            free=Mock(),
            free_segments=Mock(),
            free_full_segments=Mock(),
        )
        cache = _NativeRowCache(allocator)

        cache.free_kv_row(ReqKvInfo(req_pool_idx=0, cache_protected_len=2), [(2, 7)])

        args, kwargs = allocator.free_segments.call_args
        ((indices, start_pos),) = args[0]
        self.assertTrue(torch.equal(indices, torch.arange(42, 47)))
        self.assertEqual(start_pos, 2)
        self.assertEqual(kwargs, {})
        allocator.free_segments.assert_called_once()
        allocator.free.assert_not_called()
        allocator.free_full_segments.assert_not_called()

    def test_scala_full_release_uses_all_owned_host_pages(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        cache.free_kv_row(self._kv(pages=(11, 7, 23)), [(0, 10)])

        ((indices, pages),) = allocator.free_calls
        self.assertTrue(torch.equal(indices, torch.arange(40, 50)))
        self.assertEqual(pages, (11, 7, 23))

    def test_scala_protected_release_selects_exact_host_pages(self):
        # One range, and the same rows as two ranges that meet inside a page:
        # the shared page is named once.
        for ranges, expected_pages in (
            ([(4, 7)], (7,)),
            ([(4, 11)], (7, 23)),
            ([(4, 9), (9, 11)], (7, 23)),
        ):
            with self.subTest(ranges=ranges):
                allocator = _RecordingScalaAllocator()
                cache = _make_cache(allocator, _request_table())

                cache.free_kv_row(self._kv(pages=(11, 7, 23)), ranges)

                ((indices, pages),) = allocator.free_calls
                expected_indices = torch.arange(44, 40 + ranges[-1][1])
                self.assertTrue(torch.equal(indices, expected_indices))
                self.assertEqual(pages, expected_pages)

    def test_scala_missing_host_page_ownership_is_rejected(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        with self.assertRaisesRegex(RuntimeError, "metadata is incomplete"):
            cache.free_kv_row(self._kv(pages=(11, 7)), [(0, 10)])
        self.assertEqual(allocator.free_calls, [])

    def test_scala_misaligned_protected_release_is_rejected(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        with self.assertRaisesRegex(RuntimeError, "release is misaligned"):
            cache.free_kv_row(self._kv(pages=(11, 7)), [(2, 8)])
        self.assertEqual(allocator.free_calls, [])


if __name__ == "__main__":
    unittest.main()
