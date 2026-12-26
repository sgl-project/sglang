"""Unit tests for the NPU paged KV allocator."""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import allocator_npu as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def _allocator(size=32, page_size=4, need_sort=False, **overrides):
    allocator = mod.NPUPagedTokenToKVPoolAllocator(
        size=size,
        page_size=page_size,
        dtype=torch.float16,
        device="cpu",
        kvcache=MagicMock(),
        need_sort=need_sort,
    )
    for key, value in overrides.items():
        setattr(allocator, key, value)
    return allocator


class TestInit(CustomTestCase):
    def test_roundup_and_page_count(self):
        allocator = _allocator(size=16, page_size=4, need_sort=False)
        self.assertEqual(allocator.roundup, 3)
        self.assertEqual(allocator.num_pages, 4)
        self.assertEqual(len(allocator.free_pages), 4)


class TestAllocExtend(CustomTestCase):
    def setUp(self):
        self.mem_cache_mod = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
        self.alloc_extend_indices = MagicMock()
        setattr(self.mem_cache_mod, "alloc_extend_indices", self.alloc_extend_indices)
        self._modules_patch = patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
                "sgl_kernel_npu.operators": types.ModuleType(
                    "sgl_kernel_npu.operators"
                ),
                "sgl_kernel_npu.operators.mem_cache": self.mem_cache_mod,
            },
        )
        self._modules_patch.start()
        self.addCleanup(self._modules_patch.stop)

    def test_explicit_page_count_uses_npu_kernel(self):
        allocator = _allocator()
        out = allocator.alloc_extend(
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            seq_lens_cpu=torch.tensor([3]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=3,
            num_new_pages=1,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.shape, (3,))
        self.alloc_extend_indices.assert_called_once()
        self.assertEqual(len(allocator.free_pages), 7)

    def test_page_count_is_computed_when_omitted(self):
        allocator = _allocator()
        with patch.object(
            mod, "get_num_new_pages", wraps=mod.get_num_new_pages
        ) as get_pages:
            out = allocator.alloc_extend(
                prefix_lens=torch.tensor([0]),
                prefix_lens_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([3]),
                seq_lens_cpu=torch.tensor([3]),
                last_loc=torch.tensor([-1]),
                extend_num_tokens=3,
            )
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (3,))
        get_pages.assert_called_once()
        self.alloc_extend_indices.assert_called_once()
        self.assertEqual(len(allocator.free_pages), 7)

    def test_page_count_falls_back_when_cpu_lens_missing(self):
        allocator = _allocator()
        out = allocator.alloc_extend(
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=None,
            seq_lens=torch.tensor([3]),
            seq_lens_cpu=None,
            last_loc=torch.tensor([-1]),
            extend_num_tokens=3,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (3,))
        self.alloc_extend_indices.assert_called_once()
        self.assertEqual(len(allocator.free_pages), 7)

    def test_merge_then_give_up_when_still_short(self):
        allocator = _allocator(need_sort=True)
        with patch.object(
            allocator, "merge_and_sort_free", wraps=allocator.merge_and_sort_free
        ) as merge:
            out = allocator.alloc_extend(
                prefix_lens=torch.tensor([0]),
                prefix_lens_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([3]),
                seq_lens_cpu=torch.tensor([3]),
                last_loc=torch.tensor([-1]),
                extend_num_tokens=3,
                num_new_pages=100,
            )
        self.assertIsNone(out)
        merge.assert_called_once()

    def test_large_request_uses_naive_kernel(self):
        allocator = _allocator(size=1600)
        with patch.object(
            mod, "alloc_extend_naive", wraps=mod.alloc_extend_naive
        ) as naive:
            out = allocator.alloc_extend(
                prefix_lens=torch.tensor([0]),
                prefix_lens_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([3]),
                seq_lens_cpu=torch.tensor([3]),
                last_loc=torch.tensor([-1]),
                extend_num_tokens=3,
                num_new_pages=250,
            )
        naive.assert_called_once()
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.shape, (3,))
        self.assertEqual(len(allocator.free_pages), 150)


class TestAllocDecode(CustomTestCase):
    def test_no_new_page_returns_next_slot(self):
        allocator = _allocator()
        with patch.object(
            torch, "cumsum", side_effect=AssertionError("cumsum should not run")
        ):
            out = allocator.alloc_decode(
                seq_lens=torch.tensor([3]),
                seq_lens_cpu=torch.tensor([3]),
                last_loc=torch.tensor([4]),
            )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)
        self.assertTrue(torch.equal(out, torch.tensor([5], dtype=torch.int32)))
        self.assertEqual(len(allocator.free_pages), 8)

    def test_allocates_new_page_when_crossing_boundary(self):
        allocator = _allocator()
        out = allocator.alloc_decode(
            seq_lens=torch.tensor([5]),
            seq_lens_cpu=torch.tensor([5]),
            last_loc=torch.tensor([3]),
        )
        self.assertIsNotNone(out)
        self.assertTrue(torch.equal(out, torch.tensor([4], dtype=torch.int32)))
        self.assertEqual(len(allocator.free_pages), 7)

    def test_returns_none_when_out_of_pages(self):
        allocator = _allocator(free_pages=torch.tensor([1]), need_sort=True)
        with patch.object(
            allocator, "merge_and_sort_free", wraps=allocator.merge_and_sort_free
        ) as merge:
            out = allocator.alloc_decode(
                seq_lens=torch.tensor([5, 9]),
                seq_lens_cpu=torch.tensor([5, 9]),
                last_loc=torch.tensor([3, 7]),
            )
        self.assertIsNone(out)
        merge.assert_called_once()


class TestFree(CustomTestCase):
    def test_empty_free_is_noop(self):
        allocator = _allocator(need_sort=False)
        before = allocator.free_pages.clone()
        allocator.free(torch.tensor([], dtype=torch.int64))
        self.assertTrue(torch.equal(allocator.free_pages, before))

    def test_free_releases_unique_pages(self):
        allocator = _allocator(need_sort=False)
        allocator.free(torch.tensor([0, 1, 4, 5], dtype=torch.int64))
        self.assertEqual(len(allocator.free_pages), 10)
        self.assertTrue(torch.equal(allocator.free_pages[:2], torch.tensor([0, 1])))

    def test_free_group_defers_release_until_group_end(self):
        allocator = _allocator(need_sort=False)
        allocator.free_group_begin()
        index = torch.tensor([4, 5, 8], dtype=torch.int64)
        allocator.free(index)
        self.assertEqual(len(allocator.free_pages), 8)
        allocator.free_group_end()
        self.assertEqual(len(allocator.free_pages), 10)
        self.assertTrue(torch.equal(allocator.free_pages[:2], torch.tensor([1, 2])))


if __name__ == "__main__":
    unittest.main()
