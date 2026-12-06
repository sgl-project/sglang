"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator.

Covers ``DSV4NPUTokenToKVPoolAllocator`` construction, decode-capacity
boundary checks, capacity-exhausted early returns, and compressed-KV
allocation bundling. The C128 sub-pool, page refcounts, and page tables are
plain torch tensors and the surrounding SWA pools are stand-ins; only the
kernel-backed ``c128_attn_allocator.alloc_extend`` boundary is mocked when
exercising ``_alloc_compressed_kv``.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.allocator_npu import (
    NPUPagedTokenToKVPoolAllocator,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_allocator as mod
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")

_PAGE_SIZE = 4
_C128_PAGE_SIZE = 4
# Enough C128 pages that the sidecar never becomes the bottleneck unless narrowed.
_C128_SIZE = 128 * 8 * _C128_PAGE_SIZE

# ``BaseSWAKVPool`` is abstract; the allocator only needs the attributes below.
_StubSWAPool = type(
    "_StubSWAPool",
    (BaseSWAKVPool,),
    {
        name: (lambda self, *args, **kwargs: None)
        for name in BaseSWAKVPool.__abstractmethods__
    },
)


def _fake_swa_pool(c128_size: int = _C128_SIZE) -> BaseSWAKVPool:
    """A ``BaseSWAKVPool`` instance without running its heavy ``__init__``."""
    pool = object.__new__(_StubSWAPool)
    attrs = dict(
        full_kv_pool=SimpleNamespace(),
        swa_kv_pool=SimpleNamespace(),
        c128_size=c128_size,
        c128_kv_pool=SimpleNamespace(kernel_page_size=_C128_PAGE_SIZE),
    )
    for key, value in attrs.items():
        setattr(pool, key, value)
    return pool


def _new_allocator(size: int = 64, size_swa: int = 64, c128_size: int = _C128_SIZE):
    return mod.DSV4NPUTokenToKVPoolAllocator(
        size=size,
        size_swa=size_swa,
        page_size=_PAGE_SIZE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=_fake_swa_pool(c128_size=c128_size),
        need_sort=False,
    )


def _cpu_lens(*values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64)


class TestInit(CustomTestCase):
    def test_builds_c128_sidecar_allocator(self):
        allocator = _new_allocator()

        self.assertIsInstance(
            allocator.c128_attn_allocator, NPUPagedTokenToKVPoolAllocator
        )
        self.assertEqual(
            allocator.c128_attn_allocator.num_pages, _C128_SIZE // _C128_PAGE_SIZE
        )
        self.assertEqual(
            tuple(allocator.c128_page_refcount.shape),
            (allocator.c128_attn_allocator.num_pages + 1,),
        )
        self.assertEqual(tuple(allocator._empty_loc.shape), (0,))
        self.assertIsNone(allocator._cur_req_to_token_pool)
        # The SWA/full sides still come from the parent construction.
        self.assertEqual(allocator.page_size, _PAGE_SIZE)
        self.assertEqual(allocator.size, 64)

    def test_initial_availability_matches_swa_pool(self):
        allocator = _new_allocator(size=8, size_swa=8)
        # 8 slots at page_size 4 == two free pages; the C128 side has plenty.
        self.assertEqual(allocator.available_size(), 8)


class TestCheckDecodeCapacity(CustomTestCase):
    def test_without_requests_uses_token_budget(self):
        allocator = _new_allocator()

        self.assertTrue(
            allocator.check_decode_capacity(
                num_tokens=4, tree_cache=None, requests=None
            )
        )
        self.assertFalse(
            allocator.check_decode_capacity(
                num_tokens=10_000, tree_cache=None, requests=None
            )
        )

    def test_requests_book_exact_c128_page_boundary(self):
        # Exactly one free C128 page; full/SWA budget (64) easily fits num_tokens=8.
        allocator = _new_allocator(size=64, size_swa=64, c128_size=_C128_PAGE_SIZE)

        # Crossing 128 tokens (127 -> 128) opens 1 C128 page: fits the 1-page budget.
        one_crossing = [
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=0)),
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=127)),
        ]
        self.assertTrue(
            allocator.check_decode_capacity(
                num_tokens=8, tree_cache=None, requests=one_crossing
            )
        )

        # Two requests crossing 128 need 2 C128 pages, exceeding the 1-page budget.
        two_crossings = [
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=127)),
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=127)),
        ]
        self.assertFalse(
            allocator.check_decode_capacity(
                num_tokens=8, tree_cache=None, requests=two_crossings
            )
        )

        # Staying below 128 (126 -> 127) needs 0 new C128 pages.
        no_crossing = [
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=126)),
            SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=126)),
        ]
        self.assertTrue(
            allocator.check_decode_capacity(
                num_tokens=8, tree_cache=None, requests=no_crossing
            )
        )

    def test_requests_fail_when_full_swa_budget_is_exceeded(self):
        allocator = _new_allocator(size=8, size_swa=8)
        requests = [SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=0))]

        self.assertFalse(
            allocator.check_decode_capacity(
                num_tokens=10_000, tree_cache=None, requests=requests
            )
        )


class TestCapacityEarlyReturn(CustomTestCase):
    def test_alloc_extend_returns_none_when_c128_full(self):
        alloc = _new_allocator(c128_size=0)
        self.assertIsNone(
            alloc.alloc_extend(
                _cpu_lens(0),
                _cpu_lens(0),
                _cpu_lens(128),
                _cpu_lens(128),
                torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=128,
            )
        )

    def test_alloc_decode_returns_none_when_c128_full(self):
        alloc = _new_allocator(c128_size=0)
        # seq_len=128 -> prefix=127 -> crossing 128 requires 1 C128 page.
        self.assertIsNone(
            alloc.alloc_decode(
                _cpu_lens(128),
                _cpu_lens(128),
                torch.tensor([127], dtype=torch.int64),
            )
        )

    def test_alloc_extend_swa_tail_returns_none_when_c128_full(self):
        alloc = _new_allocator(c128_size=0)
        self.assertIsNone(
            alloc.alloc_extend_swa_tail(
                _cpu_lens(0),
                _cpu_lens(0),
                _cpu_lens(128),
                _cpu_lens(128),
                torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=128,
                swa_tail_len=4,
            )
        )


class TestWrapFullAlloc(CustomTestCase):
    def test_none_full_loc_returns_none(self):
        alloc = _new_allocator()
        self.assertIsNone(
            alloc._wrap_full_alloc(
                None,
                _cpu_lens(0),
                _cpu_lens(0),
                _cpu_lens(4),
                _cpu_lens(4),
                torch.int64,
                torch.tensor([0]),
            )
        )


class TestAllocCompressedKv(CustomTestCase):
    def test_missing_req_pool_indices_raises(self):
        alloc = _new_allocator()
        with self.assertRaises(AssertionError):
            alloc._alloc_compressed_kv(
                torch.zeros(2, device="cpu", dtype=torch.int64),
                torch.zeros(2, device="cpu", dtype=torch.int64),
                _cpu_lens(0),
                _cpu_lens(0),
                _cpu_lens(2),
                _cpu_lens(2),
                torch.int64,
                None,
            )

    def test_bundles_c4_and_c128(self):
        alloc = _new_allocator()
        alloc._cur_req_to_token_pool = SimpleNamespace(
            req_to_c128_sidecar=torch.zeros(2, 4, dtype=torch.int32)
        )
        out_full_loc = torch.tensor([0, 1, 2, 3, 4, 7], dtype=torch.int64)
        out_swa_loc = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64)
        c128_loc = torch.tensor([4], dtype=torch.int32)

        with patch.object(
            alloc.c128_attn_allocator,
            "alloc_extend",
            return_value=c128_loc,
        ) as c128_alloc_extend:
            bundle = alloc._alloc_compressed_kv(
                out_full_loc=out_full_loc,
                out_swa_loc=out_swa_loc,
                prefix_lens=_cpu_lens(0),
                prefix_lens_cpu=_cpu_lens(0),
                seq_lens=_cpu_lens(128),
                seq_lens_cpu=_cpu_lens(128),
                last_loc_dtype=torch.int64,
                req_pool_indices=torch.tensor([0], dtype=torch.int64),
            )

        self.assertIsInstance(bundle, DSV4OutCacheLoc)
        self.assertTrue(torch.equal(bundle.out_full_loc, out_full_loc))
        self.assertTrue(torch.equal(bundle.out_swa_loc, out_swa_loc))
        self.assertTrue(torch.equal(bundle.out_c4_loc, torch.tensor([0, 1])))
        self.assertTrue(torch.equal(bundle.out_c128_loc, c128_loc))

        c128_alloc_extend.assert_called_once()
        _, c_prefix_cpu, _, c_seq_cpu, c_last_loc, c_extend = (
            c128_alloc_extend.call_args.args
        )
        self.assertEqual(c_prefix_cpu.tolist(), [0])
        self.assertEqual(c_seq_cpu.tolist(), [1])
        self.assertEqual(c_last_loc.tolist(), [-1])
        self.assertEqual(c_extend, 1)


if __name__ == "__main__":
    unittest.main()
