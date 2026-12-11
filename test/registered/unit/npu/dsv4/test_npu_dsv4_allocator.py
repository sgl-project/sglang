"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.allocator_npu import (
    NPUPagedTokenToKVPoolAllocator,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_allocator as mod
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def _allocator(**overrides):
    allocator = object.__new__(mod.DSV4NPUTokenToKVPoolAllocator)
    allocator.page_size = 4
    allocator._empty_loc = torch.empty(0, dtype=torch.int64)
    allocator._cur_req_to_token_pool = None
    allocator.c128_attn_allocator = SimpleNamespace(
        page_size=4,
        available_size=MagicMock(return_value=16),
        free=MagicMock(),
        clear=MagicMock(),
        size=0,
        num_pages=0,
    )
    allocator.c128_page_refcount = torch.zeros(8, dtype=torch.int32)
    for key, value in overrides.items():
        setattr(allocator, key, value)
    return allocator


class TestGetLastLoc(CustomTestCase):
    def test_fresh_and_existing_requests(self):
        sidecar = torch.tensor([[0, 1, 2], [3, 4, 5]])
        last = mod.get_last_loc(
            sidecar,
            torch.tensor([0, 1]),
            torch.tensor([0, 9]),
            page_size=4,
        )
        self.assertEqual(last.tolist(), [-1, 20])

    def test_dtype_follows_prefix_lens(self):
        sidecar = torch.zeros(1, 2, dtype=torch.int32)
        out = mod.get_last_loc(
            sidecar, torch.tensor([0]), torch.tensor([4], dtype=torch.int32), 4
        )
        self.assertEqual(out.dtype, torch.int32)


class TestDispatch(CustomTestCase):
    def test_non_dsv4_uses_plain_allocator(self):
        batch = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
        with (
            patch.object(mod, "is_deepseek_v4", return_value=False),
            patch.object(
                mod, "alloc_paged_token_slots_extend", return_value="plain"
            ) as plain,
            patch.object(mod, "alloc_paged_token_slots_reserve_extend") as reserve,
        ):
            self.assertEqual(
                mod.alloc_paged_token_slots_extend_npu(1, 2, batch=batch), "plain"
            )
        plain.assert_called_once_with(1, 2, batch=batch)
        reserve.assert_not_called()

    def test_dsv4_uses_reserve_path(self):
        batch = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
        with (
            patch.object(mod, "is_deepseek_v4", return_value=True),
            patch.object(
                mod, "alloc_paged_token_slots_reserve_extend", return_value="reserved"
            ) as reserve,
        ):
            self.assertEqual(
                mod.alloc_paged_token_slots_extend_npu(1, 2, batch=batch), "reserved"
            )
        reserve.assert_called_once_with(1, 2, batch=batch)

    def test_no_batch_uses_plain_allocator(self):
        with patch.object(
            mod, "alloc_paged_token_slots_extend", return_value="plain"
        ) as plain:
            self.assertEqual(mod.alloc_paged_token_slots_extend_npu(1), "plain")
        plain.assert_called_once_with(1, batch=None)


class TestReserveExtend(CustomTestCase):
    def test_writes_kv_tables_after_allocation(self):
        batch = SimpleNamespace(req_pool_indices_cpu="req-cpu")
        with (
            patch.object(
                mod, "alloc_paged_token_slots_extend", return_value="loc"
            ) as alloc,
            patch.object(mod, "maybe_write_dsv4_extend") as write,
        ):
            out = mod.alloc_paged_token_slots_reserve_extend(
                "tree",
                "prefix",
                "prefix-cpu",
                "seq",
                "seq-cpu",
                "last",
                3,
                req_pool_indices="req",
                batch=batch,
            )
        self.assertEqual(out, "loc")
        write.assert_called_once_with(batch, "req-cpu", "prefix-cpu", "seq-cpu")
        self.assertEqual(alloc.call_args.kwargs["req_pool_indices"], "req")


class TestComputeCounts(CustomTestCase):
    def test_counts_new_compressed_tokens(self):
        self.assertEqual(
            mod.DSV4NPUTokenToKVPoolAllocator._compute_c_extend_counts(
                torch.tensor([0, 128]), torch.tensor([128, 256]), 128
            ),
            2,
        )

    def test_none_inputs_return_zero(self):
        self.assertEqual(
            mod.DSV4NPUTokenToKVPoolAllocator._compute_c_extend_counts(
                None, torch.tensor([1]), 128
            ),
            0,
        )

    def test_shrinking_prefix_clamps_to_zero(self):
        self.assertEqual(
            mod.DSV4NPUTokenToKVPoolAllocator._compute_c_extend_counts(
                torch.tensor([256]), torch.tensor([128]), 128
            ),
            0,
        )


class TestDeriveC4(CustomTestCase):
    def test_completed_groups_are_mapped(self):
        out = mod.DSV4NPUTokenToKVPoolAllocator._derive_c4_loc_from_full(
            torch.tensor([0, 1, 2, 3, 4, 7, -1])
        )
        self.assertTrue(torch.equal(out, torch.tensor([0, 1])))

    def test_upper_path_uses_compact_helper(self):
        with patch.object(mod, "_compact_c4_loc", return_value="compact") as compact:
            out = mod.DSV4NPUTokenToKVPoolAllocator._derive_c4_loc_from_full(
                torch.tensor([3]), upper=1
            )
        self.assertEqual(out, "compact")
        compact.assert_called_once()


class TestC128Pages(CustomTestCase):
    def test_pages_needed(self):
        allocator = _allocator()
        self.assertEqual(
            allocator.c128_num_pages_needed(
                torch.tensor([0, 256]), torch.tensor([128, 512])
            ),
            1,
        )
        self.assertEqual(
            allocator.c128_num_pages_needed(torch.tensor([256]), torch.tensor([512])),
            0,
        )
        self.assertEqual(allocator.c128_num_pages_needed(None, None), 0)

    def test_sidecar_capacity(self):
        allocator = _allocator()
        self.assertTrue(
            allocator._has_c128_sidecar_capacity(torch.tensor([0]), torch.tensor([128]))
        )
        self.assertFalse(
            allocator._has_c128_sidecar_capacity(
                torch.tensor([0]), torch.tensor([128 * 32])
            )
        )

    def test_ensure_capacity_without_eviction(self):
        allocator = _allocator()
        self.assertTrue(allocator.ensure_c128_capacity(None, 4))
        self.assertFalse(allocator.ensure_c128_capacity(None, 5))

    def test_ensure_capacity_evicts_full_leaves(self):
        allocator = _allocator()
        available = {"pages": 0}
        allocator.c128_attn_allocator.available_size = lambda: available["pages"] * 4
        tree_cache = SimpleNamespace(
            supports_prefix_sharing=MagicMock(return_value=True),
            evict=MagicMock(return_value=SimpleNamespace(num_tokens_evicted=1)),
        )

        def evict(_params):
            available["pages"] += 1
            return SimpleNamespace(num_tokens_evicted=1)

        tree_cache.evict.side_effect = evict
        self.assertTrue(allocator.ensure_c128_capacity(tree_cache, 2))
        self.assertEqual(tree_cache.evict.call_count, 2)

    def test_ensure_capacity_stops_when_evict_empty(self):
        allocator = _allocator()
        allocator.c128_attn_allocator.available_size = lambda: 0
        tree_cache = SimpleNamespace(
            supports_prefix_sharing=MagicMock(return_value=True),
            evict=MagicMock(return_value=SimpleNamespace(num_tokens_evicted=0)),
        )
        self.assertFalse(allocator.ensure_c128_capacity(tree_cache, 1))


class TestRefcount(CustomTestCase):
    def test_retain_pages(self):
        allocator = _allocator()
        allocator.retain_c128_pages(torch.tensor([1, 1, 2]))
        self.assertEqual(allocator.c128_page_refcount.tolist()[:3], [0, 2, 1])

    def test_retain_empty_is_noop(self):
        allocator = _allocator()
        allocator.retain_c128_pages(torch.tensor([], dtype=torch.int64))
        self.assertEqual(int(allocator.c128_page_refcount.sum()), 0)

    def test_release_pages_frees_zero_refcount(self):
        allocator = _allocator()
        allocator.c128_page_refcount[1] = 1
        allocator.c128_page_refcount[2] = 2
        allocator.release_c128_pages(torch.tensor([1, 1, 2, 0]))
        self.assertEqual(allocator.c128_page_refcount.tolist()[:3], [0, 0, 1])
        free = allocator.c128_attn_allocator.free
        free.assert_called_once()
        self.assertTrue(
            torch.equal(
                free.call_args.args[0],
                torch.tensor([4], dtype=torch.int64),
            )
        )

    def test_release_ignores_zero_and_empty(self):
        allocator = _allocator()
        allocator.release_c128_pages(torch.tensor([0, 0]))
        allocator.release_c128_pages(torch.tensor([], dtype=torch.int64))
        allocator.c128_attn_allocator.free.assert_not_called()

    def test_replace_prefix_releases_old_and_retains_new(self):
        allocator = _allocator()
        allocator.c128_page_refcount[1] = 1
        allocator.c128_page_refcount[2] = 1
        allocator.c128_page_refcount[3] = 1
        table = torch.tensor([[1, 2, 3]])
        pool = SimpleNamespace(req_to_c128_sidecar=table)
        allocator.replace_req_c128_prefix(0, torch.tensor([1, 5]), pool)
        self.assertTrue(torch.equal(table, torch.tensor([[1, 5, 3]])))
        self.assertEqual(allocator.c128_page_refcount.tolist()[:6], [0, 1, 0, 1, 0, 1])
        free = allocator.c128_attn_allocator.free
        free.assert_called_once()
        self.assertTrue(
            torch.equal(free.call_args.args[0], torch.tensor([8], dtype=torch.int64))
        )


class TestAllocExtend(CustomTestCase):
    def _allocator(self):
        allocator = _allocator()
        allocator._cur_req_to_token_pool = SimpleNamespace(
            req_to_c128_sidecar=torch.zeros(1, 4, dtype=torch.int32)
        )
        allocator._empty_loc = torch.empty(0, dtype=torch.int64)
        return allocator

    def test_no_compressed_token_returns_empty(self):
        allocator = self._allocator()
        out = allocator._alloc_c_extend(
            MagicMock(),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([4]),
            torch.tensor([4]),
            torch.tensor([0]),
            torch.int32,
            128,
        )
        self.assertIs(out, allocator._empty_loc)

    def test_success_returns_allocated_slots(self):
        allocator = self._allocator()
        pooled = MagicMock()
        pooled.alloc_extend.return_value = "slots"
        pooled.page_size = 4
        with patch.object(mod, "get_last_loc", return_value=torch.tensor([-1])):
            out = allocator._alloc_c_extend(
                pooled,
                torch.tensor([0]),
                torch.tensor([0]),
                torch.tensor([128]),
                torch.tensor([128]),
                torch.tensor([0]),
                torch.int32,
                128,
            )
        self.assertEqual(out, "slots")
        pooled.alloc_extend.assert_called_once()

    def test_exhausted_pool_raises(self):
        allocator = self._allocator()
        pooled = MagicMock()
        pooled.alloc_extend.return_value = None
        pooled.available_size.return_value = 0
        pooled.page_size = 4
        with patch.object(mod, "get_last_loc", return_value=torch.tensor([-1])):
            with self.assertRaisesRegex(RuntimeError, "DSV4 c128 KV pool exhausted"):
                allocator._alloc_c_extend(
                    pooled,
                    torch.tensor([0]),
                    torch.tensor([0]),
                    torch.tensor([128]),
                    torch.tensor([128]),
                    torch.tensor([0]),
                    torch.int32,
                    128,
                )


class TestSizesAndClear(CustomTestCase):
    def test_available_size_uses_c128_scaled_value(self):
        allocator = _allocator()
        allocator.c128_attn_allocator.available_size = MagicMock(return_value=10)
        with patch.object(
            mod.SWATokenToKVPoolAllocator, "available_size", return_value=100
        ):
            self.assertEqual(allocator.available_size(), 100)
            allocator.c128_attn_allocator.available_size.return_value = 0
            self.assertEqual(allocator.available_size(), 0)

    def test_full_swa_available_size_delegates(self):
        allocator = _allocator()
        with patch.object(
            mod.SWATokenToKVPoolAllocator, "available_size", return_value=42
        ):
            self.assertEqual(allocator.full_swa_available_size(), 42)

    def test_resize_updates_c128_pool(self):
        allocator = _allocator()
        with patch.object(mod.SWATokenToKVPoolAllocator, "resize") as parent:
            allocator.resize(SimpleNamespace(c128_max_total_num_tokens=100))
        self.assertEqual(allocator.c128_attn_allocator.size, 100)
        self.assertEqual(allocator.c128_attn_allocator.num_pages, 25)
        parent.assert_called_once()

    def test_clear_clears_c128_pool_and_refcount(self):
        allocator = _allocator()
        allocator.c128_page_refcount.fill_(3)
        with patch.object(mod.SWATokenToKVPoolAllocator, "clear") as parent:
            allocator.clear()
        parent.assert_called_once()
        allocator.c128_attn_allocator.clear.assert_called_once()
        self.assertEqual(int(allocator.c128_page_refcount.sum()), 0)


class TestFree(CustomTestCase):
    def test_free_index_only_delegates(self):
        allocator = _allocator()
        with patch.object(mod.SWATokenToKVPoolAllocator, "free") as parent:
            allocator.free(torch.tensor([1]))
        parent.assert_called_once()

    def test_free_req_releases_c128_and_clears_state(self):
        allocator = _allocator()
        allocator.release_c128_pages = MagicMock()
        allocator.get_kvcache = MagicMock()
        row = torch.tensor([5, 0, 6])
        pool = SimpleNamespace(req_to_c128_sidecar=torch.stack([row]))
        req = SimpleNamespace(
            kv=SimpleNamespace(kv_committed_len=3, kv_allocated_len=3, req_pool_idx=0)
        )
        allocator.free(req=req, req_to_token_pool=pool)
        self.assertTrue(
            torch.equal(
                allocator.release_c128_pages.call_args.args[0], torch.tensor([5, 6])
            )
        )
        self.assertEqual(pool.req_to_c128_sidecar.tolist(), [[0, 0, 0]])
        allocator.get_kvcache.return_value.clear_request_scoped_state.assert_called_once_with(
            0
        )

    def test_free_req_without_identity_is_noop(self):
        allocator = _allocator()
        allocator.release_c128_pages = MagicMock()
        allocator.free(
            req=SimpleNamespace(
                kv=SimpleNamespace(
                    kv_committed_len=0, kv_allocated_len=0, req_pool_idx=0
                )
            ),
            req_to_token_pool=MagicMock(),
        )
        allocator.release_c128_pages.assert_not_called()


_PAGE_SIZE = 4


_C128_PAGE_SIZE = 4


_C128_SIZE = 128 * 8 * _C128_PAGE_SIZE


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
