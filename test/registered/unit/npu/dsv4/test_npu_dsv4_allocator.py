"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_allocator as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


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


if __name__ == "__main__":
    unittest.main()
