"""Host-side KV index allocation and bookkeeping: CPU paged allocators avoid
Triton kernels even on Triton-capable platforms, and host request tables batch
prefix/extend writes through ``ReqToTokenPool.write``.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.allocation import (
    alloc_for_decode_default,
    alloc_for_extend,
    alloc_for_spec_decode,
    write_cache_indices,
)
from sglang.srt.mem_cache.allocator import paged as paged_mod
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, window_sub_pool_of
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.host_indices import (
    bookkeeping_req_to_token,
    use_host_indices,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    resolve_tree_core_backend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import device as device_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeKVCache:
    def __init__(self, size: int, page_size: int):
        self.size = size
        self.page_size = page_size
        self.device = "cpu"


class TestCPUAllocatorAndHostTableWrites(CustomTestCase):
    def test_cpu_paged_allocator_disables_triton_and_fused_write(self) -> None:
        """A CPU paged allocator disables Triton and fused decode writes even
        when the active platform advertises Triton support."""
        fake_platform = SimpleNamespace(
            capabilities=SimpleNamespace(supports_triton=True)
        )
        with mock.patch.object(paged_mod, "current_platform", fake_platform):
            alloc = PagedTokenToKVPoolAllocator(
                size=32,
                page_size=4,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=_FakeKVCache(32, 4),
                need_sort=False,
            )
        self.assertFalse(alloc.use_triton_kernels)
        self.assertFalse(alloc.supports_fused_decode_write)

        initial = alloc.available_size()
        prefix = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([3], dtype=torch.int64)
        ext = alloc.alloc_extend(prefix, prefix, seq, seq, torch.tensor([-1]), 3)
        self.assertIsNotNone(ext)
        self.assertEqual(ext.device.type, "cpu")
        self.assertEqual(len(ext), 3)

        table = torch.zeros((2, 16), dtype=torch.int32)
        with self.assertRaises(ValueError):
            alloc.alloc_decode(
                torch.tensor([4]),
                torch.tensor([4]),
                ext[-1:],
                req_to_token_write=(table, torch.tensor([1])),
            )

        dec1 = alloc.alloc_decode(torch.tensor([4]), torch.tensor([4]), ext[-1:])
        dec2 = alloc.alloc_decode(torch.tensor([5]), torch.tensor([5]), dec1)
        self.assertIsNotNone(dec1)
        self.assertIsNotNone(dec2)
        self.assertEqual(dec2.device.type, "cpu")
        alloc.free(torch.cat([ext, dec1, dec2]))
        self.assertEqual(alloc.available_size(), initial)

    def test_write_cache_indices_batches_cpu_table_and_preserves_held_prefix(
        self,
    ) -> None:
        """On a CPU request table, ``write_cache_indices`` publishes fresh
        prefixes and new slots in one batched ``write`` while leaving held
        in-place prefixes untouched."""
        pool = ReqToTokenPool(
            size=4,
            row_width=16,
            device="cpu",
            enable_memory_saver=False,
        )
        # Seed row 1 with a held prefix sentinel that must not be overwritten.
        pool.req_to_token[1, :3] = torch.tensor([71, 72, 73], dtype=torch.int32)
        writes = []
        orig_write = pool.write

        def record_write(indices, values):
            writes.append((indices, values.clone()))
            orig_write(indices, values)

        pool.write = record_write
        req_rows = torch.tensor([1, 2], dtype=torch.int64)
        prefix_lens = torch.tensor([3, 2], dtype=torch.int64)
        extend_lens = torch.tensor([2, 3], dtype=torch.int64)
        seq_lens = prefix_lens + extend_lens
        out_cache_loc = torch.tensor([11, 12, 21, 22, 23], dtype=torch.int64)
        prefix_tensors = [
            torch.tensor([99, 98, 97], dtype=torch.int32),
            torch.tensor([31, 32], dtype=torch.int64),
        ]

        write_cache_indices(
            out_cache_loc=out_cache_loc,
            req_pool_indices_tensor=req_rows,
            req_pool_indices_cpu=req_rows,
            prefix_lens_tensor=prefix_lens,
            prefix_lens_cpu=prefix_lens,
            seq_lens_tensor=seq_lens,
            seq_lens_cpu=seq_lens,
            extend_lens_tensor=extend_lens,
            extend_lens_cpu=extend_lens,
            prefix_tensors=prefix_tensors,
            req_to_token_pool=pool,
            prefix_in_place=[True, False],
        )

        self.assertEqual(len(writes), 1)
        self.assertEqual(pool.req_to_token[1, :5].tolist(), [71, 72, 73, 11, 12])
        self.assertEqual(pool.req_to_token[2, :5].tolist(), [31, 32, 21, 22, 23])


def _build_swa_pair(page_size: int = 4, kv_size: int = 64):
    pool = ReqToTokenPool(
        size=4, row_width=kv_size, device="cpu", enable_memory_saver=False
    )
    kv_pool = SWAKVPool(
        size=kv_size,
        size_swa=kv_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = SWATokenToKVPoolAllocator(
        size=kv_size,
        size_swa=kv_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    return allocator, pool


class TestUseHostIndices(CustomTestCase):
    def test_opt_in_before_tree_runs_batch_extend_decode_checkpoint_evict(
        self,
    ) -> None:
        """Enabling ``use_host_indices`` before cache construction routes
        ``alloc_for_extend`` and ``alloc_for_decode_default`` through the host
        mirror, keeps device tables identical, selects Python TreeCore, and
        reclaims both pools after checkpoint and eviction."""
        self.addCleanup(reset_context)
        allocator, pool = _build_swa_pair(page_size=4, kv_size=64)
        use_host_indices(allocator, pool)
        self.assertIs(bookkeeping_req_to_token(pool), pool.req_to_token_host)
        self.assertEqual(allocator.index_device, torch.device("cpu"))

        params = CacheInitParams(
            disable=False,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            sliding_window_size=8,
            tree_slots=tree_slots_of(
                (ComponentType.FULL, ComponentType.SWA), window=8
            ),
        )
        cache = UnifiedRadixCache(params)
        self.assertEqual(resolve_tree_core_backend("rust", params), "python")
        full_init = allocator.full_attn_allocator.available_size()
        swa_init = allocator.swa_attn_allocator.available_size()

        req = Req(
            rid="r1",
            origin_input_text="",
            origin_input_ids=array("q", range(1, 9)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=4),
        )
        req.output_ids = array("q")
        req.extra_key = None
        req.prefix_len = 0
        seq_cpu = torch.tensor([8], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            device="cpu",
            prefix_lens=[0],
            extend_lens=[8],
            extend_num_tokens=8,
            seq_lens=seq_cpu,
            seq_lens_cpu=seq_cpu,
            hisparse_coordinator=None,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            is_dllm=lambda: False,
            maybe_evict_swa=lambda: None,
        )
        ext, req_idx_dev, req_idx_cpu = alloc_for_extend(batch)
        self.assertEqual(len(ext), 8)
        batch.req_pool_indices = req_idx_dev
        batch.req_pool_indices_cpu = req_idx_cpu
        dec = alloc_for_decode_default(batch, token_per_req=1)
        self.assertEqual(len(dec), 1)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = 9
        req.output_ids.append(99)
        req.finished_reason = FINISH_LENGTH(length=1)
        req.refresh_fill_ids()

        self.assertTrue(
            torch.equal(
                pool.req_to_token_host[req.kv.req_pool_idx, :9],
                pool.req_to_token[req.kv.req_pool_idx, :9],
            )
        )
        self.assertTrue(
            torch.equal(
                allocator.full_to_swa_index_mapping,
                allocator._device_full_to_swa,
            )
        )

        cache.checkpoint(req, up_to=9)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, 9)])
        pool.free(req)
        cache.unlock(req.lock)
        req.lock = None
        sub_pool = window_sub_pool_of(allocator)
        cache.evict(
            EvictParams(num_tokens=10**9, window_num_tokens={sub_pool: 10**9})
        )
        self.assertEqual(allocator.full_attn_allocator.available_size(), full_init)
        self.assertEqual(allocator.swa_attn_allocator.available_size(), swa_init)

    def test_swa_rehome_updates_both_mirrors_and_preserves_both_on_staging_error(
        self,
    ) -> None:
        """``rehome_window`` stages device operands before mutating the host
        map, so a staging failure leaves both mirrors unchanged and a normal
        call updates both in one write."""
        allocator, pool = _build_swa_pair()
        use_host_indices(allocator, pool)
        zero, four = torch.tensor([0]), torch.tensor([4])
        kept = allocator.alloc_extend(zero, zero, four, four, torch.tensor([-1]), 4)
        incoming = allocator.alloc_extend(zero, zero, four, four, torch.tensor([-1]), 4)
        donated = allocator.translate_loc_from_full_to_swa(incoming).clone()
        allocator.free_swa(kept)

        host_before = allocator.full_to_swa_index_mapping.clone()
        dev_before = allocator._device_full_to_swa.clone()
        storage = kv_storage_of(pool, allocator)
        with mock.patch.object(
            device_utils,
            "async_h2d_tensor",
            side_effect=RuntimeError("injected staging error"),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected staging error"):
                storage.rehome_window("swa", kept, incoming)
        self.assertTrue(torch.equal(allocator.full_to_swa_index_mapping, host_before))
        self.assertTrue(torch.equal(allocator._device_full_to_swa, dev_before))

        returned = storage.rehome_window("swa", kept, incoming)
        self.assertEqual(returned.tolist(), donated.tolist())
        self.assertEqual(
            allocator.full_to_swa_index_mapping[kept].tolist(), donated.tolist()
        )
        self.assertEqual(
            allocator._device_full_to_swa[kept].tolist(), donated.tolist()
        )
        self.assertEqual(
            allocator.full_to_swa_index_mapping[incoming].tolist(), [0, 0, 0, 0]
        )
        self.assertEqual(
            allocator._device_full_to_swa[incoming].tolist(), [0, 0, 0, 0]
        )

    def test_rejects_unsupported_page_size_used_pool_and_spec_decode(self) -> None:
        allocator, pool = _build_swa_pair(page_size=1)
        with self.assertRaises(ValueError):
            use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIsNone(pool.req_to_token_host)

        allocator, pool = _build_swa_pair(page_size=4)
        pool.alloc_rows(1)
        with self.assertRaises(RuntimeError):
            use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIsNone(pool.req_to_token_host)

        allocator, pool = _build_swa_pair(page_size=4)
        use_host_indices(allocator, pool)
        z = torch.tensor([0], dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "speculative decoding"):
            alloc_for_spec_decode(
                None,
                pool,
                reqs=[],
                req_pool_indices=z,
                cur_kv_lens=z,
                cur_kv_lens_cpu=z,
                nxt_kv_lens=z,
                nxt_kv_lens_cpu=z,
                num_needed_tokens=0,
            )

    def test_mixed_decode_unilateral_exhaustion_keeps_continuation_page(
        self,
    ) -> None:
        """When one pool runs out during a mixed boundary + in-page decode,
        rollback returns only newly opened pages and leaves live continuation
        pages owned."""
        allocator, pool = _build_swa_pair(page_size=4, kv_size=16)
        use_host_indices(allocator, pool)
        # Req 0 sits mid-page (len 2); req 1 sits at page boundary (len 4).
        p0 = torch.tensor([0, 0], dtype=torch.int64)
        s0 = torch.tensor([2, 4], dtype=torch.int64)
        ext = allocator.alloc_extend(p0, p0, s0, s0, torch.tensor([-1, -1]), 6)
        last_loc = torch.tensor([ext[1], ext[5]], dtype=torch.int64)
        # Exhaust remaining SWA pages while Full still has free pages.
        remaining_swa = allocator.swa_attn_allocator.available_size()
        allocator.swa_attn_allocator.alloc(remaining_swa)
        full_before = allocator.full_attn_allocator.available_size()
        swa_before = allocator.swa_attn_allocator.available_size()

        next_lens = torch.tensor([3, 5], dtype=torch.int64)
        out = allocator.alloc_decode(next_lens, next_lens, last_loc)
        self.assertIsNone(out)
        self.assertEqual(allocator.full_attn_allocator.available_size(), full_before)
        self.assertEqual(allocator.swa_attn_allocator.available_size(), swa_before)


if __name__ == "__main__":
    unittest.main()
