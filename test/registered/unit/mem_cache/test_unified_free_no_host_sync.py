# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The unified allocator free path must not sync the host.

Two syncs are guarded. A tombstone written as ``t[idx] = -1`` makes torch
materialise the scalar as a CPU tensor and copy it H2D, which BLOCKS the host
until the stream drains. And `torch.unique`, recovering distinct PAGE ids from
freed TOKEN ids, has a data-dependent output shape and so must D2H the count;
`free_segment` instead takes stride slices off the caller's `start_pos`, a
page's tokens sitting consecutively in the kv row.

Mirrors `test_paged_free_segment.py`, which pins the same properties for
`PagedTokenToKVPoolAllocator`.
"""

import unittest
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc import band as mea
from sglang.srt.mem_cache.kv.alloc import chain
from sglang.srt.mem_cache.kv.decl import WindowLifetime
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.token_demand import token_demand
from sglang.test.unified_allocator_fixtures import (
    FakeKVCache,
    arena_of,
    build_paged_band_pair,
    build_window_chain,
    stand_in_views,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")

PAGE_SIZE = 8


def _paged_allocator(lazy: bool):
    """A real paged `Band`."""
    _pool, full, _swa, _fkv, _skv = build_paged_band_pair(page_size=PAGE_SIZE)
    full.lazy_compaction = lazy
    return full


_aten = torch.ops.aten

# Output shape depends on tensor values: on CUDA each one copies a count to the
# host and blocks it until the stream drains.
_SHAPE_SYNC_OPS = {
    _aten.nonzero.default,
    _aten.masked_select.default,
    _aten._local_scalar_dense.default,
    _aten._unique2.default,
    _aten.unique_dim.default,
    _aten.unique_consecutive.default,
}
_INDEX_OPS = {_aten.index.Tensor, _aten.index_put.default, _aten.index_put_.default}


class _ShapeSyncRecorder(TorchDispatchMode):
    """Records every host-syncing op a call dispatches. A boolean-mask index is
    one: its `nonzero` runs inside the index kernel, below this mode."""

    def __init__(self):
        super().__init__()
        self.hits = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _SHAPE_SYNC_OPS or (
            func in _INDEX_OPS
            and any(i is not None and i.dtype == torch.bool for i in args[1])
        ):
            self.hits.append(str(func))
        return func(*args, **kwargs)


# --------------------------------------------------------------------------
# 1. tombstone scatters
# --------------------------------------------------------------------------


# Methods that MUST tombstone through index_fill_; hand-listed because "writes
# a tombstone" is a per-method design fact a scan cannot infer.


# --------------------------------------------------------------------------
# 2. free_segment: stride page extraction instead of torch.unique
# --------------------------------------------------------------------------


class TestFreeSegment(unittest.TestCase):
    """Mirrors `test_paged_free_segment.TestFreeSegment`."""

    def test_matches_unique_over_tail_alignments(self):
        for num_tokens in (1, PAGE_SIZE, PAGE_SIZE + 1, 3 * PAGE_SIZE - 1):
            for start in range(0, num_tokens, PAGE_SIZE):
                for end in (start + 1, num_tokens):
                    if end <= start:
                        continue
                    alloc = _paged_allocator(lazy=True)
                    row = alloc.alloc(3 * PAGE_SIZE)
                    seg = row[start:end]
                    expected = torch.unique(seg // PAGE_SIZE)
                    alloc.free_segment(seg, start_pos=start)
                    freed = torch.sort(alloc._free_phys_pages)[0]
                    with self.subTest(n=num_tokens, start=start, end=end):
                        # v2p is identity-ish here, so freed physical pages map
                        # 1:1 onto the expected virtual pages.
                        self.assertEqual(freed.numel(), expected.numel())


class TestFreeGroupKeepsPositions(unittest.TestCase):
    """Mirrors `test_paged_free_segment.test_group_defers_until_group_end`.

    Bug regression: a free group must buffer page REPRESENTATIVES, not raw
    tokens -- concatenating raw tokens loses the page structure and sends
    `free_group_end` back to `torch.unique`.
    """

    def test_group_defers_until_group_end(self):
        alloc = _paged_allocator(lazy=True)
        row = alloc.alloc(2 * PAGE_SIZE)
        before = alloc._free_phys_pages.numel()
        alloc.free_group_begin()
        alloc.free_segment(row, start_pos=0)
        self.assertEqual(
            alloc._free_phys_pages.numel(), before, "must defer inside the group"
        )
        alloc.free_group_end()
        self.assertEqual(alloc._free_phys_pages.numel(), before + 2)

    def test_group_end_does_not_sync(self):
        alloc = _paged_allocator(lazy=True)
        row = alloc.alloc(3 * PAGE_SIZE)
        alloc.free_group_begin()
        alloc.free_segment(row[:PAGE_SIZE], start_pos=0)
        alloc.free_segment(row[PAGE_SIZE : 2 * PAGE_SIZE + 3], start_pos=PAGE_SIZE)
        with mock.patch.object(
            torch, "unique", side_effect=AssertionError("sync path taken")
        ):
            alloc.free_group_end()
        self.assertGreater(alloc._free_phys_pages.numel(), 0)

    def test_positionless_group_still_uses_the_unique_path(self):
        """Plain `free()` carries no position to keep, so it must still take
        the syncing dedup -- correctness over speed."""
        alloc = _paged_allocator(lazy=True)
        row = alloc.alloc(2 * PAGE_SIZE)
        alloc.free_group_begin()
        alloc.free(row)
        with self.assertRaises(AssertionError):
            with mock.patch.object(
                torch, "unique", side_effect=AssertionError("expected")
            ):
                alloc.free_group_end()


class TestEveryUnifiedAllocatorOverridesFreeSegment(unittest.TestCase):
    """Completeness guard: the base `free_segment` DISCARDS `start_pos` and
    calls plain `free`, so an allocator that inherits it sends every segment
    free into the syncing dedup -- silently, with no error and no wrong answer.
    """

    def test_all_overridden(self):
        for cls in (
            mea.Band,
            chain.ChainAllocator,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertIsNot(
                    cls.free_segment,
                    BaseTokenToKVPoolAllocator.free_segment,
                    msg=(
                        f"{cls.__name__} inherits the base `free_segment`, which "
                        f"discards `start_pos` -- every segment free will take the "
                        f"host-syncing dedup."
                    ),
                )

    def test_composites_buffer_reps_not_tokens_in_a_group(self):
        """Every allocator that can receive a segment free needs the group
        buffer, or `free_segment` raises inside a group."""
        for cls in (
            mea.Band,
            chain.ChainAllocator,
        ):
            with self.subTest(cls=cls.__name__):
                alloc = object.__new__(cls)
                alloc.free_group = None
                alloc.free_group_begin()
                self.assertEqual(alloc.free_page_reps_group, [])


class TestIndependentWindowFree(unittest.TestCase):
    def test_request_cleanup_and_grouped_free_keep_fixed_shapes(self):
        """Unequal window cursors must not force a device count read during cleanup."""
        from kv.test_declared_parts import _build

        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.layout.fused_draft import (
            DenseDraftRegion,
            FusedDraftPlacement,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.addCleanup(reset_context)
        for cursors in ((0, 0), (16, 24), (24, 16)):
            for grouped in (False, True):
                with self.subTest(cursors=cursors, grouped=grouped):
                    placement = FusedDraftPlacement.from_counts(
                        counts={"draft_swa": [1]},
                        regions={
                            "draft_swa": DenseDraftRegion(
                                lane_num=1,
                                head_num=1,
                                head_dim=8,
                                store_dtype=torch.bfloat16,
                            )
                        },
                        lifetimes={"draft_swa": WindowLifetime(window=8)},
                    )
                    storage, _, _ = _build(fused_draft=placement, lazy_compaction=True)
                    a = storage.allocator
                    cache = UnifiedRadixCache(
                        CacheInitParams(
                            disable=False,
                            req_to_token_pool=storage.requests,
                            token_to_kv_pool_allocator=a,
                            page_size=4,
                            sliding_window_size=16,
                            tree_slots=storage.tree_slots(),
                            tree_core_backend="python",
                        )
                    )
                    ids = a.alloc(32)
                    kv = ReqKvInfo(req_pool_idx=0, window_evict_floor=8)
                    storage.requests.req_to_token[0, :32] = ids
                    for name, end in zip(("window_16", "draft_swa"), cursors):
                        # Every window frees from the request's shield up.
                        start = 8 if end else 0
                        a.free_window_segment(name, ids[start:end], start_pos=start)
                        kv.set_evicted_seqlen(name, end)
                    recorder = _ShapeSyncRecorder()
                    with (
                        envs.SGLANG_INVARIANT_CHECK.override(
                            int(InvariantCheckLevel.OFF)
                        ),
                        recorder,
                    ):
                        if grouped:
                            a.free_group_begin()
                        if cursors == (0, 0):
                            a.free_segment(ids, start_pos=0)
                        else:
                            cache.free_kv_row(kv, [(0, 32)])
                        if grouped:
                            a.free_group_end()
                    self.assertEqual(recorder.hits, [])
                    self.assertEqual(storage.accounting_violations(), [])
                    self.assertTrue(all(b.allocated_count() == 0 for b in a.bands))

    def test_overlap_frees_only_each_windows_unadopted_segments(self):
        """Recovering one window must preserve its payload without filtering GPU IDs."""
        from array import array

        from kv.test_declared_parts import _build

        from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.layout.fused_draft import (
            DenseDraftRegion,
            FusedDraftPlacement,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.cache_action import (
            FreeComponentDeviceSlot,
            FreeDeviceKV,
            FreeDeviceKVFullOnly,
        )
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.addCleanup(reset_context)
        placement = FusedDraftPlacement.from_counts(
            counts={"draft_swa": [1]},
            regions={
                "draft_swa": DenseDraftRegion(
                    lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
                )
            },
            lifetimes={"draft_swa": WindowLifetime(window=8)},
        )
        storage, _, _ = _build(fused_draft=placement, lazy_compaction=True)
        a = storage.allocator
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=a,
                page_size=4,
                sliding_window_size=16,
                tree_slots=storage.tree_slots(),
                tree_core_backend="python",
            )
        )
        recorder = _ShapeSyncRecorder()
        apply = cache._apply_cache_action

        def tracked(action):
            if isinstance(
                action, (FreeDeviceKV, FreeDeviceKVFullOnly, FreeComponentDeviceSlot)
            ):
                with recorder:
                    apply(action)
            else:
                apply(action)

        with (
            envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.OFF)),
            mock.patch.object(cache, "_apply_cache_action", side_effect=tracked),
        ):
            for primary, auxiliary in ((48, 40), (32, 16)):
                ids = a.alloc(64)
                a.free_window_segment("window_16", ids[:primary], start_pos=0)
                a.free_window_segment("draft_swa", ids[:auxiliary], start_pos=0)
                cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", range(64))),
                        value=ids,
                        component_evicted_seqlens={
                            ComponentType.of("WINDOW_16"): primary,
                            ComponentType.of("DRAFT_SWA"): auxiliary,
                        },
                    )
                )
            self.assertEqual(recorder.hits, [])
            self.assertEqual(
                {b.sub_pool_name: b.allocated_count() for b in a.bands},
                {"full": 64, "window_16": 32, "draft_swa": 48},
            )
            cache.evict(
                EvictParams(
                    num_tokens=64,
                    window_num_tokens={"window_16": 64, "draft_swa": 64},
                )
            )
        self.assertEqual(recorder.hits, [])
        self.assertEqual(storage.accounting_violations(), [])
        self.assertTrue(all(b.allocated_count() == 0 for b in a.bands))


class TestUnifiedSwaFullSideGroup(unittest.TestCase):
    """`free_full` inside a free group must defer and land at `free_group_end`;
    the composite carries that pile itself, not through the SWA parent's hooks."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_allocation_reclaim_flushes_full_only_segment_frees(self):
        """FULL-only queued pages already satisfy this allocation. Ignoring
        their queue makes two-pool reclaim report insufficient capacity."""
        _arena, alloc, _kvcache = build_window_chain(
            n_full_slots=64, n_swa_slots=32, full_layer_num=2, swa_layer_num=4
        )
        indices = alloc.alloc(8)
        alloc.free_swa(indices)
        before = alloc.full_available_size()
        alloc.free_group_begin()
        self.addCleanup(alloc.free_group_end)
        alloc.free_full_segment(indices, start_pos=0)
        self.assertEqual(alloc.full_available_size(), before)
        cache = mock.Mock()
        cache.supports_prefix_sharing.return_value = True
        cache.full_evictable_size.return_value = 0
        cache.window_evictable_size.return_value = 0
        cache.evict_for_alloc.side_effect = AssertionError("no tree eviction needed")

        alloc.flush_deferred_full_frees()
        self.assertTrue(
            cache.reclaim(alloc.page_demands(token_demand(alloc, before + 4, 0)))
        )
        self.assertEqual(alloc.full_available_size(), before + 8)

    def test_full_only_frees_defer_until_group_end(self):
        _arena, alloc, _kvcache = build_window_chain(
            n_full_slots=64, n_swa_slots=32, full_layer_num=2, swa_layer_num=4
        )
        idx = alloc.alloc(8)
        alloc.free_swa(idx)
        before = alloc.full_available_size()

        alloc.free_group_begin()
        alloc.free_full(idx[:4])
        alloc.free_full_segment(idx[4:], start_pos=4)
        self.assertEqual(alloc.full_available_size(), before)
        alloc.free_group_end()
        self.assertEqual(alloc.full_available_size(), before + 8)


class TestFreeSwaWindowRatchetNoHostSync(CustomTestCase):
    """The per-decode-step SWA window ratchet frees a CONTIGUOUS row slice with
    host-int, page-aligned bounds, so `free_swa_segment` must reach the
    swa side with caller-derived page ids: no `torch.unique` and no stale-slot
    `.item()` on the per-step path.
    """

    PS = 4

    def _swa_composite(self, lazy=True, ps=None):
        from test_multi_ended_allocator import _make_mha_sub_pool

        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()

        full = _make_mha_sub_pool("full", "up", layer_num=4)
        swa = _make_mha_sub_pool("swa", "down", layer_num=2)
        total = 64 * full.layout.entry_bytes + 64 * swa.layout.entry_bytes
        pool = arena_of(
            [full, swa],
            total_bytes=total,
            device="cpu",
            enable_memory_saver=False,
            page_size=ps or self.PS,
        )

        class _KV:
            def __init__(self, p):
                self.full_kv_pool = FakeKVCache(p, "full")
                self.swa_kv_pool = FakeKVCache(p, "swa")

            def attach_allocators(self, **kwargs):
                pass

        return chain.ChainAllocator(
            roles=chain.ChainRoles(owner="full", window="swa"),
            arena=pool,
            kvcache=_KV(pool),
            views=stand_in_views(
                chain.ChainRoles(owner="full", window="swa"), _KV(pool)
            ),
            device="cpu",
            full_max_total_num_tokens=64,
            swa_max_total_num_tokens=64,
            page_size=ps or self.PS,
            need_sort=False,
            forward_stream=None,
            lazy_compaction=lazy,
        )

    def test_ratchet_shape_free_swa_never_syncs(self):
        """Aligned bounds, which the ratchet guarantees at ps > 1."""
        alloc = self._swa_composite(lazy=True)
        v = alloc.alloc(8 * self.PS)
        self.assertIsNotNone(v)
        with (
            mock.patch.object(
                torch, "unique", side_effect=AssertionError("unique = host sync")
            ),
            mock.patch.object(
                torch.Tensor, "item", side_effect=AssertionError("item = host sync")
            ),
        ):
            alloc.free_swa_segment(v[: 4 * self.PS], start_pos=0)
            alloc.free_swa_segment(v[4 * self.PS :], start_pos=4 * self.PS)

    def test_full_only_segment_free_never_syncs(self):
        """Request-finish shape: the swa side is already tombstoned, so the
        full side must free by page reps rather than `free_full`'s dedup."""
        alloc = self._swa_composite(lazy=True)
        v = alloc.alloc(8 * self.PS)
        alloc.free_swa_segment(v, start_pos=0)
        before = alloc.full_available_size()
        with (
            mock.patch.object(
                torch, "unique", side_effect=AssertionError("unique = host sync")
            ),
            mock.patch.object(
                torch.Tensor, "item", side_effect=AssertionError("item = host sync")
            ),
        ):
            alloc.free_full_segment(v[: 4 * self.PS], start_pos=0)
            alloc.free_full_segment(v[4 * self.PS :], start_pos=4 * self.PS)
        self.assertEqual(alloc.full_available_size(), before + 8 * self.PS)

    def test_unaligned_start_pos_is_rejected(self):
        """A mid-page start must fail loudly, not release the head page whole."""
        alloc = self._swa_composite(lazy=True)
        v = alloc.alloc(8 * self.PS)
        with self.assertRaises(AssertionError):
            alloc.free_swa_segment(v[1 : 5 * self.PS], start_pos=1)

    def test_start_pos_path_matches_the_fallback_end_state(self):
        """Derived property: the stride-rep path and the dedup fallback leave
        identical v2p tombstones and capacity."""
        for lazy in (True,):
            with self.subTest(lazy=lazy):
                a1 = self._swa_composite(lazy=lazy)
                a2 = self._swa_composite(lazy=lazy)
                v1 = a1.alloc(6 * self.PS)
                v2 = a2.alloc(6 * self.PS)
                self.assertTrue(torch.equal(v1, v2))
                a1.free_swa_segment(v1[: 4 * self.PS], start_pos=0)
                a2.free_swa(v2[: 4 * self.PS])  # fallback (radix shape)
                self.assertTrue(
                    torch.equal(
                        a1.swa_attn_allocator.ids.virtual_to_physical,
                        a2.swa_attn_allocator.ids.virtual_to_physical,
                    )
                )
                self.assertEqual(a1.available_size(), a2.available_size())
                self.assertEqual(a1.swa_available_size(), a2.swa_available_size())

    def test_segment_frees_dispatch_no_data_dependent_shape(self):
        """Bug regression: the ratchet, a request's release and a tree eviction
        must not filter by liveness on the device; a boolean-mask index blocks
        the scheduler on the in-flight forward at every prefill."""
        recorder = _ShapeSyncRecorder()
        with recorder:
            torch.arange(4)[torch.arange(4) > 1]
        self.assertEqual(len(recorder.hits), 1, "the recorder went blind")
        for ps in (1, self.PS):
            with self.subTest(page_size=ps):
                alloc = self._swa_composite(lazy=True, ps=ps)
                full_before = alloc.full_available_size()
                swa_before = alloc.swa_available_size()
                v = alloc.alloc(8 * ps)
                recorder = _ShapeSyncRecorder()
                with recorder:
                    alloc.free_swa_segment(v[: 2 * ps], start_pos=0)
                    alloc.free_group_begin()
                    alloc.free_full_segment(v[: 2 * ps], start_pos=0)
                    alloc.free_segment(v[2 * ps : 5 * ps], start_pos=2 * ps)
                    alloc.free_group_end()
                    alloc.free_segment(v[5 * ps :], start_pos=5 * ps)
                self.assertEqual(recorder.hits, [])
                self.assertEqual(alloc.full_available_size(), full_before)
                self.assertEqual(alloc.swa_available_size(), swa_before)

    def test_a_double_ratchet_is_reported(self):
        """A segment free trusts its caller that the swa pages are bound (the
        ratchet's cursor only moves up); a second free must be loud under
        strict checks, not corrupt the swa hole list."""
        alloc = self._swa_composite(lazy=True)
        v = alloc.alloc(4 * self.PS)
        alloc.free_swa_segment(v, start_pos=0)
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
            with self.assertRaises(RuntimeError):
                alloc.free_swa_segment(v, start_pos=0)

    def test_a_full_only_free_of_a_bound_swa_page_is_reported(self):
        """`free_full_segment` releases the full side only; a swa page still
        bound under it would leak, so the caller wanted `free_segment`."""
        alloc = self._swa_composite(lazy=True)
        v = alloc.alloc(4 * self.PS)
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
            with self.assertRaises(RuntimeError):
                alloc.free_full_segment(v, start_pos=0)


@unittest.skipUnless(
    torch.cuda.is_available(), "the fused tombstone is a Triton kernel"
)
class TestFusedTombstoneWritesBothTables(unittest.TestCase):
    """On CPU the `free_unbind_inplace` launcher takes its pure-torch reference
    path, so nothing else in the suite runs the kernel that does the tombstoning.
    """

    def test_matches_the_reference_over_randomized_bindings(self):
        from sglang.kernels.ops.memory.virtual_slot import (
            bind_inplace,
            free_unbind_inplace,
        )

        g = torch.Generator(device="cuda").manual_seed(11)
        for trial in range(20):
            n_pages = int(torch.randint(4, 400, (1,), generator=g, device="cuda"))
            n_free = int(
                torch.randint(1, n_pages + 1, (1,), generator=g, device="cuda")
            )
            phys = torch.randperm(n_pages, device="cuda", generator=g).to(torch.int64)
            virt = torch.randperm(n_pages, device="cuda", generator=g).to(torch.int64)
            v2p = torch.full((n_pages,), -1, dtype=torch.int64, device="cuda")
            p2v = torch.full((n_pages,), -1, dtype=torch.int64, device="cuda")
            bind_inplace(virt, phys, v2p, p2v)
            self.assertTrue(torch.equal(v2p[virt], phys), f"bind trial {trial}")
            self.assertTrue(torch.equal(p2v[phys], virt), f"bind trial {trial}")

            freed_v = virt[:n_free]
            want_p = v2p[freed_v].clone()
            got_p = free_unbind_inplace(freed_v, v2p, p2v)

            self.assertTrue(torch.equal(got_p, want_p), f"freed pages, trial {trial}")
            self.assertTrue(
                torch.all(v2p[freed_v] == -1), f"v2p not tombstoned, trial {trial}"
            )
            self.assertTrue(
                torch.all(p2v[want_p] == -1), f"p2v not tombstoned, trial {trial}"
            )
            live_v = virt[n_free:]
            self.assertTrue(
                torch.equal(v2p[live_v], phys[n_free:]),
                f"a live binding was disturbed, trial {trial}",
            )


def _end_and_float_bands(device):
    """A state | float | end arena; returns its end `Band` and its `FloatBand`."""
    from test_multi_ended_allocator import _make_mamba_spec, _make_mha_sub_pool

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    state = _make_mamba_spec("state", "up")
    swa, full = _make_mha_sub_pool("swa", "float"), _make_mha_sub_pool("full", "down")
    arena = arena_of(
        [state, swa, full],
        total_bytes=16
        * (state.entry_bytes() + swa.layout.entry_bytes + full.layout.entry_bytes),
        device=device,
    )
    state, flt, end = (
        (mea.FloatBand if name == "swa" else mea.Band)(
            arena=arena, sub_pool_name=name, device=device, is_id_owner=True
        )
        for name in ("state", "swa", "full")
    )
    state.bind_high_peer(flt)
    flt.bind_low_peer(state)
    flt.bind_high_peer(end)
    end.bind_low_peer(flt)
    return {"end": end, "float": flt}


def _free_an_unbound_page(device, band_kind, case):
    """Free a page twice, or one never allocated, through one band."""
    band = _end_and_float_bands(device)[band_kind]
    if case == "double free":
        pages = band.alloc(4)
        band.free(pages)
    else:
        pages = torch.tensor([3], dtype=torch.int64, device=device)
    band.free(pages)


_UNBOUND_FREE_CASES = [
    (band_kind, case, level)
    for band_kind in ("end", "float")
    for case in ("double free", "never allocated")
    for level in (InvariantCheckLevel.WARN, InvariantCheckLevel.STRICT)
]


class TestFreeOfAnUnboundPage(CustomTestCase):
    """A double free, or a free of a page never allocated, reads physical page -1:
    the tombstone skips it, and the invariant check reports the free."""

    def test_the_tombstone_skips_an_unbound_page(self):
        from sglang.kernels.ops.memory.virtual_slot import free_unbind_inplace

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                # Guard rows on both sides of p2v catch a write outside it.
                guarded = torch.arange(10, 20, dtype=torch.int64, device=device)
                p2v = guarded[1:-1]
                v2p = torch.full((8,), -1, dtype=torch.int64, device=device)
                v2p[2], p2v[5] = 5, 2
                want = guarded.clone()
                want[1 + 5] = -1
                freed = torch.tensor([2, 3], dtype=torch.int64, device=device)
                out = free_unbind_inplace(freed, v2p, p2v)
                self.assertEqual(out.tolist(), [5, -1])
                self.assertEqual(guarded.tolist(), want.tolist())
                self.assertTrue(torch.all(v2p == -1))

    def test_a_free_of_an_unbound_page_is_reported(self):
        for band_kind, case, level in _UNBOUND_FREE_CASES:
            with self.subTest(band=band_kind, case=case, level=level.name):
                with envs.SGLANG_INVARIANT_CHECK.override(int(level)):
                    with self.assertRaisesRegex(
                        RuntimeError, r"\[band\.free_of_bound_page\]"
                    ):
                        _free_an_unbound_page("cpu", band_kind, case)

    def test_a_free_of_reallocated_pages_is_not_reported(self):
        """Freeing pages whose virtual ids were freed and reallocated is no
        double free."""
        for band_kind in ("end", "float"):
            for level in (InvariantCheckLevel.WARN, InvariantCheckLevel.STRICT):
                with (
                    self.subTest(band=band_kind, level=level.name),
                    envs.SGLANG_INVARIANT_CHECK.override(int(level)),
                ):
                    band = _end_and_float_bands("cpu")[band_kind]
                    # Take every virtual id, so the reallocation reuses the freed ones.
                    size = band.free_virtual_ids.numel() * band.page_size
                    pages = band.alloc(size)
                    band.free(pages)
                    again = band.alloc(size)
                    self.assertEqual(again.tolist(), pages.tolist())
                    band.free(again)


if __name__ == "__main__":
    unittest.main()
