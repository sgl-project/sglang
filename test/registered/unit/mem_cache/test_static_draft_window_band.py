"""A window band beside the static sliding-window pool.

The SWA allocator can keep further window pools ("bands") next to its
sliding-window one: every token it hands out takes a row in each band too,
each band keeps its own full -> band mapping and frees by its own cursor, and
the static storage routes a band's tree slot, ids and frees by its name. In the
prefix tree a band's slot never gates a match; it reports a floor instead, the
first matched position whose band rows are live, and the lock refreshes it.
"""

import contextlib
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import free_kv_row, lock_matched_prefix
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.components import EvictLayer
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BaseEvictionResult,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_BAND = "window_40"
_TARGET_WINDOW = 8
_BAND_REACH = 40
_FULL_SIZE = 64
_SWA_SIZE = 32
_BAND_SIZE = 48
_CHUNK = 64


def _build(*, window_bands=None, full=_FULL_SIZE, swa=_SWA_SIZE, page_size=1):
    device = "cpu"
    req_to_token_pool = ReqToTokenPool(
        size=4, row_width=64, device=device, enable_memory_saver=False
    )
    kv_pool = SWAKVPool(
        size=full,
        size_swa=swa,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        device=device,
    )
    allocator = SWATokenToKVPoolAllocator(
        size=full,
        size_swa=swa,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=device,
        kvcache=kv_pool,
        need_sort=False,
        req_to_token_pool=req_to_token_pool,
        window_bands=window_bands,
    )
    return allocator, req_to_token_pool, kv_pool


def _build_banded(band_size=_BAND_SIZE):
    return _build(window_bands={_BAND: band_size})


def _storage(allocator, req_to_token_pool):
    storage = kv_storage_of(
        req_to_token_pool,
        allocator,
        shape=StaticPoolShape(
            has_window=True,
            has_state=False,
            token_capacity=_FULL_SIZE,
            full_tokens_per_layer=_FULL_SIZE,
            swa_tokens_per_layer=_SWA_SIZE,
            window=_TARGET_WINDOW,
            chunk_tokens=_CHUNK,
        ),
    )
    storage.bind_window_retention(_TARGET_WINDOW, {_BAND: _BAND_REACH})
    return storage


def _sizes(allocator):
    return (
        allocator.full_available_size(),
        allocator.swa_available_size(),
        allocator.window_available_size(_BAND),
    )


def _band_rows(allocator, ids):
    return allocator.full_to_window_index_mapping[_BAND][ids]


def _swa_rows(allocator, ids):
    return allocator.full_to_swa_index_mapping[ids]


class TestBandAllocator(CustomTestCase):
    def test_every_token_takes_a_peer_in_every_window_pool(self):
        allocator, _, _ = _build_banded()
        ids = allocator.alloc(5)

        swa, band = _swa_rows(allocator, ids), _band_rows(allocator, ids)
        self.assertTrue(bool((swa > 0).all()))
        self.assertTrue(bool((band > 0).all()))
        self.assertEqual(torch.unique(band).numel(), 5)
        self.assertEqual(
            _sizes(allocator), (_FULL_SIZE - 5, _SWA_SIZE - 5, _BAND_SIZE - 5)
        )

    def test_available_size_is_the_smallest_pool(self):
        allocator, _, _ = _build_banded(band_size=10)
        self.assertEqual(allocator.available_size(), 10)

        self.assertIsNone(allocator.alloc(11))
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, 10))

        ids = allocator.alloc(10)
        self.assertEqual(ids.numel(), 10)
        self.assertEqual(allocator.available_size(), 0)

    def test_free_round_trips_every_pool(self):
        allocator, _, _ = _build_banded()
        ids = allocator.alloc(7)
        allocator.free(ids)

        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))
        self.assertTrue(bool((_swa_rows(allocator, ids) == 0).all()))
        self.assertTrue(bool((_band_rows(allocator, ids) == 0).all()))

        ids = allocator.alloc(7)
        allocator.free_segment(ids, start_pos=0)
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))

    def test_free_group_defers_the_band_release(self):
        allocator, _, _ = _build_banded()
        ids = allocator.alloc(4)
        allocator.free_group_begin()
        allocator.free(ids)
        # The mapping is cleared at once; the rows wait for the group's end.
        self.assertTrue(bool((_band_rows(allocator, ids) == 0).all()))
        self.assertEqual(allocator.window_available_size(_BAND), _BAND_SIZE - 4)
        allocator.free_group_end()
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))

    def test_each_window_frees_by_its_own_cursor(self):
        """Band rows go back below the band's cursor and target rows below the
        target's; freeing each window's live part and then the full side gives
        every pool back exactly."""
        allocator, req_to_token_pool, _ = _build_banded()
        storage = _storage(allocator, req_to_token_pool)
        seq_len, band_window = 30, 16
        ids = allocator.alloc(seq_len)
        req_to_token_pool.req_to_token[0, :seq_len] = ids.to(torch.int32)
        req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=0))

        storage.advance(req, seq_len, window=_TARGET_WINDOW, window_sub_pool="swa")
        storage.advance(req, seq_len, window=band_window, window_sub_pool=_BAND)

        swa_cursor = seq_len - _TARGET_WINDOW
        band_cursor = seq_len - band_window
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), swa_cursor)
        self.assertEqual(req.kv.get_evicted_seqlen(_BAND), band_cursor)
        swa, band = _swa_rows(allocator, ids), _band_rows(allocator, ids)
        self.assertTrue(bool((swa[:swa_cursor] == 0).all()))
        self.assertTrue(bool((swa[swa_cursor:] > 0).all()))
        self.assertTrue(bool((band[:band_cursor] == 0).all()))
        self.assertTrue(bool((band[band_cursor:] > 0).all()))
        self.assertEqual(
            _sizes(allocator),
            (
                _FULL_SIZE - seq_len,
                _SWA_SIZE - _TARGET_WINDOW,
                _BAND_SIZE - band_window,
            ),
        )

        allocator.free_swa_segment(ids[swa_cursor:], start_pos=swa_cursor)
        allocator.free_window_segment(_BAND, ids[band_cursor:], start_pos=band_cursor)
        allocator.free_full_segment(ids, start_pos=0)
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))

    def test_target_advance_leaves_the_band_alone(self):
        allocator, req_to_token_pool, _ = _build_banded()
        storage = _storage(allocator, req_to_token_pool)
        ids = allocator.alloc(20)
        req_to_token_pool.req_to_token[0, :20] = ids.to(torch.int32)
        req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=0))

        storage.advance(req, 20, window=_TARGET_WINDOW)

        self.assertEqual(req.kv.get_evicted_seqlen(_BAND), 0)
        self.assertTrue(bool((_band_rows(allocator, ids) > 0).all()))


class TestBandPeerInvariants(CustomTestCase):
    """A band frees what its mapping names, as the sliding-window pool does:
    a band row already gone is flagged, and so is a full free that would
    strand a live band row."""

    def _checked(self, fn):
        """The predicates the frees hand the async assert, as python bools."""
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
            with mock.patch.object(torch, "_assert_async") as assert_async:
                fn()
        return [bool(call.args[0]) for call in assert_async.call_args_list]

    def test_band_free_flags_a_row_already_gone(self):
        allocator, _, _ = _build_banded()
        live = allocator.alloc(4)
        gone = allocator.alloc(4)
        allocator.free_window_segment(_BAND, gone, start_pos=0)

        self.assertEqual(
            self._checked(
                lambda: allocator.free_window_segment(_BAND, live, start_pos=0)
            ),
            [True],
        )
        self.assertEqual(
            self._checked(
                lambda: allocator.free_window_segment(_BAND, gone, start_pos=0)
            ),
            [False],
        )

    def test_full_free_flags_a_live_band_row(self):
        allocator, _, _ = _build_banded()
        ids = allocator.alloc(4)
        allocator.free_swa(ids)

        # The SWA peer is gone; the band's is still live.
        self.assertEqual(self._checked(lambda: allocator.free_full(ids)), [True, False])

        ids = allocator.alloc(4)
        allocator.free_swa(ids)
        allocator.free_window_segment(_BAND, ids, start_pos=0)
        self.assertEqual(self._checked(lambda: allocator.free_full(ids)), [True, True])


class TestBandAllocatorSurface(CustomTestCase):
    def test_window_pools_name_the_band_after_the_target_window(self):
        allocator, _, _ = _build_banded()
        self.assertEqual(allocator.window_pool_names(), ("swa", _BAND))
        self.assertEqual(allocator.target_window_pool(), "swa")
        self.assertEqual(
            KVDemand.same_tokens(allocator, 3).window_tokens, {"swa": 3, _BAND: 3}
        )
        self.assertEqual(
            allocator.window_capacity_and_available(_BAND), (_BAND_SIZE, _BAND_SIZE)
        )
        self.assertEqual(
            allocator.window_capacity_and_available("swa"), (_SWA_SIZE, _SWA_SIZE)
        )

    def test_id_spaces_translate_through_each_mapping(self):
        allocator, _, kv_pool = _build_banded()
        ids = allocator.alloc(6)

        spaces = allocator.id_spaces()
        self.assertEqual(
            set(spaces), {IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW, _BAND}
        )
        self.assertTrue(torch.equal(spaces[_BAND].ids(ids), _band_rows(allocator, ids)))
        self.assertTrue(
            torch.equal(
                spaces[IdSpaceKind.SLIDING_WINDOW].ids(ids), _swa_rows(allocator, ids)
            )
        )

        pool_spaces = kv_pool.id_spaces()
        self.assertEqual(pool_spaces[_BAND].key, (_BAND, id(kv_pool)))
        self.assertTrue(
            torch.equal(pool_spaces[_BAND].ids(ids), _band_rows(allocator, ids))
        )
        # A runner reading the band shares the pool's key.
        self.assertEqual(allocator.window_id_space(_BAND).key, pool_spaces[_BAND].key)
        self.assertTrue(
            torch.equal(
                allocator.translate_loc_from_full_to_window(_BAND, ids),
                _band_rows(allocator, ids),
            )
        )
        # The trailing sentinel maps -1 to -1.
        minus_one = torch.tensor([-1], dtype=torch.int64)
        self.assertEqual(int(spaces[_BAND].ids(minus_one)), -1)

    def test_eviction_names_every_window_pool(self):
        allocator, _, _ = _build_banded(band_size=4)
        tree_cache = mock.Mock()
        tree_cache.supports_prefix_sharing.return_value = True

        allocator.evict_to_free_tokens(tree_cache, 6)
        (demand,), _ = tree_cache.evict_for_alloc.call_args
        self.assertEqual(demand.full_tokens, 6)
        self.assertEqual(demand.window_tokens, {"swa": 6, _BAND: 6})

        tree_cache.reset_mock()
        allocator.evict_to_free_tokens(tree_cache, 4)
        tree_cache.evict_for_alloc.assert_not_called()

    def test_prealloc_reclaims_for_the_short_band(self):
        allocator, _, _ = _build_banded(band_size=4)
        tree_cache = mock.Mock()

        demand = KVDemand(window_tokens={"swa": 6, _BAND: 6})
        shortfall = allocator.reclaim_for_prealloc(tree_cache, demand)
        (evicted,), _ = tree_cache.evict_for_alloc.call_args
        self.assertEqual(evicted.window_tokens, {"swa": 6, _BAND: 6})
        self.assertEqual(
            shortfall, f"{_BAND} eviction insufficient: needed=6, available=4"
        )

        tree_cache.reset_mock()
        fits = KVDemand(window_tokens={"swa": 4, _BAND: 4})
        self.assertIsNone(allocator.reclaim_for_prealloc(tree_cache, fits))
        tree_cache.evict_for_alloc.assert_not_called()

    def test_clear_and_resize_give_every_band_back(self):
        allocator, _, _ = _build_banded()
        ids = allocator.alloc(9)
        allocator.clear()
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))
        self.assertTrue(bool((_band_rows(allocator, ids) == 0).all()))
        self.assertEqual(int(allocator.full_to_window_index_mapping[_BAND][-1]), -1)

        allocator.alloc(9)
        allocator.resize(
            SimpleNamespace(full_max_total_num_tokens=48, swa_max_total_num_tokens=24)
        )
        self.assertEqual(_sizes(allocator), (48, 24, _BAND_SIZE))

    def test_bands_need_page_size_one(self):
        with self.assertRaises(AssertionError):
            _build(window_bands={_BAND: _BAND_SIZE}, page_size=4)

    def test_no_bands_keeps_one_window(self):
        for bands in (None, {}):
            with self.subTest(bands=bands):
                allocator, _, kv_pool = _build(window_bands=bands)
                self.assertEqual(allocator.window_pool_names(), ("swa",))
                self.assertEqual(dict(allocator.window_allocators), {})
                self.assertEqual(
                    set(allocator.id_spaces()),
                    {IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW},
                )
                self.assertEqual(
                    set(kv_pool.id_spaces()),
                    {IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW},
                )
                self.assertEqual(allocator.available_size(), min(_FULL_SIZE, _SWA_SIZE))


class TestBandStorageRouting(CustomTestCase):
    def setUp(self):
        self.allocator, self.req_to_token_pool, _ = _build_banded()
        self.storage = _storage(self.allocator, self.req_to_token_pool)

    def test_tree_slots_carry_the_band_slot(self):
        slots = self.storage.tree_slots()
        self.assertEqual(
            [(s.component, s.family) for s in slots],
            [("FULL", TREE_TOKEN), ("SWA", TREE_WINDOW), (_BAND, TREE_WINDOW)],
        )
        target, band = slots[1], slots[2]
        self.assertEqual(target.window, _TARGET_WINDOW)
        self.assertIsNone(target.gates_prefix_match)
        # Both windows are shorter than the prefill chunk.
        self.assertIs(target.chunk_tails, False)
        self.assertEqual(band.window, _BAND_REACH)
        self.assertIs(band.gates_prefix_match, False)
        self.assertIs(band.chunk_tails, False)
        self.assertEqual(
            self.storage.retained_window_lengths(),
            {"swa": _TARGET_WINDOW, _BAND: _BAND_REACH},
        )

    def test_tree_slots_route_to_their_sub_pools(self):
        storage = self.storage
        self.assertEqual(storage.tree_sub_pool("SWA", family=TREE_WINDOW), "swa")
        self.assertEqual(storage.tree_sub_pool(_BAND, family=TREE_WINDOW), _BAND)
        self.assertEqual(storage.tree_sub_pool("window_8", family=TREE_WINDOW), "swa")
        self.assertEqual(storage.tree_sub_pool("FULL"), "kv")

    def test_window_ids_bind_and_free_by_name(self):
        storage, allocator = self.storage, self.allocator
        ids = allocator.alloc(5)
        swa_before = _swa_rows(allocator, ids).clone()

        self.assertTrue(
            torch.equal(storage.window_ids(_BAND, ids), _band_rows(allocator, ids))
        )
        self.assertTrue(torch.equal(storage.window_ids("swa", ids), swa_before))

        band_rows = storage.window_ids(_BAND, ids)
        storage.free_units(_BAND, ids[:2])
        self.assertTrue(bool((_band_rows(allocator, ids[:2]) == 0).all()))
        self.assertTrue(torch.equal(_swa_rows(allocator, ids), swa_before))
        self.assertEqual(storage.available_units(_BAND), _BAND_SIZE - 3)
        self.assertEqual(storage.available_units("swa"), _SWA_SIZE - 5)

        storage.bind_window(_BAND, ids[:2], band_rows[2:4])
        self.assertTrue(torch.equal(_band_rows(allocator, ids[:2]), band_rows[2:4]))
        self.assertTrue(torch.equal(_swa_rows(allocator, ids), swa_before))

    def test_take_and_release_units_use_the_band(self):
        storage = self.storage
        rows = storage.take_units(_BAND, 3)
        self.assertEqual(storage.available_units(_BAND), _BAND_SIZE - 3)
        self.assertTrue(storage.units_fit(_BAND, _BAND_SIZE - 3))
        self.assertFalse(storage.units_fit(_BAND, _BAND_SIZE - 2))
        storage.release_taken(_BAND, rows)
        self.assertEqual(storage.available_units(_BAND), _BAND_SIZE)
        self.assertEqual(storage.available_units("swa"), _SWA_SIZE)

    def test_rehome_moves_band_rows_only(self):
        storage, allocator = self.storage, self.allocator
        kept = allocator.alloc(3)
        incoming = allocator.alloc(3)
        storage.free_units(_BAND, kept)
        incoming_rows = _band_rows(allocator, incoming).clone()
        swa_kept = _swa_rows(allocator, kept).clone()
        swa_incoming = _swa_rows(allocator, incoming).clone()

        moved = storage.rehome_window(_BAND, kept, incoming)

        self.assertTrue(torch.equal(moved, incoming_rows))
        self.assertTrue(torch.equal(_band_rows(allocator, kept), incoming_rows))
        self.assertTrue(bool((_band_rows(allocator, incoming) == 0).all()))
        self.assertTrue(torch.equal(_swa_rows(allocator, kept), swa_kept))
        self.assertTrue(torch.equal(_swa_rows(allocator, incoming), swa_incoming))

    def test_rehome_onto_the_same_ids_keeps_them(self):
        storage, allocator = self.storage, self.allocator
        ids = allocator.alloc(3)
        rows = _band_rows(allocator, ids).clone()

        self.assertTrue(torch.equal(storage.rehome_window(_BAND, ids, ids), rows))
        self.assertTrue(torch.equal(_band_rows(allocator, ids), rows))

    def test_usage_reports_one_entry_per_band(self):
        self.allocator.alloc(5)
        usage = {u.name: u for u in self.storage.usage()}
        self.assertEqual(list(usage), ["full", "swa", _BAND])
        band = usage[_BAND]
        self.assertEqual(
            (band.metrics, band.label, band.capacity, band.available),
            ("window", _BAND, _BAND_SIZE, _BAND_SIZE - 5),
        )
        self.assertEqual(usage["swa"].available, _SWA_SIZE - 5)

    def test_transfers_and_host_pools_refuse_a_band(self):
        req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=0))
        with self.assertRaisesRegex(NotImplementedError, _BAND):
            self.storage.resume_units(_BAND, req, token_start=0, token_boundary=4)
        with self.assertRaisesRegex(NotImplementedError, _BAND):
            self.storage.host_pool_name(_BAND)


class TestReleaseByWindowCursor(CustomTestCase):
    """A request's row goes back window by window, each window by its own
    cursor, and the full side once."""

    def _running_row(self, *, seq_len=30, band_window=16, protected=0):
        allocator, req_to_token_pool, _ = _build_banded()
        storage = _storage(allocator, req_to_token_pool)
        ids = allocator.alloc(seq_len)
        req_to_token_pool.req_to_token[0, :seq_len] = ids.to(torch.int32)
        req = SimpleNamespace(
            kv=ReqKvInfo(req_pool_idx=0, cache_protected_len=protected)
        )
        storage.advance(req, seq_len, window=_TARGET_WINDOW, window_sub_pool="swa")
        storage.advance(req, seq_len, window=band_window, window_sub_pool=_BAND)
        return allocator, req_to_token_pool, storage, req, ids

    def test_storage_frees_each_window_by_its_cursor(self):
        allocator, _, storage, req, _ = self._running_row()
        storage.free_row(req.kv, [(0, 30)])
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))

    def test_shared_helper_frees_each_window_by_its_cursor(self):
        allocator, req_to_token_pool, _, req, _ = self._running_row()
        free_kv_row(
            allocator,
            req_to_token_pool.req_to_token[0],
            req.kv,
            [(0, 10), (10, 30)],
            page_size=1,
        )
        self.assertEqual(_sizes(allocator), (_FULL_SIZE, _SWA_SIZE, _BAND_SIZE))

    def test_a_tree_owned_prefix_stays(self):
        allocator, _, storage, req, ids = self._running_row(protected=10)
        storage.free_row(req.kv, [(10, 30)])
        # The tree keeps [0, 10) in every pool; the windows had freed their
        # rows from 10 to their cursors (22 and 14) already.
        self.assertEqual(
            _sizes(allocator), (_FULL_SIZE - 10, _SWA_SIZE - 10, _BAND_SIZE - 10)
        )
        self.assertTrue(bool((_band_rows(allocator, ids[:10]) > 0).all()))
        self.assertTrue(bool((_band_rows(allocator, ids[10:]) == 0).all()))

    def test_rehomed_owner_ids_give_back_the_band_rows_they_still_map(self):
        allocator, req_to_token_pool, _ = _build_banded()
        storage = _storage(allocator, req_to_token_pool)
        kept, incoming = allocator.alloc(4), allocator.alloc(4)
        storage.free_units("swa", kept)
        storage.rehome_window("swa", kept, incoming)
        # One band row already moved with its own rehome.
        storage.free_units(_BAND, kept[:1])
        storage.rehome_window(_BAND, kept[:1], incoming[:1])

        storage.release_rehomed_owner_rows(incoming)

        self.assertTrue(bool((_band_rows(allocator, incoming) == 0).all()))
        self.assertEqual(
            _sizes(allocator), (_FULL_SIZE - 4, _SWA_SIZE - 4, _BAND_SIZE - 4)
        )


_TREE_POOL = 128


def _band_tree(*, band_rows=_TREE_POOL, pool=_TREE_POOL):
    """A prefix tree over static pools keeping the target window and a band."""
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    allocator, req_to_token_pool, _ = _build(
        window_bands={_BAND: band_rows}, full=pool, swa=pool
    )
    storage = kv_storage_of(
        req_to_token_pool,
        allocator,
        shape=StaticPoolShape(
            has_window=True,
            has_state=False,
            token_capacity=_TREE_POOL,
            window=_TARGET_WINDOW,
            chunk_tokens=_CHUNK,
        ),
    )
    storage.bind_window_retention(_TARGET_WINDOW, {_BAND: _BAND_REACH})
    params = CacheInitParams(
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        disable=False,
        sliding_window_size=_TARGET_WINDOW,
        tree_slots=storage.tree_slots(),
    )
    with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
        cache = UnifiedRadixCache(params=params)
    return cache, allocator


class TestBandSlotInTheTree(CustomTestCase):
    """Test-plan items 2 (gating) and 6 (floor)."""

    def setUp(self):
        self.cache, self.allocator = _band_tree()
        self.target, self.band = self.cache.window_slots()
        self.assertEqual(self.cache.window_sub_pool_of_slot(self.band), _BAND)

    def _insert(self, *lengths):
        """Insert growing prefixes of one sequence, one node per step."""
        ids = self.allocator.alloc(lengths[-1])
        previous = 0
        for n in lengths:
            self.cache.insert(
                InsertParams(
                    key=RadixKey(array("q", range(n))),
                    value=ids[:n].clone(),
                    prev_prefix_len=previous,
                )
            )
            previous = n
        return lengths[-1]

    def _match(self, n):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", range(n))))
        )

    def _node_ending_at(self, n):
        return self.cache.tree_core.node_by_id(self._match(n).last_device_node)

    def _evict(self, node, slot):
        core = self.cache.tree_core
        result = BaseEvictionResult()
        core._evict_component_and_detach_lru(
            node,
            core.components_by_type[slot],
            result.device_frees,
            result.host_frees,
            result.cache_actions,
            EvictLayer.DEVICE,
            result.tracker,
        )
        self.cache._apply_eviction_result(result)
        self.assertIsNone(node.component_data[slot].value)

    def test_the_band_slot_does_not_gate(self):
        comps = self.cache.tree_core.components_by_type
        self.assertTrue(comps[self.target].gates_prefix_match)
        self.assertFalse(comps[self.target].reports_floor)
        self.assertFalse(comps[self.band].gates_prefix_match)
        self.assertTrue(comps[self.band].reports_floor)

    def test_a_band_tombstone_never_shortens_the_match(self):
        total = self._insert(48)
        self._evict(self._node_ending_at(total), self.band)
        match = self._match(total)
        self.assertEqual(match.device_prefix_len, total)
        self.assertEqual(dict(match.window_floors), {_BAND: total})

    def test_a_short_live_band_run_after_a_tombstone_still_matches(self):
        total = self._insert(24, 48)
        self._evict(self._node_ending_at(24), self.band)
        match = self._match(total)
        # 24 live band tokens, under the band's window of 40.
        self.assertEqual(match.device_prefix_len, total)
        self.assertEqual(dict(match.window_floors), {_BAND: 24})

    def test_the_target_tail_decides_the_prefix(self):
        total = self._insert(24, 48)
        self._evict(self._node_ending_at(total), self.target)
        self.assertLess(self._match(total).device_prefix_len, total)

    def test_floor_is_the_window_back_from_a_live_tail(self):
        total = self._insert(8, 48)
        # The leaf alone holds the band's 40 tokens.
        self.assertEqual(
            dict(self._match(total).window_floors), {_BAND: total - _BAND_REACH}
        )

    def test_floor_reaches_the_root_on_a_short_prefix(self):
        total = self._insert(24)
        self.assertEqual(dict(self._match(total).window_floors), {_BAND: 0})

    def test_the_lock_recomputes_the_floor(self):
        total = self._insert(8, 48)
        match = self._match(total)
        req = SimpleNamespace(
            last_node=match.last_device_node,
            prefix_len=match.device_prefix_len,
            kv=ReqKvInfo(window_floors=dict(match.window_floors)),
            lock=None,
        )
        self.assertEqual(req.kv.window_floors, {_BAND: total - _BAND_REACH})
        # Evicted between the match and the lock.
        self._evict(self._node_ending_at(total), self.band)
        lock_matched_prefix(req, self.cache)
        self.assertEqual(req.kv.window_floors, {_BAND: total})
        self.cache.unlock(req.lock)

    def test_release_frees_every_window_alike(self):
        ids = self.allocator.alloc(20)
        rows = self.cache.req_to_token_pool.req_to_token
        rows[0, :20] = ids.to(torch.int32)
        kv = ReqKvInfo(req_pool_idx=0)
        self.cache.kv_storage().advance(
            SimpleNamespace(kv=kv), 20, window=_TARGET_WINDOW, window_sub_pool="swa"
        )
        self.cache.free_kv_row(kv, [(0, 20)])
        self.assertEqual(
            (
                self.allocator.full_available_size(),
                self.allocator.swa_available_size(),
                self.allocator.window_available_size(_BAND),
            ),
            (_TREE_POOL, _TREE_POOL, _TREE_POOL),
        )

    def test_release_resets_the_floors(self):
        kv = ReqKvInfo(window_floors={_BAND: 3})
        kv.mark_kv_released()
        self.assertEqual(kv.window_floors, {})


class TestBandAdmission(CustomTestCase):
    """Test-plan item 7: each band is admitted against its own rows."""

    def setUp(self):
        self.cache, self.allocator = _band_tree()

    def _budget(self):
        return self.allocator.create_prefill_budget(self.cache)

    def _check(self, budget, extend=32):
        return budget.check_prefill(
            extend_input_len=extend,
            total_tokens=extend + 8,
            max_new_tokens=8,
            input_tokens=extend,
            chunk_limit=64,
        )

    def test_admits_when_every_window_has_room(self):
        budget = self._budget()
        self.assertEqual(budget.bands, ((_BAND, _BAND_REACH),))
        self.assertEqual(self._check(budget), (True, 64))
        self.assertTrue(budget.has_capacity())

    def test_refuses_when_only_the_band_is_short(self):
        # The band's rows go elsewhere; the full and target pools stay empty.
        held = self.allocator.window_allocators[_BAND].alloc(_TREE_POOL - 20)
        budget = self._budget()
        self.assertEqual(budget.remaining_window_tokens, 20)
        self.assertEqual(self._check(budget), (False, None))
        self.allocator.window_allocators[_BAND].free(held)
        self.assertEqual(self._check(self._budget()), (True, 64))

    def test_reserve_charges_the_band(self):
        budget = self._budget()
        budget.reserve(32, 8, chunk_limit=64)
        # min(extend + new, window) + page, the band's window being 40.
        self.assertEqual(budget.band_offsets, {_BAND: 41})
        self.assertEqual(budget.remaining_window_tokens, _TREE_POOL - 41)

    def test_no_bands_admit_as_before(self):
        allocator, req_to_token_pool, _ = _build(full=_TREE_POOL, swa=_TREE_POOL)
        cache = mock.Mock(sliding_window_size=_TARGET_WINDOW)
        cache.window_evictable_size.return_value = 0
        cache.full_evictable_size.return_value = 0
        budget = allocator.create_prefill_budget(cache)
        self.assertEqual(budget.bands, ())
        self.assertEqual(budget.remaining_window_tokens, _TREE_POOL)
        self.assertEqual(self._check(budget), (True, 64))
        cache.window_retain_size.assert_not_called()


class TestBandWithoutHostCopies(CustomTestCase):
    """HiCache keeps host copies of the target's full and window rows only."""

    def setUp(self):
        self.cache, self.allocator = _band_tree()
        self.target, self.band = self.cache.window_slots()
        core = self.cache.tree_core
        # As init_hicache leaves a tree whose target window has a host pool.
        core.set_hicache_enabled()
        core.has_swa_host_pool = True
        ids = self.allocator.alloc(16)
        self.cache.insert(
            InsertParams(key=RadixKey(array("q", range(16))), value=ids.clone())
        )
        self.node = core.node_by_id(
            self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", range(16))))
            ).last_device_node
        )

    def test_the_band_slot_has_no_host_pool(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _select_strategy,
            _SwaStrategy,
            host_backed_components,
        )

        comps = self.cache.tree_core.components_by_type
        self.assertEqual(self.cache.host_window_slots(), (self.target,))
        self.assertIsNone(comps[self.band].pool_name)
        self.assertTrue(comps[self.target].keeps_host_copies)
        self.assertFalse(comps[self.band].keeps_host_copies)
        components = host_backed_components(self.cache)
        self.assertNotIn(self.band, components)
        kvcache = self.allocator.get_kvcache()
        self.assertIsInstance(_select_strategy(kvcache, components), _SwaStrategy)

    def test_band_rows_never_move_to_or_from_the_host(self):
        from sglang.srt.mem_cache.unified_cache.components.base import (
            CacheTransferPhase,
        )

        comps = self.cache.tree_core.components_by_type
        self.assertEqual(comps[self.band]._collect_unbacked_swa_nodes(self.node), [])
        self.assertEqual(
            comps[self.target]._collect_unbacked_swa_nodes(self.node), [self.node]
        )
        for phase in CacheTransferPhase:
            with self.subTest(phase=phase):
                self.assertIsNone(
                    comps[self.band].build_hicache_transfers(self.node, phase)
                )

    def test_a_host_hit_matches_past_the_band_and_floors_at_the_prefix(self):
        from sglang.srt.mem_cache.unified_cache.components.swa import (
            _accepts_unless_dead,
        )

        # A host-backed node whose device copy is gone still matches the band.
        self.assertTrue(
            _accepts_unless_dead(SimpleNamespace(backuped=True, evicted=True))
        )
        self.assertFalse(
            _accepts_unless_dead(SimpleNamespace(backuped=False, evicted=True))
        )
        # A load-back restores the target's rows and none of the band's.
        core = self.cache.tree_core
        result = BaseEvictionResult()
        core._evict_component_and_detach_lru(
            self.node,
            core.components_by_type[self.band],
            result.device_frees,
            result.host_frees,
            result.cache_actions,
            EvictLayer.DEVICE,
            result.tracker,
        )
        self.cache._apply_eviction_result(result)
        req = SimpleNamespace(
            last_node=self.node.id, prefix_len=16, kv=ReqKvInfo(), lock=None
        )
        lock_matched_prefix(req, self.cache)
        self.assertEqual(req.kv.window_floors, {_BAND: 16})
        self.cache.unlock(req.lock)


class TestBandFollowingRunnerReads(CustomTestCase):
    """A draft pool holding a band's rows reads and writes them by band row,
    through the target's iteration plan, for full ids past the band's size."""

    def setUp(self):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.runtime_context import publish, reset_context

        reset_context()
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        band_rows = 16
        self.allocator, self.req_to_token_pool, kv_pool = _build(
            window_bands={_BAND: band_rows}
        )
        draft_pool = MHATokenToKVPool(
            size=band_rows,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        draft_pool.follows_target_window = _BAND
        req_to_token = self.req_to_token_pool.req_to_token
        self.target = RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=self.allocator,
            token_to_kv_pool=kv_pool,
            page_size=1,
            device="cpu",
        )
        self.draft = RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=self.allocator,
            token_to_kv_pool=draft_pool,
            page_size=1,
            device="cpu",
            is_draft_worker=True,
        )
        # A request whose first rows left the band before the rest came: the
        # later full ids run past the band's 16 rows.
        retired = self.allocator.alloc(12)
        self.allocator.free_window_segment(_BAND, retired, start_pos=0)
        self.live = self.allocator.alloc(12)
        self.assertGreater(int(self.live.max()), band_rows)
        req_to_token[0, :24] = torch.cat([retired, self.live]).to(req_to_token.dtype)
        self.rows = torch.tensor([0], dtype=torch.int64)
        self.next_id = self.allocator.alloc(1)
        self.plan = self.target.plan(
            req_pool_indices=self.rows,
            seq_lens=torch.tensor([24]),
            seq_lens_cpu=torch.tensor([24]),
            write_virtual=self.next_id,
            read_extent=1,
        )

    def _band_rows(self, ids):
        return self.allocator.translate_loc_from_full_to_window(_BAND, ids)

    def test_the_draft_reads_through_the_targets_plan(self):
        self.assertTrue(self.draft.reads_are_translated)
        self.assertTrue(self.plan.is_read_by(self.draft))

    def test_the_read_stream_names_band_rows(self):
        out = torch.full((12,), -7, dtype=torch.int64)
        translated = self.draft.pack_read_stream(
            self.plan,
            req_pool_indices=self.rows,
            seq_lens=torch.tensor([12]),
            indptr=torch.tensor([0, 12]),
            out=out,
            kv_start_idx=torch.tensor([12]),
        )
        self.assertTrue(translated)
        self.assertTrue(torch.equal(out, self._band_rows(self.live)))
        self.assertLessEqual(int(out.max()), 16)

    def test_the_read_table_names_band_rows(self):
        src = self.draft.read_source(self.plan, req_pool_indices=self.rows, bs=1)
        self.assertTrue(src.is_translated)
        table = self.draft.read_table(self.plan, rows=1)
        self.assertTrue(torch.equal(table.ids[0, 12:24], self._band_rows(self.live)))
        # Rows the band gave back read the sink.
        self.assertTrue(bool((table.ids[0, :12] == 0).all()))
        # The target's own table stays in full ids.
        target = self.target.read_table(self.plan, rows=1)
        self.assertFalse(target.is_translated)

    def test_writes_and_reads_agree(self):
        write = self.plan.write_ids(self.draft)
        self.assertTrue(torch.equal(write, self._band_rows(self.next_id)))
        self.req_to_token_pool.req_to_token[0, 24] = int(self.next_id)
        out = torch.empty(1, dtype=torch.int64)
        self.draft.pack_read_stream(
            self.plan,
            req_pool_indices=self.rows,
            seq_lens=torch.tensor([1]),
            indptr=torch.tensor([0, 1]),
            out=out,
            kv_start_idx=torch.tensor([24]),
        )
        self.assertTrue(torch.equal(out, write))

    def test_the_window_rail_translates_once(self):
        from sglang.srt.layers.attention.triton_backend import (
            update_sliding_window_buffer,
        )

        indptr = torch.zeros(2, dtype=torch.int32)
        _, indices, _, _ = update_sliding_window_buffer(
            indptr,
            self.draft,
            self.plan,
            self.rows,
            12,
            torch.tensor([24]),
            1,
            device="cpu",
        )
        self.assertTrue(torch.equal(indices, self._band_rows(self.live)))


class TestBandEvictsAlone(CustomTestCase):
    """The band never gates a match, so evicting it strips its rows and keeps
    the cached prefix: leaves stay, and the target window stays live."""

    _CONV = 16

    def _tree(self, *, band_rows, pool=256):
        self.cache, self.allocator = _band_tree(band_rows=band_rows, pool=pool)
        self.target, self.band = self.cache.window_slots()

    def _conversation(self, seed):
        return [seed * 1000 + i for i in range(self._CONV)]

    def _cache_conversation(self, tokens):
        n = len(tokens)
        self.allocator.evict_to_free_tokens(self.cache, n)
        ids = self.allocator.alloc(n)
        self.assertIsNotNone(ids, "the pools cannot take the conversation")
        self.cache.insert(
            InsertParams(key=RadixKey(array("q", tokens)), value=ids.clone())
        )

    def _match(self, tokens):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )

    def _band_live(self, tokens):
        node = self.cache.tree_core.node_by_id(self._match(tokens).last_device_node)
        return node.component_data[self.band].value is not None

    def test_band_pressure_strips_band_rows_only(self):
        """(a)"""
        self._tree(band_rows=3 * self._CONV)
        conversations = [self._conversation(seed) for seed in range(1, 4)]
        for tokens in conversations:
            self._cache_conversation(tokens)
        full_before = self.allocator.full_available_size()
        swa_before = self.allocator.swa_available_size()
        self.cache.evict(EvictParams(window_num_tokens={_BAND: self._CONV}))
        self.assertEqual(self.allocator.window_available_size(_BAND), self._CONV)
        self.assertEqual(self.allocator.full_available_size(), full_before)
        self.assertEqual(self.allocator.swa_available_size(), swa_before)
        for tokens in conversations:
            match = self._match(tokens)
            self.assertEqual(match.device_prefix_len, self._CONV)
        # The least recent conversation lost its band rows: its floor is its
        # prefix length; the others keep theirs.
        self.assertFalse(self._band_live(conversations[0]))
        self.assertEqual(dict(self._match(conversations[0]).window_floors), {_BAND: 16})
        self.assertEqual(dict(self._match(conversations[2]).window_floors), {_BAND: 0})
        self.assertEqual(self.cache.window_evictable_size(_BAND), 2 * self._CONV)

    def test_target_window_pressure_collapses_leaves(self):
        """(b)"""
        self._tree(band_rows=256, pool=256)
        conversations = [self._conversation(seed) for seed in range(1, 4)]
        for tokens in conversations:
            self._cache_conversation(tokens)
        self.cache.evict(EvictParams(window_num_tokens={"swa": self._CONV}))
        self.assertEqual(self._match(conversations[0]).device_prefix_len, 0)
        self.assertEqual(self._match(conversations[2]).device_prefix_len, self._CONV)

    def test_full_pressure_frees_every_pool_of_a_leaf(self):
        """(c)"""
        self._tree(band_rows=256, pool=256)
        conversations = [self._conversation(seed) for seed in range(1, 4)]
        for tokens in conversations:
            self._cache_conversation(tokens)
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
            self.cache.evict(EvictParams(num_tokens=self._CONV))
        self.assertEqual(self._match(conversations[0]).device_prefix_len, 0)
        used = 2 * self._CONV
        self.assertEqual(self.allocator.full_available_size(), 256 - used)
        self.assertEqual(self.allocator.swa_available_size(), 256 - used)
        self.assertEqual(self.allocator.window_available_size(_BAND), 256 - used)

    def test_a_small_band_keeps_every_conversation_warm(self):
        """(d) Many conversations through a band holding four: each still
        matches its whole prompt, with its band rows gone or not."""
        self._tree(band_rows=4 * self._CONV)
        conversations = [self._conversation(seed) for seed in range(1, 11)]
        for tokens in conversations:
            self._cache_conversation(tokens)
        for tokens in conversations:
            self.assertEqual(self._match(tokens).device_prefix_len, self._CONV)


class TestBandSizingAndArgs(CustomTestCase):
    def _kvc(self, *, sliding_window=41, layer_types=None, target="ergo"):
        hf_config = {
            "layer_types": layer_types or ["sliding_attention"] * 5,
            "sliding_window": sliding_window,
        }
        return SimpleNamespace(
            is_draft_worker=False,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=target)
            ),
            spec_aux_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=hf_config)
            ),
        )

    @contextlib.contextmanager
    def _patched(
        self,
        band_tokens,
        *,
        chunk=16,
        num_draft_tokens=9,
        backend="triton",
        rocm=True,
    ):
        from sglang.srt.model_executor import pool_configurator
        from sglang.srt.speculative import draft_worker_common

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    pool_configurator,
                    "get_spec",
                    return_value=SimpleNamespace(
                        draft_window_band_tokens=band_tokens,
                        speculative_num_draft_tokens=num_draft_tokens,
                    ),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    pool_configurator,
                    "get_schedule",
                    return_value=SimpleNamespace(
                        chunked_prefill_size=chunk, page_size=1
                    ),
                )
            )
            stack.enter_context(mock.patch.object(pool_configurator, "_is_hip", rocm))
            stack.enter_context(
                mock.patch.object(
                    draft_worker_common,
                    "resolve_draft_worker_attention_backend",
                    return_value=backend,
                )
            )
            yield

    def test_the_band_is_named_by_reach_and_verify_block(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        with self._patched(40 + 16 + 9 + 1):
            self.assertEqual(draft_window_band(self._kvc()), "window_49")

    def test_a_served_draft_window_names_its_band(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        with self._patched(8191 + 16 + 9 + 1):
            self.assertEqual(
                draft_window_band(self._kvc(sliding_window=8192)), "window_8200"
            )

    def test_a_band_shorter_than_reach_chunk_and_block_is_refused(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        with self._patched(40 + 16 + 9), self.assertRaisesRegex(ValueError, "below"):
            draft_window_band(self._kvc())

    def test_no_band_without_the_arg(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        with self._patched(None):
            self.assertIsNone(draft_window_band(self._kvc()))

    def test_a_band_needs_the_triton_draft_backend(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        for backend in ("aiter", "flashinfer", "flashinfer_mla"):
            with self.subTest(backend=backend):
                with (
                    self._patched(66, backend=backend),
                    self.assertRaisesRegex(
                        ValueError, "triton draft attention backend"
                    ),
                ):
                    draft_window_band(self._kvc())

    def test_a_band_needs_every_draft_layer_windowed(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        layers = ["sliding_attention"] * 4 + ["full_attention"]
        with self._patched(66), self.assertRaisesRegex(ValueError, "every layer"):
            draft_window_band(self._kvc(layer_types=layers))

    def test_a_band_is_refused_where_the_verify_epilogue_runs(self):
        from sglang.srt.model_executor.pool_configurator import draft_window_band

        with (
            self._patched(66, rocm=False),
            self.assertRaisesRegex(ValueError, "needs ROCm"),
        ):
            draft_window_band(self._kvc())
        with self._patched(66), self.assertRaisesRegex(ValueError, "DeepSeek-V4.1"):
            draft_window_band(self._kvc(target="deepseek_v41"))

    def test_the_band_names_the_drafts_reach(self):
        from sglang.srt.mem_cache import kv_cache_builder

        allocator, _, _ = _build(window_bands={"window_49": 66})
        spec = mock.patch.object(
            kv_cache_builder,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=9),
        )
        with spec:
            kv_cache_builder.check_window_bands(allocator, {"window_49": 40})
            with self.assertRaisesRegex(ValueError, "window_49"):
                kv_cache_builder.check_window_bands(allocator, {"window_49": 39})
            with self.assertRaisesRegex(ValueError, "window_49"):
                kv_cache_builder.check_window_bands(allocator, None)

    def test_the_arg_refuses_what_moves_kv_off_the_device(self):
        from sglang.srt.arg_groups.speculative_hook import _check_draft_window_band

        good = dict(
            draft_window_band_tokens=66,
            speculative_algorithm="DSPARK",
            page_size=1,
            enable_unified_memory=False,
            disable_radix_cache=False,
            disaggregation_mode="null",
            disaggregation_decode_retraction_backup=None,
        )
        _check_draft_window_band(SimpleNamespace(**good))
        for field, value, words in (
            ("speculative_algorithm", "DFLASH", "DSPARK"),
            ("page_size", 16, "page-size"),
            ("enable_unified_memory", True, "static KV pools"),
            ("disable_radix_cache", True, "radix"),
            ("disaggregation_mode", "decode", "PD"),
            ("disaggregation_decode_retraction_backup", "cpu_tensor", "retraction"),
            ("draft_window_band_tokens", 0, "positive"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, words):
                    _check_draft_window_band(SimpleNamespace(**{**good, field: value}))


if __name__ == "__main__":
    unittest.main()
