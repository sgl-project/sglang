"""Unit tests for SupernodeLinker, SlotGuard, PeerTransport, and Mooncake coverage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import base64
import os
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.supernode.linker import (
    SupernodeLinker,
    _join_transfers,
    _parse_fallback_specs,
)
from sglang.srt.mem_cache.storage.supernode.peer import PeerTier, SlotGuard
from sglang.srt.mem_cache.storage.supernode.transport import (
    ControlService,
    NVLinkTransport,
    _row_runs,
    rpc,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LookupCoverage,
    UnifiedCacheLinker,
)
from sglang.test.test_utils import CustomTestCase


class _FakeFallbackLinker(UnifiedCacheLinker):
    load_mode = "prefetch"

    def __init__(self, coverage: LookupCoverage | None = None):
        self.pools = {PoolName.KV: SimpleNamespace(page_size=2)}
        self.layer_done_counter = object()
        self.coverage = coverage or LookupCoverage([], [])
        self.prefetch_calls: list[list[PoolTransfer]] = []
        self.prefetch_futures: list[Future[bool]] = []
        self.offload_calls = 0

    def lookup_coverage(self, transfers, hashes, rid=""):
        return self.coverage

    def prefetch(self, transfers):
        self.prefetch_calls.append(transfers)
        fut: Future[bool] = Future()
        self.prefetch_futures.append(fut)
        return fut

    def offload(self, transfers, session_id=None):
        self.offload_calls += 1
        return True

    def lookup(self, rid, transfers):
        return []

    def load(self, rid, transfers):
        return False

    def start_layer_wise_loading(self):
        return 0

    def finish_layer_wise_loading(self, counter_index):
        return True

    def cancel_queued_load(self, rid):
        return False

    def num_completed_offloads(self):
        return 0

    def pop_completed_offload(self):
        return True

    def reset(self):
        pass

    def close(self):
        pass


class TestSlotGuard(CustomTestCase):
    def test_resident_pinned_excludes_evicted_deferred_slots(self):
        """Evicting a pinned slot moves it to deferred so resident_pinned drops to 0
        while the physical slot stays withheld until unpin and drain."""
        released: list[list[int]] = []
        changed_keys: list[set[str]] = []

        class FakeAllocator:
            def free(self, batch):
                released.append(batch.tolist())

            def _do_alloc(self, n):
                return n

            def available_size(self):
                return 0

            def clear(self):
                pass

        allocator = FakeAllocator()
        guard = SlotGuard(lambda keys: changed_keys.append(set(keys)) if keys else None)
        guard.attach(
            allocator,
            PoolName.MAMBA,
            release_name="free",
            drain_methods=("available_size", "_do_alloc"),
        )
        guard.publish(
            [
                (PoolName.MAMBA, "k1", 10, (PoolName.MAMBA, 10)),
                (PoolName.MAMBA, "k2", 11, (PoolName.MAMBA, 11)),
            ]
        )

        ttl = 10.0
        rows = guard.pin("lease-1", ttl, {PoolName.MAMBA: ["k1"]})
        self.assertEqual(rows, {PoolName.MAMBA: [10]})
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.MAMBA], 1)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.MAMBA], 1)

        # Releasing both slots frees unpinned slot 11 immediately, defers pinned slot 10,
        # and drops resident_pinned to 0 so tree evictable accounting does not double-count it.
        allocator.free(torch.tensor([10, 11], dtype=torch.int64))
        self.assertEqual(released, [[11]])
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.MAMBA], 1)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.MAMBA], 0)
        self.assertIn((PoolName.MAMBA, 10), guard.deferred)

        # Unpinning releases the lease; next allocator drain returns slot 10.
        guard.unpin("lease-1", ttl)
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.MAMBA], 0)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.MAMBA], 0)
        allocator.available_size()
        self.assertEqual(released, [[11], [10]])
        self.assertFalse(guard.deferred)

    def test_unpin_fences_late_or_duplicate_pin_and_clear_rejects_active_pin(self):
        guard = SlotGuard(lambda _: None)
        guard.publish([(PoolName.KV, "k1", 0, (PoolName.KV, 0))])
        ttl = 10.0

        # Pre-cancelling a lease via unpin must fence a late-arriving pin.
        guard.unpin("late-lease", ttl)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            guard.pin("late-lease", ttl, {PoolName.KV: ["k1"]})

        # Active lease rejects duplicate pin and refuses pool/full clear.
        guard.pin("active", ttl, {PoolName.KV: ["k1"]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            guard.pin("active", ttl, {PoolName.KV: ["k1"]})
        with self.assertRaisesRegex(RuntimeError, "active remote readers"):
            guard.clear(PoolName.KV)
        with self.assertRaisesRegex(RuntimeError, "active remote readers"):
            guard.clear()

        guard.unpin("active", ttl)
        guard.clear(PoolName.KV)
        self.assertFalse(guard.catalog)


class TestSupernodeTransport(CustomTestCase):
    def test_control_service_unix_socket_roundtrip_and_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            endpoint = str(Path(tmp) / "peer.sock")

            def dispatch(msg):
                if msg.get("action") == "ping":
                    return {"pong": msg["value"]}
                raise ValueError("unknown")

            service = ControlService(endpoint, dispatch)
            try:
                self.assertEqual(
                    rpc(endpoint, {"action": "ping", "value": 7}, tls=None),
                    {"pong": 7},
                )
                with self.assertRaisesRegex(ValueError, "refused"):
                    rpc(endpoint, {"action": "bad"}, tls=None)
            finally:
                service.close()
            self.assertFalse(Path(endpoint).exists())

    def test_row_runs_coalesces_adjacent_steps(self):
        runs = list(_row_runs([0, 4, 8, 20, 24], [12, 16, 20, 4, 8], step=4))
        self.assertEqual(runs, [(0, 12, 3), (20, 4, 2)])


class TestSupernodeLinker(CustomTestCase):
    def _make_linker(
        self,
        peer_sources: tuple[str, ...] = ("peer-0",),
        fallbacks: tuple[_FakeFallbackLinker, ...] = (),
        domain: str = "dom-a",
        page_size: int = 2,
        max_prefetch_tokens: int = 32,
    ):
        peer_tier = MagicMock()
        peer_tier.domain = domain
        peer_tier.sources = peer_sources
        peer_tier.pools = {PoolName.KV: SimpleNamespace(page_size=page_size)}
        peer_tier.layer_done_counter = object()
        peer_tier.pinned_slots.return_value = 0
        peer_futures: list[Future[bool]] = []
        peer_calls: list[tuple[list[PoolTransfer], int]] = []

        def peer_prefetch(transfers, source_index):
            peer_calls.append((transfers, source_index))
            fut: Future[bool] = Future()
            peer_futures.append(fut)
            return fut

        peer_tier.prefetch.side_effect = peer_prefetch

        params = SimpleNamespace(page_size=page_size)
        with (
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker.create_peer_tier",
                return_value=peer_tier,
            ),
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker._create_fallback_linkers",
                return_value=(fallbacks, fallbacks[0] if fallbacks else None),
            ),
        ):
            linker = SupernodeLinker(
                server_args=None,
                params=params,
                components=set(),
                extra_config={"max_prefetch_tokens": max_prefetch_tokens},
            )
        self.addCleanup(linker.close)
        return linker, peer_tier, peer_calls, peer_futures

    def test_defaults_and_config_validation(self):
        linker, _, _, _ = self._make_linker(domain="supernode-1")
        self.assertTrue(linker.prefetch_async_lookup)
        self.assertEqual(linker.load_mode, "prefetch")
        self.assertEqual(linker.supported_load_modes, ("prefetch",))
        self.assertEqual(linker.supernode_domain, "supernode-1")
        self.assertTrue(linker.publishes_inserted_kv)
        self.assertTrue(linker.supports_peer_hint)

        with self.assertRaisesRegex(ValueError, "at most one"):
            _parse_fallback_specs(
                {"mooncake": {}, "fallback_linker": {"backend": "mori"}}
            )

    def test_select_prefetch_path_stitches_peer_prefix_and_fallback_suffix(self):
        fallback = _FakeFallbackLinker()
        linker, _, peer_calls, peer_futures = self._make_linker(
            peer_sources=("peer-0",),
            fallbacks=(fallback,),
            page_size=2,
        )
        # Peer holds pages 1..2 (full-only, no terminal end at 2); fallback holds
        # pages 3..4 with legal terminal stop at 4 -> stitched 4-page plan (split=2).
        result = ([1, 2], [], [3, 4], [4])
        reduce_calls = []

        def reduce_min(mask, op):
            reduce_calls.append(op)

        pages, submit = linker.select_prefetch_path(
            result=result,
            num_pages=4,
            prefetch_size=lambda _: 0,
            reduce=reduce_min,
        )
        self.assertEqual(pages, 4)
        self.assertEqual(reduce_calls, [torch.distributed.ReduceOp.MIN])
        self.assertEqual(peer_calls, [])
        self.assertEqual(fallback.prefetch_calls, [])

        kv_transfer = PoolTransfer(
            name=PoolName.KV,
            device_indices=torch.arange(8, dtype=torch.int64),
            keys=["h1", "h2", "h3", "h4"],
        )
        joined = submit([kv_transfer])
        self.assertIsNotNone(joined)
        self.assertEqual(len(peer_calls), 1)
        self.assertEqual(peer_calls[0][1], 0)
        self.assertEqual(peer_calls[0][0][0].keys, ["h1", "h2"])
        self.assertEqual(peer_calls[0][0][0].device_indices.tolist(), [0, 1, 2, 3])
        self.assertEqual(len(fallback.prefetch_calls), 1)
        self.assertEqual(fallback.prefetch_calls[0][0].keys, ["h3", "h4"])
        self.assertEqual(
            fallback.prefetch_calls[0][0].device_indices.tolist(), [4, 5, 6, 7]
        )

        # Joined future resolves False if either tier fails.
        peer_futures[0].set_result(True)
        self.assertFalse(joined.done())
        fallback.prefetch_futures[0].set_result(False)
        self.assertTrue(joined.done())
        self.assertFalse(joined.result())

    def test_select_prefetch_path_single_rank_failure_reduces_without_leases(self):
        """When one TP rank falls back to result=[] on lookup error, select_prefetch_path
        must still participate in reduce(MIN) with an all-zero mask and acquire no leases."""
        linker, _, peer_calls, _ = self._make_linker(
            peer_sources=("peer-0",), fallbacks=()
        )
        rank_masks: list[torch.Tensor] = []

        def fake_reduce_rank0(mask, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            rank_masks.append(mask.clone())
            # Simulate MIN with rank 1 having all ones: stays all zeros.
            mask.zero_()

        pages, _ = linker.select_prefetch_path(
            result=[],
            num_pages=3,
            prefetch_size=lambda _: 0,
            reduce=fake_reduce_rank0,
        )
        self.assertEqual(pages, 0)
        self.assertEqual(len(rank_masks), 1)
        self.assertEqual(int(rank_masks[0].sum().item()), 0)
        self.assertEqual(peer_calls, [])

    def test_join_transfers_returns_none_when_all_children_missing(self):
        self.assertIsNone(_join_transfers(None, None))


class TestMooncakeCoverageAndPackedNamespace(CustomTestCase):
    def test_lookup_coverage_handles_gapped_prefix_and_trailing_policy(self):
        """MooncakeDirectLinker.lookup_coverage must report available suffix pages
        even when page 1 is missing so SupernodeLinker can stitch after peer L1."""
        linker = object.__new__(MooncakeDirectLinker)
        kv_child = SimpleNamespace(
            name=PoolName.KV,
            keys=["h1", "h2", "h3", "h4"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        )
        mamba_child = SimpleNamespace(
            name=PoolName.MAMBA,
            keys=["h4"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, allow_partial=True: [
                kv_child,
                mamba_child,
            ]
        )
        # Page 1 missing in KV; pages 2,3,4 present in KV; Mamba present on pages 3,4.
        present = {"kv_h2", "kv_h3", "kv_h4", "mamba_h3", "mamba_h4"}
        linker.storage = SimpleNamespace(
            _get_hybrid_page_component_keys=lambda hashes, child: (
                [f"{child.name.value}_{h}" for h in hashes],
                1,
            ),
            _tag_keys=lambda keys: keys,
            _batch_exist=lambda keys: [1 if k in present else 0 for k in keys],
        )

        coverage = linker.lookup_coverage([], ["h1", "h2", "h3", "h4"])
        self.assertEqual(coverage.available_pages, [2, 3, 4])
        self.assertEqual(coverage.valid_end_pages, [3, 4])


def _resolved(value: bool) -> Future[bool]:
    future: Future[bool] = Future()
    future.set_running_or_notify_cancel()
    future.set_result(value)
    return future


def _kv_transfers(keys: list[str]) -> list[PoolTransfer]:
    indices = torch.arange(len(keys), dtype=torch.int64)
    return [PoolTransfer(name=PoolName.KV, keys=list(keys), device_indices=indices)]


class _DirectFallbackLinker(_FakeFallbackLinker):
    def __init__(self, succeed: bool = True, coverage: LookupCoverage | None = None):
        super().__init__(coverage=coverage)
        self.pools = {PoolName.KV: SimpleNamespace(page_size=1)}
        self.succeed = succeed
        self.prefetch_keys: list[list[str]] = []
        self.prefetch_direct_keys: list[list[str]] = []

    def prefetch(self, transfers):
        keys = next(t.keys for t in transfers if t.name == PoolName.KV)
        self.prefetch_keys.append(list(keys))
        return _resolved(self.succeed)

    def prefetch_direct(self, transfers):
        keys = next(t.keys for t in transfers if t.name == PoolName.KV)
        self.prefetch_direct_keys.append(list(keys))
        return _resolved(self.succeed)


class TestFabricImport(CustomTestCase):
    @staticmethod
    def _fabric_transport() -> NVLinkTransport:
        with patch("sglang.srt.mem_cache.storage.supernode.transport.C.CDLL"):
            return NVLinkTransport(device=0, fabric=True)

    def test_open_passes_the_raw_64_byte_handle_to_the_driver(self):
        handle = base64.b64encode(bytes(range(64))).decode()
        seen = {}

        class _FakeDriver:
            class CUmemAllocationHandleType:
                CU_MEM_HANDLE_TYPE_FABRIC = 8

            def cuMemImportFromShareableHandle(self, data, handle_type):
                seen["data"] = data
                seen["type"] = handle_type
                raise RuntimeError("stop here: the import argument is what matters")

        transport = self._fabric_transport()
        with (
            patch(
                "sglang.srt.utils.cuda_vmm_utils._get_cuda_driver",
                return_value=_FakeDriver(),
            ),
            patch(
                "sglang.srt.utils.cuda_vmm_utils.check_drv",
                side_effect=lambda value, msg: value,
            ),
        ):
            with self.assertRaises(RuntimeError):
                transport._open(handle, size=4096)
        # Raw decoded 64 bytes go to cuMemImportFromShareableHandle, not a wrapped struct.
        self.assertEqual(seen["data"], bytes(range(64)))
        self.assertEqual(len(seen["data"]), 64)

    def test_open_falls_back_to_fabric_handle_struct_on_type_error(self):
        handle = base64.b64encode(bytes(range(64))).decode()
        calls = []

        class _FakeStruct:
            def __init__(self):
                self.data = None

        class _FakeDriver:
            class CUmemAllocationHandleType:
                CU_MEM_HANDLE_TYPE_FABRIC = 8

            CUmemFabricHandle = _FakeStruct

            def cuMemImportFromShareableHandle(self, arg, handle_type):
                calls.append(arg)
                if isinstance(arg, (bytes, bytearray)):
                    raise TypeError("older cuda-bindings expects CUmemFabricHandle")
                raise RuntimeError("stop after verifying struct fallback")

        transport = self._fabric_transport()
        with (
            patch(
                "sglang.srt.utils.cuda_vmm_utils._get_cuda_driver",
                return_value=_FakeDriver(),
            ),
            patch(
                "sglang.srt.utils.cuda_vmm_utils.check_drv",
                side_effect=lambda value, msg: value,
            ),
        ):
            with self.assertRaises(RuntimeError):
                transport._open(handle, size=4096)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], bytes(range(64)))
        self.assertIsInstance(calls[1], _FakeStruct)
        self.assertEqual(calls[1].data, bytes(range(64)))

    def test_open_rejects_a_handle_of_the_wrong_size(self):
        transport = self._fabric_transport()
        with self.assertRaises(ValueError):
            transport._open(base64.b64encode(b"short").decode(), size=4096)


class TestCascadingFallback(CustomTestCase):
    """A failed peer transfer cascades to the backup fallback tier."""

    def _make_cascade_linker(self, peer_succeed: bool = False, fallback=None):
        peer_tier = MagicMock()
        peer_tier.domain = "dom0"
        peer_tier.sources = ("peer0",)
        peer_tier.pools = {PoolName.KV: SimpleNamespace(page_size=1)}
        peer_tier.layer_done_counter = object()
        peer_tier.pinned_slots.return_value = 0
        peer_calls: list[tuple[list[str], int]] = []

        def peer_prefetch(transfers, source_index):
            keys = next(t.keys for t in transfers if t.name == PoolName.KV)
            peer_calls.append((list(keys), source_index))
            return _resolved(peer_succeed)

        peer_tier.prefetch.side_effect = peer_prefetch
        fallback = fallback or _DirectFallbackLinker()
        params = SimpleNamespace(page_size=1)
        with (
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker.create_peer_tier",
                return_value=peer_tier,
            ),
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker._create_fallback_linkers",
                return_value=((fallback,), fallback),
            ),
        ):
            linker = SupernodeLinker(
                server_args=None,
                params=params,
                components=set(),
                extra_config={"max_prefetch_tokens": 32},
            )
        self.addCleanup(linker.close)
        return linker, peer_tier, peer_calls, fallback

    def test_pure_peer_failure_cascades_full_prefix_to_backup(self):
        linker, _, peer_calls, fallback = self._make_cascade_linker(peer_succeed=False)
        transfers = _kv_transfers(["p0", "p1", "p2", "p3"])
        joined = linker._prefetch(
            transfers, peer=0, split=4, fallback=None, backup_fallback=0
        )
        self.assertTrue(joined.result(timeout=1))
        self.assertEqual(peer_calls, [(["p0", "p1", "p2", "p3"], 0)])
        self.assertEqual(fallback.prefetch_keys, [])
        self.assertEqual(fallback.prefetch_direct_keys, [["p0", "p1", "p2", "p3"]])

    def test_pure_peer_exception_in_future_also_cascades(self):
        linker, peer_tier, _, fallback = self._make_cascade_linker(peer_succeed=False)

        def boom(transfers, peer_index):
            future: Future[bool] = Future()
            future.set_running_or_notify_cancel()
            future.set_exception(RuntimeError("peer died"))
            return future

        peer_tier.prefetch.side_effect = boom
        transfers = _kv_transfers(["p0", "p1"])
        joined = linker._prefetch(
            transfers, peer=0, split=2, fallback=None, backup_fallback=0
        )
        self.assertTrue(joined.result(timeout=1))
        self.assertEqual(fallback.prefetch_keys, [])
        self.assertEqual(fallback.prefetch_direct_keys, [["p0", "p1"]])

    def test_pure_peer_success_never_touches_backup(self):
        linker, _, _, fallback = self._make_cascade_linker(peer_succeed=True)
        transfers = _kv_transfers(["p0", "p1"])
        joined = linker._prefetch(
            transfers, peer=0, split=2, fallback=None, backup_fallback=0
        )
        self.assertTrue(joined.result(timeout=1))
        self.assertEqual(fallback.prefetch_keys, [])
        self.assertEqual(fallback.prefetch_direct_keys, [])

    def test_spliced_peer_failure_cascades_only_the_peer_span(self):
        linker, _, _, fallback = self._make_cascade_linker(peer_succeed=False)
        transfers = _kv_transfers(["p0", "p1", "p2", "p3"])
        joined = linker._prefetch(
            transfers, peer=0, split=2, fallback=0, backup_fallback=0
        )
        self.assertTrue(joined.result(timeout=1))
        self.assertEqual(fallback.prefetch_keys, [["p2", "p3"]])
        self.assertEqual(fallback.prefetch_direct_keys, [["p0", "p1"]])

    def test_no_backup_returns_false_cleanly(self):
        linker, _, _, fallback = self._make_cascade_linker(peer_succeed=False)
        transfers = _kv_transfers(["p0", "p1"])
        joined = linker._prefetch(
            transfers, peer=0, split=2, fallback=None, backup_fallback=None
        )
        self.assertFalse(joined.result(timeout=1))
        self.assertEqual(fallback.prefetch_keys, [])
        self.assertEqual(fallback.prefetch_direct_keys, [])

    def test_select_prefetch_path_wires_backup_for_pure_peer(self):
        fallback = _DirectFallbackLinker(
            coverage=LookupCoverage([1, 2, 3, 4], [1, 2, 3, 4])
        )
        linker, _, _, fallback = self._make_cascade_linker(
            peer_succeed=False, fallback=fallback
        )
        # Both tiers cover the whole 4-page prefix: pure-peer plan with backup.
        result = ([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4])
        best_pages, submit = linker.select_prefetch_path(
            result, num_pages=4, prefetch_size=lambda name: 0, reduce=lambda m, op: None
        )
        self.assertEqual(best_pages, 4)
        joined = submit(_kv_transfers(["p0", "p1", "p2", "p3"]))
        self.assertTrue(joined.result(timeout=1))
        self.assertEqual(fallback.prefetch_keys, [])
        self.assertEqual(fallback.prefetch_direct_keys, [["p0", "p1", "p2", "p3"]])


class TestSlotGuardTTL(CustomTestCase):
    """Relative TTL pin/unpin is immune to wall-clock skew."""

    def _guard(self):
        guard = SlotGuard(on_change=lambda changes: None)
        guard.publish([(PoolName.KV, "k1", 0, (PoolName.KV, 0))])
        return guard

    def test_pin_accepts_valid_ttl_regardless_of_wall_clock(self):
        transfers = {PoolName.KV: ["k1"]}
        # Simulate the caller's wall clock being 30 s ahead or behind: the
        # server uses only the relative ttl, so both pins behave identically.
        for skew in (+30.0, -30.0):
            guard = self._guard()
            with patch(
                "sglang.srt.mem_cache.storage.supernode.peer.time.time",
                return_value=1_700_000_000.0 + skew,
            ):
                rows = guard.pin("lease-a", 15.0, transfers)
            self.assertIn(PoolName.KV, rows)
            self.assertEqual(guard.refs[(PoolName.KV, 0)], 1)

    def test_invalid_ttl_is_refused(self):
        guard = self._guard()
        for bad in (0.0, -1.0, 15.0 + 0.1, 100.0):
            with self.assertRaises(ValueError):
                guard.pin("lease-b", bad, {PoolName.KV: ["k1"]})

    def test_unpin_fences_the_lease_against_duplicate_pin(self):
        guard = self._guard()
        guard.pin("lease-c", 15.0, {PoolName.KV: ["k1"]})
        guard.unpin("lease-c", 15.0)
        self.assertEqual(guard.refs[(PoolName.KV, 0)], 0)
        with self.assertRaises(ValueError):
            guard.pin("lease-c", 15.0, {PoolName.KV: ["k1"]})

    def _dispatch_peer(self):
        return SimpleNamespace(
            domain="dom0",
            layout_id=1,
            guard=self._guard(),
            full_pools={PoolName.KV},
            terminal_pools={PoolName.KV},
            identity="id",
            buffers={},
            _resolve_ttl_and_deadline=PeerTier._resolve_ttl_and_deadline,
        )

    def test_dispatch_uses_ttl_and_rejects_missing_ttl(self):
        tier = self._dispatch_peer()
        message = {
            "domain": "dom0",
            "layout": 1,
            "action": "pin",
            "lease": "lease-d",
            "ttl": 15.0,
            "expires": 0.0,  # Skewed legacy timestamp is ignored when ttl is present.
            "transfers": {PoolName.KV: ["k1"]},
        }
        response = PeerTier._dispatch(tier, dict(message))
        self.assertIn("rows", response)
        PeerTier._dispatch(tier, {**message, "action": "unpin"})
        self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 0)
        del message["ttl"]
        del message["expires"]
        with self.assertRaises(KeyError):
            PeerTier._dispatch(tier, dict(message))

    def test_dispatch_accepts_legacy_expires_for_mixed_version_peers(self):
        tier = self._dispatch_peer()
        now = 1_700_000_000.0
        legacy_msg = {
            "domain": "dom0",
            "layout": 1,
            "action": "pin",
            "lease": "lease-legacy",
            "expires": now + 10.0,
            "transfers": {PoolName.KV: ["k1"]},
        }
        with patch(
            "sglang.srt.mem_cache.storage.supernode.peer.time.time",
            return_value=now,
        ):
            response = PeerTier._dispatch(tier, dict(legacy_msg))
            self.assertIn("rows", response)
            self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 1)
            PeerTier._dispatch(tier, {**legacy_msg, "action": "unpin"})
            self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 0)

    def test_dispatch_server_monotonic_deadline_rejects_delayed_pin(self):
        tier = self._dispatch_peer()
        with patch(
            "sglang.srt.mem_cache.storage.supernode.peer.time.monotonic",
            return_value=1000.0,
        ):
            lookup = PeerTier._dispatch(
                tier,
                {"domain": "dom0", "layout": 1, "action": "lookup", "keys": ["k1"]},
            )
        self.assertEqual(lookup["identity"], tier.identity)
        self.assertEqual(lookup["server_mono"], 1000.0)
        delayed_pin = {
            "domain": "dom0",
            "layout": 1,
            "action": "pin",
            "lease": "lease-delayed",
            "ttl": 15.0,
            "deadline_identity": lookup["identity"],
            "deadline": lookup["server_mono"] + 15.0,
            "transfers": {PoolName.KV: ["k1"]},
        }
        # Server clock moved 20s forward while the RPC sat delayed: refused!
        with patch(
            "sglang.srt.mem_cache.storage.supernode.peer.time.monotonic",
            return_value=1020.0,
        ):
            with self.assertRaises(ValueError):
                PeerTier._dispatch(tier, dict(delayed_pin))
        self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 0)

    def test_unpin_fence_outlives_pin_valid_seconds_and_reply_fail_rolls_back(self):
        tier = self._dispatch_peer()
        with patch(
            "sglang.srt.mem_cache.storage.supernode.peer.time.monotonic",
            return_value=100.0,
        ):
            tier.guard.unpin("early-unpin", 15.0)
        # 25s later (> PIN_VALID_SECONDS=15s) the delayed Pin is still fenced.
        with patch(
            "sglang.srt.mem_cache.storage.supernode.peer.time.monotonic",
            return_value=125.0,
        ):
            with self.assertRaises(ValueError):
                tier.guard.pin("early-unpin", 15.0, {PoolName.KV: ["k1"]})
        # Reply failure rolls back the granted pin and fences its lease.
        tier.guard.pin("reply-fail", 15.0, {PoolName.KV: ["k1"]})
        self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 1)
        PeerTier._on_control_reply_failed(
            tier, {"action": "pin", "lease": "reply-fail"}
        )
        self.assertEqual(tier.guard.refs[(PoolName.KV, 0)], 0)
        with self.assertRaises(ValueError):
            tier.guard.pin("reply-fail", 15.0, {PoolName.KV: ["k1"]})

    def test_slot_guard_per_pool_generation_unpublishes_stale_mamba_after_kv_republish(
        self,
    ):
        kv_freed = []
        mamba_freed = []
        guard = SlotGuard(lambda changed: None)
        guard.releasers = {
            PoolName.KV: lambda t, **kw: kv_freed.extend(t.tolist()),
            PoolName.MAMBA: lambda t, **kw: mamba_freed.extend(t.tolist()),
        }
        # Gen 1: leaf ending at K publishes both KV slot 10 and Mamba slot 1.
        guard.publish(
            [
                (PoolName.KV, "k1", 10, (PoolName.KV, 10)),
                (PoolName.MAMBA, "k1", 1, (PoolName.MAMBA, 1)),
            ]
        )
        evict_gen = guard.current_gen()
        # Remote peer pins the old Mamba slot while async write-back is in flight.
        guard.pin("remote-mamba", 15.0, {PoolName.MAMBA: ["k1"]})
        # Gen 2: recomputed longer prefix republishes K with ONLY a new KV slot 20
        # (Mamba checkpoint moved to a deeper leaf).
        guard.publish([(PoolName.KV, "k1", 20, (PoolName.KV, 20))])

        # Old write-back finishes with max_gen=evict_gen: KV(gen=2) stays published,
        # stale MAMBA(gen=1) is unpublished AND its pinned slot 1 is deferred!
        with guard.unpublishing_keys(["k1"], max_gen=evict_gen):
            guard.release(PoolName.KV, (torch.tensor([10], dtype=torch.int64),), {})
            guard.release(PoolName.MAMBA, (torch.tensor([1], dtype=torch.int64),), {})

        self.assertIn(PoolName.KV, guard.catalog["k1"])
        self.assertEqual(guard.catalog["k1"][PoolName.KV][1], (PoolName.KV, 20))
        self.assertNotIn(PoolName.MAMBA, guard.catalog["k1"])
        self.assertEqual(kv_freed, [10])
        self.assertEqual(mamba_freed, [])
        # Once the remote reader unpins, the deferred Mamba slot is freed on drain.
        guard.unpin("remote-mamba", 15.0)
        guard.drain()
        self.assertEqual(mamba_freed, [1])


class TestZeroSyncRelease(CustomTestCase):
    """Eviction inside unpublishing_keys never copies batches to host."""

    def _guard(self, num_slots: int = 4, pool: PoolName = PoolName.KV):
        guard = SlotGuard(on_change=lambda changes: None)
        for i in range(num_slots):
            guard.publish([(pool, f"k{i}", 0, (pool, i))])
        self.released = []
        guard.releasers[pool] = lambda *batches, **kw: self.released.extend(batches)
        return guard

    def _assert_slot_guard_invariants(self, guard: SlotGuard, pool: PoolName) -> None:
        expected_tracked = sum(1 for slot in guard.by_slot if slot[0] == pool)
        expected_pinned = sum(
            1 for slot, cnt in guard.refs.items() if slot[0] == pool and cnt > 0
        )
        expected_resident_pinned = sum(
            1 for slot in guard.by_slot if slot[0] == pool and guard.refs[slot] > 0
        )
        self.assertEqual(guard.tracked_by_pool[pool], expected_tracked)
        self.assertEqual(guard.pinned_slots_by_pool[pool], expected_pinned)
        self.assertEqual(
            guard.resident_pinned_slots_by_pool[pool], expected_resident_pinned
        )

    def test_unpinned_release_skips_cpu_and_releases_everything(self):
        guard = self._guard()
        batch = torch.arange(4, dtype=torch.int64)
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            guard.release(PoolName.KV, [batch], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], batch))
        self.assertFalse(guard.catalog)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_pinned_slot_is_filtered_on_device_and_deferred(self):
        guard = self._guard()
        guard.pin("lease-e", 15.0, {PoolName.KV: ["k2"]})
        batch = torch.arange(4, dtype=torch.int64)
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            guard.release(PoolName.KV, [batch], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1, 3])))
        self.assertIn((PoolName.KV, 2), guard.deferred)
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.KV], 1)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.KV], 0)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

        guard.unpin("lease-e", 15.0)
        self._assert_slot_guard_invariants(guard, PoolName.KV)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2])))
        self.assertFalse(guard.deferred)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_unpin_before_release_frees_inline_without_leak(self):
        guard = self._guard()
        guard.pin("lease-f", 15.0, {PoolName.KV: ["k2"]})
        batch = torch.arange(4, dtype=torch.int64)
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.KV], 0)
            self._assert_slot_guard_invariants(guard, PoolName.KV)
            guard.unpin("lease-f", 15.0)
            self._assert_slot_guard_invariants(guard, PoolName.KV)
            guard.release(PoolName.KV, [batch], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], batch))
        self.assertFalse(guard.deferred)
        guard.drain()
        self.assertEqual(len(self.released), 1)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_outside_eviction_context_falls_back_to_host_scan(self):
        guard = self._guard()
        batch = torch.arange(4, dtype=torch.int64)
        with patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy:
            guard.release(PoolName.KV, [batch], {})
        self.assertGreater(cpu_spy.call_count, 0)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_multi_release_in_unpublishing_keys_never_double_frees_pinned_slot(self):
        guard = self._guard()
        guard.pin("lease-multi", 15.0, {PoolName.KV: ["k2"]})
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            guard.release(PoolName.KV, [torch.tensor([0, 1])], {})
            guard.release(PoolName.KV, [torch.tensor([2, 3])], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1])))
        self.assertTrue(torch.equal(self.released[1], torch.tensor([3])))
        self.assertIn((PoolName.KV, 2), guard.deferred)
        guard.unpin("lease-multi", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 3)
        self.assertTrue(torch.equal(self.released[2], torch.tensor([2])))
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1, 2, 3])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_multi_release_unpin_between_releases_never_double_frees(self):
        guard = self._guard()
        guard.pin("lease-between", 15.0, {PoolName.KV: ["k2"]})
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            guard.release(PoolName.KV, [torch.tensor([0, 1])], {})
            self.assertNotIn((PoolName.KV, 2), guard.deferred)
            guard.unpin("lease-between", 15.0)
            guard.release(PoolName.KV, [torch.tensor([2, 3])], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1])))
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2, 3])))
        self.assertFalse(guard.deferred)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1, 2, 3])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_partial_release_does_not_defer_unreleased_pinned_slot(self):
        guard = self._guard()
        guard.pin("lease-partial", 15.0, {PoolName.KV: ["k2"]})
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            # Only slots [0, 1] are actually freed; slot 2 must not enter deferred.
            guard.release(PoolName.KV, [torch.tensor([0, 1])], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertNotIn((PoolName.KV, 2), guard.deferred)
        guard.unpin("lease-partial", 15.0)
        guard.drain()
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_empty_batch_release_preserves_pinned_ids(self):
        guard = self._guard()
        guard.pin("lease-empty", 15.0, {PoolName.KV: ["k2"]})
        empty = torch.empty(0, dtype=torch.int64)
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0", "k1", "k2", "k3"]),
        ):
            guard.release(PoolName.KV, [empty], {})
            self.assertEqual(self.released, [])
            guard.release(PoolName.KV, [torch.tensor([2, 3])], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([3])))
        self.assertIn((PoolName.KV, 2), guard.deferred)
        guard.unpin("lease-empty", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2])))
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_stale_max_gen_unpublish_preserves_republished_key_and_protects_orphaned_pin(
        self,
    ):
        guard = self._guard(num_slots=1)
        gen1 = guard.current_gen()
        guard.pin("lease-stale", 15.0, {PoolName.KV: ["k0"]})
        self._assert_slot_guard_invariants(guard, PoolName.KV)
        guard.publish([(PoolName.KV, "k0", 0, (PoolName.KV, 10))])
        self._assert_slot_guard_invariants(guard, PoolName.KV)
        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k0"], max_gen=gen1),
        ):
            self.assertIsNotNone(guard._evict_pinned_by_pool)
            self.assertIn(0, guard._evict_pinned_by_pool[PoolName.KV])
            guard.release(PoolName.KV, [torch.tensor([0])], {})
        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(guard.catalog["k0"][PoolName.KV][1], (PoolName.KV, 10))
        self.assertEqual(self.released, [])
        self.assertIn((PoolName.KV, 0), guard.deferred)
        guard.unpin("lease-stale", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0])))
        self.assertFalse(guard._active_pinned_ids[PoolName.KV])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_newer_sync_eviction_does_not_lose_pin_for_older_async_slot(self):
        guard = self._guard(num_slots=1)
        gen1 = guard.current_gen()
        guard.pin("lease-old", 15.0, {PoolName.KV: ["k0"]})
        # Newer copy republishes k0 at slot 10 while old slot 0 is pending async write-back.
        guard.publish([(PoolName.KV, "k0", 10, (PoolName.KV, 10))])

        # Newer copy is evicted synchronously first (unbounded max_gen=None), releasing slot 10.
        with guard.unpublishing_keys(["k0"]):
            guard.release(PoolName.KV, [torch.tensor([10])], {})
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([10])))
        self.assertNotIn((PoolName.KV, 0), guard.deferred)

        # Older async batch finishes later and releases slot 0: pin must still defer slot 0.
        with guard.unpublishing_keys(["k0"], max_gen=gen1):
            guard.release(PoolName.KV, [torch.tensor([0])], {})
        self.assertEqual(len(self.released), 1)
        self.assertIn((PoolName.KV, 0), guard.deferred)

        guard.unpin("lease-old", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([0])))
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_publish_inserted_kv_republishes_same_keys_on_moved_slots(self):
        guard = self._guard(num_slots=1)
        gen1 = guard.current_gen()
        submitted = []
        peer = SimpleNamespace(
            guard=guard,
            group=SimpleNamespace(
                resolve_transfers=lambda transfers, **_kw: list(transfers)
            ),
            record_transfer_ready=lambda: object(),
            _publish=lambda transfers, ready: None,
            publish_worker=SimpleNamespace(
                submit=lambda fn, transfers, ready: submitted.append(transfers)
            ),
        )
        transfer = PoolTransfer(
            name=PoolName.KV,
            keys=["k0"],
            device_indices=torch.tensor([10], dtype=torch.int64),
        )
        PeerTier.publish_inserted_kv(peer, [transfer])
        self.assertEqual(len(submitted), 1)
        guard.publish([(PoolName.KV, "k0", 10, (PoolName.KV, 10))])
        with guard.unpublishing_keys(["k0"], max_gen=gen1):
            guard.release(PoolName.KV, [torch.tensor([0])], {})
        self.assertEqual(guard.catalog["k0"][PoolName.KV], (10, (PoolName.KV, 10)))

    def test_unrelated_eviction_does_not_defer_or_double_free_orphaned_pin(self):
        guard = self._guard(num_slots=1)
        gen1 = guard.current_gen()
        guard.pin("lease-stale", 15.0, {PoolName.KV: ["k0"]})
        guard.publish([(PoolName.KV, "k0", 0, (PoolName.KV, 10))])
        guard.publish([(PoolName.KV, "k99", 0, (PoolName.KV, 55))])

        with (
            patch.object(torch.Tensor, "cpu", autospec=True) as cpu_spy,
            guard.unpublishing_keys(["k99"], max_gen=guard.current_gen()),
        ):
            guard.release(PoolName.KV, [torch.tensor([55])], {})

        self.assertEqual(cpu_spy.call_count, 0)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([55])))
        self.assertNotIn((PoolName.KV, 0), guard.deferred)

        guard.unpin("lease-stale", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 1)

        with guard.unpublishing_keys(["k0"], max_gen=gen1):
            guard.release(PoolName.KV, [torch.tensor([0])], {})

        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([0])))
        self.assertEqual(guard.catalog["k0"][PoolName.KV][1], (PoolName.KV, 10))
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 55])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_resident_pinned_slots_invariant_across_unpublishing_orphan_and_unpin(self):
        """resident_pinned_slots_by_pool tracks slots that are both pinned and
        still resident in by_slot across unpublishing_keys(), re-publish
        orphaning, deferred release, and unpin()."""
        pool = PoolName.MAMBA
        guard = self._guard(num_slots=3, pool=pool)
        gen_before_republish = guard.current_gen()

        guard.pin("lease-evict", 15.0, {pool: ["k0"]})
        guard.pin("lease-orphan", 15.0, {pool: ["k1"]})
        self.assertEqual(guard.pinned_slots_by_pool[pool], 2)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 2)
        self._assert_slot_guard_invariants(guard, pool)

        # Evicting k0 via unpublishing_keys drops resident_pinned immediately
        # while keeping pinned_slots_by_pool at 2 until lease-evict unpins.
        with guard.unpublishing_keys(["k0"]):
            self.assertEqual(guard.pinned_slots_by_pool[pool], 2)
            self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 1)
            self._assert_slot_guard_invariants(guard, pool)
            guard.release(pool, [torch.tensor([0], dtype=torch.int64)], {})
            self._assert_slot_guard_invariants(guard, pool)

        # Re-publishing k1 onto a new slot orphans slot 1: resident_pinned drops
        # to 0 while both old leases remain counted in pinned_slots_by_pool.
        guard.publish([(pool, "k1", 21, (pool, 21))])
        self.assertEqual(guard.pinned_slots_by_pool[pool], 2)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 0)
        self._assert_slot_guard_invariants(guard, pool)

        # Pinning the newly resident slot 21 increments both counters.
        guard.pin("lease-new", 15.0, {pool: ["k1"]})
        self.assertEqual(guard.pinned_slots_by_pool[pool], 3)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 1)
        self._assert_slot_guard_invariants(guard, pool)

        # Stale-gen unpublish defers orphaned slot 1 without touching resident slot 21.
        with guard.unpublishing_keys(["k1"], max_gen=gen_before_republish):
            guard.release(pool, [torch.tensor([1], dtype=torch.int64)], {})
        self.assertEqual(guard.pinned_slots_by_pool[pool], 3)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 1)
        self._assert_slot_guard_invariants(guard, pool)

        # Unpinning evicted and orphaned slots must not underflow resident_pinned.
        guard.unpin("lease-evict", 15.0)
        self.assertEqual(guard.pinned_slots_by_pool[pool], 2)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 1)
        self._assert_slot_guard_invariants(guard, pool)

        guard.unpin("lease-orphan", 15.0)
        self.assertEqual(guard.pinned_slots_by_pool[pool], 1)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 1)
        self._assert_slot_guard_invariants(guard, pool)

        # Unpinning the resident slot drops both counters to 0.
        guard.unpin("lease-new", 15.0)
        self.assertEqual(guard.pinned_slots_by_pool[pool], 0)
        self.assertEqual(guard.resident_pinned_slots_by_pool[pool], 0)
        self._assert_slot_guard_invariants(guard, pool)

        guard.drain()
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1])
        self.assertFalse(guard.deferred)

    def test_unpublishing_hook_chain_reaches_the_slot_guard(self):
        peer_tier = MagicMock()
        peer_tier.domain = "dom0"
        peer_tier.sources = ("peer0",)
        peer_tier.pools = {PoolName.KV: SimpleNamespace(page_size=1)}
        peer_tier.layer_done_counter = object()
        peer_tier.guard = self._guard()
        fallback = _FakeFallbackLinker()
        with (
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker.create_peer_tier",
                return_value=peer_tier,
            ),
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker._create_fallback_linkers",
                return_value=((fallback,), fallback),
            ),
        ):
            linker = SupernodeLinker(
                server_args=None,
                params=SimpleNamespace(page_size=1),
                components=set(),
                extra_config={"max_prefetch_tokens": 32},
            )
        self.addCleanup(linker.close)
        self.assertEqual(linker.publish_generation(), peer_tier.guard.current_gen())
        with linker.unpublishing_evicted_keys(["k0"]):
            self.assertIsNotNone(peer_tier.guard._evict_pinned_by_pool)
        self.assertIsNone(peer_tier.guard._evict_pinned_by_pool)

    def test_pin_rejects_mismatched_deadline_identity_and_expired_deadline(self):
        guard = self._guard()
        pool = PoolName.KV
        guard.publish([(pool, "k0", 0, (pool, 0))])
        peer = SimpleNamespace(
            domain="dom0",
            layout_id="lay0",
            identity="inst-2",
            guard=guard,
            full_pools={pool},
            terminal_pools={pool},
            buffers={},
            _resolve_ttl_and_deadline=PeerTier._resolve_ttl_and_deadline,
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            PeerTier._dispatch(
                peer,
                {
                    "domain": "dom0",
                    "layout": "lay0",
                    "action": "pin",
                    "lease": "l-old",
                    "ttl": 10.0,
                    "deadline_identity": "inst-1",
                    "deadline": time.monotonic() + 10.0,
                    "transfers": {pool: ["k0"]},
                },
            )
        # Unpin targeting an older restarted peer instance is a safe no-op.
        self.assertEqual(
            PeerTier._dispatch(
                peer,
                {
                    "domain": "dom0",
                    "layout": "lay0",
                    "action": "unpin",
                    "lease": "l-old",
                    "ttl": 10.0,
                    "deadline_identity": "inst-1",
                    "deadline": time.monotonic() + 10.0,
                },
            ),
            {},
        )
        with self.assertRaisesRegex(ValueError, "Expired or invalid Pin"):
            guard.pin(
                "l-expired",
                10.0,
                {pool: ["k0"]},
                deadline=time.monotonic() - 0.1,
            )


class TestSupernodeWriteBackDelegation(CustomTestCase):
    def _make_linker(self, peer_tier, fallback, page_size: int = 2):
        with (
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker.create_peer_tier",
                return_value=peer_tier,
            ),
            patch(
                "sglang.srt.mem_cache.storage.supernode.linker._create_fallback_linkers",
                return_value=((fallback,), fallback),
            ),
        ):
            linker = SupernodeLinker(
                server_args=None,
                params=SimpleNamespace(page_size=page_size),
                components=set(),
                extra_config={"max_prefetch_tokens": 32},
            )
        self.addCleanup(linker.close)
        return linker

    def test_wrapper_offload_nodes_touches_through_supernode(self):
        from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
            UnifiedCacheLinkerWrapper,
        )

        class _TouchingFallback(_FakeFallbackLinker):
            wants_prefix_touch = True

            def __init__(self):
                super().__init__()
                self.touched: list[list[str]] = []

            def touch_prefix(self, keys: list[str]) -> None:
                self.touched.append(list(keys))

        fallback = _TouchingFallback()
        linker = self._make_linker(None, fallback)
        cache = SimpleNamespace(
            components={},
            _components_tuple=(),
            tree_components=(),
            window_slots=lambda: (),
            token_to_kv_pool_allocator=None,
            pp_size=1,
            write_through_threshold=1,
            page_size=1,
            metrics_collector=None,
            tree_core=SimpleNamespace(
                build_external_linker_offload_transfers=lambda node_id: ["t"],
                get_prefix_hash_values=lambda node_id: ["h0"],
                get_hash_values=lambda node_id: ["h1"],
            ),
        )
        wrapper = UnifiedCacheLinkerWrapper(cache, linker)
        offloaded = []
        wrapper._offload_node = lambda node_id, transfers: offloaded.append(node_id)
        wrapper.offload_nodes([11])
        self.assertEqual(offloaded, [11])
        self.assertEqual(fallback.touched, [["h0", "h1"]])

    def test_no_touch_when_fallback_does_not_want_it(self):
        class _TouchingFallback(_FakeFallbackLinker):
            wants_prefix_touch = False

            def __init__(self):
                super().__init__()
                self.touched: list[list[str]] = []

            def touch_prefix(self, keys: list[str]) -> None:
                self.touched.append(list(keys))

        fallback = _TouchingFallback()
        linker = self._make_linker(None, fallback)
        self.assertFalse(linker.wants_prefix_touch)
        linker.touch_prefix(["h0"])
        self.assertEqual(fallback.touched, [])

    def test_supernode_delegates_sync_and_async_evict_offload(self):
        class _WriteBackFallback(_FakeFallbackLinker):
            supports_async_evict_offload = True

            def __init__(self):
                super().__init__()
                self.sync_calls = []
                self.async_calls = []

            def offload_sync(self, transfers, wait_ready: bool = True) -> bool:
                self.sync_calls.append((list(transfers), wait_ready))
                return True

            def offload_async_evict(self, transfers, wait_ready: bool = True):
                fut: Future[bool] = Future()
                fut.set_result(True)
                self.async_calls.append((list(transfers), wait_ready))
                return fut

        fallback = _WriteBackFallback()
        linker = self._make_linker(None, fallback)
        transfer = PoolTransfer(
            name=PoolName.KV,
            keys=["p0"],
            device_indices=torch.tensor([0, 1], dtype=torch.int64),
        )
        self.assertTrue(linker.offload_sync([transfer], wait_ready=False))
        self.assertEqual(len(fallback.sync_calls), 1)
        self.assertFalse(fallback.sync_calls[0][1])
        self.assertTrue(linker.supports_async_evict_offload)
        fut = linker.offload_async_evict([transfer], wait_ready=False)
        self.assertIsNotNone(fut)
        self.assertTrue(fut.result())
        self.assertEqual(len(fallback.async_calls), 1)
        self.assertFalse(fallback.async_calls[0][1])

    def test_async_eviction_write_back_deferred_free_unpublishes_and_touches(self):
        from array import array
        from contextlib import contextmanager

        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.runtime_context import get_context
        from sglang.test.kits.unified_radix_cache import fixtures as shared_cache_suite
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        class _FakeGuard:
            def __init__(self):
                self.catalog: set[str] = set()
                self.unpublished: list[str] = []

            def current_gen(self):
                return 0

            @contextmanager
            def unpublishing_keys(self, keys, max_gen=None):
                for key in keys:
                    self.catalog.discard(key)
                    self.unpublished.append(key)
                yield

        class _PeerTier:
            def __init__(self):
                self.domain = "dom0"
                self.sources = ("peer0",)
                self.pools = {PoolName.KV: SimpleNamespace(page_size=2)}
                self.layer_done_counter = object()
                self.guard = _FakeGuard()

            def pinned_slots(self, pool):
                return 0

            def publish_inserted_kv(self, transfers):
                for transfer in transfers:
                    if transfer.name == PoolName.KV:
                        self.guard.catalog.update(transfer.keys)
                return None

            def reset(self):
                pass

            def close(self):
                pass

        class _AsyncFallback(_FakeFallbackLinker):
            wants_prefix_touch = True
            supports_async_evict_offload = True

            def __init__(self):
                super().__init__()
                self.touched: list[list[str]] = []
                self.sync_calls = []
                self.evict_futures = []

            def touch_prefix(self, keys: list[str]) -> None:
                self.touched.append(list(keys))

            def offload_sync(self, transfers, wait_ready: bool = True) -> bool:
                self.sync_calls.append((list(transfers), wait_ready))
                return True

            def offload_async_evict(self, transfers, wait_ready: bool = True):
                fut: Future[bool] = Future()
                fut.set_running_or_notify_cancel()
                keys = list(next(t.keys for t in transfers if t.name == PoolName.KV))
                self.evict_futures.append((keys, wait_ready, fut))
                return fut

        def _build(ratio: float):
            cfg = CacheConfig(
                page_size=2,
                components=(ComponentType.FULL,),
                kv_size=32,
                num_layers=2,
                full_attention_layer_ids=(0,),
            )
            with patch.object(shared_cache_suite, "get_device", return_value="cpu"):
                cache, allocator, _ = build_fixture(cfg, tree_core_backend="python")
            peer = _PeerTier()
            fallback = _AsyncFallback()
            linker = self._make_linker(peer, fallback, page_size=cfg.page_size)
            linker.prefetch_async_lookup = True
            linker.write_policy = "write_back"
            linker.write_back_headroom_ratio = ratio
            with get_context().override_server_args(
                hicache_storage_prefetch_policy="best_effort",
                unified_cache_external_linker_config={
                    "load_mode": "prefetch",
                    "prefetch_policy": "wait_complete",
                    "prefetch_timeout_base": 1,
                    "prefetch_timeout_per_ki_token": 512,
                    "write_policy": "write_back",
                    "write_back_headroom_ratio": ratio,
                },
            ):
                cache.init_cache_linker(linker)
            self.addCleanup(cache.linker.close)
            return cache, allocator, peer, fallback

        # 1) Async deferred free holds HBM slots and catalog entries until future completes.
        cache, allocator, peer, fallback = _build(0.04)
        tokens = [71, 72]
        slots = allocator.alloc(len(tokens))
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=slots, inserted_len=len(tokens)
            )
        )
        cache.check_hicache_events()
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        keys = list(cache.tree_core.get_hash_values(match.last_device_node))
        self.assertIn(keys[0], peer.guard.catalog)
        avail_before = allocator.available_size()

        self.assertEqual(cache._drain_for_linker_write_back(2), 2)
        self.assertEqual(len(fallback.evict_futures), 1)
        self.assertEqual(allocator.available_size(), avail_before)
        self.assertIn(keys[0], peer.guard.catalog)

        fallback.evict_futures[0][2].set_result(True)
        cache.check_hicache_events()
        self.assertEqual(allocator.available_size(), avail_before + 2)
        self.assertNotIn(keys[0], peer.guard.catalog)
        self.assertIn(keys[0], peer.guard.unpublished)
        self.assertEqual(fallback.touched, [keys])
        self.assertFalse(cache.linker.pending_eviction_offloads)
        cache.sanity_check()

        # 2) Zero headroom stays on the synchronous write-back path.
        cache2, allocator2, _, fallback2 = _build(0.0)
        self.assertFalse(cache2.linker.supports_async_evict_write_back())
        slots2 = allocator2.alloc(2)
        cache2.insert(
            InsertParams(
                key=RadixKey(array("q", [91, 92])), value=slots2, inserted_len=2
            )
        )
        cache2.check_hicache_events()
        cache2.evict(EvictParams(num_tokens=2))
        self.assertEqual(len(fallback2.sync_calls), 1)
        self.assertEqual(fallback2.evict_futures, [])
        cache2.sanity_check()


if __name__ == "__main__":
    unittest.main()
