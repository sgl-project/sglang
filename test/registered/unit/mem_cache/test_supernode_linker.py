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

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.supernode.linker import (
    SupernodeLinker,
    _join_transfers,
)
from sglang.srt.mem_cache.storage.supernode.peer import PeerTier, SlotGuard
from sglang.srt.mem_cache.storage.supernode.transport import (
    ControlService,
    NVLinkTransport,
    _row_runs,
    create_peer_transport,
    rpc,
)
from sglang.srt.mem_cache.unified_cache.linker_config import (
    parse_supernode_fallbacks,
    requires_fabric_backend,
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
        self.direct_calls: list[list[PoolTransfer]] = []
        self.direct_future: Future[bool] = Future()
        self.offload_calls = 0

    def lookup_coverage(self, transfers, hashes, rid=""):
        return self.coverage

    def prefetch(self, transfers):
        self.prefetch_calls.append(transfers)
        fut: Future[bool] = Future()
        self.prefetch_futures.append(fut)
        return fut

    def prefetch_direct(self, transfers):
        self.direct_calls.append(transfers)
        return self.direct_future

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
        """Evicting a pinned slot drops its resident count to zero while the
        allocator waits for unpin and drain."""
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
            allocator, PoolName.MAMBA, drain_methods=("available_size", "_do_alloc")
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
        self.assertIn((PoolName.MAMBA, 10), guard.deferred_releases)

        # Unpinning releases the lease; next allocator drain returns slot 10.
        guard.unpin("lease-1", ttl)
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.MAMBA], 0)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.MAMBA], 0)
        allocator.available_size()
        self.assertEqual(released, [[11], [10]])
        self.assertFalse(guard.deferred_releases)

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
        self.assertFalse(guard.published_by_key)


class TestSupernodeTransport(CustomTestCase):
    def test_transport_and_pool_agree_on_aliases(self):
        for spec, fabric in (
            ("nvlink_ipc", False),
            ("ipc", False),
            ({"backend": " IPC "}, False),
            ("nvlink_fabric", True),
            ("fabric", True),
            ({"backend": " FABRIC "}, True),
        ):
            peer = {"transport": spec}
            memory = SimpleNamespace(
                enable_unified_cache_external_linker=True,
                unified_cache_external_linker_backend="supernode",
                unified_cache_external_linker_config={"peer": peer},
            )
            with (
                self.subTest(spec=spec),
                patch(
                    "sglang.srt.mem_cache.storage.supernode.transport.NVLinkTransport"
                ) as transport,
            ):
                self.assertIs(requires_fabric_backend(memory), fabric)
                create_peer_transport(0, peer)
                transport.assert_called_once_with(0, fabric=fabric)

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
            parse_supernode_fallbacks(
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

    def _submit_plan(self, linker, *coverage):
        pages, submit = linker.select_prefetch_path(
            result=coverage,
            num_pages=4,
            prefetch_size=lambda _: 0,
            reduce=lambda *_: None,
        )
        self.assertEqual(pages, 4)
        transfer = PoolTransfer(
            name=PoolName.KV,
            keys=["h1", "h2", "h3", "h4"],
            device_indices=torch.arange(8),
        )
        return submit([transfer])

    def test_peer_failure_retries_full_prefix_only_at_valid_storage_end(self):
        incomplete, backup = _FakeFallbackLinker(), _FakeFallbackLinker()
        linker, _, _, peer_futures = self._make_linker(fallbacks=(incomplete, backup))
        pages = [1, 2, 3, 4]
        result = self._submit_plan(linker, pages, [4], pages, [3], pages, [4])
        self.assertFalse(backup.direct_calls)
        peer_futures[0].set_exception(RuntimeError("peer died"))
        self.assertFalse(incomplete.direct_calls)
        self.assertEqual(backup.direct_calls[0][0].keys, ["h1", "h2", "h3", "h4"])
        self.assertFalse(result.cancel())
        self.assertFalse(result.done())
        backup.direct_future.set_result(True)
        self.assertTrue(result.result(timeout=1))

    def test_peer_success_skips_storage(self):
        backup = _FakeFallbackLinker()
        linker, _, _, peer_futures = self._make_linker(fallbacks=(backup,))
        pages = [1, 2, 3, 4]
        result = self._submit_plan(linker, pages, [4], pages, [4])
        peer_futures[0].set_result(True)
        self.assertTrue(result.result(timeout=1))
        self.assertFalse(backup.prefetch_calls)
        self.assertFalse(backup.direct_calls)

    def test_spliced_retry_preserves_suffix_and_waits_for_both_reads(self):
        for retry_first in (True, False):
            with self.subTest(retry_first=retry_first):
                suffix, backup = _FakeFallbackLinker(), _FakeFallbackLinker()
                linker, _, _, peer_futures = self._make_linker(
                    fallbacks=(suffix, backup)
                )
                result = self._submit_plan(linker, [1, 2], [], [3, 4], [4], [1, 2], [])
                peer_futures[0].set_result(False)
                self.assertEqual(suffix.prefetch_calls[0][0].keys, ["h3", "h4"])
                self.assertFalse(suffix.direct_calls)
                prefix = backup.direct_calls[0][0]
                self.assertEqual(prefix.keys, ["h1", "h2"])
                self.assertEqual(prefix.device_indices.tolist(), [0, 1, 2, 3])
                first, last = backup.direct_future, suffix.prefetch_futures[0]
                if not retry_first:
                    first, last = last, first
                first.set_result(True)
                self.assertFalse(result.done())
                last.set_result(True)
                self.assertTrue(result.result(timeout=1))
                self.assertEqual(len(suffix.prefetch_calls), 1)

    def test_spliced_retry_rejects_gapped_backup(self):
        suffix, backup = _FakeFallbackLinker(), _FakeFallbackLinker()
        linker, _, _, peer_futures = self._make_linker(fallbacks=(suffix, backup))
        result = self._submit_plan(linker, [1, 2], [], [3, 4], [4], [2], [2])
        peer_futures[0].set_result(False)
        suffix.prefetch_futures[0].set_result(True)
        self.assertFalse(result.result(timeout=1))
        self.assertFalse(backup.direct_calls)

    def test_peer_submission_error_still_reads_both_spans(self):
        suffix, backup = _FakeFallbackLinker(), _FakeFallbackLinker()
        linker, peer, _, _ = self._make_linker(fallbacks=(suffix, backup))
        peer.prefetch.side_effect = RuntimeError("peer unavailable")
        result = self._submit_plan(linker, [1, 2], [], [3, 4], [4], [1, 2], [])
        backup.direct_future.set_result(True)
        self.assertFalse(result.done())
        suffix.prefetch_futures[0].set_result(True)
        self.assertTrue(result.result(timeout=1))

    def test_discard_waits_for_active_writes_and_skips_retry(self):
        suffix, backup = _FakeFallbackLinker(), _FakeFallbackLinker()
        linker, _, _, peer_futures = self._make_linker(fallbacks=(suffix, backup))
        result = self._submit_plan(linker, [1, 2], [], [3, 4], [4], [1, 2], [])
        self.assertFalse(result.cancel())
        self.assertFalse(result.done())
        peer_futures[0].set_result(False)
        self.assertFalse(backup.direct_calls)
        self.assertFalse(result.done())
        suffix.prefetch_futures[0].set_result(True)
        self.assertFalse(result.result(timeout=1))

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

    def test_forwards_refresh_device_hits_and_leases_to_opt_in_fallbacks(self):
        idle = _FakeFallbackLinker()
        active = _FakeFallbackLinker()
        active.refresh_device_hits = True
        idle_calls = []
        active_calls = []
        idle.refresh_leases = idle_calls.append
        active.refresh_leases = active_calls.append

        plain, _, _, _ = self._make_linker(fallbacks=(idle,))
        self.assertFalse(plain.refresh_device_hits)

        linker, _, _, _ = self._make_linker(fallbacks=(idle, active))
        self.assertTrue(linker.refresh_device_hits)
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["h1", "h2"]),
            PoolTransfer(
                name=PoolName.SWA,
                keys=["h2"],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            ),
        ]
        linker.refresh_leases(transfers)
        self.assertEqual(idle_calls, [])
        self.assertEqual(active_calls, [transfers])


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


class TestSlotGuardTTL(CustomTestCase):
    """Relative TTL pin/unpin is immune to wall-clock skew."""

    def _guard(self):
        guard = SlotGuard(on_publication_change=lambda changes: None)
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
            per_page_pools={PoolName.KV},
            prefix_end_pools={PoolName.KV},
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


class TestEvictionScope(CustomTestCase):
    def _guard(self, num_slots: int = 4, pool: PoolName = PoolName.KV):
        guard = SlotGuard(on_publication_change=lambda changes: None)
        for i in range(num_slots):
            guard.publish([(pool, f"k{i}", 0, (pool, i))])
        self.released = []
        guard.releasers[pool] = self.released.append
        return guard

    def _transfers(self, *slots, pool=PoolName.KV):
        return [
            PoolTransfer(
                name=pool,
                keys=[f"k{i}" for i in slots],
                device_indices=torch.tensor(slots, dtype=torch.int64),
            )
        ]

    def _no_readback(self):
        return patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("unexpected readback")
        )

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
        transfers = self._transfers(0, 1, 2, 3)
        batch = transfers[0].device_indices
        with guard.eviction_scope(transfers), self._no_readback():
            guard.release(PoolName.KV, batch)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], batch))
        self.assertFalse(guard.published_by_key)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_pinned_slot_is_filtered_on_device_and_deferred(self):
        guard = self._guard()
        guard.pin("lease-e", 15.0, {PoolName.KV: ["k2"]})
        transfers = self._transfers(0, 1, 2, 3)
        batch = transfers[0].device_indices
        with guard.eviction_scope(transfers), self._no_readback():
            guard.release(PoolName.KV, batch)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1, 3])))
        self.assertIn((PoolName.KV, 2), guard.deferred_releases)
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.KV], 1)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.KV], 0)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

        guard.unpin("lease-e", 15.0)
        self._assert_slot_guard_invariants(guard, PoolName.KV)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2])))
        self.assertFalse(guard.deferred_releases)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_unpin_before_release_frees_inline_without_leak(self):
        guard = self._guard()
        guard.pin("lease-f", 15.0, {PoolName.KV: ["k2"]})
        transfers = self._transfers(0, 1, 2, 3)
        batch = transfers[0].device_indices
        with guard.eviction_scope(transfers), self._no_readback():
            self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.KV], 0)
            self._assert_slot_guard_invariants(guard, PoolName.KV)
            guard.unpin("lease-f", 15.0)
            self._assert_slot_guard_invariants(guard, PoolName.KV)
            guard.release(PoolName.KV, batch)
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], batch))
        self.assertFalse(guard.deferred_releases)
        guard.drain()
        self.assertEqual(len(self.released), 1)
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_release_outside_eviction_invalidates_only_released_slots(self):
        guard = self._guard()
        guard.release(PoolName.KV, torch.tensor([0, 2]))
        self.assertEqual(set(guard.published_by_key), {"k1", "k3"})
        self.assertEqual([b.tolist() for b in self.released], [[0, 2]])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_grouped_segment_and_raw_free_return_each_page_once(self):
        allocator = PagedTokenToKVPoolAllocator(
            size=8,
            page_size=2,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        guard = SlotGuard(lambda _: None)
        pool = PoolName.KV
        guard.attach(allocator, pool, drain_methods=("available_size",))
        tokens = allocator.alloc(8)
        guard.publish([(pool, f"k{i}", i, (pool, i)) for i in range(1, 5)])
        guard.pin("reader", 15.0, {pool: ["k2", "k4"]})
        segment = tokens[:6]
        transfer = PoolTransfer(
            name=pool, keys=["k1", "k2", "k3"], device_indices=segment
        )
        allocator.free_group_begin()
        with guard.eviction_scope([transfer]), self._no_readback():
            allocator.free_segment(segment.view_as(segment), start_pos=0)
        self.assertIn((pool, 2), guard.deferred_releases)
        allocator.free(free_index=tokens[6:])
        allocator.free_group_end()
        self.assertEqual(sorted(allocator.get_all_free_pages().tolist()), [1, 3])
        self.assertFalse(guard.published_by_key)

        allocator.free_group_begin()
        allocator.free(tokens[2:4])
        guard.unpin("reader", 15.0)
        self.assertEqual(allocator.available_size(), 4)
        allocator.free_group_end()
        self.assertEqual(allocator.available_size(), 8)
        self.assertEqual(sorted(allocator.get_all_free_pages().tolist()), [1, 2, 3, 4])

    def test_unrelated_same_length_release_checks_actual_slots(self):
        guard = self._guard()
        pool = PoolName.KV
        guard.pin("reader", 15.0, {pool: ["k2"]})
        indices = torch.arange(4)
        transfer = PoolTransfer(
            name=pool, keys=["k0", "k1"], device_indices=indices[:2]
        )
        with guard.eviction_scope([transfer]):
            guard.release(pool, indices[2:])
        self.assertFalse(guard.published_by_key)
        self.assertEqual([b.tolist() for b in self.released], [[3]])
        guard.unpin("reader", 15.0)
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[3], [2]])

    def test_multi_release_in_eviction_scope_never_double_frees_pinned_slot(self):
        guard = self._guard()
        guard.pin("lease-multi", 15.0, {PoolName.KV: ["k2"]})
        with guard.eviction_scope(self._transfers(0, 1, 2, 3)):
            guard.release(PoolName.KV, torch.tensor([0, 1]))
            guard.release(PoolName.KV, torch.tensor([2, 3]))
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1])))
        self.assertTrue(torch.equal(self.released[1], torch.tensor([3])))
        self.assertIn((PoolName.KV, 2), guard.deferred_releases)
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
        with guard.eviction_scope(self._transfers(0, 1, 2, 3)):
            guard.release(PoolName.KV, torch.tensor([0, 1]))
            self.assertNotIn((PoolName.KV, 2), guard.deferred_releases)
            guard.unpin("lease-between", 15.0)
            guard.release(PoolName.KV, torch.tensor([2, 3]))
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([0, 1])))
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2, 3])))
        self.assertFalse(guard.deferred_releases)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1, 2, 3])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_partial_release_does_not_defer_unreleased_pinned_slot(self):
        guard = self._guard()
        guard.pin("lease-partial", 15.0, {PoolName.KV: ["k2"]})
        with guard.eviction_scope(self._transfers(0, 1, 2, 3)):
            # The allocator has only requested slots 0 and 1 so far.
            guard.release(PoolName.KV, torch.tensor([0, 1]))
        self.assertNotIn((PoolName.KV, 2), guard.deferred_releases)
        guard.unpin("lease-partial", 15.0)
        guard.drain()
        freed = sorted(int(v) for batch in self.released for v in batch.tolist())
        self.assertEqual(freed, [0, 1])
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_partial_release_protects_slot_across_evictions(self):
        guard = self._guard()
        pool = PoolName.KV
        for lease in ("first", "second"):
            guard.pin(lease, 15.0, {pool: ["k2"]})

        with guard.eviction_scope(self._transfers(0, 1, 2)):
            guard.release(pool, torch.tensor([0, 1]))
        self.assertNotIn((pool, 2), guard.deferred_releases)
        guard.unpin("first", 15.0)
        guard.drain()

        # k2 is unpublished, but its slot still has a reader.
        with guard.eviction_scope(self._transfers(2, 3)):
            guard.release(pool, torch.tensor([2, 3]))
        self.assertEqual([batch.tolist() for batch in self.released], [[0, 1], [3]])
        self.assertIn((pool, 2), guard.deferred_releases)
        guard.unpin("second", 15.0)
        guard.drain()
        guard.drain()
        self.assertEqual(
            [batch.tolist() for batch in self.released], [[0, 1], [3], [2]]
        )
        self.assertFalse(guard.deferred_releases)
        self._assert_slot_guard_invariants(guard, pool)

    def test_repeated_release_across_evictions_waits_for_drain(self):
        """Repeated frees before drain must return a leased slot exactly once."""
        pool = PoolName.KV
        guard = self._guard(num_slots=2)
        guard.pin("reader", 15.0, {pool: ["k0"]})
        with guard.eviction_scope(self._transfers(0)):
            guard.release(pool, torch.tensor([0]))
        with guard.eviction_scope(self._transfers(0, 1)):
            guard.release(pool, torch.tensor([0, 1]))
        self.assertEqual([b.tolist() for b in self.released], [[1]])
        guard.unpin("reader", 15.0)
        with guard.eviction_scope([]):
            guard.release(pool, torch.tensor([0]))
        guard.release(pool, torch.tensor([0]))
        self.assertEqual([b.tolist() for b in self.released], [[1]])
        guard.drain()
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[1], [0]])

    def test_shared_slot_loses_aliases_only_on_physical_release(self):
        """A freed slot must disappear from every alias, even without a reader."""
        pool = PoolName.KV
        guard = self._guard()
        guard.publish([(pool, "a", 1, (pool, 1)), (pool, "b", 2, (pool, 2))])
        guard.pin("reader", 15.0, {pool: ["a"]})
        with guard.eviction_scope(self._transfers(0, 1, 2)):
            guard.release(pool, torch.tensor([0]))
        guard.unpin("reader", 15.0)
        self.assertEqual(guard.lookup_prefix_coverage(["a", "b"], {pool}, set())[0], 2)
        guard.pin("next-reader", 15.0, {pool: ["a"]})
        with guard.eviction_scope(self._transfers(3)):
            guard.release(pool, torch.tensor([1, 2, 3]))
        self.assertFalse(guard.published_by_key)
        self._assert_slot_guard_invariants(guard, pool)
        self.assertEqual([b.tolist() for b in self.released], [[0], [2, 3]])
        guard.unpin("next-reader", 15.0)
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[0], [2, 3], [1]])

    def test_unpin_between_evictions_releases_inline(self):
        pool = PoolName.MAMBA
        guard = self._guard(pool=pool)
        guard.pin("lease", 15.0, {pool: ["k2"]})
        with guard.eviction_scope(self._transfers(2, pool=pool)):
            pass
        guard.unpin("lease", 15.0)
        guard.drain()
        self.assertFalse(self.released)
        with guard.eviction_scope(self._transfers(2, pool=pool)):
            guard.release(pool, torch.tensor([2]))
        guard.drain()
        self.assertEqual([batch.tolist() for batch in self.released], [[2]])
        self._assert_slot_guard_invariants(guard, pool)

    def test_empty_batch_release_preserves_pinned_ids(self):
        guard = self._guard()
        guard.pin("lease-empty", 15.0, {PoolName.KV: ["k2"]})
        empty = torch.empty(0, dtype=torch.int64)
        with guard.eviction_scope(self._transfers(0, 1, 2, 3)):
            guard.release(PoolName.KV, empty)
            self.assertEqual(self.released, [])
            guard.release(PoolName.KV, torch.tensor([2, 3]))
        self.assertEqual(len(self.released), 1)
        self.assertTrue(torch.equal(self.released[0], torch.tensor([3])))
        self.assertIn((PoolName.KV, 2), guard.deferred_releases)
        guard.unpin("lease-empty", 15.0)
        guard.drain()
        self.assertEqual(len(self.released), 2)
        self.assertTrue(torch.equal(self.released[1], torch.tensor([2])))
        self._assert_slot_guard_invariants(guard, PoolName.KV)

    def test_publication_rejects_slot_changes_before_eviction(self):
        """A conflicting placement must leave the entire publication unapplied."""
        pool = PoolName.KV
        guard = self._guard(num_slots=1)
        guard.pin("reader", 15.0, {pool: ["k0"]})
        for key in ("k0", "k1"):
            with self.assertRaisesRegex(RuntimeError, "before eviction"):
                guard.publish([(pool, "k1", 1, (pool, 1)), (pool, key, 2, (pool, 2))])
            self.assertNotIn("k1", guard.published_by_key)
        self.assertEqual(guard.pin("next", 15.0, {pool: ["k0"]}), {pool: [0]})
        self._assert_slot_guard_invariants(guard, pool)

    def test_delayed_free_after_reinsertion_preserves_both_readers(self):
        """An old grouped free must leave the reinserted page available to peers."""
        pool = PoolName.KV
        guard = self._guard(num_slots=2)
        guard.pin("old", 15.0, {pool: ["k0"]})
        with guard.eviction_scope(self._transfers(0, 1)):
            guard.release(pool, torch.tensor([1]))
        self.assertFalse(guard.published_by_key)
        guard.publish([(pool, "k0", 10, (pool, 10))])
        guard.release(pool, torch.tensor([0]))
        self.assertEqual(guard.pin("new", 15.0, {pool: ["k0"]}), {pool: [10]})
        self.assertEqual([b.tolist() for b in self.released], [[1]])
        guard.unpin("old", 15.0)
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[1], [0]])
        self._assert_slot_guard_invariants(guard, pool)

        with guard.eviction_scope(self._transfers(0)):
            guard.release(pool, torch.tensor([10]))
        self.assertFalse(guard.published_by_key)
        self.assertEqual([b.tolist() for b in self.released], [[1], [0]])
        guard.unpin("new", 15.0)
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[1], [0], [10]])

    def test_mamba_reinsertion_refreshes_same_kv_slot(self):
        """Rebuilding a checkpoint preserves the leased KV page and old state."""
        kv, state = PoolName.KV, PoolName.MAMBA
        guard = self._guard(num_slots=1)
        guard.releasers[state] = guard.releasers[kv]
        guard.publish([(state, "k0", 5, (state, 5))])
        guard.pin("reader", 15.0, {kv: ["k0"], state: ["k0"]})
        guard.release(state, torch.tensor([5]))
        self.assertEqual(guard.published_by_key["k0"], {kv: (0, (kv, 0))})
        guard.publish([(kv, "k0", 0, (kv, 0)), (state, "k0", 7, (state, 7))])
        self.assertEqual(
            guard.pin("next", 15.0, {kv: ["k0"], state: ["k0"]}),
            {kv: [0], state: [7]},
        )
        self.assertFalse(self.released)
        guard.unpin("reader", 15.0)
        guard.drain()
        self.assertEqual([b.tolist() for b in self.released], [[5]])
        for pool in (kv, state):
            self._assert_slot_guard_invariants(guard, pool)

    def test_linker_eviction_scope_reaches_the_slot_guard(self):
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
        with linker.eviction_scope(self._transfers(0)):
            self.assertNotIn("k0", peer_tier.guard.published_by_key)
        peer_tier.guard.release(PoolName.KV, torch.tensor([1]))
        self.assertNotIn("k1", peer_tier.guard.published_by_key)

    def test_pin_rejects_mismatched_deadline_identity_and_expired_deadline(self):
        guard = self._guard()
        pool = PoolName.KV
        guard.publish([(pool, "k0", 0, (pool, 0))])
        peer = SimpleNamespace(
            domain="dom0",
            layout_id="lay0",
            identity="inst-2",
            guard=guard,
            per_page_pools={pool},
            prefix_end_pools={pool},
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


if __name__ == "__main__":
    unittest.main()
