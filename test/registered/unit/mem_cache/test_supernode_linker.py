"""Unit tests for SupernodeLinker, SlotGuard, PeerTransport, and Mooncake coverage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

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
    _storage_sharing,
)
from sglang.srt.mem_cache.storage.supernode.linker import (
    SupernodeLinker,
    _join_transfers,
    _parse_fallback_specs,
)
from sglang.srt.mem_cache.storage.supernode.peer import SlotGuard
from sglang.srt.mem_cache.storage.supernode.transport import (
    ControlService,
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

        expires = time.time() + 10
        rows = guard.pin("lease-1", expires, {PoolName.MAMBA: ["k1"]})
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
        guard.unpin("lease-1", expires)
        self.assertEqual(guard.pinned_slots_by_pool[PoolName.MAMBA], 0)
        self.assertEqual(guard.resident_pinned_slots_by_pool[PoolName.MAMBA], 0)
        allocator.available_size()
        self.assertEqual(released, [[11], [10]])
        self.assertFalse(guard.deferred)

    def test_unpin_fences_late_or_duplicate_pin_and_clear_rejects_active_pin(self):
        guard = SlotGuard(lambda _: None)
        guard.publish([(PoolName.KV, "k1", 0, (PoolName.KV, 0))])
        expires = time.time() + 10

        # Pre-cancelling a lease via unpin must fence a late-arriving pin.
        guard.unpin("late-lease", expires)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            guard.pin("late-lease", expires, {PoolName.KV: ["k1"]})

        # Active lease rejects duplicate pin and refuses pool/full clear.
        guard.pin("active", expires, {PoolName.KV: ["k1"]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            guard.pin("active", expires, {PoolName.KV: ["k1"]})
        with self.assertRaisesRegex(RuntimeError, "active remote readers"):
            guard.clear(PoolName.KV)
        with self.assertRaisesRegex(RuntimeError, "active remote readers"):
            guard.clear()

        guard.unpin("active", expires)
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

    def test_packed_mtp_key_suffix_isolates_from_non_draft(self):
        non_draft_pools = {
            PoolName.KV: SimpleNamespace(
                tp_replicated=True, dcp_sharded=False, packed_draft_layers=0
            ),
            PoolName.MAMBA: SimpleNamespace(
                tp_replicated=False, dcp_sharded=False, packed_draft_layers=0
            ),
        }
        packed_pools = {
            PoolName.KV: SimpleNamespace(
                tp_replicated=True, dcp_sharded=False, packed_draft_layers=2
            ),
            PoolName.MAMBA: SimpleNamespace(
                tp_replicated=False, dcp_sharded=False, packed_draft_layers=1
            ),
        }
        non_draft_suffixes, _, _ = _storage_sharing(
            non_draft_pools,
            rank_replicated=False,
            tp_rank=0,
            tp_size=2,
            attn_cp_rank=None,
            pp_rank=0,
            offload_owner=True,
            dcp_size=1,
            dcp_rank=0,
        )
        packed_suffixes, _, _ = _storage_sharing(
            packed_pools,
            rank_replicated=False,
            tp_rank=0,
            tp_size=2,
            attn_cp_rank=None,
            pp_rank=0,
            offload_owner=True,
            dcp_size=1,
            dcp_rank=0,
        )
        self.assertEqual(non_draft_suffixes, {PoolName.KV: "tpshared_v1_pp0"})
        self.assertEqual(
            packed_suffixes,
            {
                PoolName.KV: "tpshared_v1_pp0_mtp2",
                PoolName.MAMBA: "tp0_pp0_mtp1",
            },
        )


if __name__ == "__main__":
    unittest.main()
