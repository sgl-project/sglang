"""Shared helpers for base and extra test modules."""

from collections import defaultdict
from dataclasses import replace

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
)
from sglang.test.kits.unified_radix_cache import fixtures as shared_cache_suite


class _InMemoryUnifiedCacheLinker(UnifiedCacheLinker):
    """Controllable transport for shared Python/Rust TreeCore tests."""

    def __init__(self, stored_keys=None):
        self.layer_done_counter = object()
        self.pools = dict.fromkeys(PoolName)
        self.stored_keys = defaultdict(set) if stored_keys is None else stored_keys
        self.lookup_calls = []
        self.offload_calls = []
        self.pending_offloads = []
        self.queued_loads = {}
        self.started_loads = []
        self.load_landed = True
        self.completed_offloads = []

    @staticmethod
    def _clone_transfer(transfer):
        return replace(
            transfer,
            host_indices=(
                None if transfer.host_indices is None else transfer.host_indices.clone()
            ),
            device_indices=(
                None
                if transfer.device_indices is None
                else transfer.device_indices.clone()
            ),
            keys=None if transfer.keys is None else list(transfer.keys),
            nodes_to_load=(
                None if transfer.nodes_to_load is None else list(transfer.nodes_to_load)
            ),
        )

    @classmethod
    def _clone_transfers(cls, transfers):
        return [cls._clone_transfer(transfer) for transfer in transfers]

    def lookup(self, rid, transfers, key=None, device_hit_len=None):
        transfers = self._clone_transfers(transfers)
        self.lookup_calls.append((rid, transfers))
        by_pool = {transfer.name: transfer for transfer in transfers}
        kv = by_pool.get(PoolName.KV)
        if kv is None or not kv.keys:
            return []

        restorable = []
        for prefix_pages in range(1, len(kv.keys) + 1):
            if not set(kv.keys[:prefix_pages]) <= self.stored_keys[PoolName.KV]:
                continue
            for transfer in transfers:
                if transfer.name == PoolName.KV:
                    continue
                if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                    window_pages = max(1, len(transfer.keys or ()))
                    required = kv.keys[
                        max(0, prefix_pages - window_pages) : prefix_pages
                    ]
                else:
                    required = kv.keys[:prefix_pages]
                if not set(required) <= self.stored_keys[transfer.name]:
                    break
            else:
                restorable.append(prefix_pages)
        return restorable

    def load(self, rid, transfers):
        self.queued_loads[rid] = self._clone_transfers(transfers)
        return True

    def prefetch(self, rid, transfers):
        return None

    def start_layer_wise_loading(self):
        if not self.queued_loads:
            return -1
        rids = list(self.queued_loads)
        self.started_loads.append(rids)
        return len(self.started_loads) - 1

    def cancel_queued_load(self, rid):
        return self.queued_loads.pop(rid, None) is not None

    def finish_layer_wise_loading(self, counter_index):
        for rid in self.started_loads[counter_index]:
            self.queued_loads.pop(rid, None)
        return self.load_landed

    def offload(self, node_id, transfers, session_id=None):
        transfers = self._clone_transfers(transfers)
        self.offload_calls.append(transfers)
        self.pending_offloads.append(transfers)
        return True

    def num_completed_offloads(self):
        return len(self.completed_offloads)

    def pop_completed_offload(self):
        return self.completed_offloads.pop(0)

    def complete_next_offload(self, success):
        transfers = self.pending_offloads.pop(0)
        if success:
            for transfer in transfers:
                self.stored_keys[transfer.name].update(transfer.keys or ())
        self.completed_offloads.append(success)

    def reset(self):
        self.queued_loads.clear()
        self.pending_offloads.clear()
        self.completed_offloads.clear()

    def close(self):
        self.reset()


class _TreeCoreBackendTestMixin:
    tree_core_backend = "python"

    def setUp(self):
        previous = shared_cache_suite.TREE_CORE_TEST_BACKEND
        self.addCleanup(
            setattr,
            shared_cache_suite,
            "TREE_CORE_TEST_BACKEND",
            previous,
        )
        shared_cache_suite.TREE_CORE_TEST_BACKEND = self.tree_core_backend
        super().setUp()
