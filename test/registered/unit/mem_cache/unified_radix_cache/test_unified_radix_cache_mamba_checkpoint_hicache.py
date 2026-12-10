"""HiCache host-tier tests for recurrent-state checkpoint KV events.

With ``publish_recurrent_checkpoints`` on, a recurrent state that HiCache backs up
to host memory is announced in the host tier (``medium=CPU_PINNED``) next to the
GPU-tier events that ``test_mamba_checkpoint_kv_events.py`` covers. A host copy is
announced only once it is confirmed resident, and it is withdrawn from the host
tier only when that tier drops it:

* the write-through (or write-back) acknowledgement confirms a backup, never its
  submission, and a repeat acknowledgement publishes nothing;
* evicting the host copy publishes the host-tier removal, and a copy that was
  never announced is never withdrawn;
* evicting only the GPU copy leaves the host announcement alone, and a load-back
  publishes the GPU store and nothing for the host copy that stays;
* a host-only checkpoint (no GPU slot) is announced when it is committed.

Both tree-core backends are covered.
"""

import unittest
from array import array

from sglang.srt.disaggregation.kv_events import (
    RECURRENT_CHECKPOINT_GROUP_IDX,
    RECURRENT_CHECKPOINT_SPEC_KIND,
    BlockRemoved,
    BlockStored,
    StorageMedium,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    write_backup,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")

PAGE = 4
PREFIX = list(range(1, 2 * PAGE + 1))
EXTENDED = PREFIX + list(range(101, 101 + 2 * PAGE))
# An acknowledgement id that names no node, as a repeat acknowledgement would.
STALE_ACK = 10**9


def _is_checkpoint(event) -> bool:
    return event.kv_cache_spec_kind == RECURRENT_CHECKPOINT_SPEC_KIND


def _split(events):
    """(attention events, checkpoint events), each in emission order."""
    attention = [e for e in events if not _is_checkpoint(e)]
    checkpoints = [e for e in events if _is_checkpoint(e)]
    return attention, checkpoints


def _removal(block_hash, medium) -> BlockRemoved:
    return BlockRemoved(
        block_hashes=[block_hash],
        medium=medium,
        group_idx=RECURRENT_CHECKPOINT_GROUP_IDX,
        kv_cache_spec_kind=RECURRENT_CHECKPOINT_SPEC_KIND,
    )


class _MambaCheckpointHiCacheBase(UnifiedRadixCacheFixtures):
    tree_core_backend: str
    cfg = CacheConfig(
        page_size=PAGE,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=256,
        max_context_len=256,
        mamba_cache_size=8,
    )

    def _build(self, *, publish: bool = True, write_policy: str = "write_through"):
        cache, allocator, rtp = build_fixture(
            self.cfg,
            enable_kv_cache_events=True,
            publish_recurrent_checkpoints=publish,
            tree_core_backend=self.tree_core_backend,
            mamba_cache_chunk_size=PAGE,
        )
        self._init_hicache(cache, write_policy=write_policy)
        cache.take_events()
        return cache, allocator, rtp

    @staticmethod
    def _node_id(node):
        return node if isinstance(node, int) else node.id

    def _confirm_host_copy(self, cache, node):
        """Back ``node`` up and acknowledge it; return the (attention events,
        checkpoint events) that the acknowledgement published. Only host-tier
        checkpoint events can come from it."""
        cache.take_events()  # the GPU-tier events that cached the state
        self._backup_node(cache, node)
        attention, checkpoints = _split(cache.take_events())
        self.assertTrue(all(e.medium == StorageMedium.CPU for e in checkpoints))
        return attention, checkpoints

    def _assert_host_checkpoint(self, event, attention, parent_hash):
        self.assertIsInstance(event, BlockStored)
        self.assertEqual(event.medium, StorageMedium.CPU)
        self.assertEqual(event.group_idx, RECURRENT_CHECKPOINT_GROUP_IDX)
        self.assertEqual(event.kv_cache_spec_kind, RECURRENT_CHECKPOINT_SPEC_KIND)
        self.assertEqual(event.token_ids, [])
        self.assertEqual(event.block_size, PAGE)
        self.assertEqual(event.parent_block_hash, parent_hash)
        self.assertIsNone(event.ownership)
        # The state is keyed by the last page the attention host store announced.
        host_hashes = [
            h
            for e in attention
            if isinstance(e, BlockStored) and e.medium == StorageMedium.CPU
            for h in e.block_hashes
        ]
        self.assertTrue(host_hashes)
        self.assertEqual(event.block_hashes, host_hashes[-1:])

    def test_the_acknowledgement_confirms_the_host_copy_not_the_submission(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        node = match_prefix(cache, PREFIX).last_device_node
        cache.take_events()  # the GPU-tier events of the insert

        self.assertGreater(write_backup(cache, node, write_back=True), 0)
        _, submitted = _split(cache.take_events())
        self.assertEqual(submitted, [])

        cache.writing_check(write_back=True)
        attention, confirmed = _split(cache.take_events())
        self.assertEqual(len(confirmed), 1)
        self._assert_host_checkpoint(confirmed[0], attention, parent_hash=None)

    def test_a_repeat_acknowledgement_publishes_nothing(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        node = match_prefix(cache, PREFIX).last_device_node
        _, confirmed = self._confirm_host_copy(cache, node)
        self.assertEqual(len(confirmed), 1)

        # An auxiliary-only backup of an already backed-up node acknowledges the
        # node again; its attention pages are re-announced, its state is not.
        cache.tree_core.finish_write_through([self._node_id(node)], STALE_ACK)
        _, repeated = _split(cache.take_events())
        self.assertEqual(repeated, [])

    def test_host_eviction_withdraws_the_host_copy(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        node = match_prefix(cache, PREFIX).last_device_node
        _, confirmed = self._confirm_host_copy(cache, node)
        host_hash = confirmed[0].block_hashes[0]

        # Demote: the device copies go, so the GPU tier loses the state and the
        # host tier keeps it.
        cache.evict(EvictParams(num_tokens=len(PREFIX)))
        _, demoted = _split(cache.take_events())
        self.assertEqual(demoted, [_removal(host_hash, StorageMedium.GPU)])

        cache.evict_host(1, ComponentType.MAMBA)
        _, evicted = _split(cache.take_events())
        self.assertEqual(evicted, [_removal(host_hash, StorageMedium.CPU)])

    def test_a_gpu_tombstone_leaves_the_host_announcement_alone(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        self._insert(cache, allocator, rtp, EXTENDED)
        prefix_node = match_prefix(cache, PREFIX).last_device_node
        leaf = match_prefix(cache, EXTENDED).last_device_node
        # Backing the leaf up backs its parent up too, so both states are
        # announced on the host.
        _, announced = self._confirm_host_copy(cache, leaf)
        host_hashes = {
            h
            for e in announced
            if e.medium == StorageMedium.CPU
            for h in e.block_hashes
        }
        self.assertEqual(len(host_hashes), 2)

        # Only the prefix's GPU state goes (an internal tombstone): one GPU-tier
        # removal, and nothing for the host copy, which is still resident.
        self._evict_device_component(cache, prefix_node, ComponentType.MAMBA)
        _, tombstoned = _split(cache.take_events())
        self.assertEqual(len(tombstoned), 1)
        self.assertIsInstance(tombstoned[0], BlockRemoved)
        self.assertEqual(tombstoned[0].medium, StorageMedium.GPU)
        self.assertIn(tombstoned[0].block_hashes[0], host_hashes)

    def test_a_load_back_publishes_the_gpu_store_and_nothing_for_the_host(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        node = match_prefix(cache, PREFIX).last_device_node
        _, confirmed = self._confirm_host_copy(cache, node)
        host_hash = confirmed[0].block_hashes[0]
        cache.evict(EvictParams(num_tokens=len(PREFIX)))
        cache.take_events()

        self._load_back_node(cache, node)
        _, restored = _split(cache.take_events())
        self.assertEqual([e.medium for e in restored], [StorageMedium.GPU])
        self.assertIsInstance(restored[0], BlockStored)
        # The host copy stays and keeps its announcement: the same page is now
        # live in both tiers, and only the GPU tier was told.
        self.assertEqual(restored[0].block_hashes, [host_hash])

    def test_an_unbacked_state_tombstone_publishes_only_the_gpu_removal(self):
        cache, allocator, rtp = self._build()
        self._insert(cache, allocator, rtp, PREFIX)
        self._insert(cache, allocator, rtp, EXTENDED)
        cache.take_events()

        # No backup happened (write-through is not triggered), so the state has
        # no host copy to announce or withdraw.
        cache.evict(EvictParams(mamba_num=1))
        _, tombstoned = _split(cache.take_events())
        self.assertEqual([e.medium for e in tombstoned], [StorageMedium.GPU])
        self.assertTrue(all(isinstance(e, BlockRemoved) for e in tombstoned))

    def test_a_host_only_checkpoint_is_announced_when_it_is_committed(self):
        cache, allocator, rtp = self._build()
        host_pool = cache.host_pool_group.get_pool(PoolName.MAMBA)
        host_value = host_pool.alloc(1)
        self.assertIsNotNone(host_value)
        key = RadixKey(array("q", PREFIX))
        value = self._alloc(allocator, len(key))
        cache.insert(
            InsertParams(key=key, value=value[: len(key)], mamba_host_value=host_value)
        )
        attention, checkpoints = _split(cache.take_events())
        self.assertEqual(len(checkpoints), 1)
        event = checkpoints[0]
        self.assertEqual(event.medium, StorageMedium.CPU)
        # No GPU slot holds the state, so the GPU tier is told nothing.
        attention_hashes = [h for e in attention for h in e.block_hashes]
        self.assertEqual(event.block_hashes, attention_hashes[-1:])

    def test_the_option_off_publishes_no_checkpoint_events(self):
        cache, allocator, rtp = self._build(publish=False)
        self._insert(cache, allocator, rtp, PREFIX)
        node = match_prefix(cache, PREFIX).last_device_node
        self._backup_node(cache, node)
        cache.evict(EvictParams(num_tokens=len(PREFIX)))
        cache.evict_host(1, ComponentType.MAMBA)
        events = cache.take_events()
        self.assertTrue(events)
        self.assertEqual(_split(events)[1], [])


class TestMambaCheckpointHiCachePython(_MambaCheckpointHiCacheBase, CustomTestCase):
    tree_core_backend = "python"


class TestMambaCheckpointHiCacheRust(_MambaCheckpointHiCacheBase, CustomTestCase):
    tree_core_backend = "rust"


if __name__ == "__main__":
    unittest.main()
