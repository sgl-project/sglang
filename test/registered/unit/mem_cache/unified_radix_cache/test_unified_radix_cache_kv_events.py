import unittest
from array import array
from collections import defaultdict
from unittest import mock

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import (
    KV_COMPONENT_FULL,
    KV_COMPONENT_MAMBA,
    KV_COMPONENT_SWA,
    BlockRemoved,
    BlockStored,
    StorageMedium,
    kv_event_namespace_seed,
    namespaced_block_hash,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_events import page_rows
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeDeviceKV,
    MambaEvictExcessPathStates,
    RecoverEvictedSWA,
    RecoverSWAWithLockedFull,
    SWARebuild,
    UpdatePendingBackupOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    _rust_fallback_reason,
    resolve_tree_core_backend,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
from sglang.srt.mem_cache.utils import get_hash_str, hash_str_to_int64
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    node_children,
    node_token_ids,
    write_backup,
)
from sglang.test.kits.unified_radix_cache.kv_events import (
    LoraReq,
    UnifiedRadixCacheKVEventsFixtures,
    make_lora_names,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd")


class TestUnifiedRadixCacheKVEvents(UnifiedRadixCacheKVEventsFixtures, CustomTestCase):
    cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)

    def test_kv_events_store_and_remove_full_blocks(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache.take_events()  # Clear the reset event.

        seq = [1, 2, 3, 4]
        self._insert(cache, allocator, seq)
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 1)
        self.assertEqual(list(stored[0].token_ids), [1, 2, 3, 4])
        stored_hashes = self._event_hashes(stored)

        result = cache.evict(EvictParams(num_tokens=len(seq)))
        self.assertGreaterEqual(result.num_tokens_evicted, len(seq))
        removed = self._removed_events(cache, StorageMedium.GPU)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0].block_hashes, stored_hashes)

    def test_mm_routing_spans_match_across_tree_cores(self):
        """Both tree cores report the same label spans, only in the dynamo format."""
        label = "9e3779b97f4a7c15"
        pads = [11_000_000_001, 12_000_000_002, 13_000_000_003, 14_000_000_004]
        expected = {
            True: [[], [(0, 2, label)], [(0, 2, label)]],
            False: [[], [], []],
        }
        self.addCleanup(setattr, events, "MM_ROUTING_LABELS", events.MM_ROUTING_LABELS)
        for backend in ("python", "rust"):
            for dynamo_format in (True, False):
                with self.subTest(
                    tree_core_backend=backend, dynamo_format=dynamo_format
                ):
                    events.MM_ROUTING_LABELS = events.MmRoutingLabels()
                    cache, allocator, _ = build_fixture(
                        self.cfg,
                        enable_kv_cache_events=True,
                        dynamo_kv_event_format=dynamo_format,
                        tree_core_backend=backend,
                    )
                    # Only a dynamo-format recorder turns label registration on.
                    self.assertEqual(events.MM_ROUTING_LABELS.enabled, dynamo_format)
                    cache.take_events()
                    events.MM_ROUTING_LABELS.register(pads, label)
                    self._insert(cache, allocator, [1, 2] + pads)
                    stored = self._stored_events(cache, StorageMedium.GPU)
                    self.assertTrue(stored)
                    for event in stored:
                        self.assertIs(
                            event.request_cache_salt,
                            msgspec.UNSET,
                        )
                    spans = [
                        block_spans
                        for event in stored
                        for block_spans in (
                            event.mm_routing_spans or [[]] * len(event.block_hashes)
                        )
                    ]
                    self.assertEqual(spans, expected[dynamo_format])

    def test_cache_salt_is_included_in_store_and_remove_events(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache.take_events()

        seq = [1, 2, 3, 4]
        self._insert(cache, allocator, seq, cache_salt="tenant-a")
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].cache_salt, "tenant-a")
        salted_hashes = self._event_hashes(stored)

        cache.evict(EvictParams(num_tokens=len(seq)))
        removed = self._removed_events(cache, StorageMedium.GPU)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0].block_hashes, salted_hashes)

        unsalted, unsalted_allocator, _ = build_fixture(
            self.cfg, enable_kv_cache_events=True
        )
        unsalted.take_events()
        self._insert(unsalted, unsalted_allocator, seq)
        self.assertNotEqual(
            self._event_hashes(self._stored_events(unsalted, StorageMedium.GPU)),
            salted_hashes,
        )

    def test_request_cache_salt_survives_host_backup_and_load_back(self):
        for backend in ("python", "rust"):
            for user_salt in (None, "tenant-a"):
                with self.subTest(backend=backend, user_salt=user_salt):
                    cache, allocator, _ = build_fixture(
                        self.cfg,
                        enable_kv_cache_events=True,
                        dynamo_kv_event_format=True,
                        tree_core_backend=backend,
                    )
                    self._init_hicache(cache)
                    cache.take_events()
                    tokens = [1, 2, 3, 4]
                    internal_salt = "sglang-mm-v1:internal-identity"
                    self._insert(
                        cache,
                        allocator,
                        tokens,
                        cache_salt=internal_salt,
                        request_cache_salt=user_salt,
                    )
                    initial = self._stored_events(cache, StorageMedium.GPU)
                    leaf = cache.match_prefix(
                        MatchPrefixParams(
                            key=RadixKey(array("q", tokens), cache_salt=internal_salt)
                        )
                    ).last_device_node
                    self._backup_node(cache, leaf)
                    host = self._stored_events(cache, StorageMedium.CPU)
                    cache.evict(EvictParams(num_tokens=len(tokens)))
                    cache.take_events()
                    self._load_back_node(cache, leaf)
                    restored = self._stored_events(cache, StorageMedium.GPU)
                    for stored in (initial, host, restored):
                        self.assertTrue(stored)
                        self.assertEqual(
                            self._event_hashes(stored), self._event_hashes(initial)
                        )
                        for event in stored:
                            self.assertEqual(event.cache_salt, internal_salt)
                            self.assertEqual(event.request_cache_salt, user_salt)

    def test_session_id_is_attributed_without_changing_block_hash(self):
        cache_a, allocator_a, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache_a.take_events()
        self._insert(cache_a, allocator_a, [1, 2, 3, 4], session_id="session-a")
        stored_a = self._stored_events(cache_a, StorageMedium.GPU)
        self.assertEqual(len(stored_a), 1)
        self.assertEqual(stored_a[0].session_id, "session-a")

        cache_b, allocator_b, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache_b.take_events()
        self._insert(cache_b, allocator_b, [1, 2, 3, 4], session_id="session-b")
        stored_b = self._stored_events(cache_b, StorageMedium.GPU)
        self.assertEqual(stored_b[0].session_id, "session-b")
        self.assertEqual(self._event_hashes(stored_a), self._event_hashes(stored_b))

    def test_shared_prefix_hit_is_quiet_and_divergent_tails_are_attributed(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache.take_events()

        shared_prefix = [1, 2, 3, 4]
        self._insert(cache, allocator, shared_prefix, session_id="session-a")
        initial = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(initial), 1)
        shared_parent = initial[0].block_hashes[-1]

        self._insert(cache, allocator, shared_prefix, session_id="session-b")
        self.assertEqual(self._stored_events(cache, StorageMedium.GPU), [])

        self._insert(
            cache,
            allocator,
            shared_prefix + [5, 6],
            session_id="session-a",
        )
        session_a_tail = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(session_a_tail), 1)
        self.assertEqual(session_a_tail[0].parent_block_hash, shared_parent)
        self.assertEqual(list(session_a_tail[0].token_ids), [5, 6])
        self.assertEqual(session_a_tail[0].session_id, "session-a")

        self._insert(
            cache,
            allocator,
            shared_prefix + [7, 8],
            session_id="session-b",
        )
        session_b_tail = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(session_b_tail), 1)
        self.assertEqual(session_b_tail[0].parent_block_hash, shared_parent)
        self.assertEqual(list(session_b_tail[0].token_ids), [7, 8])
        self.assertEqual(session_b_tail[0].session_id, "session-b")

    def test_cache_salt_event_parentage_survives_node_split(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache.take_events()

        self._insert(cache, allocator, [1, 2, 3, 4], cache_salt="tenant-a")
        original = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(original), 1)
        self.assertEqual(len(original[0].block_hashes), 2)

        self._insert(cache, allocator, [1, 2, 5, 6], cache_salt="tenant-a")
        branch = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(branch), 1)
        self.assertEqual(branch[0].cache_salt, "tenant-a")
        self.assertEqual(branch[0].parent_block_hash, original[0].block_hashes[0])
        self.assertEqual(list(branch[0].token_ids), [5, 6])

    def test_event_hashes_depend_on_cache_salt_but_not_extra_key(self):
        def stored_hashes(*, extra_key=None, cache_salt=None):
            cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
            cache.take_events()
            self._insert(
                cache,
                allocator,
                [1, 2, 3, 4],
                extra_key=extra_key,
                cache_salt=cache_salt,
            )
            return self._event_hashes(self._stored_events(cache, StorageMedium.GPU))

        self.assertNotEqual(
            stored_hashes(cache_salt="tenant-a"),
            stored_hashes(cache_salt="tenant-b"),
        )
        self.assertEqual(
            stored_hashes(extra_key="adapter-a", cache_salt="tenant-a"),
            stored_hashes(extra_key="adapter-b", cache_salt="tenant-a"),
        )

    def test_lora_external_ids_separate_adapter_loads(self):
        lora_names, _reqs = make_lora_names(
            **{
                "uuid-a": "adapter-a",
                "user|uuid-a2": "adapter-a",
                "uuid-b": "adapter-b",
            }
        )

        def store_then_evict(extra_key):
            cache, allocator, _ = build_fixture(
                self.cfg, enable_kv_cache_events=True, kv_event_lora_names=lora_names
            )
            cache.take_events()
            self._insert(cache, allocator, [1, 2, 3, 4], extra_key=extra_key)
            stored = self._stored_events(cache, StorageMedium.GPU)
            cache.evict(EvictParams(num_tokens=4))
            removed = self._removed_events(cache, StorageMedium.GPU)
            self.assertEqual(self._event_hashes(removed), self._event_hashes(stored))
            return stored

        base = store_then_evict(None)
        lora_a = store_then_evict("uuid-a")
        self.assertIsNone(base[0].lora_name)
        self.assertEqual(lora_a[0].lora_name, "adapter-a")
        seed = kv_event_namespace_seed(extra_key="uuid-a", cache_salt=None)
        self.assertEqual(
            self._event_hashes(lora_a),
            [
                namespaced_block_hash(h, namespace_seed=seed)
                for h in self._event_hashes(base)
            ],
        )
        self.assertNotEqual(
            self._event_hashes(store_then_evict("user|uuid-a2")),
            self._event_hashes(lora_a),
        )
        self.assertNotEqual(
            self._event_hashes(store_then_evict("uuid-b")),
            self._event_hashes(lora_a),
        )

    def test_dynamo_lora_hashes_keep_the_dynamo_namespace(self):
        """The default LoRA mix must not be applied a second time to Dynamo hashes."""
        extra_key = "0123456789abcdef0123456789abcdef"
        names, reqs = make_lora_names(**{extra_key: "adapter-a"})

        def publish(*, dynamo_format, namespace):
            cache, allocator, _ = build_fixture(
                self.cfg,
                enable_kv_cache_events=True,
                dynamo_kv_event_format=dynamo_format,
                kv_event_lora_names=names,
            )
            cache.take_events()
            self._insert(
                cache,
                allocator,
                [1, 2, 3, 4],
                extra_key=namespace,
                cache_salt="tenant-a",
            )
            stored = self._stored_events(cache, StorageMedium.GPU)
            cache.evict(EvictParams(num_tokens=4))
            removed = self._removed_events(cache, StorageMedium.GPU)
            self.assertEqual(self._event_hashes(removed), self._event_hashes(stored))
            return stored

        base = publish(dynamo_format=False, namespace=None)
        lora = publish(dynamo_format=True, namespace=extra_key)
        seed = kv_event_namespace_seed(extra_key=extra_key, cache_salt="tenant-a")
        self.assertEqual(
            self._event_hashes(lora),
            [
                namespaced_block_hash(h, namespace_seed=seed)
                for h in self._event_hashes(base)
            ],
        )
        self.assertEqual(lora[0].lora_name, "adapter-a")

    def test_lora_request_without_optional_ipc_name_uses_loaded_adapter(self):
        names = KvEventLoraNames()
        names.register(lora_id="loaded-id", lora_name="adapter-a")
        req = LoraReq("user|loaded-id", lora_id="loaded-id")
        names.register(req)
        cache, allocator, _ = build_fixture(
            self.cfg, enable_kv_cache_events=True, kv_event_lora_names=names
        )
        cache.take_events()
        self._insert(cache, allocator, [1, 2, 3, 4], extra_key=req.extra_key)
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(stored[0].lora_name, "adapter-a")
        cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(
            self._event_hashes(self._removed_events(cache, StorageMedium.GPU)),
            self._event_hashes(stored),
        )

    def test_lora_name_survives_a_gap_before_a_delayed_store(self):
        """Write-back can publish a store after the request and GPU blocks are gone."""
        lora_names, reqs = make_lora_names(**{"uuid-a": "adapter-a"})
        cache, allocator, _ = build_fixture(
            self.cfg, enable_kv_cache_events=True, kv_event_lora_names=lora_names
        )
        cache.take_events()
        self._insert(cache, allocator, [1, 2, 3, 4], extra_key="uuid-a")
        del reqs
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(lora_names.get("uuid-a"), "adapter-a")

        cache.evict(EvictParams(num_tokens=4))
        removed = self._removed_events(cache, StorageMedium.GPU)
        self.assertEqual(self._event_hashes(removed), self._event_hashes(stored))
        self.assertEqual(lora_names.get("uuid-a"), "adapter-a")
        # A late background store needs no new request/name registration.
        self._insert(cache, allocator, [1, 2, 3, 4], extra_key="uuid-a")
        delayed = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(delayed[0].lora_name, "adapter-a")
        self.assertEqual(self._event_hashes(delayed), self._event_hashes(stored))

    def test_lora_name_survives_until_queued_stores_are_taken(self):
        """A finished request's blocks still publish under its adapter when
        other requests register before the events are taken."""
        lora_names, reqs = make_lora_names(**{"uuid-a": "adapter-a"})
        cache, allocator, _ = build_fixture(
            self.cfg, enable_kv_cache_events=True, kv_event_lora_names=lora_names
        )
        cache.take_events()
        self._insert(cache, allocator, [1, 2, 3, 4], extra_key="uuid-a")
        del reqs
        for i in range(200):
            lora_names.register(LoraReq(f"other-{i}"), "adapter-b")

        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual([e.lora_name for e in stored], ["adapter-a"])

    def test_lora_event_parentage_survives_node_split(self):
        lora_names, _reqs = make_lora_names(**{"uuid-a": "adapter-a"})
        cache, allocator, _ = build_fixture(
            self.cfg, enable_kv_cache_events=True, kv_event_lora_names=lora_names
        )
        cache.take_events()

        self._insert(cache, allocator, [1, 2, 3, 4], extra_key="uuid-a")
        original = self._stored_events(cache, StorageMedium.GPU)
        self._insert(cache, allocator, [1, 2, 5, 6], extra_key="uuid-a")
        branch = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(branch), 1)
        self.assertEqual(branch[0].lora_name, "adapter-a")
        self.assertEqual(branch[0].parent_block_hash, original[0].block_hashes[0])

    def test_kv_events_split_preserves_block_hash_parentage(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        cache.take_events()  # Clear the reset event.

        self._insert(cache, allocator, [1, 2, 3, 4])
        first_insert = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(first_insert), 1)
        split_parent_hash = first_insert[0].block_hashes[0]

        self._insert(cache, allocator, [1, 2, 5, 6])
        second_insert = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(second_insert), 1)
        self.assertEqual(list(second_insert[0].token_ids), [5, 6])
        self.assertEqual(second_insert[0].parent_block_hash, split_parent_hash)

        split_parent = node_children(cache, cache.root_node_handle())[0]
        split_child = next(
            (
                child
                for child in node_children(cache, split_parent)
                if node_token_ids(cache, child)[:2] == [3, 4]
            ),
            None,
        )
        self.assertIsNotNone(split_child)
        self.assertEqual(len(cache.tree_core.get_hash_values(split_parent)), 1)
        self.assertEqual(len(cache.tree_core.get_hash_values(split_child)), 1)

    def test_hicache_kv_events_track_gpu_cpu_transitions(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        self._init_hicache(cache)
        cache.take_events()  # Clear reset / init events.

        seq = [1, 2, 3, 4]
        self._insert(cache, allocator, seq)
        stored_gpu = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored_gpu), 1)
        stored_hashes = self._event_hashes(stored_gpu)

        node = self._leaf_for(cache, seq)
        self._backup_node(cache, node)
        stored_cpu = self._stored_events(cache, StorageMedium.CPU)
        self.assertCountEqual(self._event_hashes(stored_cpu), stored_hashes)

        cache.evict(EvictParams(num_tokens=len(seq)))
        removed_gpu = self._removed_events(cache, StorageMedium.GPU)
        self.assertCountEqual(self._event_hashes(removed_gpu), stored_hashes)

        self._load_back_node(cache, node)
        restored_gpu = self._stored_events(cache, StorageMedium.GPU)
        self.assertCountEqual(self._event_hashes(restored_gpu), stored_hashes)

        cache.evict(EvictParams(num_tokens=len(seq)))
        self._removed_events(cache, StorageMedium.GPU)
        cache.evict_host(len(seq))
        removed_cpu = self._removed_events(cache, StorageMedium.CPU)
        self.assertCountEqual(self._event_hashes(removed_cpu), stored_hashes)

    def test_hicache_storage_prefetch_publishes_host_only_suffix(self):
        from sglang.srt.mem_cache.utils import get_hash_str, hash_str_to_int64

        cache, _, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        self._init_hicache(cache)
        cache.take_events()  # Clear reset / init events.

        tokens = [1, 2, 7, 8]
        hash_values = get_hash_str(array("q", tokens), None, page_size=cache.page_size)
        result = cache.tree_core.insert_host(
            cache.root_node_handle(),
            RadixKey(array("q", tokens)),
            torch.tensor([100, 101, 102, 103], dtype=torch.int64),
            hash_values,
        )
        self.assertFalse(result.host_insert_dropped)
        self.assertIsNotNone(result.inserted_host_node)

        stored_cpu = self._stored_events(cache, StorageMedium.CPU)
        self.assertEqual(len(stored_cpu), 1)
        self.assertEqual(list(stored_cpu[0].token_ids), tokens)
        self.assertEqual(stored_cpu[0].block_size, cache.page_size)
        self.assertEqual(
            self._event_hashes(stored_cpu),
            [hash_str_to_int64(value) for value in hash_values],
        )
        self.assertIsNone(stored_cpu[0].parent_block_hash)

    def test_hicache_split_pending_write_through_publishes_fragments(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        self._init_hicache(cache)
        cache.take_events()

        self._insert(cache, allocator, [1, 2, 3, 4])
        node = self._leaf_for(cache, [1, 2, 3, 4])
        backed_up = write_backup(cache, node, write_back=True)
        self.assertGreater(backed_up, 0)

        # Split the node while its write-through DMA is still pending.
        self._insert(cache, allocator, [1, 2, 5, 6])
        self.assertEqual(self._stored_events(cache, StorageMedium.CPU), [])

        # Each fragment must also be persisted to L3 on ack: lock_node only
        # holds the suffix after the split.
        cache.enable_storage = True
        with mock.patch.object(cache, "write_backup_storage") as backup_storage:
            cache.writing_check(write_back=True)
        self.assertEqual(
            [
                node_token_ids(cache, call.args[0])
                for call in backup_storage.call_args_list
            ],
            [[1, 2], [3, 4]],
        )

        stored_cpu = self._stored_events(cache, StorageMedium.CPU)
        self.assertEqual(len(stored_cpu), 1)
        self.assertEqual(list(stored_cpu[0].token_ids), [1, 2, 3, 4])
        self.assertIsNone(stored_cpu[0].parent_block_hash)
        self.assertEqual(len(stored_cpu[0].block_hashes), 2)

    def test_hicache_reinsert_evicted_node_emits_gpu_store(self):
        cache, allocator, _ = build_fixture(self.cfg, enable_kv_cache_events=True)
        self._init_hicache(cache)
        cache.take_events()  # Clear reset / init events.

        seq = [1, 2, 3, 4]
        self._insert(cache, allocator, seq)
        stored_gpu = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored_gpu), 1)
        stored_hashes = self._event_hashes(stored_gpu)

        node = self._leaf_for(cache, seq)
        self._backup_node(cache, node)
        self._stored_events(cache, StorageMedium.CPU)

        cache.evict(EvictParams(num_tokens=len(seq)))
        self._removed_events(cache, StorageMedium.GPU)
        self.assertTrue(cache.tree_core.is_full_device_evicted(node))
        self.assertTrue(cache.tree_core.is_backuped(node))

        self._insert(cache, allocator, seq, session_id="session-a")
        restored_gpu = self._stored_events(cache, StorageMedium.GPU)
        self.assertFalse(cache.tree_core.is_full_device_evicted(node))
        self.assertCountEqual(self._event_hashes(restored_gpu), stored_hashes)
        self.assertEqual(restored_gpu[0].session_id, "session-a")


class _ComponentPlacementEvents(
    UnifiedRadixCacheKVEventsFixtures, UnifiedRadixCacheFixtures
):
    backend = "python"
    mamba_cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        mamba_cache_size=60,
        kv_size=256,
        max_context_len=256,
    )
    swa_cfg = CacheConfig(
        page_size=2,
        components=(ComponentType.FULL, ComponentType.SWA),
        sliding_window_size=4,
        kv_size=128,
        max_context_len=128,
    )
    dense_cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)

    def _build(
        self,
        cfg: CacheConfig | None = None,
        *,
        component_types: bool = True,
        kv_events: bool = True,
    ):
        cache, allocator, rtp = build_fixture(
            cfg or self.mamba_cfg,
            enable_kv_cache_events=kv_events,
            enable_kv_events_component_types=component_types,
            tree_core_backend=self.backend,
        )
        if self.backend == "rust" and cache._tree_core_backend != "rust":
            self.skipTest(_rust_fallback_reason(cache.cache_init_params))
        self.assertEqual(cache._tree_core_backend, self.backend)
        cache.take_events()
        return cache, allocator, rtp

    @staticmethod
    def _clear_eviction_result(cache, res) -> None:
        cache._drain_device_frees(res.device_frees)
        cache._apply_cache_actions(res.cache_actions)
        res.device_frees.clear()
        res.host_frees.clear()
        res.cache_actions.clear()

    @staticmethod
    def _split_events(events_list, medium: StorageMedium | None = None):
        if medium is not None:
            events_list = [
                e for e in events_list if getattr(e, "medium", None) == medium
            ]
        stored = [e for e in events_list if isinstance(e, BlockStored)]
        removed = [e for e in events_list if isinstance(e, BlockRemoved)]
        return stored, removed

    def _insert_hybrid(
        self,
        cache,
        allocator,
        rtp,
        cfg: CacheConfig,
        tokens: list[int],
        *,
        session_id: str | None = None,
        mamba_host_value: torch.Tensor | None = None,
    ):
        self.cfg = cfg
        key = RadixKey(array("q", tokens))
        value = self._alloc(allocator, len(tokens))
        self.assertIsNotNone(value)
        params = InsertParams(key=key, value=value[: len(key)], session_id=session_id)
        if mamba_host_value is not None:
            params.mamba_host_value = mamba_host_value
        elif cfg.has_mamba:
            req = self._make_req(rtp)
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
        return cache.insert(params)

    def test_flag_off_leaves_component_types_none_on_hybrid_cache(self):
        cache, allocator, rtp = self._build(component_types=False)
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 9)))
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 1)
        self.assertEqual(len(stored[0].block_hashes), 2)
        self.assertIsNone(stored[0].component_types)

    def test_dense_full_only_cache_omits_component_types_even_when_flag_on(self):
        cache, allocator, rtp = self._build(self.dense_cfg)
        self._insert_hybrid(cache, allocator, rtp, self.dense_cfg, [1, 2, 3, 4])
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 1)
        self.assertIsNone(stored[0].component_types)

    def test_component_events_do_not_change_backend_selection(self):
        for cfg in (self.mamba_cfg, self.swa_cfg, self.dense_cfg):
            cache, _, _ = self._build(cfg)
            params = cache.cache_init_params
            with mock.patch.object(params, "enable_kv_events_component_types", False):
                expected = resolve_tree_core_backend("rust", params)
            for publishes in (False, True):
                with mock.patch.object(params, "enable_kv_cache_events", publishes):
                    self.assertEqual(
                        resolve_tree_core_backend("rust", params), expected
                    )

    def test_mamba_anchors_to_leaf_last_page_and_blocks_cross_component_coalescing(
        self,
    ):
        cache, allocator, rtp = self._build()
        self._insert_hybrid(
            cache,
            allocator,
            rtp,
            self.mamba_cfg,
            list(range(1, 13)),
            session_id="sess-hybrid",
        )
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 2)
        self.assertEqual(list(stored[0].token_ids), list(range(1, 9)))
        self.assertEqual(stored[0].component_types, [KV_COMPONENT_FULL])
        self.assertEqual(stored[0].session_id, "sess-hybrid")
        self.assertIsNone(stored[0].parent_block_hash)

        self.assertEqual(list(stored[1].token_ids), list(range(9, 13)))
        self.assertEqual(
            stored[1].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]
        )
        self.assertEqual(stored[1].session_id, "sess-hybrid")
        self.assertEqual(stored[1].parent_block_hash, stored[0].block_hashes[-1])

    def test_mamba_internal_tombstone_restates_full_without_block_removed(self):
        for policy in ("lru", "state_cost"):
            with self.subTest(eviction_policy=policy):
                cfg = CacheConfig(
                    page_size=4,
                    components=(ComponentType.FULL, ComponentType.MAMBA),
                    enable_mamba_extra_buffer=True,
                    mamba_cache_size=60,
                    kv_size=512,
                    max_context_len=512,
                    eviction_policy=policy,
                )
                cache, allocator, rtp = self._build(cfg)
                self._insert_hybrid(cache, allocator, rtp, cfg, list(range(1, 9)))
                turn1_hashes = self._event_hashes(
                    self._stored_events(cache, StorageMedium.GPU)
                )
                self._insert_hybrid(cache, allocator, rtp, cfg, list(range(1, 25)))
                cache.take_events()

                cache.evict(EvictParams(mamba_num=1))
                restated, removed = self._split_events(cache.take_events())
                self.assertEqual(removed, [])
                self.assertEqual(len(restated), 1)
                self.assertEqual(restated[0].medium, StorageMedium.GPU)
                self.assertEqual(restated[0].block_hashes, [turn1_hashes[-1]])
                self.assertEqual(restated[0].parent_block_hash, turn1_hashes[-2])
                self.assertEqual(list(restated[0].token_ids), list(range(5, 9)))
                self.assertEqual(restated[0].component_types, [KV_COMPONENT_FULL])

                # Reinsert the lost checkpoint on the still-resident Full path.
                self._insert_hybrid(cache, allocator, rtp, cfg, list(range(1, 9)))
                restored = self._stored_events(cache, StorageMedium.GPU)
                self.assertEqual(self._event_hashes(restored), turn1_hashes)
                self.assertEqual(
                    [e.component_types for e in restored],
                    [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
                )

    def test_mamba_leaf_eviction_emits_block_removed_not_restate(self):
        cache, allocator, rtp = self._build()
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 9)))
        leaf_hashes = self._event_hashes(self._stored_events(cache, StorageMedium.GPU))

        cache.evict(EvictParams(mamba_num=1))
        restated, removed = self._split_events(cache.take_events())
        self.assertEqual(restated, [])
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0].block_hashes, leaf_hashes)

    def test_swa_internal_tombstone_restates_full_without_block_removed(self):
        cache, allocator, rtp = self._build(self.swa_cfg)
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4])
        prefix_stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(
            prefix_stored[0].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_SWA]
        )
        prefix_hashes = self._event_hashes(prefix_stored)

        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4, 5, 6])
        cache.take_events()
        cache.evict(EvictParams(window_num_tokens={"swa": 4}))
        restated, removed = self._split_events(cache.take_events())
        self.assertEqual(removed, [])
        self.assertEqual(len(restated), 1)
        self.assertEqual(restated[0].block_hashes, prefix_hashes)
        self.assertEqual(restated[0].component_types, [KV_COMPONENT_FULL])

    def test_swa_split_insert_and_block_hash_parity_with_legacy(self):
        tokens = list(range(1, 9))
        cache_comp, alloc_comp, rtp_comp = self._build(self.swa_cfg)
        self._insert_hybrid(cache_comp, alloc_comp, rtp_comp, self.swa_cfg, tokens)
        stored_comp = self._stored_events(cache_comp, StorageMedium.GPU)
        self.assertEqual(len(stored_comp), 1)
        self.assertEqual(
            stored_comp[0].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_SWA]
        )

        cache_leg, alloc_leg, rtp_leg = self._build(self.swa_cfg, component_types=False)
        self._insert_hybrid(cache_leg, alloc_leg, rtp_leg, self.swa_cfg, tokens)
        stored_leg = self._stored_events(cache_leg, StorageMedium.GPU)
        self.assertEqual(
            self._event_hashes(stored_comp), self._event_hashes(stored_leg)
        )

    def test_hicache_prefetch_emits_after_mamba_and_swa_commits(self):
        mamba_cache, _, _ = self._build()
        tokens = list(range(1, 9))
        hashes = get_hash_str(array("q", tokens), None, page_size=mamba_cache.page_size)
        root_id = mamba_cache.root_node_handle()
        insert_res = mamba_cache.tree_core.insert_host(
            root_id,
            RadixKey(array("q", tokens)),
            torch.arange(100, 108, dtype=torch.int64),
            hashes,
        )
        mamba_cache.tree_core.commit_hicache_transfers(
            root_id,
            CacheTransferPhase.PREFETCH,
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([7], dtype=torch.int64),
                    )
                ]
            },
            cache_actions=[],
            insert_result=insert_res,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=2, extra_pool_hit_pages={PoolName.MAMBA: 1}
            ),
        )
        cpu_stored = self._stored_events(mamba_cache, StorageMedium.CPU)
        self.assertEqual(
            [(list(e.token_ids), e.component_types) for e in cpu_stored],
            [
                (list(range(1, 5)), [KV_COMPONENT_FULL]),
                (list(range(5, 9)), [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]),
            ],
        )

        # Re-prefetching Mamba onto an already FULL-backed host node restates trailing page only.
        mamba_cache, _, _ = self._build()
        root_id = mamba_cache.root_node_handle()
        mamba_cache.tree_core.insert_host(
            root_id,
            RadixKey(array("q", tokens)),
            torch.arange(100, 108, dtype=torch.int64),
            hashes,
        )
        mamba_cache.take_events()
        refill_res = mamba_cache.tree_core.insert_host(
            root_id,
            RadixKey(array("q", tokens)),
            torch.arange(100, 108, dtype=torch.int64),
            hashes,
        )
        mamba_cache.tree_core.commit_hicache_transfers(
            root_id,
            CacheTransferPhase.PREFETCH,
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([8], dtype=torch.int64),
                    )
                ]
            },
            cache_actions=[],
            insert_result=refill_res,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=2, extra_pool_hit_pages={PoolName.MAMBA: 1}
            ),
        )
        cpu_refilled = self._stored_events(mamba_cache, StorageMedium.CPU)
        self.assertEqual(len(cpu_refilled), 1)
        self.assertEqual(list(cpu_refilled[0].token_ids), list(range(5, 9)))
        self.assertEqual(
            cpu_refilled[0].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]
        )

        # SWA prefetch with mid-node window split ([1..4] FULL, [5..8] FULL+SWA).
        swa_cache, _, _ = self._build(self.swa_cfg)
        swa_tokens = list(range(1, 9))
        swa_hashes = get_hash_str(
            array("q", swa_tokens), None, page_size=swa_cache.page_size
        )
        swa_root = swa_cache.root_node_handle()
        swa_insert_res = swa_cache.tree_core.insert_host(
            swa_root,
            RadixKey(array("q", swa_tokens)),
            torch.arange(200, 208, dtype=torch.int64),
            swa_hashes,
        )
        swa_ct = next(
            ct for ct in swa_cache.tree_components if ct != ComponentType.FULL
        )
        swa_pool_name = PoolName.SWA
        swa_cache.tree_core.commit_hicache_transfers(
            swa_root,
            CacheTransferPhase.PREFETCH,
            {
                swa_ct: [
                    PoolTransfer(
                        name=swa_pool_name,
                        host_indices=torch.arange(300, 304, dtype=torch.int64),
                    )
                ]
            },
            cache_actions=[],
            insert_result=swa_insert_res,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=4, extra_pool_hit_pages={swa_pool_name: 2}
            ),
        )
        swa_cpu_stored = self._stored_events(swa_cache, StorageMedium.CPU)
        self.assertEqual(
            [(list(e.token_ids), e.component_types) for e in swa_cpu_stored],
            [
                ([1, 2, 3, 4], [KV_COMPONENT_FULL]),
                ([5, 6, 7, 8], [KV_COMPONENT_FULL, KV_COMPONENT_SWA]),
            ],
        )
        self.assertEqual(
            swa_cpu_stored[1].parent_block_hash, swa_cpu_stored[0].block_hashes[-1]
        )

    def test_kvcr_storage_and_prefetch_metadata_omit_component_residency(self):
        rank0, alloc0, rtp0 = self._build(self.swa_cfg, kv_events=True)
        rank1, alloc1, rtp1 = self._build(self.swa_cfg, kv_events=False)
        tokens = list(range(1, 9))
        self._insert_hybrid(rank0, alloc0, rtp0, self.swa_cfg, tokens)
        self._insert_hybrid(rank1, alloc1, rtp1, self.swa_cfg, tokens)

        # SWA splits [1..8] into [1..4] -> [5..8] (2 pages each at page_size=2);
        # Rank 1 has events disabled so its split parent has no cached hash yet.
        meta0 = rank0.tree_core.storage_event_metadata(self._leaf_for(rank0, tokens))
        meta1 = rank1.tree_core.storage_event_metadata(self._leaf_for(rank1, tokens))
        self.assertEqual(len(meta0), 2)
        self.assertTrue(all(ev.component_types is None for ev in meta0.values()))
        self.assertEqual(
            page_rows(list(meta0.values()), digests=True),
            page_rows(list(meta1.values()), digests=True),
        )
        prefetch_meta = rank0.tree_core.kv_events.prefetch_storage_metadata(
            RadixKey(array("q", tokens)),
            matched_prefix_tokens=None,
            last_hash=None,
            storage_keys=[
                h
                for nid in self._path_chain(rank0, self._leaf_for(rank0, tokens))
                for h in rank0.tree_core.get_hash_values(nid)
            ],
        )
        self.assertEqual(len(prefetch_meta), 4)
        self.assertTrue(
            all(ev.component_types is None for ev in prefetch_meta.values())
        )

    def test_buffer_mode_attach_swa_window_restates_gpu_placement(self):
        cache, allocator, rtp = self._build(self.swa_cfg)
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4])
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4, 5, 6])
        cache.evict(EvictParams(window_num_tokens={"swa": 4}))
        cache.take_events()

        swa_ct = next(ct for ct in cache.tree_components if ct != ComponentType.FULL)
        cache.tree_core.attach_swa_window(
            RadixKey(array("q", [1, 2, 3, 4, 5, 6])),
            0,
            4,
            torch.tensor([11, 12, 13, 14], dtype=torch.int64, device=allocator.device),
            swa_ct,
        )
        restored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(restored), 1)
        self.assertEqual(list(restored[0].token_ids), [1, 2, 3, 4])
        self.assertEqual(
            restored[0].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_SWA]
        )

    def test_reclaim_full_host_duplicate_retains_mamba_until_last_aux_evicted(self):
        cache, allocator, rtp = self._build()
        cache.tree_core.set_hicache_enabled()
        cache.tree_core.is_write_back = True
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 9)))
        node1_hashes = self._event_hashes(self._stored_events(cache, StorageMedium.GPU))
        node1_id = self._leaf_for(cache, list(range(1, 9)))
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 17)))

        # Back up Full + Mamba to CPU, then evict GPU Mamba -> GPU: Full, CPU: Full + Mamba.
        cache.tree_core.mark_write_through_pending([node1_id], node1_id)
        cache.tree_core.commit_backup(
            node1_id,
            torch.arange(500, 508, dtype=torch.int64),
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([9], dtype=torch.int64),
                    )
                ]
            },
        )
        cache.tree_core.finish_write_through([node1_id], node1_id)
        cache.tree_core.evict_device_start(ComponentType.MAMBA, 1)
        self._clear_eviction_result(
            cache,
            cache.tree_core.evict_device_next_node(
                ComponentType.MAMBA, {ct: 0 for ct in cache.tree_components}
            ),
        )
        cache.tree_core.evict_device_end(ComponentType.MAMBA)
        self.assertTrue(
            cache.tree_core.component_has_host_value_only(node1_id, ComponentType.MAMBA)
        )
        cache.take_events()

        # Reclaim duplicate Full on CPU -> leading page removed, trailing page restated ["mamba"].
        self._clear_eviction_result(
            cache, cache.tree_core.drive_host_eviction(ComponentType.FULL, 8)
        )
        cpu_stored, cpu_removed = self._split_events(
            cache.take_events(), StorageMedium.CPU
        )
        self.assertEqual(len(cpu_removed), 1)
        self.assertEqual(cpu_removed[0].block_hashes, [node1_hashes[0]])
        self.assertEqual(len(cpu_stored), 1)
        self.assertEqual(cpu_stored[0].block_hashes, [node1_hashes[1]])
        self.assertEqual(cpu_stored[0].parent_block_hash, node1_hashes[0])
        self.assertEqual(cpu_stored[0].component_types, [KV_COMPONENT_MAMBA])

        # Evicting the sole remaining host Mamba emits BlockRemoved for the trailing page.
        self._clear_eviction_result(
            cache, cache.tree_core.drive_host_eviction(ComponentType.MAMBA, 1)
        )
        cpu_stored_end, cpu_removed_end = self._split_events(
            cache.take_events(), StorageMedium.CPU
        )
        self.assertEqual(cpu_stored_end, [])
        self.assertEqual(len(cpu_removed_end), 1)
        self.assertEqual(cpu_removed_end[0].block_hashes, [node1_hashes[1]])

        # Flag off preserves legacy whole-node BlockRemoved on Full duplicate reclaim.
        leg_cache, leg_alloc, leg_rtp = self._build(component_types=False)
        leg_cache.tree_core.set_hicache_enabled()
        leg_cache.tree_core.is_write_back = True
        self._insert_hybrid(
            leg_cache, leg_alloc, leg_rtp, self.mamba_cfg, list(range(1, 9))
        )
        leg_hashes = self._event_hashes(
            self._stored_events(leg_cache, StorageMedium.GPU)
        )
        leg_id = self._leaf_for(leg_cache, list(range(1, 9)))
        leg_cache.tree_core.mark_write_through_pending([leg_id], leg_id)
        leg_cache.tree_core.commit_backup(
            leg_id,
            torch.arange(600, 608, dtype=torch.int64),
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([10], dtype=torch.int64),
                    )
                ]
            },
        )
        leg_cache.tree_core.finish_write_through([leg_id], leg_id)
        leg_cache.take_events()
        self._clear_eviction_result(
            leg_cache, leg_cache.tree_core.drive_host_eviction(ComponentType.FULL, 8)
        )
        leg_stored, leg_removed = self._split_events(
            leg_cache.take_events(), StorageMedium.CPU
        )
        self.assertEqual(leg_stored, [])
        self.assertEqual(len(leg_removed), 1)
        self.assertEqual(leg_removed[0].block_hashes, leg_hashes)

    def test_reclaim_full_host_duplicate_retains_swa_until_last_aux_evicted(self):
        cache, allocator, rtp = self._build(self.swa_cfg)
        cache.tree_core.set_hicache_enabled()
        cache.tree_core.is_write_back = True
        cache.tree_core.has_swa_host_pool = True
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4])
        node1_hashes = self._event_hashes(self._stored_events(cache, StorageMedium.GPU))
        node1_id = self._leaf_for(cache, [1, 2, 3, 4])
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4, 5, 6])

        swa_ct = next(ct for ct in cache.tree_components if ct != ComponentType.FULL)
        swa_pool = PoolName.SWA
        cache.tree_core.mark_write_through_pending([node1_id], node1_id)
        cache.tree_core.commit_backup(
            node1_id,
            torch.arange(700, 704, dtype=torch.int64),
            {
                swa_ct: [
                    PoolTransfer(
                        name=swa_pool,
                        host_indices=torch.arange(800, 804, dtype=torch.int64),
                        nodes_to_load=[node1_id],
                    )
                ]
            },
        )
        cache.tree_core.finish_write_through([node1_id], node1_id)
        cache.evict(EvictParams(window_num_tokens={"swa": 4}))
        cache.take_events()

        # Reclaim duplicate Full on CPU -> all pages stay alive on CPU with ["swa"].
        self._clear_eviction_result(
            cache, cache.tree_core.drive_host_eviction(ComponentType.FULL, 4)
        )
        cpu_stored, cpu_removed = self._split_events(
            cache.take_events(), StorageMedium.CPU
        )
        self.assertEqual(cpu_removed, [])
        self.assertEqual(len(cpu_stored), 1)
        self.assertEqual(cpu_stored[0].block_hashes, node1_hashes)
        self.assertEqual(cpu_stored[0].component_types, [KV_COMPONENT_SWA])

        # Evicting the remaining host SWA emits BlockRemoved for all pages of node1.
        self._clear_eviction_result(
            cache, cache.tree_core.drive_host_eviction(swa_ct, 4)
        )
        cpu_stored_end, cpu_removed_end = self._split_events(
            cache.take_events(), StorageMedium.CPU
        )
        self.assertEqual(cpu_stored_end, [])
        self.assertEqual(len(cpu_removed_end), 1)
        self.assertEqual(cpu_removed_end[0].block_hashes, node1_hashes)

    def test_mamba_host_only_checkpoint_publishes_cpu_mamba_and_cleans_up_on_evict(
        self,
    ):
        cache, allocator, rtp = self._build()
        self._insert_hybrid(
            cache,
            allocator,
            rtp,
            self.mamba_cfg,
            list(range(1, 9)),
            mamba_host_value=torch.tensor([3], dtype=torch.int64),
        )
        batch = cache.take_events()
        gpu_stored, _ = self._split_events(batch, StorageMedium.GPU)
        cpu_stored, cpu_removed = self._split_events(batch, StorageMedium.CPU)
        self.assertEqual(len(gpu_stored), 1)
        self.assertEqual(gpu_stored[0].component_types, [KV_COMPONENT_FULL])
        gpu_hashes = gpu_stored[0].block_hashes
        self.assertEqual(cpu_removed, [])
        self.assertEqual(len(cpu_stored), 1)
        self.assertEqual(cpu_stored[0].block_hashes, [gpu_hashes[-1]])
        self.assertEqual(cpu_stored[0].parent_block_hash, gpu_hashes[0])
        self.assertEqual(cpu_stored[0].component_types, [KV_COMPONENT_MAMBA])

        # Evicting the unbacked GPU leaf also frees its host-only Mamba slot and
        # must emit BlockRemoved(CPU) for the trailing page so no ghost remains.
        cache.evict(EvictParams(num_tokens=8))
        evict_batch = cache.take_events()
        _, gpu_evicted = self._split_events(evict_batch, StorageMedium.GPU)
        cpu_after_store, cpu_evicted = self._split_events(
            evict_batch, StorageMedium.CPU
        )
        self.assertEqual(gpu_evicted[0].block_hashes, gpu_hashes)
        self.assertEqual(cpu_after_store, [])
        self.assertEqual(len(cpu_evicted), 1)
        self.assertEqual(cpu_evicted[0].block_hashes, [gpu_hashes[-1]])

    def test_three_component_swa_split_with_host_only_mamba_preserves_hash_chain(self):
        tri_cfg = CacheConfig(
            page_size=64,
            components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            sliding_window_size=64,
            enable_mamba_extra_buffer=True,
            mamba_cache_size=60,
            kv_size=1024,
            max_context_len=1024,
        )
        cache, allocator, rtp = self._build(tri_cfg)
        suffix = list(range(2000, 2064))
        req1 = list(range(1000, 1064)) + suffix
        req2 = list(range(3000, 3064)) + suffix
        exp1 = [
            hash_str_to_int64(h)
            for h in get_hash_str(array("q", req1), None, page_size=64)
        ]
        exp2 = [
            hash_str_to_int64(h)
            for h in get_hash_str(array("q", req2), None, page_size=64)
        ]
        self.assertNotEqual(exp1[1], exp2[1])

        for slot_id, req, exp in ((1, req1, exp1), (2, req2, exp2)):
            self._insert_hybrid(
                cache,
                allocator,
                rtp,
                tri_cfg,
                req,
                mamba_host_value=torch.tensor([slot_id], dtype=torch.int64),
            )
            batch = cache.take_events()
            gpu_stored, _ = self._split_events(batch, StorageMedium.GPU)
            cpu_stored, cpu_removed = self._split_events(batch, StorageMedium.CPU)
            self.assertEqual(cpu_removed, [])
            self.assertEqual(self._event_hashes(gpu_stored), exp)
            self.assertEqual(len(cpu_stored), 1)
            self.assertEqual(cpu_stored[0].block_hashes, [exp[1]])
            self.assertEqual(cpu_stored[0].parent_block_hash, exp[0])
            self.assertEqual(cpu_stored[0].component_types, [KV_COMPONENT_MAMBA])
            self.assertLess(batch.index(gpu_stored[-1]), batch.index(cpu_stored[0]))

    @unittest.skipUnless(torch.cuda.is_available(), "HiCache kernel DMA requires CUDA")
    def test_hicache_mamba_backup_and_load_back_preserve_component_types(self):
        cache, allocator, rtp = self._build()
        self.cfg = self.mamba_cfg
        UnifiedRadixCacheKVEventsFixtures._init_hicache(self, cache)
        cache.take_events()

        seq = list(range(1, 9))
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, seq)
        gpu_initial = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(
            [e.component_types for e in gpu_initial],
            [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
        )

        leaf = self._leaf_for(cache, seq)
        self._backup_node(cache, leaf)
        cpu_stored = self._stored_events(cache, StorageMedium.CPU)
        self.assertEqual(
            [e.component_types for e in cpu_stored],
            [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
        )

        cache.evict(EvictParams(num_tokens=len(seq)))
        cache.take_events()
        self._load_back_node(cache, leaf)
        gpu_restored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(
            [e.component_types for e in gpu_restored],
            [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
        )


class TestRustComponentPlacementEvents(_ComponentPlacementEvents, CustomTestCase):
    backend = "rust"


class TestUnifiedRadixCacheComponentPlacementEvents(
    _ComponentPlacementEvents, CustomTestCase
):
    # White-box tests below also exercise Python-only mutation helpers.
    def test_mamba_excess_path_states_eviction_restates_trimmed_ancestor(self):
        cache, allocator, rtp = self._build()
        cache.tree_core.component_of(TREE_STATE).mamba_max_states_per_path = 2
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 9)))
        node1_hashes = self._event_hashes(self._stored_events(cache, StorageMedium.GPU))
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 17)))
        cache.take_events()

        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 25)))
        stored, removed = self._split_events(cache.take_events())
        self.assertEqual(removed, [])
        self.assertEqual(len(stored), 3)
        self.assertEqual(stored[0].block_hashes, [node1_hashes[-1]])
        self.assertEqual(stored[0].parent_block_hash, node1_hashes[-2])
        self.assertEqual(list(stored[0].token_ids), list(range(5, 9)))
        self.assertEqual(stored[0].component_types, [KV_COMPONENT_FULL])
        self.assertEqual(list(stored[1].token_ids), list(range(17, 21)))
        self.assertEqual(stored[1].component_types, [KV_COMPONENT_FULL])
        self.assertEqual(list(stored[2].token_ids), list(range(21, 25)))
        self.assertEqual(
            stored[2].component_types, [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]
        )

    def _make_synthetic_node(self, cache, tokens, *, device=(), host=()):
        node = UnifiedTreeNode(cache.tree_core.component_types)
        node.parent = cache.tree_core.root_node
        node.key = RadixKey(array("q", tokens))
        dummy = torch.zeros(max(1, len(tokens)), dtype=torch.int64)
        for ct in device:
            node.component_data[ct].value = dummy
        for ct in host:
            node.component_data[ct].host_value = dummy
        return node

    def test_snapshot_reports_three_components_and_mamba_last_page(self):
        cfg = CacheConfig(
            page_size=2,
            components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            sliding_window_size=128,
            head_num=8,
            num_layers=32,
            full_attention_layer_ids=(7, 15, 23, 31),
            kv_size=512,
            max_context_len=512,
        )
        cache, _, _ = self._build(cfg)
        node = self._make_synthetic_node(
            cache,
            [1, 2, 3, 4, 5, 6],
            device=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
        )
        self.assertEqual(
            cache.tree_core._component_types_for_page(node, StorageMedium.GPU, 0, 3),
            [KV_COMPONENT_FULL, KV_COMPONENT_SWA],
        )
        self.assertEqual(
            cache.tree_core._component_types_for_page(node, StorageMedium.GPU, 2, 3),
            [KV_COMPONENT_FULL, KV_COMPONENT_SWA, KV_COMPONENT_MAMBA],
        )

    def test_host_store_and_trailing_only_mamba_restate_on_cpu(self):
        cache, _, _ = self._build()
        node = self._make_synthetic_node(
            cache, list(range(1, 9)), host=(ComponentType.FULL, ComponentType.MAMBA)
        )
        cache.tree_core.kv_events.record_store(node, medium=StorageMedium.CPU)
        stored = self._stored_events(cache, StorageMedium.CPU)
        self.assertEqual(
            [e.component_types for e in stored],
            [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
        )

        node.component_data[ComponentType.MAMBA].host_value = None
        cache.tree_core._restate_component_placement(
            node, StorageMedium.CPU, trailing_only=True
        )
        restated = self._stored_events(cache, StorageMedium.CPU)
        self.assertEqual(len(restated), 1)
        self.assertEqual(restated[0].block_hashes, stored[1].block_hashes)
        self.assertEqual(restated[0].parent_block_hash, stored[0].block_hashes[-1])
        self.assertEqual(restated[0].component_types, [KV_COMPONENT_FULL])

    def test_record_store_skips_empty_pages_while_advancing_parent_hash(self):
        cache, _, _ = self._build()
        node = self._make_synthetic_node(
            cache, list(range(1, 13)), device=(ComponentType.MAMBA,)
        )
        cache.tree_core.kv_events.record_store(node, medium=StorageMedium.GPU)
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].component_types, [KV_COMPONENT_MAMBA])
        self.assertEqual(list(stored[0].token_ids), list(range(9, 13)))
        self.assertEqual(
            stored[0].parent_block_hash, hash_str_to_int64(node.hash_value[1])
        )

    def test_commit_load_back_unions_auxiliary_restored_nodes_on_cpu(self):
        cache, allocator, rtp = self._build()
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 9)))
        node1_id = self._leaf_for(cache, list(range(1, 9)))
        self._insert_hybrid(cache, allocator, rtp, self.mamba_cfg, list(range(1, 17)))
        cache.evict(EvictParams(mamba_num=1))
        node1 = cache.tree_core.node_by_id(node1_id)
        self.assertIsNone(node1.component_data[ComponentType.MAMBA].value)
        restored_slot = torch.tensor([1], dtype=torch.int64)
        node1.component_data[ComponentType.MAMBA].host_value = restored_slot.clone()
        cache.take_events()

        empty = torch.empty(0, dtype=torch.int64)
        kv_xfer = PoolTransfer(name=PoolName.KV, host_indices=empty, nodes_to_load=[])
        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=restored_slot.clone(),
            device_indices=restored_slot.clone(),
            nodes_to_load=[node1_id],
        )
        cache.tree_core.commit_load_back(
            node1_id, empty, kv_xfer, {ComponentType.MAMBA: [mamba_xfer]}
        )
        stored = self._stored_events(cache, StorageMedium.GPU)
        self.assertEqual(
            [e.component_types for e in stored],
            [[KV_COMPONENT_FULL], [KV_COMPONENT_FULL, KV_COMPONENT_MAMBA]],
        )

    def test_aux_commit_actions_are_not_deferrable(self):
        cache, _, _ = self._build(self.dense_cfg)
        deferrable = cache.tree_core._is_deferrable_action
        one = torch.zeros(1, dtype=torch.int64)
        for action in (
            SWARebuild(node_id=1, source_value=one),
            RecoverSWAWithLockedFull(node_id=1, kept_full=one, incoming_full=one),
            RecoverEvictedSWA(
                component_type=ComponentType.SWA, kept_full=one, incoming_full=one
            ),
            MambaEvictExcessPathStates(tail_node_id=1),
        ):
            self.assertFalse(deferrable(action))
        self.assertTrue(deferrable(FreeDeviceKV(indices=[])))
        self.assertTrue(
            deferrable(
                UpdatePendingBackupOnNodeSplit(
                    ack_id=1, old_node_id=1, new_node_id=2, new_child_node_id=3
                )
            )
        )

    def test_demote_emits_only_block_removed_without_extra_store(self):
        cache, allocator, rtp = self._build(self.swa_cfg)
        self._insert_hybrid(cache, allocator, rtp, self.swa_cfg, [1, 2, 3, 4])
        leaf = cache.tree_core.node_by_id(self._leaf_for(cache, [1, 2, 3, 4]))
        for ct in (ComponentType.FULL, ComponentType.SWA):
            leaf.component_data[ct].host_value = leaf.component_data[ct].value.clone()
        cache.take_events()

        cache.tree_core._demote(
            leaf,
            {ct: 0 for ct in cache.tree_components},
            device_frees=defaultdict(list),
            host_frees=defaultdict(list),
            cache_actions=[],
        )
        stored, removed = self._split_events(cache.take_events())
        self.assertEqual(stored, [])
        self.assertEqual(len(removed), 1)

    def test_write_back_finish_internal_eviction_restates_mamba_and_swa(self):
        mamba_cache, mamba_alloc, mamba_rtp = self._build()
        mamba_cache.tree_core.set_hicache_enabled()
        mamba_cache.tree_core.is_write_back = True
        self._insert_hybrid(
            mamba_cache, mamba_alloc, mamba_rtp, self.mamba_cfg, list(range(1, 9))
        )
        node1_hashes = self._event_hashes(
            self._stored_events(mamba_cache, StorageMedium.GPU)
        )
        node1_id = self._leaf_for(mamba_cache, list(range(1, 9)))
        self._insert_hybrid(
            mamba_cache, mamba_alloc, mamba_rtp, self.mamba_cfg, list(range(1, 17))
        )
        mamba_cache.take_events()

        mamba_cache.tree_core.evict_device_start(ComponentType.MAMBA, 1)
        step = mamba_cache.tree_core.evict_device_next_node(
            ComponentType.MAMBA, {ct: 0 for ct in mamba_cache.tree_components}
        )
        self.assertEqual(step.mamba_backup_node_id, node1_id)
        node1 = mamba_cache.tree_core.node_by_id(node1_id)
        node1.component_data[ComponentType.MAMBA].host_value = node1.component_data[
            ComponentType.MAMBA
        ].value.clone()
        self._clear_eviction_result(
            mamba_cache, mamba_cache.tree_core.finish_mamba_state_eviction(node1_id)
        )
        mamba_cache.tree_core.evict_device_end(ComponentType.MAMBA)

        mamba_restated, mamba_removed = self._split_events(mamba_cache.take_events())
        self.assertEqual(mamba_removed, [])
        self.assertEqual(len(mamba_restated), 1)
        self.assertEqual(mamba_restated[0].block_hashes, [node1_hashes[-1]])
        self.assertEqual(mamba_restated[0].parent_block_hash, node1_hashes[-2])
        self.assertEqual(mamba_restated[0].component_types, [KV_COMPONENT_FULL])

        swa_cache, swa_alloc, swa_rtp = self._build(self.swa_cfg)
        swa_cache.tree_core.set_hicache_enabled()
        swa_cache.tree_core.is_write_back = True
        swa_cache.tree_core.has_swa_host_pool = True
        self._insert_hybrid(swa_cache, swa_alloc, swa_rtp, self.swa_cfg, [1, 2, 3, 4])
        swa_hashes = self._event_hashes(
            self._stored_events(swa_cache, StorageMedium.GPU)
        )
        swa_node_id = self._leaf_for(swa_cache, [1, 2, 3, 4])
        self._insert_hybrid(
            swa_cache, swa_alloc, swa_rtp, self.swa_cfg, [1, 2, 3, 4, 5, 6]
        )
        swa_cache.take_events()

        swa_ct = swa_cache.tree_core.joint_window_type or ComponentType.SWA
        swa_cache.tree_core.evict_device_start(swa_ct, 4)
        swa_step = swa_cache.tree_core.evict_device_next_node(
            swa_ct, {ct: 0 for ct in swa_cache.tree_components}
        )
        self.assertEqual(swa_step.swa_backup_node_id, swa_node_id)
        swa_node = swa_cache.tree_core.node_by_id(swa_node_id)
        swa_node.component_data[swa_ct].host_value = swa_node.component_data[
            swa_ct
        ].value.clone()
        self._clear_eviction_result(
            swa_cache, swa_cache.tree_core.finish_swa_state_eviction(swa_node_id)
        )
        swa_cache.tree_core.evict_device_end(swa_ct)

        swa_restated, swa_removed = self._split_events(swa_cache.take_events())
        self.assertEqual(swa_removed, [])
        self.assertEqual(len(swa_restated), 1)
        self.assertEqual(swa_restated[0].block_hashes, swa_hashes)
        self.assertEqual(swa_restated[0].component_types, [KV_COMPONENT_FULL])


if __name__ == "__main__":
    unittest.main()
