import unittest
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
    TreeLock,
    zero_match_result,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import (
    available_and_evictable_str,
    checkpoint_kv_cache,
    match_kv_cache,
    release_kv_cache,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand, request_demand
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import (
    ReqToTokenPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeDeviceKV,
    UpdatePendingBackupOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import EvictLayer
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedLRUList,
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    EvictDeviceLeafResult,
)
from sglang.srt.mem_cache.unified_radix_cache import (
    COMPONENT_REGISTRY,
    UnifiedRadixCache,
    _OngoingWriteThrough,
)
from sglang.srt.runtime_context import (
    get_context,
    get_serving,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
    define_config_test_classes,
    requires,
    requires_full_swa_ps1_window4,
    requires_mamba,
    requires_paged,
    requires_ps1_window4,
    requires_swa,
    requires_swa_and_mamba,
    requires_swa_only,
)
from sglang.test.kits.unified_radix_cache.core import (
    DisabledUnifiedRadixCacheFixtures,
    FakeFullComponent,
    MambaCheckpointGridFixtures,
    MambaFinishedOvershootCheckpointFixtures,
    PagedFullComponent,
    UnifiedLRUListBoundedRefreshFixtures,
    UnifiedMambaLRUMatchRefreshFixtures,
    UnifiedRadixAllocationEvictionRealComponentsFixtures,
    UnifiedRadixCacheCoreFixtures,
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures,
    UnifiedRadixCacheInt8MambaCheckpointFixtures,
    session_radix_cache_test_values,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_children,
    node_device_lock_ref,
    node_device_value,
    node_key_length,
    node_parent,
)
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import (
    FAMILY_OF,
    index_slots,
    tree_slots_of,
    window_evictable,
    window_protected,
)

register_cuda_ci(est_time=24, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=24, suite="base-b-test-1-gpu-small-amd")


class TestUnifiedRadixComponentRegistryOverride(CustomTestCase):
    def test_component_registry_override_is_instance_local(self):
        params = CacheInitParams(
            req_to_token_pool=ReqToTokenPool(
                size=2,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
            ),
            token_to_kv_pool_allocator=None,
            page_size=1,
            disable=True,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            component_registry_override={
                FAMILY_OF[ComponentType.FULL]: FakeFullComponent
            },
        )

        cache = UnifiedRadixCache(params=params)

        self.assertIsInstance(cache.components[ComponentType.FULL], FakeFullComponent)
        self.assertIsNot(
            COMPONENT_REGISTRY[FAMILY_OF[ComponentType.FULL]], FakeFullComponent
        )


class TestUnifiedRadixComponentLedgerUnits(CustomTestCase):
    def test_ledgers_count_reclaimable_tokens(self):
        """Ledgers count allocator units: every site reads reclaimable_value_len,
        not len(value), or the ledger drifts from sanity_check's recount."""
        cache, allocator, _ = build_fixture(
            CacheConfig(),
            component_registry_override={
                FAMILY_OF[ComponentType.FULL]: PagedFullComponent
            },
            tree_core_backend="python",
        )
        component = cache.components[ComponentType.FULL]

        def ledgers():
            cache.sanity_check()
            return cache.evictable_size(), cache.protected_size()

        tokens = array("q", range(1, 9))
        value = allocator.alloc(len(tokens))
        self.assertIsNotNone(value)
        cache.insert(InsertParams(key=RadixKey(tokens), value=value))
        self.assertEqual(ledgers(), (4, 0))

        leaf = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens))
        ).last_device_node
        lock_params = cache.inc_lock_ref(leaf).to_dec_params()
        self.assertEqual(ledgers(), (0, 4))

        # The figure changes in place, without a lock transition.
        component.rows_handed_back[leaf] = 1
        cache.tree_core.adjust_component_size(leaf, ComponentType.FULL, -1)
        self.assertEqual(ledgers(), (0, 3))

        cache.dec_lock_ref(leaf, lock_params)
        self.assertEqual(ledgers(), (3, 0))

        # The eviction walk is satisfied by what the node reclaims, not by
        # its value length.
        cache.evict(EvictParams(num_tokens=3))
        self.assertEqual(ledgers(), (0, 0))
        self.assertEqual(
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey(tokens))
            ).device_prefix_len,
            0,
        )


class TestDisabledUnifiedRadixCache(DisabledUnifiedRadixCacheFixtures, CustomTestCase):
    def test_disabled_cache_skips_events_and_eviction_config(self):
        cache = UnifiedRadixCache(params=self._params(disable=True))
        cache.reset()
        self.assertEqual(cache.take_events(), [])

        with self.assertRaises(TypeError):
            UnifiedRadixCache(params=self._params(disable=False))


class TestUnifiedTreeNodeGetPrefixHashValues(CustomTestCase):
    def test_get_prefix_hash_values_not_shared_across_calls(self):
        """Cached prefix hash lists must not be mutated by callers."""

        def make_node():
            return UnifiedTreeNode(tree_components=(ComponentType.FULL,))

        root = make_node()
        n1 = make_node()
        n1.parent = root
        n1.hash_value = ["h1"]
        n2 = make_node()
        n2.parent = n1
        n2.hash_value = ["h2"]
        n3 = make_node()
        n3.parent = n2
        n3.hash_value = ["h3"]

        first = n3.get_prefix_hash_values(n2)
        self.assertEqual(first, ["h1", "h2"])

        # Mimic downstream storage code that extends `prefix_keys` in place.
        first += ["h3"]

        second = n3.get_prefix_hash_values(n2)
        self.assertEqual(second, ["h1", "h2"])
        self.assertIsNot(second, first)

        n4 = make_node()
        n4.parent = n3
        n4.hash_value = ["h4"]
        self.assertEqual(n4.get_prefix_hash_values(n3), ["h1", "h2", "h3"])


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestUnifiedRadixAllocationEvictionRealComponents(
    UnifiedRadixAllocationEvictionRealComponentsFixtures, CustomTestCase
):
    """Allocation targets are observed between real auxiliary-tree steps."""

    _SHORTFALL = 100

    def test_swa_write_back_host_full_preserves_full_and_continues(self):
        ct = ComponentType.SWA
        for session in session_radix_cache_test_values():
            for pinned in (False, True):
                with self.subTest(session=session, pinned=pinned):
                    # Rust independently of the fixtures' default backend;
                    # session caches fall back to the Python TreeCore.
                    with mock.patch(
                        "sglang.test.kits.unified_radix_cache.fixtures.TREE_CORE_TEST_BACKEND",
                        "rust",
                    ):
                        cache, first, second, leaf = self._build_internal_chain(
                            ct, session
                        )
                    cache.tree_core.is_write_back = True
                    cache.tree_core.has_swa_host_pool = True
                    # Both cores gate the internal SWA component backup on the
                    # HiCache attachment.
                    cache.tree_core.set_hicache_enabled()
                    cache.host_pool_group = mock.Mock()
                    cache.host_pool_group.get_pool.return_value = None
                    if pinned:
                        receipt = cache.inc_host_lock_ref(first).to_dec_params()
                    tracker = {ComponentType.FULL: 0, ct: 0}
                    # Only host allocation fails; tree walking and freeing are real.
                    with (
                        mock.patch.object(cache, "cache_controller", mock.Mock()),
                        mock.patch.object(
                            cache, "_execute_and_commit_kv_backup", return_value=None
                        ) as backup,
                    ):
                        cache._evict_components({ComponentType.FULL: 0, ct: 2}, tracker)
                    backup.assert_called_once()
                    self.assertEqual(tracker[ct], 2)
                    self.assertEqual(tracker[ComponentType.FULL], 0)
                    for node_id in (first, second, leaf):
                        self.assertIsNotNone(
                            node_device_value(cache, node_id, ComponentType.FULL)
                        )
                    if pinned:
                        # A host pin does not pin a device-only SWA value.
                        self.assertIsNone(node_device_value(cache, first, ct))
                        cache.dec_host_lock_ref(first, receipt)
                    cache.sanity_check()

    def test_allocation_target_stops_after_one_internal_tombstone(self):
        for component_type in (ComponentType.SWA, ComponentType.MAMBA):
            for enable_session_radix_cache in session_radix_cache_test_values():
                with self.subTest(
                    component_type=component_type,
                    enable_session_radix_cache=enable_session_radix_cache,
                ):
                    cache, first, second, leaf = self._build_internal_chain(
                        component_type, enable_session_radix_cache
                    )
                    first_size = len(node_device_value(cache, first, component_type))

                    result, drain_count = self._evict_for_alloc_after_first_drain(
                        cache, component_type
                    )

                    self.assertIsNone(node_device_value(cache, first, component_type))
                    self.assertIsNotNone(
                        node_device_value(cache, second, component_type)
                    )
                    self.assertIsNotNone(node_device_value(cache, leaf, component_type))
                    self.assertIsNotNone(
                        node_device_value(cache, leaf, ComponentType.FULL)
                    )
                    self.assertEqual(result.num_tokens_evicted, 0)
                    self.assertEqual(drain_count, 1)
                    evicted = (
                        result.window_num_tokens_evicted.get(
                            cache.window_sub_pool_of_slot(ComponentType.SWA), 0
                        )
                        if component_type is ComponentType.SWA
                        else result.mamba_num_evicted
                    )
                    self.assertEqual(evicted, first_size)
                    cache.sanity_check()

    def test_explicit_evict_continues_across_internal_steps(self):
        for component_type in (ComponentType.SWA, ComponentType.MAMBA):
            for enable_session_radix_cache in session_radix_cache_test_values():
                with self.subTest(
                    component_type=component_type,
                    enable_session_radix_cache=enable_session_radix_cache,
                ):
                    cache, first, second, leaf = self._build_internal_chain(
                        component_type, enable_session_radix_cache
                    )
                    request_count = sum(
                        len(node_device_value(cache, node_id, component_type))
                        for node_id in (first, second)
                    )
                    params = (
                        EvictParams(
                            window_num_tokens={
                                cache.window_sub_pool_of_slot(
                                    ComponentType.SWA
                                ): request_count
                            }
                        )
                        if component_type is ComponentType.SWA
                        else EvictParams(mamba_num=request_count)
                    )

                    result = cache.evict(params)

                    self.assertIsNone(node_device_value(cache, first, component_type))
                    self.assertIsNone(node_device_value(cache, second, component_type))
                    self.assertIsNotNone(node_device_value(cache, leaf, component_type))
                    self.assertIsNotNone(
                        node_device_value(cache, leaf, ComponentType.FULL)
                    )
                    evicted = (
                        result.window_num_tokens_evicted.get(
                            cache.window_sub_pool_of_slot(ComponentType.SWA), 0
                        )
                        if component_type is ComponentType.SWA
                        else result.mamba_num_evicted
                    )
                    self.assertEqual(evicted, request_count)
                    cache.sanity_check()


class UnifiedRadixCacheCoreSuite(UnifiedRadixCacheCoreFixtures):
    def test_insert_and_match_basic(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        seq_a = self._make_seq(1, 2)
        seq_b = seq_a + self._make_seq(1000, 1)

        self._insert(cache, allocator, req_to_token_pool, seq_a)
        result = self._insert(cache, allocator, req_to_token_pool, seq_b)
        self.assertEqual(result.prefix_len, len(seq_a))

        m = match_prefix(cache, seq_b)
        self.assertEqual(result.last_device_node, m.last_device_node)
        self.assertEqual(m.device_prefix_len, len(seq_b))

        m = match_prefix(cache, seq_a + self._make_seq(9000, 1))
        self.assertEqual(m.device_prefix_len, len(seq_a))

        m = match_prefix(cache, self._make_seq(5000, 2))
        self.assertEqual(m.device_prefix_len, 0)

        cache.sanity_check()

    def test_cache_salt_and_extra_key_form_independent_namespaces(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq = self._make_seq(1, 2)

        first = self._insert(
            cache,
            allocator,
            req_to_token_pool,
            seq,
            extra_key="bc",
            cache_salt="a",
        )
        second = self._insert(
            cache,
            allocator,
            req_to_token_pool,
            seq,
            extra_key="c",
            cache_salt="ab",
        )
        self.assertEqual(first.prefix_len, 0)
        self.assertEqual(second.prefix_len, 0)

        first_match = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", seq), extra_key="bc", cache_salt="a")
            )
        )
        second_match = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", seq), extra_key="c", cache_salt="ab")
            )
        )
        default_match = match_prefix(cache, seq)
        self.assertEqual(first_match.device_prefix_len, len(seq))
        self.assertEqual(second_match.device_prefix_len, len(seq))
        self.assertEqual(default_match.device_prefix_len, 0)
        self.assertNotEqual(first_match.last_device_node, second_match.last_device_node)
        cache.sanity_check()

    def test_shared_prefix_split(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        base = self._make_seq(1, 2)
        self._insert(cache, allocator, req_to_token_pool, base)

        branch_a = base + self._make_seq(100, 2)
        branch_b = base + self._make_seq(200, 2)

        result_a = self._insert(cache, allocator, req_to_token_pool, branch_a)
        self.assertEqual(result_a.prefix_len, len(base))
        result_b = self._insert(cache, allocator, req_to_token_pool, branch_b)
        self.assertEqual(result_b.prefix_len, len(base))

        for seq in (branch_a, branch_b):
            m = match_prefix(cache, seq)
            self.assertEqual(m.device_prefix_len, len(seq))

        m = match_prefix(cache, base + self._make_seq(999, 1))
        self.assertEqual(m.device_prefix_len, len(base))
        cache.sanity_check()

    def test_evict_respects_lock_ref(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq_a = self._make_seq(1, 2)
        seq_b = self._make_seq(500, 2)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_b)

        m = match_prefix(cache, seq_a)
        lock_result = cache.inc_lock_ref(m.last_device_node)

        result = cache.evict(EvictParams(num_tokens=len(seq_a) + len(seq_b)))
        self.assertGreaterEqual(result.num_tokens_evicted, len(seq_b))

        m = match_prefix(cache, seq_a)
        self.assertEqual(m.device_prefix_len, len(seq_a))

        cache.dec_lock_ref(
            m.last_device_node,
            lock_result.to_dec_params(),
        )
        result = cache.evict(EvictParams(num_tokens=len(seq_a)))
        self.assertGreaterEqual(result.num_tokens_evicted, len(seq_a))
        cache.sanity_check()

    def test_prev_prefix_len(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        initial_avail = allocator.available_size()

        seq_1p = self._make_seq(1, 1)  # 1 page
        seq_2p = self._make_seq(1, 2)  # 2 pages (extends seq_1p)
        seq_3p = self._make_seq(1, 3)  # 3 pages (extends seq_2p)

        self._insert(cache, allocator, req_to_token_pool, seq_1p)
        self.assertEqual(allocator.available_size(), initial_avail - len(seq_1p))

        key_2p = RadixKey(array("q", seq_2p))
        value_2p = self._alloc(allocator, len(seq_2p))
        params = InsertParams(
            key=key_2p,
            value=value_2p[: len(key_2p)],
            prev_prefix_len=0,
            track_adopted_ranges=True,
        )
        if self.cfg.has_mamba:
            req = self._make_req(req_to_token_pool)
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
        result = cache.insert(params)
        self.assertEqual(result.prefix_len, len(seq_1p))
        self.assertEqual(
            result.adopted_ranges[ComponentType.FULL],
            [(len(seq_1p), len(seq_2p))],
        )
        self.assertEqual(
            allocator.available_size(),
            initial_avail - len(seq_1p) - (len(seq_2p) - len(seq_1p)),
        )

        avail_before = allocator.available_size()
        key_3p = RadixKey(array("q", seq_3p))
        value_3p = self._alloc(allocator, len(seq_3p))
        params = InsertParams(
            key=key_3p,
            value=value_3p[: len(key_3p)],
            prev_prefix_len=len(seq_2p),
            track_adopted_ranges=True,
        )
        if self.cfg.has_mamba:
            req = self._make_req(req_to_token_pool)
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
        result = cache.insert(params)
        self.assertEqual(result.prefix_len, len(seq_2p))
        self.assertEqual(
            result.adopted_ranges[ComponentType.FULL],
            [(len(seq_2p), len(seq_3p))],
        )
        # alloc(3p), freed 0, stored 1p new -> net -3p.
        self.assertEqual(allocator.available_size(), avail_before - len(seq_3p))
        cache.sanity_check()

    def test_checkpoint(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size

        input_ids = self._make_seq(1, 3)
        output_ids = self._make_seq(2000, 1)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, input_ids, output_ids
        )
        kv_len = req.extend_end
        if self.cfg.has_mamba:
            req.kv.mamba_last_track_seqlen = kv_len

        finish_req(cache, req, req.owned_kv_len())

        all_ids = input_ids + output_ids
        aligned_len = (len(all_ids) // ps) * ps
        m = match_prefix(cache, all_ids[:aligned_len])
        self.assertEqual(m.device_prefix_len, aligned_len)

        prompt_aligned_len = (len(input_ids) // ps) * ps
        if self.cfg.components == (ComponentType.FULL,):
            (prompt_node,) = node_children(cache, cache.root_node_handle())
            (output_node,) = node_children(cache, prompt_node)
            self.assertEqual(node_key_length(cache, prompt_node), prompt_aligned_len)
            self.assertEqual(
                node_key_length(cache, output_node),
                aligned_len - prompt_aligned_len,
            )

            result = cache.evict(
                EvictParams(num_tokens=aligned_len - prompt_aligned_len)
            )
            self.assertEqual(
                result.num_tokens_evicted,
                aligned_len - prompt_aligned_len,
            )
            prompt_only = match_prefix(cache, all_ids[:aligned_len])
            self.assertEqual(prompt_only.device_prefix_len, prompt_aligned_len)
        cache.sanity_check()

    def test_checkpoint_strips_thinking(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size

        prompt_ids = self._make_seq(1, 3)
        output_ids = self._make_seq(2000, 7)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt_ids, output_ids, allocated=True
        )
        kv_len = req.extend_end
        if self.cfg.has_mamba:
            req.kv.mamba_last_track_seqlen = kv_len
            if self.cfg.enable_mamba_extra_buffer:
                # The prompt-only key needs its own checkpoint, not the
                # latest state that has already consumed thinking + answer.
                req.kv.mamba_prev_track_seqlen = len(prompt_ids)
                prompt_slot = req.kv.mamba_ping_pong_track_buffer[
                    req_to_token_pool.get_mamba_ping_pong_other_idx(
                        req.kv.mamba_last_track_idx
                    )
                ].clone()
        req.reasoning_tokens = 1

        # owned_kv_len reads get_serving().strip_thinking_cache
        with get_serving().override(strip_thinking_cache=True):
            avail_before = allocator.available_size()
            finish_req(cache, req, req.owned_kv_len())
            start_p, end_p = req.owned_kv_len(), req.kv.kv_allocated_len
        if ps > 1:
            start_p = ((start_p + ps - 1) // ps) * ps
        if start_p < end_p:
            allocator.free(
                req_to_token_pool.req_to_token[req.kv.req_pool_idx][start_p:end_p]
            )

        prompt_aligned = (len(prompt_ids) // ps) * ps
        if self.cfg.has_mamba and not self.cfg.enable_mamba_extra_buffer:
            prompt_aligned = 0
        m = match_prefix(cache, prompt_ids + output_ids)
        self.assertEqual(m.device_prefix_len, prompt_aligned)
        if self.cfg.has_mamba and self.cfg.enable_mamba_extra_buffer:
            node_value = cache.tree_core.get_component_device_value(
                m.last_device_node, ComponentType.MAMBA
            )
            self.assertTrue(
                torch.equal(
                    node_value.reshape(-1),
                    prompt_slot.reshape(-1),
                )
            )
        self.assertEqual(
            allocator.available_size(), avail_before + kv_len - prompt_aligned
        )
        cache.sanity_check()

    def test_release_without_insert(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        tokens = self._make_seq(1, 2)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, tokens, allocated=True
        )
        kv_len = len(tokens)

        avail_before = allocator.available_size()
        release_kv_cache(req, cache, checkpoint=False)

        self.assertEqual(allocator.available_size(), avail_before + kv_len)
        m = match_prefix(cache, tokens)
        self.assertEqual(m.device_prefix_len, 0)
        cache.sanity_check()

    def test_checkpoint_mid_flight(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        tokens = self._make_seq(1, 3)
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, tokens)
        kv_len = len(tokens)
        if self.cfg.has_mamba:
            req.kv.mamba_last_track_seqlen = kv_len

        cache.checkpoint(req, up_to=req.extend_end)

        self.assertGreater(req.kv.cache_protected_len, 0)
        self.assertIsNotNone(req.last_node)
        self.assertFalse(req.lock.swa_released)

        cache.unlock(req.lock)
        cache.sanity_check()

    @requires_swa_only
    @requires_ps1_window4
    def test_swa_unfinished_req_repoints_whole_insert_below_window(self):
        # Even a live SWA tail shorter than the window must be protected for the whole
        # insert, else the request frees tree-owned SWA pages and re-inserts them at
        # finish.
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        full_avail = allocator.full_attn_allocator.available_size()
        swa_avail = allocator.swa_attn_allocator.available_size()

        tokens = self._make_seq(1, 8)
        # Live SWA is [6, 8): two tokens, below the window of four.
        evicted_len = 6
        req, kv_indices = self._make_inflight_req(
            cache, allocator, req_to_token_pool, tokens
        )
        # The window already slid past [0, 6): those SWA slots are freed.
        allocator.free_swa(kv_indices[:evicted_len])
        req.kv.set_evicted_seqlen(cache.window_sub_pools()[0][0], evicted_len)

        cache.checkpoint(req, up_to=req.extend_end)

        inserted = len(tokens) - (1 if self.cfg.is_eagle else 0)
        self.assertEqual(req.kv.cache_protected_len, inserted)
        torch.testing.assert_close(
            req_to_token_pool.req_to_token[req.kv.req_pool_idx, : len(tokens)],
            kv_indices,
            check_dtype=False,
        )
        # A fresh matcher still needs a full live window and gets nothing.
        m = match_prefix(cache, tokens)
        self.assertEqual(m.device_prefix_len, 0)

        finish_req(cache, req, len(tokens))
        req.kv.mark_kv_released()
        cache.sanity_check()
        # Everything the request held is now tree-owned exactly once.
        self.assertEqual(
            allocator.full_attn_allocator.available_size()
            + cache.full_evictable_size(),
            full_avail,
        )
        self.assertEqual(
            allocator.swa_attn_allocator.available_size() + window_evictable(cache),
            swa_avail,
        )

    @requires_swa_only
    @requires_ps1_window4
    def test_swa_unfinished_req_preserves_existing_eviction_boundary(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        tokens = self._make_seq(1, 8)
        evicted_len = 4
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, tokens)
        req.kv.set_evicted_seqlen(cache.window_sub_pools()[0][0], evicted_len)

        cache.checkpoint(req, up_to=req.extend_end)

        (first,) = node_children(cache, cache.root_node_handle())
        self.assertEqual(node_key_length(cache, first), evicted_len)
        self.assertIsNone(node_device_value(cache, first, ComponentType.SWA))
        (live,) = node_children(cache, first)
        self.assertEqual(node_key_length(cache, live), len(tokens) - evicted_len)
        self.assertIsNotNone(node_device_value(cache, live, ComponentType.SWA))

        m = match_prefix(cache, tokens)
        self.assertEqual(m.device_prefix_len, len(tokens))

        cache.unlock(req.lock)
        cache.sanity_check()

    def test_diagnostics(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        self._insert(cache, allocator, req_to_token_pool, self._make_seq(1, 2))

        diag = cache.available_and_evictable_str()
        self.assertIn("Available full tokens", diag)
        if self.cfg.has_mamba:
            self.assertIn("mamba", diag.lower())
        if self.cfg.has_swa:
            self.assertIn("swa", diag.lower())

        diag2 = available_and_evictable_str(cache)
        self.assertIn("Available full tokens", diag2)
        cache.pretty_print()
        cache.sanity_check()

    @requires_paged
    def test_paged_match_truncates_unaligned_key(self):
        ps = self.cfg.page_size
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq = self._make_seq(1, 2)
        self._insert(cache, allocator, req_to_token_pool, seq)

        unaligned = seq + list(range(9000, 9000 + ps - 1))
        m = match_prefix(cache, unaligned)
        self.assertEqual(m.device_prefix_len, len(seq))

        m = match_prefix(cache, seq[: ps - 1])
        self.assertEqual(m.device_prefix_len, 0)

        cache.sanity_check()

    @requires_paged
    def test_paged_page_boundary_mismatch(self):
        ps = self.cfg.page_size
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        first_page = self._make_seq(1, 1)
        seq = self._make_seq(1, 2)
        # Insert first page so it retains component data after the split
        # triggered by the partial-page match below.
        self._insert(cache, allocator, req_to_token_pool, first_page)
        self._insert(cache, allocator, req_to_token_pool, seq)

        bad_page2 = seq[:ps] + [9999] * ps
        m = match_prefix(cache, bad_page2)
        self.assertEqual(m.device_prefix_len, ps)

        bad_page1 = [9999] + seq[1:]
        m = match_prefix(cache, bad_page1)
        self.assertEqual(m.device_prefix_len, 0)
        cache.sanity_check()

    @requires_paged
    @requires(
        lambda cfg: not cfg.has_swa, "SWA paged allocator accounts in pages, not tokens"
    )
    def test_paged_checkpoint_unaligned_tail_freed(self):
        ps = self.cfg.page_size
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        tail_extra = ps // 2
        input_ids = self._make_seq(1, 1) + list(range(8000, 8000 + tail_extra))
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, input_ids)
        kv_len = len(input_ids)
        if self.cfg.has_mamba:
            req.kv.mamba_last_track_seqlen = kv_len

        avail_before = allocator.available_size()
        finish_req(cache, req, req.owned_kv_len())

        self.assertEqual(allocator.available_size(), avail_before + tail_extra)
        aligned = input_ids[: (len(input_ids) // ps) * ps]
        m = match_prefix(cache, aligned)
        self.assertEqual(m.device_prefix_len, len(aligned))
        cache.sanity_check()

    @requires_mamba
    def test_mamba_evict_breaks_match(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq_short = self._make_seq(1, 2)
        seq_long = seq_short + self._make_seq(500, 1)
        self._insert(cache, allocator, req_to_token_pool, seq_short)
        self._insert(cache, allocator, req_to_token_pool, seq_long)

        cache.evict(EvictParams(num_tokens=0, mamba_num=10))
        self.assertEqual(cache.mamba_evictable_size(), 0)

        m = match_prefix(cache, seq_long)
        self.assertEqual(m.device_prefix_len, 0)
        cache.sanity_check()

    @requires_mamba
    def test_mamba_evict_cascades_on_full_leaf(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq = self._make_seq(1, 2)
        self._insert(cache, allocator, req_to_token_pool, seq)

        result = cache.evict(EvictParams(num_tokens=len(seq)))
        self.assertGreaterEqual(result.num_tokens_evicted, len(seq))
        self.assertGreaterEqual(result.mamba_num_evicted, 1)
        cache.sanity_check()

    @requires_mamba
    def test_mamba_cow_on_match(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        mamba_pool = req_to_token_pool.mamba_pool

        seq = self._make_seq(1, 2)
        self._insert(cache, allocator, req_to_token_pool, seq)

        req2 = self._make_req(req_to_token_pool)
        m = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", seq)), cow_mamba=True, req=req2)
        )
        self.assertEqual(m.device_prefix_len, len(seq))
        self.assertIsNotNone(req2.kv.mamba_pool_idx)

        src_value = node_device_value(cache, m.last_device_node, ComponentType.MAMBA)
        self.assertTrue(
            torch.all(
                mamba_pool.mamba_cache.conv[0][:, req2.kv.mamba_pool_idx]
                == mamba_pool.mamba_cache.conv[0][:, src_value]
            )
        )
        cache.sanity_check()

    @requires_swa_only
    @requires_ps1_window4
    def test_swa_unfinished_recovery_preserves_locked_full_value(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        tokens = self._make_seq(1, 4)
        self._insert(cache, allocator, req_to_token_pool, tokens)
        self._insert(
            cache, allocator, req_to_token_pool, tokens + self._make_seq(100, 1)
        )

        last_device_node = match_prefix(cache, tokens).last_device_node
        old_full_value = node_device_value(
            cache, last_device_node, ComponentType.FULL
        ).clone()
        result = cache.tree_core.evict_component(
            last_device_node, ComponentType.SWA, EvictLayer.DEVICE
        )
        cache._free_values(result.device_frees, result.host_frees)
        self.assertIsNone(node_device_value(cache, last_device_node, ComponentType.SWA))

        lock_result = cache.inc_lock_ref(last_device_node)
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, tokens)
        req.kv.set_evicted_seqlen(cache.window_sub_pools()[0][0], 0)

        full_available_before_insert = allocator.full_attn_allocator.available_size()

        cache.checkpoint(req, up_to=req.extend_end)

        self.assertEqual(
            allocator.full_attn_allocator.available_size(),
            full_available_before_insert + len(tokens),
        )
        self.assertTrue(
            torch.equal(
                node_device_value(cache, last_device_node, ComponentType.FULL),
                old_full_value,
            )
        )
        swa_value = node_device_value(cache, last_device_node, ComponentType.SWA)
        self.assertIsNotNone(swa_value)
        self.assertTrue(
            torch.equal(
                allocator.id_spaces()[IdSpaceKind.SLIDING_WINDOW].ids(old_full_value),
                swa_value,
            )
        )
        self.assertEqual(req.kv.cache_protected_len, len(tokens))

        cache.unlock(req.lock)
        cache.dec_lock_ref(last_device_node, lock_result.to_dec_params())
        cache.sanity_check()

    @requires_swa_only
    def test_swa_insert_keeps_full_leaf_when_entire_span_is_outside_window(self):
        # A leaf survives on its Full value alone: even when the whole span is
        # past the SWA window (swa_evicted_seqlen >= total), the Full leaf must
        # be materialized (and the Full KV kept) so the prefix stays cacheable.
        # Runs across all SWA configs, including page_size > sliding_window_size
        cache, allocator, _ = build_fixture(self.cfg)

        tokens = self._make_seq(1, 2)
        value = self._alloc(allocator, len(tokens))
        if value is None:
            self.skipTest("insufficient pool for this config")
        full_available_before = allocator.full_attn_allocator.available_size()

        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)),
                value=value,
                prev_prefix_len=0,
                component_evicted_seqlens={ComponentType.SWA: len(tokens)},
            )
        )

        self.assertEqual(
            allocator.full_attn_allocator.available_size(), full_available_before
        )
        (node,) = node_children(cache, cache.root_node_handle())
        self.assertTrue(
            torch.equal(node_device_value(cache, node, ComponentType.FULL), value)
        )
        self.assertIsNone(node_device_value(cache, node, ComponentType.SWA))
        cache.sanity_check()

    def _swa_head_len(self, tokens) -> int:
        """Tokens a fresh insert leaves above its window-capped SWA leaf."""
        page_size = self.cfg.page_size
        window = self.cfg.sliding_window_size
        return len(tokens) - (window + page_size - 1) // page_size * page_size

    def _swa_match_len(self, cache, tokens) -> int:
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        return match.device_prefix_len

    @requires_swa_only
    def test_swa_evict_reclaims_branch_tails_last(self):
        """SWA pressure tombstones windows no branch ends on first;
        it reclaims an older branch's tail only once nothing else is left."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        n_pages = (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        idle = self._make_seq(1, n_pages)
        busy = self._make_seq(5000, n_pages)
        self._insert(cache, allocator, req_to_token_pool, idle)
        self._insert(cache, allocator, req_to_token_pool, busy)

        self._swa_evict(cache, 2 * self._swa_head_len(idle))
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        self.assertEqual(self._swa_match_len(cache, busy), len(busy))

        self._swa_evict(cache, len(idle) + len(busy))
        self.assertEqual(self._swa_match_len(cache, idle), 0)
        self.assertEqual(self._swa_match_len(cache, busy), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_spares_the_window_above_a_fork(self):
        """A window two branches fork from outlives their stale windows,
        so a third branch still reuses the shared prefix."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        n_pages = (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        shared = self._make_seq(1, n_pages)
        self._insert(cache, allocator, req_to_token_pool, shared)
        for start in (5000, 6000):
            branch = shared + self._make_seq(start, n_pages)
            self._insert(cache, allocator, req_to_token_pool, branch)

        self._swa_evict(cache, 2 * self._swa_head_len(shared))
        third = shared + self._make_seq(7000, 1)
        self.assertEqual(self._swa_match_len(cache, third), len(shared))
        cache.sanity_check()

    def _swa_evict(self, cache, num_tokens) -> None:
        name = cache.window_sub_pool_of_slot(ComponentType.SWA)
        cache.evict(EvictParams(window_num_tokens={name: num_tokens}))

    def _swa_window_seqs(self, allocator, *specs) -> list[list[int]]:
        """One sequence per ``(start, windows)``, each that many page-aligned windows;
        skips the config when the pools cannot hold them all."""
        window_pages = -(-self.cfg.sliding_window_size // self.cfg.page_size)
        seqs = [self._make_seq(start, n * window_pages) for start, n in specs]
        needed = sum(len(seq) for seq in seqs)
        if needed > min(
            allocator.full_attn_allocator.available_size(),
            allocator.swa_attn_allocator.available_size(),
        ):
            self.skipTest("insufficient pool for this config")
        return seqs

    def _insert_past_freed_swa(self, cache, allocator, tokens, freed_len):
        """Insert ``tokens`` as a request whose first ``freed_len`` tokens
        already gave up their SWA slots."""
        value = self._alloc(allocator, len(tokens))
        allocator.free_swa_segment(value[:freed_len], start_pos=0)
        params = InsertParams(key=RadixKey(array("q", tokens)), value=value)
        params.set_evicted_seqlen(ComponentType.SWA, freed_len)
        return cache.insert(params)

    @requires_swa_only
    def test_swa_evict_treats_a_window_above_a_tombstone_as_stale(self):
        """A window right above a freed node ends no branch, and the short leaf below
        the freed node has no full window; both go before an older conversation's tail.
        """
        page_size = self.cfg.page_size
        if self.cfg.sliding_window_size <= 2 * page_size:
            self.skipTest("needs a freed page and a live page within one window")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        idle, chunk, rest = self._swa_window_seqs(
            allocator, (1, 1), (5000, 1), (6000, 1)
        )
        self._insert(cache, allocator, req_to_token_pool, idle)
        self._insert(cache, allocator, req_to_token_pool, chunk)
        # A request that freed the page right below chunk's window before caching;
        # that page and the live one below it span less than one window.
        tokens = chunk + rest[: 2 * page_size]
        self._insert_past_freed_swa(cache, allocator, tokens, len(chunk) + page_size)

        # No match between the evictions: a match refreshes what it reads.
        self._swa_evict(cache, len(chunk))
        self._swa_evict(cache, page_size)
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        self.assertEqual(self._swa_match_len(cache, chunk), 0)
        cache.sanity_check()

    def _finish_turn(self, cache, allocator, req_to_token_pool, prompt, reply) -> None:
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, reply, allocated=True
        )
        cache.checkpoint(req, up_to=len(prompt))
        req.finished_reason = FINISH_LENGTH(length=len(reply))
        release_kv_cache(req, cache, checkpoint=True)

    @requires_swa_only
    def test_swa_evict_spares_a_finished_prompt_end(self):
        """A follow-up that re-renders the reply resumes at the previous prompt end,
        so that window outlives an older conversation's while the reply sits below it.
        """
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        older, prompt, reply = self._swa_window_seqs(
            allocator, (1, 1), (5000, 1), (9000, 1)
        )
        self._insert(cache, allocator, req_to_token_pool, older)
        self._finish_turn(cache, allocator, req_to_token_pool, prompt, reply)

        self._swa_evict(cache, len(older))
        self.assertEqual(self._swa_match_len(cache, older), 0)
        follow_up = prompt + self._make_seq(7000, 1)
        self.assertEqual(self._swa_match_len(cache, follow_up), len(prompt))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_spares_only_the_latest_prompt_end(self):
        """A turn whose prompt carries the reply resumes past the last prompt end,
        so that window goes first again, even after a walk spared it."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        prompt, reply, tool, next_reply = self._swa_window_seqs(
            allocator, (5000, 1), (9000, 2), (13000, 1), (17000, 1)
        )
        self._finish_turn(cache, allocator, req_to_token_pool, prompt, reply)
        # Spares the prompt end and frees the reply's first, stale window.
        self._swa_evict(cache, len(prompt))
        next_prompt = prompt + reply + tool
        self._finish_turn(cache, allocator, req_to_token_pool, next_prompt, next_reply)

        self._swa_evict(cache, len(prompt))
        self.assertEqual(self._swa_match_len(cache, prompt), 0)
        follow_up = next_prompt + self._make_seq(7000, 1)
        self.assertEqual(self._swa_match_len(cache, follow_up), len(next_prompt))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_rechecks_a_fork_that_lost_a_branch(self):
        """A spared fork ends no branch once Full eviction deletes its other branch,
        so the next walk frees it before an older conversation's tail."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        fork, dropped, idle, kept, chat = self._swa_window_seqs(
            allocator, (5000, 1), (6000, 1), (1000, 1), (7000, 1), (9000, 2)
        )
        # The dropped branch keeps Full KV only, as a request that freed its SWA.
        self._insert_past_freed_swa(
            cache, allocator, fork + dropped, len(fork + dropped)
        )
        for tokens in (fork, idle, fork + kept, chat):
            self._insert(cache, allocator, req_to_token_pool, tokens)
        # Spares the fork, the kept branch and the idle tail; frees chat's stale window.
        self._swa_evict(cache, len(fork))
        # Deletes the dropped branch, the oldest Full leaf,
        # with no match, since a match would refresh the fork.
        cache.evict(EvictParams(num_tokens=len(dropped)))

        self._swa_evict(cache, len(fork))
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        self.assertEqual(self._swa_match_len(cache, fork), 0)
        cache.sanity_check()

    def _insert_prompt_end(self, cache, allocator, tokens) -> None:
        value = self._alloc(allocator, len(tokens))
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=value, swa_prompt_end=True
            )
        )

    @requires_swa_only
    def test_swa_evict_spares_only_the_deepest_prompt_end_on_a_path(self):
        """Prompt ends checkpointed at two, one, then three windows: the third runs
        through both earlier ones, so both go before an older conversation's tail."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        idle, path = self._swa_window_seqs(allocator, (1000, 1), (5000, 3))
        self._insert(cache, allocator, req_to_token_pool, idle)
        window = len(path) // 3
        for end in (2 * window, window, 3 * window):
            self._insert_prompt_end(cache, allocator, path[:end])

        self._swa_evict(cache, 2 * window)
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        self.assertEqual(self._swa_match_len(cache, path[:window]), 0)
        self.assertEqual(self._swa_match_len(cache, path[: 2 * window]), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_clears_a_shallower_prompt_end_on_a_repeat(self):
        """Prompt ends checkpointed at two windows, one, then two again: the repeat
        still runs through the shallower one, so that window goes first."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        idle, path = self._swa_window_seqs(allocator, (1000, 1), (5000, 2))
        self._insert(cache, allocator, req_to_token_pool, idle)
        window = len(path) // 2
        for end in (2 * window, window, 2 * window):
            self._insert_prompt_end(cache, allocator, path[:end])

        self._swa_evict(cache, window)
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        self.assertEqual(self._swa_match_len(cache, path[:window]), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_spares_a_fork_its_branches_still_read(self):
        """A short fork right below a freed window has no full window of its own,
        but each branch's window runs through it, so it outlives a stale window."""
        page_size = self.cfg.page_size
        window_pages = -(-self.cfg.sliding_window_size // page_size)
        if window_pages < 4:
            self.skipTest("needs a window of four pages or more")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        idle, freed, chat = self._swa_window_seqs(
            allocator, (1000, 1), (5000, 1), (9000, 2)
        )
        half = window_pages // 2 * page_size
        fork = self._make_seq(6000, window_pages // 2)
        branches = [self._make_seq(start, window_pages // 2) for start in (7000, 8000)]
        self._insert(cache, allocator, req_to_token_pool, idle)
        for tokens in (freed + fork, *(freed + fork + b for b in branches)):
            self._insert_past_freed_swa(cache, allocator, tokens, len(freed))
        self._insert(cache, allocator, req_to_token_pool, chat)

        self._swa_evict(cache, half)
        for branch in branches:
            full = freed + fork + branch
            self.assertEqual(self._swa_match_len(cache, full), len(full))
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_keeps_lru_order_for_a_window_locked_while_passed(self):
        """A window locked when a walk passes it keeps its LRU place, so after an
        unlock without an access it still goes before younger tails."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        older, younger, chat = self._swa_window_seqs(
            allocator, (1000, 1), (2000, 1), (9000, 2)
        )
        older_node = self._insert(
            cache, allocator, req_to_token_pool, older
        ).last_device_node
        for tokens in (younger, chat):
            self._insert(cache, allocator, req_to_token_pool, tokens)
        lock = cache.inc_lock_ref(older_node)
        # Passes both conversations' windows and frees chat's stale one.
        self._swa_evict(cache, len(older))
        cache.dec_lock_ref(older_node, lock.to_dec_params())

        self._swa_evict(cache, len(older))
        self.assertEqual(self._swa_match_len(cache, older), 0)
        self.assertEqual(self._swa_match_len(cache, younger), len(younger))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_rechecks_a_window_unlocked_after_going_stale(self):
        """A window that a walk passed while it was locked, and that is stale once
        unlocked, goes before an older conversation's tail."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        older, chat, other = self._swa_window_seqs(
            allocator, (1000, 1), (2000, 2), (9000, 2)
        )
        self._insert(cache, allocator, req_to_token_pool, older)
        # From the insert, not a match: a match would refresh chat's windows.
        tail = self._insert(cache, allocator, req_to_token_pool, chat).last_device_node
        self._insert(cache, allocator, req_to_token_pool, other)
        half = len(chat) // 2
        head = cache.tree_core.get_parent_node_id(tail)
        lock = cache.inc_lock_ref(head)
        # Passes older, chat's locked head and its tail; frees other's stale window.
        self._swa_evict(cache, half)
        cache.dec_lock_ref(head, lock.to_dec_params())

        self._swa_evict(cache, half)
        self.assertEqual(self._swa_match_len(cache, older), len(older))
        self.assertEqual(self._swa_match_len(cache, chat[:half]), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_rechecks_a_leaf_that_gains_a_child(self):
        """A spared leaf that a later chunk extends by more than a window is stale,
        though the insert refreshes only the window behind its new end."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        older, chunk, other, next_chunk = self._swa_window_seqs(
            allocator, (1000, 1), (2000, 1), (9000, 2), (3000, 2)
        )
        for tokens in (older, chunk, other):
            self._insert(cache, allocator, req_to_token_pool, tokens)
        self._swa_evict(cache, len(chunk))
        self._insert(cache, allocator, req_to_token_pool, chunk + next_chunk)

        self._swa_evict(cache, len(chunk))
        self.assertEqual(self._swa_match_len(cache, older), len(older))
        self.assertEqual(self._swa_match_len(cache, chunk), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_rechecks_a_short_leaf_below_a_freed_window(self):
        """Freeing a window strands the short leaf below it, which then goes before an
        older conversation's tail."""
        if self.cfg.sliding_window_size <= self.cfg.page_size:
            self.skipTest("needs a leaf shorter than one window")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        if not isinstance(cache.tree_core, UnifiedTreeCore):
            self.skipTest("orders the Python core's window LRU by hand")
        window, idle = self._swa_window_seqs(allocator, (5000, 1), (1000, 1))
        short = self._make_seq(6000, 1)
        self._insert(cache, allocator, req_to_token_pool, window)
        leaf = self._insert(
            cache, allocator, req_to_token_pool, window + short
        ).last_device_node
        idle_leaf = self._insert(
            cache, allocator, req_to_token_pool, idle
        ).last_device_node
        # Window, idle tail, short leaf from least to most recent.
        lru = cache.tree_core.lru_lists[ComponentType.SWA]
        for node_id in (idle_leaf, leaf):
            lru.reset_node_mru(cache.tree_core.node_by_id(node_id))
        # Every window is a tail, so the walk reclaims the oldest: the window.
        self._swa_evict(cache, len(window))
        self._swa_evict(cache, len(short))
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_rechecks_the_window_above_a_freed_window(self):
        """Freeing a window leaves the spared window above it ending no usable branch,
        so it goes before an older conversation's tail."""
        window_pages = -(-self.cfg.sliding_window_size // self.cfg.page_size)
        if window_pages < 3:
            self.skipTest("needs a window of three pages or more")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        if not isinstance(cache.tree_core, UnifiedTreeCore):
            self.skipTest("orders the Python core's window LRU by hand")
        top, idle = self._swa_window_seqs(allocator, (5000, 1), (1000, 1))
        mid = self._make_seq(6000, window_pages // 2)
        short = self._make_seq(7000, 1)
        for tokens in (top, top + mid):
            self._insert(cache, allocator, req_to_token_pool, tokens)
        leaf_id = self._insert(
            cache, allocator, req_to_token_pool, top + mid + short
        ).last_device_node
        idle_id = self._insert(
            cache, allocator, req_to_token_pool, idle
        ).last_device_node
        leaf = cache.tree_core.node_by_id(leaf_id)
        # Mid, idle tail, top, short leaf from least to most recent.
        lru = cache.tree_core.lru_lists[ComponentType.SWA]
        for node in (
            leaf.parent,
            cache.tree_core.node_by_id(idle_id),
            leaf.parent.parent,
            leaf,
        ):
            lru.reset_node_mru(node)

        # Every window is a tail, so the walk reclaims the oldest: mid.
        self._swa_evict(cache, len(mid))
        self._swa_evict(cache, len(top) + len(short))
        self.assertEqual(self._swa_match_len(cache, idle), len(idle))
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_moves_past_a_leaf_the_caller_could_not_free(self):
        """A stale leaf the caller fails to free, as after a failed backup, is passed
        for the rest of the walk, so the next step offers another victim."""
        page_size = self.cfg.page_size
        if self.cfg.sliding_window_size <= 2 * page_size:
            self.skipTest("needs a freed page and a live page within one window")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        idle, chunk, rest = self._swa_window_seqs(
            allocator, (1, 1), (5000, 1), (6000, 1)
        )
        idle_leaf = self._insert(
            cache, allocator, req_to_token_pool, idle
        ).last_device_node
        self._insert(cache, allocator, req_to_token_pool, chunk)
        # A freed page below chunk's window, then a one-page leaf with no full window.
        tokens = chunk + rest[: 2 * page_size]
        short_leaf = self._insert_past_freed_swa(
            cache, allocator, tokens, len(chunk) + page_size
        ).last_device_node
        tracker = {ComponentType.FULL: 0, ComponentType.SWA: 0}

        cache.tree_core.evict_device_start(ComponentType.SWA, 10 * len(idle))
        try:
            # Chunk's stale window is tombstoned, then the short leaf is offered.
            self.assertEqual(
                cache._evict_device_next_node(ComponentType.SWA, tracker)[0], None
            )
            offered = cache._evict_device_next_node(ComponentType.SWA, tracker)[0]
            self.assertEqual(offered, short_leaf)
            # Left in place, it is not offered again, even once the walk falls
            # back to the LRU end.
            offered = cache._evict_device_next_node(ComponentType.SWA, tracker)[0]
            self.assertEqual(offered, idle_leaf)
            offered = cache._evict_device_next_node(ComponentType.SWA, tracker)[0]
            self.assertIsNone(offered)
        finally:
            cache.tree_core.evict_device_end(ComponentType.SWA)

    @requires_swa_only
    def test_swa_evict_reclaims_past_a_fork_its_own_walk_made_stale(self):
        """Freeing one branch of a spared fork mid-walk leaves the fork stale; the walk
        still reclaims every spared window it needs, in LRU order."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        fork, first, second = self._swa_window_seqs(
            allocator, (5000, 1), (6000, 1), (7000, 1)
        )
        self._insert(cache, allocator, req_to_token_pool, fork + first)
        # Refresh the fork so the first branch is the least recent window.
        self._swa_match_len(cache, fork)
        self._insert(cache, allocator, req_to_token_pool, fork + second)

        name = cache.window_sub_pool_of_slot(ComponentType.SWA)
        result = cache.evict(EvictParams(window_num_tokens={name: 3 * len(fork)}))
        self.assertEqual(result.window_num_tokens_evicted[name], 3 * len(fork))
        self.assertEqual(self._swa_match_len(cache, fork + second), 0)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_evict_checks_each_branch_tail_once(self):
        """A walk moves the branch tails it passes over behind the spare marker,
        so the next walk does not check them again."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        if not isinstance(cache.tree_core, UnifiedTreeCore):
            self.skipTest("counts the Python core's branch-tail checks")
        *idle, first, second = self._swa_window_seqs(
            allocator, (1000, 1), (2000, 1), (3000, 1), (6000, 2), (7000, 2)
        )
        # The later two leave a stale window above their last one.
        for tokens in (*idle, first, second):
            self._insert(cache, allocator, req_to_token_pool, tokens)
        half = len(first) // 2
        swa = cache.tree_core.components_by_type[ComponentType.SWA]
        is_tail = swa._is_in_branch_tail
        checked = []

        def record(node):
            spared = is_tail(node)
            checked.append((node, spared))
            return spared

        with mock.patch.object(swa, "_is_in_branch_tail", side_effect=record):
            self._swa_evict(cache, half)
            spared = {node for node, was_spared in checked if was_spared}
            checked.clear()
            self._swa_evict(cache, half)
        self.assertGreaterEqual(len(spared), len(idle))
        self.assertFalse(spared & {node for node, _ in checked})
        for tokens in (first, second):
            self.assertEqual(self._swa_match_len(cache, tokens[:half]), 0)
        cache.sanity_check()

    @requires_swa_and_mamba
    def test_leaf_transition_swa_evict_spares_locked_full(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        n_short = (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        seq_a = self._make_seq(1, n_short)
        seq_ab = seq_a + self._make_seq(7000, 2)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_ab)

        m = match_prefix(cache, seq_a)
        node_a = m.last_device_node
        self.assertGreater(len(node_children(cache, node_a)), 0, "A must be internal")

        # Early SWA release on an internal node also drops the lower-tier Mamba lock,
        # so later SWA eviction never meets a locked Mamba.
        lock_result = cache.inc_lock_ref(node_a)
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.MAMBA),
            1,
            "Mamba locked before release",
        )
        cache.release_swa(TreeLock(node_a, lock_result.to_dec_params()))
        self.assertEqual(node_device_lock_ref(cache, node_a, ComponentType.SWA), 0)
        self.assertEqual(
            node_device_lock_ref(cache, node_a, ComponentType.MAMBA),
            0,
            "dec_swa_lock_only drops the lower-tier Mamba lock",
        )
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL), 1
        )
        self.assertTrue(
            cache.tree_core.is_node_in_device_lru(node_a, ComponentType.SWA)
        )

        # Evicting the child makes A a Full-locked leaf with its SWA still in the LRU.
        cache.evict(EvictParams(num_tokens=len(seq_ab)))

        self.assertEqual(len(node_children(cache, node_a)), 0, "A should now be a leaf")
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL),
            1,
            "Full must stay locked",
        )
        self.assertTrue(
            cache.tree_core.is_node_in_device_lru(node_a, ComponentType.SWA),
            "A's unlocked SWA stays in the LRU (not tombstoned at transition)",
        )

        # SWA eviction skips A's Full lock and cascades the unlocked lower-tier Mamba.
        cache.evict(
            EvictParams(
                window_num_tokens={
                    cache.window_sub_pool_of_slot(ComponentType.SWA): len(seq_a)
                }
            )
        )
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL),
            1,
            "Full must remain locked",
        )
        self.assertIsNotNone(
            node_device_value(cache, node_a, ComponentType.FULL),
            "Full KV must survive the SWA cascade",
        )
        self.assertIsNone(
            node_device_value(cache, node_a, ComponentType.SWA),
            "A's SWA was freed by its own eviction",
        )
        cache.sanity_check()

        cache.dec_lock_ref(node_a, lock_result.to_dec_params(), skip_swa=True)
        cache.sanity_check()

    @requires_swa_and_mamba
    def test_mamba_opt_out_holder_cannot_release_another_holders_mamba_lock(self):
        """Holder A takes the mamba lock; holder B opts out (skip_lock_components=(ComponentType.MAMBA,))
        on the same node. B's early SWA release and final release must leave
        A's mamba lock intact."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        seq = self._make_seq(
            1, (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        )
        self._insert(cache, allocator, req_to_token_pool, seq)
        node = match_prefix(cache, seq).last_device_node
        self.assertIsNotNone(node_device_value(cache, node, ComponentType.MAMBA))

        lock_a = cache.inc_lock_ref(node)
        lock_b = cache.inc_lock_ref(node, skip_lock_components=(ComponentType.MAMBA,))
        self.assertNotIn(ComponentType.MAMBA, lock_a.skipped_lock_components)
        self.assertIn(ComponentType.MAMBA, lock_b.skipped_lock_components)
        self.assertEqual(
            node_device_lock_ref(cache, node, ComponentType.MAMBA),
            1,
            "only A holds mamba",
        )

        # B: early SWA release, then final release -- both replay B's receipt.
        cache.release_swa(TreeLock(node, lock_b.to_dec_params()))
        self.assertEqual(
            node_device_lock_ref(cache, node, ComponentType.MAMBA),
            1,
            "B's early release spares A",
        )
        cache.dec_lock_ref(node, lock_b.to_dec_params(), skip_swa=True)
        self.assertEqual(
            node_device_lock_ref(cache, node, ComponentType.MAMBA),
            1,
            "B's final release spares A",
        )

        cache.release_swa(TreeLock(node, lock_a.to_dec_params()))
        self.assertEqual(
            node_device_lock_ref(cache, node, ComponentType.MAMBA),
            0,
            "A's release drops its own lock",
        )
        cache.dec_lock_ref(node, lock_a.to_dec_params(), skip_swa=True)
        cache.sanity_check()

    @requires_swa_and_mamba
    def test_swa_early_release_drops_co_located_mamba_lock(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        n_short = (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        seq_a = self._make_seq(1, n_short)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        node_a = match_prefix(cache, seq_a).last_device_node
        self.assertEqual(len(node_children(cache, node_a)), 0, "A must be a leaf")
        self.assertIsNotNone(
            node_device_value(cache, node_a, ComponentType.MAMBA),
            "A must hold a Mamba checkpoint",
        )

        lock_result = cache.inc_lock_ref(node_a)
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.SWA), 1, "SWA locked"
        )
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.MAMBA), 1, "Mamba locked"
        )
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL), 1, "Full locked"
        )

        # Early SWA release (decode advanced past the window), via the public
        # path the scheduler calls. The leaf's SWA is tombstoned and the
        # co-located lower-tier Mamba lock must drop in the same release.
        cache.release_swa(TreeLock(node_a, lock_result.to_dec_params()))
        self.assertEqual(
            node_device_lock_ref(cache, node_a, ComponentType.SWA),
            0,
            "SWA early-released",
        )
        self.assertEqual(
            node_device_lock_ref(cache, node_a, ComponentType.MAMBA),
            0,
            "Mamba lock must drop on early SWA release",
        )
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL),
            1,
            "Full stays locked",
        )

    @requires_swa_and_mamba
    def test_cascade_evict_asserts_on_locked_leaf_mamba(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        n_short = (self.cfg.sliding_window_size // self.cfg.page_size) + 4
        seq_a = self._make_seq(1, n_short)
        self._insert(cache, allocator, req_to_token_pool, seq_a)

        node_a = match_prefix(cache, seq_a).last_device_node
        self.assertEqual(len(node_children(cache, node_a)), 0, "A must be a leaf")
        self.assertIsNotNone(
            node_device_value(cache, node_a, ComponentType.MAMBA),
            "A must hold a Mamba checkpoint",
        )

        # Same stranded-Mamba-lock setup as above.
        cache.tree_core.set_component_device_lock_ref(node_a, ComponentType.MAMBA, 1)
        self.assertGreaterEqual(
            node_device_lock_ref(cache, node_a, ComponentType.MAMBA), 1, "Mamba locked"
        )
        self.assertEqual(
            node_device_lock_ref(cache, node_a, ComponentType.FULL), 0, "Full unlocked"
        )

        result = cache.tree_core.evict_component(
            node_a, ComponentType.SWA, EvictLayer.DEVICE
        )
        cache._free_values(result.device_frees, result.host_frees)
        with self.assertRaises(AssertionError):
            cache.tree_core.validate_cascade_evict(
                node_a, ComponentType.SWA, EvictLayer.DEVICE
            )

        cache.tree_core.set_component_device_lock_ref(node_a, ComponentType.MAMBA, 0)

    @requires_swa
    def test_swa_leaf_capped_to_window_on_insert(self):
        ps = self.cfg.page_size
        window = self.cfg.sliding_window_size
        tail_size = ((window + ps - 1) // ps) * ps
        tail_pages = tail_size // ps

        for case in ("long_splits", "short_keeps"):
            with self.subTest(case=case):
                cache, allocator, req_to_token_pool = build_fixture(self.cfg)
                num_pages = tail_pages + 2 if case == "long_splits" else tail_pages
                seq = self._make_seq(1, num_pages)
                self._insert(cache, allocator, req_to_token_pool, seq)
                cache.sanity_check()

                leaf = match_prefix(cache, seq).last_device_node
                swa_val = node_device_value(cache, leaf, ComponentType.SWA)
                self.assertIsNotNone(swa_val)

                if case == "long_splits":
                    self.assertEqual(len(swa_val), tail_size)
                    self.assertNotEqual(
                        node_parent(cache, leaf), cache.root_node_handle()
                    )
                else:
                    self.assertEqual(len(swa_val), len(seq))
                    self.assertEqual(node_parent(cache, leaf), cache.root_node_handle())

                lock_result = cache.inc_lock_ref(leaf)
                # SWA pins one window; full attention pins everything.
                self.assertEqual(window_protected(cache), len(swa_val))
                self.assertEqual(cache.full_protected_size(), len(seq))
                cache.sanity_check()
                cache.dec_lock_ref(
                    leaf,
                    lock_result.to_dec_params(),
                )
                cache.sanity_check()

    def test_swa_lru_walk_down_does_not_refresh_ancestors_during_insert(self):
        if not self._swa_pinning_cfg_supported():
            self.skipTest("requires SWA-only config with node size >= cushion")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        seq_a = self._make_seq(1, 8)
        seq_ab = seq_a + self._make_seq(100, 8)
        seq_abc = seq_ab + self._make_seq(200, 8)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_ab)
        self._insert(cache, allocator, req_to_token_pool, seq_abc)

        seq_side = self._make_seq(900, 5)
        self._insert(cache, allocator, req_to_token_pool, seq_side)

        pre = self._swa_lru_order(cache)
        # Each 8-page segment is cap-split into [prefix, tail]; the tail leads
        # the pair in MRU order, so segment tails sit at even indices.
        self.assertEqual(len(pre), 8)
        side_node, c_node, b_node, a_node = pre[0], pre[2], pre[4], pre[6]

        seq_abcd = seq_abc + self._make_seq(300, 8)
        self._insert(cache, allocator, req_to_token_pool, seq_abcd)

        post = self._swa_lru_order(cache)
        # New segment E adds two nodes (prefix + tail).
        self.assertEqual(len(post), 10)
        # side branch must still appear BEFORE B and A in MRU->LRU order:
        # walk-down on the new segment must not refresh old ancestors.
        side_pos = post.index(side_node)
        self.assertLess(
            side_pos,
            post.index(b_node),
            f"side branch must remain ahead of B (no walk-down refresh); "
            f"post={post}, side={side_node}, B={b_node}",
        )
        self.assertLess(
            side_pos,
            post.index(a_node),
            f"side branch must remain ahead of A (no walk-down refresh); "
            f"post={post}, side={side_node}, A={a_node}",
        )
        cache.sanity_check()

    @requires(lambda cfg: cfg.has_swa or cfg.has_mamba, "requires an aux LRU")
    def test_partial_match_keeps_unmatched_suffix_lru_position(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        cold_tokens = self._make_seq(1, 2)
        hot_tokens = self._make_seq(100, 2)
        cold = self._insert(cache, allocator, req_to_token_pool, cold_tokens)
        hot = self._insert(cache, allocator, req_to_token_pool, hot_tokens)

        match_prefix(cache, cold_tokens[: self.cfg.page_size])

        for ct in self.cfg.components:
            if ct == ComponentType.FULL:
                continue
            order = cache.tree_core.get_component_device_lru_node_ids(ct)
            self.assertLess(
                order.index(hot.last_device_node), order.index(cold.last_device_node)
            )
        cache.sanity_check()

    def test_swa_lru_match_only_refreshes_window_cushion(self):
        if not self._swa_pinning_cfg_supported():
            self.skipTest("requires SWA-only config with node size >= cushion")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        seq_a = self._make_seq(1, 8)
        seq_ab = seq_a + self._make_seq(100, 8)
        seq_abc = seq_ab + self._make_seq(200, 8)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_ab)
        self._insert(cache, allocator, req_to_token_pool, seq_abc)

        seq_side = self._make_seq(900, 5)
        self._insert(cache, allocator, req_to_token_pool, seq_side)

        pre = self._swa_lru_order(cache)
        # Same segment layout as above.
        self.assertEqual(len(pre), 8)
        side_node, c_node, b_node, a_node = pre[0], pre[2], pre[4], pre[6]

        m = match_prefix(cache, seq_abc)
        self.assertEqual(m.device_prefix_len, len(seq_abc))

        post = self._swa_lru_order(cache)
        # Matching seq_abc refreshes only the window cushion (C's capped nodes)
        # to the MRU side; out-of-cushion ancestors B and A keep their order.
        self.assertIn(c_node, post[:2], f"C must be refreshed to MRU; post={post}")
        self.assertLess(
            post.index(side_node),
            post.index(b_node),
            "Side branch must NOT be pushed below ancestors after deep match",
        )
        self.assertLess(post.index(b_node), post.index(a_node), "B must stay above A")
        self.assertGreaterEqual(
            post.index(a_node),
            len(post) - 2,
            "Oldest out-of-cushion ancestor A must stay at the LRU-tail end",
        )
        cache.sanity_check()

    def test_swa_lru_old_ancestors_evict_first_under_pressure(self):
        if not self._swa_pinning_cfg_supported():
            self.skipTest("requires SWA-only config with node size >= cushion")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        seq_a = self._make_seq(1, 8)
        seq_ab = seq_a + self._make_seq(100, 8)
        seq_abc = seq_ab + self._make_seq(200, 8)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_ab)
        self._insert(cache, allocator, req_to_token_pool, seq_abc)

        seq_side = self._make_seq(900, 5)
        self._insert(cache, allocator, req_to_token_pool, seq_side)

        m = match_prefix(cache, seq_abc)
        self.assertEqual(m.device_prefix_len, len(seq_abc))

        m_side_before = match_prefix(cache, seq_side)
        self.assertEqual(m_side_before.device_prefix_len, len(seq_side))

        cache.evict(
            EvictParams(
                window_num_tokens={
                    cache.window_sub_pool_of_slot(ComponentType.SWA): self.cfg.page_size
                }
            )
        )

        m_side_after = match_prefix(cache, seq_side)
        self.assertEqual(
            m_side_after.device_prefix_len,
            len(seq_side),
            "Side branch SWA must survive eviction; oldest ancestors (A) "
            "should be evicted first under bounded SWA LRU refresh.",
        )
        cache.sanity_check()

    @requires(
        lambda cfg: cfg.has_swa and not cfg.has_mamba,
        "requires SWA without Mamba (mamba alters effective_cache_len)",
    )
    @requires_ps1_window4
    def test_swa_eager_eviction_on_unfinished_req(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        pre_len = 20
        tokens = self._make_seq(1, pre_len)
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, tokens)

        swa_avail_before = allocator.swa_attn_allocator.available_size()

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.checkpoint(req, up_to=req.extend_end)

        cushion = max(self.cfg.sliding_window_size, self.cfg.page_size)
        expected_evicted = (pre_len - 1) - cushion
        self.assertEqual(
            req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0]),
            expected_evicted,
            f"swa_evicted_seqlen should advance to (pre_len-1) - cushion = "
            f"{expected_evicted}, got {req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0])}",
        )

        swa_avail_after = allocator.swa_attn_allocator.available_size()
        self.assertGreaterEqual(
            swa_avail_after - swa_avail_before,
            expected_evicted,
            f"SWA pool should have freed at least {expected_evicted} slots; "
            f"before={swa_avail_before}, after={swa_avail_after}",
        )

        cache.unlock(req.lock)
        cache.sanity_check()

    def test_swa_lru_fresh_leaf_cap_rebuilds_both_nodes(self):
        if not self._swa_pinning_cfg_supported():
            self.skipTest("requires SWA-only config with node size >= cushion")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        # A single fresh in-window leaf longer than the cushion is cap-split into
        # an older prefix + a one-window tail; both are rebuilt via SWARebuild.
        seq = self._make_seq(1, 8)
        self._insert(cache, allocator, req_to_token_pool, seq)

        order = self._swa_lru_order(cache)
        self.assertEqual(len(order), 2)
        tail, prefix = order[0], order[1]

        # Both nodes received an SWA value at apply time.
        tail_swa = node_device_value(cache, tail, ComponentType.SWA)
        prefix_swa = node_device_value(cache, prefix, ComponentType.SWA)
        self.assertIsNotNone(tail_swa)
        self.assertIsNotNone(prefix_swa)

        # The in-window tail leaf is more-MRU (order[0]) than its older prefix
        # parent (order[1]); the tail is capped to one cushion.
        cushion = self.cfg.sliding_window_size + self.cfg.page_size
        self.assertEqual(len(node_children(cache, tail)), 0)
        self.assertEqual(prefix, node_parent(cache, tail))
        self.assertLess(node_key_length(cache, tail), cushion)
        self.assertEqual(
            node_key_length(cache, tail) + node_key_length(cache, prefix), len(seq)
        )

        # Rebuilt SWA spans the whole leaf, and evictable SWA size matches it.
        self.assertEqual(len(tail_swa) + len(prefix_swa), len(seq))
        self.assertEqual(
            cache.tree_core.component_evictable_size(ComponentType.SWA), len(seq)
        )

        cache.sanity_check()

    @requires_swa_only
    @requires_ps1_window4
    def test_swa_eager_eviction_noop_when_within_window(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        cushion = self.cfg.sliding_window_size + self.cfg.page_size  # = 5
        pre_len = cushion  # exactly at the boundary, nothing slid out
        tokens = self._make_seq(1, pre_len)
        req, _ = self._make_inflight_req(cache, allocator, req_to_token_pool, tokens)

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.checkpoint(req, up_to=req.extend_end)

        self.assertEqual(
            req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0]),
            0,
            "Nothing should be evicted when prefill fits inside the cushion",
        )

        cache.unlock(req.lock)
        cache.sanity_check()

    def _advance_chunks_retaining_windows(self, cache, allocator, req_to_token_pool):
        """An unpublished request over three chunks with interior points every
        two windows, keeping only each point's window."""
        ps = self.cfg.page_size
        window = self.cfg.sliding_window_size
        window_pages = -(-window // ps)
        prompt = self._make_seq(1, 8 * window_pages)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, [], allocated=True
        )
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.kv.kv_committed_len = len(prompt)
        interval = 2 * window_pages * ps
        for end in (
            3 * window_pages * ps,
            5 * window_pages * ps,
            7 * window_pages * ps,
        ):
            req.extend_end = end
            cache.advance_unpublished_req(req)
        return req, prompt, interval, window_pages * ps

    def test_unpublished_request_retains_each_checkpoint_window(self):
        if ComponentType.SWA not in self.cfg.components or len(self.cfg.components) > 2:
            self.skipTest("requires Full + SWA only")
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                with mock.patch(
                    "sglang.test.kits.unified_radix_cache.fixtures.TREE_CORE_TEST_BACKEND",
                    backend,
                ):
                    cache, allocator, req_to_token_pool = build_fixture(self.cfg)
                with (
                    envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(
                        2
                        * (-(-self.cfg.sliding_window_size // self.cfg.page_size))
                        * self.cfg.page_size
                    ),
                ):
                    req, prompt, interval, wp = self._advance_chunks_retaining_windows(
                        cache, allocator, req_to_token_pool
                    )
                    sub_pool = cache.window_sub_pools()[0][0]
                    self.assertEqual(req.kv.cache_protected_len, 0)
                    # The cursor followed the frontier (7 windows), not a floor.
                    self.assertGreaterEqual(req.kv.get_evicted_seqlen(sub_pool), 5 * wp)
                    evicted = req.kv.get_evicted_seqlen(sub_pool)
                    held = req.kv.retained_window_ranges(sub_pool)
                    # Exactly the window of each point, up to the cursor (a
                    # window straddling it is live above).
                    self.assertEqual(
                        held,
                        [
                            (p - wp, min(p, evicted))
                            for p in range(interval, evicted + wp, interval)
                        ],
                    )
                    req.extend_end = len(prompt)
                    cache.checkpoint(req, up_to=len(prompt))
                    self.assertEqual(req.kv.retained_window_ranges(sub_pool), [])
                for point in range(interval, len(prompt), interval):
                    forked = prompt[: point + wp // 2] + self._make_seq(50000, 1)
                    hit = match_prefix(cache, forked).device_prefix_len
                    self.assertGreaterEqual(hit, point, f"fork past {point}")
                req.finished_reason = FINISH_LENGTH(length=1)
                release_kv_cache(req, cache, checkpoint=True)
                cache.sanity_check()

    def test_swa_retained_windows_random_chunks(self):
        """Random chunk boundaries, grid intervals, published or
        aborted: the allocator gets every row back, the tree stays sane, and a
        published request resumes at every one of its points."""
        if ComponentType.SWA not in self.cfg.components or len(self.cfg.components) > 2:
            self.skipTest("requires Full + SWA only")
        import random

        rng = random.Random(1234)
        ps = self.cfg.page_size
        wp = -(-self.cfg.sliding_window_size // ps) * ps
        for trial in range(12):
            cache, allocator, req_to_token_pool = build_fixture(self.cfg)
            free_before = allocator.available_size()
            n_windows = rng.randint(4, 8)
            prompt = self._make_seq(1 + 1000 * trial, n_windows * wp // ps)
            interval = rng.choice([1, 2, 3]) * wp
            cuts = sorted(
                {rng.randint(1, n_windows - 1) * wp for _ in range(rng.randint(1, 4))}
            )
            publish = rng.random() < 0.7
            with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval):
                req, _ = self._make_inflight_req(
                    cache, allocator, req_to_token_pool, prompt, [], allocated=True
                )
                req.output_ids = array("q")
                req.full_untruncated_fill_ids = array("q", prompt)
                req.kv.kv_committed_len = len(prompt)
                for cut in cuts:
                    req.extend_end = cut
                    cache.advance_unpublished_req(req)
                points = []
                if publish:
                    req.extend_end = len(prompt)
                    points = cache._interior_resume_points(req, up_to=len(prompt))
                    cache.checkpoint(req, up_to=len(prompt))
                    self.assertFalse(any(req.kv.retained_windows.values()))
                    req.finished_reason = FINISH_LENGTH(length=1)
                else:
                    req.finished_reason = FINISH_ABORT()
                release_kv_cache(req, cache, checkpoint=publish)
            cache.sanity_check()
            for point in points:
                forked = prompt[: point + wp // 2] + self._make_seq(90000, 1)
                hit = match_prefix(cache, forked).device_prefix_len
                self.assertGreaterEqual(hit, point, f"trial {trial} point {point}")
            if not publish:
                self.assertEqual(
                    allocator.available_size(), free_before, f"trial {trial}"
                )

    def test_swa_retained_windows_random_cuts_with_cached_prefix(self):
        """Production-like: a cached prefix from an earlier request, then a
        request whose unpublished chunks end at arbitrary pages. Every grid point
        of the computed span more than a window above the prefix resumes."""
        if ComponentType.SWA not in self.cfg.components or len(self.cfg.components) > 2:
            self.skipTest("requires Full + SWA only")
        import random

        rng = random.Random(4321)
        ps = self.cfg.page_size
        wp = -(-self.cfg.sliding_window_size // ps) * ps
        if 5 * wp > self.cfg.kv_size // 2:
            self.skipTest("the pool holds too few windows for this test")
        for trial in range(16):
            cache, allocator, req_to_token_pool = build_fixture(self.cfg)
            interval = rng.choice([2, 3]) * wp
            n = rng.randint(5 * wp, min(7 * wp, self.cfg.kv_size // 2)) // ps * ps
            prompt = self._make_seq(1 + 1000 * trial, n // ps)
            with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval):
                cached = rng.randint(1, n // 2) // ps * ps
                self._insert(cache, allocator, req_to_token_pool, prompt[:cached])
                req, _ = self._make_inflight_req(
                    cache,
                    allocator,
                    req_to_token_pool,
                    prompt,
                    [],
                    allocated=True,
                )
                start = req.kv.cache_protected_len
                req.output_ids = array("q")
                req.full_untruncated_fill_ids = array("q", prompt)
                req.kv.kv_committed_len = len(prompt)
                cuts = sorted(
                    {
                        rng.randint(start // ps + 1, n // ps - 1) * ps
                        for _ in range(rng.randint(1, 4))
                    }
                )
                for cut in cuts:
                    req.extend_end = cut
                    cache.advance_unpublished_req(req)
                req.extend_end = n
                cache.checkpoint(req, up_to=n)
                self.assertFalse(any(req.kv.retained_windows.values()))
                req.finished_reason = FINISH_LENGTH(length=1)
                release_kv_cache(req, cache, checkpoint=True)
            cache.sanity_check()
            for point in range(interval, n, interval):
                if point < start + wp:
                    continue
                forked = prompt[: point + wp // 2] + self._make_seq(90000, 1)
                hit = match_prefix(cache, forked).device_prefix_len
                self.assertGreaterEqual(
                    hit,
                    point,
                    f"trial {trial}: start {start} cuts {cuts} n {n} point {point}",
                )

    def _check_branch_then_grid_points(self, *, unpublished):
        """A request with a pending SWA branch (dependency miss) and interior
        grid points above it: the branch insert must not retire the windows
        of the points above it, published at once or after an unpublished
        advance."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        wp = -(-self.cfg.sliding_window_size // ps) * ps
        window_pages = wp // ps
        if 9 * wp > self.cfg.kv_size or 7 * wp > self.cfg.max_context_len:
            self.skipTest("the pool holds too few windows for this test")
        shared = self._make_seq(1, window_pages + 1)
        branching_seqlen = len(shared)
        earlier = shared + self._make_seq(1000, window_pages + 1)
        earlier_kv = self._alloc(allocator, len(earlier))
        allocator.free_swa_segment(earlier_kv[:branching_seqlen], start_pos=0)
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", earlier)),
                value=earlier_kv,
                component_evicted_seqlens={ComponentType.SWA: branching_seqlen},
            )
        )
        prompt = shared + self._make_seq(2000, 5 * window_pages)
        match = match_prefix(cache, prompt)
        self.assertEqual(match.swa_branching_seqlen, branching_seqlen)
        interval = 2 * wp
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval):
            req, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, [], allocated=True
            )
            req.output_ids = array("q")
            req.full_untruncated_fill_ids = array("q", prompt)
            req.swa_branching_seqlen = match.swa_branching_seqlen
            req.num_matched_prefix_tokens = match.device_prefix_len
            req.kv.kv_committed_len = len(prompt)
            req.extend_end = len(prompt)
            if unpublished:
                cache.advance_unpublished_req(req)
            cache.checkpoint(req, up_to=len(prompt))
            req.finished_reason = FINISH_LENGTH(length=1)
            release_kv_cache(req, cache, checkpoint=True)
        cache.sanity_check()
        for point in range(interval, len(prompt), interval):
            if point < branching_seqlen + wp:
                continue
            forked = prompt[: point + wp // 2] + self._make_seq(90000, 1)
            hit = match_prefix(cache, forked).device_prefix_len
            self.assertGreaterEqual(hit, point, f"point {point}")

    @requires_swa_only
    def test_swa_branch_keeps_grid_points_above_it(self):
        for unpublished in (False, True):
            with self.subTest(unpublished=unpublished):
                self._check_branch_then_grid_points(unpublished=unpublished)

    def test_swa_retained_windows_freed_on_abort(self):
        """A request released without a checkpoint gives its retained windows
        back with the rest of its row."""
        if ComponentType.SWA not in self.cfg.components or len(self.cfg.components) > 2:
            self.skipTest("requires Full + SWA only")
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        free_before = allocator.available_size()
        with (
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(
                2
                * (-(-self.cfg.sliding_window_size // self.cfg.page_size))
                * self.cfg.page_size
            ),
        ):
            req, prompt, interval, wp = self._advance_chunks_retaining_windows(
                cache, allocator, req_to_token_pool
            )
            self.assertTrue(any(req.kv.retained_windows.values()))
            req.finished_reason = FINISH_ABORT()
            release_kv_cache(req, cache, checkpoint=False)
        self.assertEqual(allocator.available_size(), free_before)
        cache.sanity_check()

    def test_aux_evict_full_locked_leaf_tombstones_aux_only(self):
        aux_types = [
            ct
            for ct in (ComponentType.SWA, ComponentType.MAMBA)
            if ct in self.cfg.components
        ]
        if not aux_types:
            self.skipTest("requires an auxiliary component")
        if len(aux_types) > 1:
            self.skipTest("single-aux case keeps cascade expectations precise")
        aux = aux_types[0]

        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seq = self._make_seq(1, 1)
        self._insert(cache, allocator, req_to_token_pool, seq)

        match = match_prefix(cache, seq)
        node = match.last_device_node
        self.assertEqual(len(node_children(cache, node)), 0)
        self.assertIsNotNone(node_device_value(cache, node, ComponentType.FULL))
        self.assertIsNotNone(node_device_value(cache, node, aux))

        # Reach "FULL locked, aux unlocked" as production does: Mamba via the
        # decode-hold opt-out, SWA via early window release.
        aux_len = len(node_device_value(cache, node, aux))
        if aux == ComponentType.MAMBA:
            lock_result = cache.inc_lock_ref(
                node, skip_lock_components=(ComponentType.MAMBA,)
            )
        else:
            lock_result = cache.inc_lock_ref(node)
            self.assertGreater(node_device_lock_ref(cache, node, aux), 0)
            cache.release_swa(TreeLock(node, lock_result.to_dec_params()))
            self.assertIsNotNone(node_device_value(cache, node, aux))
        self.assertGreater(node_device_lock_ref(cache, node, ComponentType.FULL), 0)
        self.assertEqual(node_device_lock_ref(cache, node, aux), 0)
        self.assertFalse(cache.tree_core.is_device_evictable_leaf(node))

        evict_params = EvictParams(num_tokens=0)
        if aux == ComponentType.SWA:
            evict_params.window_num_tokens = {
                cache.window_sub_pool_of_slot(aux): aux_len
            }
        else:
            evict_params.mamba_num = aux_len
        result = cache.evict(evict_params)

        self.assertEqual(result.num_tokens_evicted, 0)
        if aux == ComponentType.SWA:
            self.assertEqual(
                result.window_num_tokens_evicted.get(
                    cache.window_sub_pool_of_slot(ComponentType.SWA), 0
                ),
                aux_len,
            )
        else:
            self.assertEqual(result.mamba_num_evicted, aux_len)
        self.assertIsNotNone(node_device_value(cache, node, ComponentType.FULL))
        self.assertIsNone(node_device_value(cache, node, aux))
        self.assertFalse(cache.tree_core.is_node_in_device_lru(node, aux))

        cache.dec_lock_ref(
            node,
            lock_result.to_dec_params(),
            skip_swa=(aux == ComponentType.SWA),
        )
        cache.sanity_check()

    def test_evict_cascade_parent_becomes_d_leaf(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        base = self._make_seq(1, 2)
        leaf = base + self._make_seq(500, 2)
        self._insert(cache, allocator, req_to_token_pool, base)
        self._insert(cache, allocator, req_to_token_pool, leaf)

        m_base = match_prefix(cache, base)
        lock_result = cache.inc_lock_ref(m_base.last_device_node)

        result = cache.evict(EvictParams(num_tokens=len(leaf)))
        cache.sanity_check()

        cache.dec_lock_ref(
            m_base.last_device_node,
            lock_result.to_dec_params(),
        )
        self.assertTrue(
            cache.tree_core.is_device_evictable_leaf(m_base.last_device_node)
        )
        cache.sanity_check()

    def test_evict_iterative_tombstone_cleanup(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        chain = self._make_seq(1, 6)
        self._insert(cache, allocator, req_to_token_pool, chain[: 2 * ps])
        self._insert(cache, allocator, req_to_token_pool, chain[: 4 * ps])
        self._insert(cache, allocator, req_to_token_pool, chain)

        initial_evictable = cache.full_evictable_size()
        self.assertGreater(initial_evictable, 0)

        result = cache.evict(EvictParams(num_tokens=initial_evictable * 2))
        self.assertGreaterEqual(result.num_tokens_evicted, initial_evictable)
        self.assertEqual(cache.full_evictable_size(), 0)
        if self.cfg.has_mamba:
            self.assertEqual(cache.mamba_evictable_size(), 0)
        if self.cfg.has_swa:
            self.assertEqual(window_evictable(cache), 0)
        self.assertEqual(len(node_children(cache, cache.root_node_handle())), 0)
        cache.sanity_check()

    def test_evict_respects_lru_order(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        seq_old = self._make_seq(1, 2)
        seq_new = self._make_seq(500, 2)

        self._insert(cache, allocator, req_to_token_pool, seq_old)
        self._insert(cache, allocator, req_to_token_pool, seq_new)

        match_prefix(cache, seq_new)

        cache.evict(EvictParams(num_tokens=len(seq_old)))

        m_old = match_prefix(cache, seq_old)
        m_new = match_prefix(cache, seq_new)
        self.assertEqual(m_old.device_prefix_len, 0)
        self.assertEqual(m_new.device_prefix_len, len(seq_new))
        cache.sanity_check()

    @requires(
        lambda cfg: cfg.components == (ComponentType.FULL,),
        "priority policy ordering is covered on Full-only configs",
    )
    def test_evict_respects_priority_policy(self):
        priority_cfg = replace(self.cfg, eviction_policy="priority")
        cache, allocator, req_to_token_pool = build_fixture(priority_cfg)
        seq_high = self._make_seq(1, 2)
        seq_low = self._make_seq(500, 2)

        self._insert(cache, allocator, req_to_token_pool, seq_high, priority=10)
        self._insert(cache, allocator, req_to_token_pool, seq_low, priority=0)

        cache.evict(EvictParams(num_tokens=len(seq_low)))

        m_high = match_prefix(cache, seq_high)
        m_low = match_prefix(cache, seq_low)
        self.assertEqual(m_high.device_prefix_len, len(seq_high))
        self.assertEqual(m_low.device_prefix_len, 0)
        cache.sanity_check()

    def test_evict_result_accounting_matches_actual(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        seqs = [self._make_seq(i * 100, 2) for i in range(5)]
        for s in seqs:
            self._insert(cache, allocator, req_to_token_pool, s)

        before = cache.full_evictable_size()
        half = before // 2
        result = cache.evict(EvictParams(num_tokens=half))
        after = cache.full_evictable_size()
        self.assertGreaterEqual(result.num_tokens_evicted, half)
        self.assertEqual(result.num_tokens_evicted, before - after)

        remaining = cache.full_evictable_size()
        cache.evict(EvictParams(num_tokens=remaining * 2))
        self.assertEqual(cache.full_evictable_size(), 0)
        cache.sanity_check()

    @requires_swa
    def test_swa_evict_internal_tombstone(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        base = self._make_seq(1, 3)
        leaf = base + self._make_seq(500, 3)
        self._insert(cache, allocator, req_to_token_pool, base)
        self._insert(cache, allocator, req_to_token_pool, leaf)

        swa_before = window_evictable(cache)
        result = cache.evict(
            EvictParams(
                window_num_tokens={
                    cache.window_sub_pool_of_slot(ComponentType.SWA): swa_before * 2
                }
            )
        )
        self.assertEqual(window_evictable(cache), 0)
        cache.sanity_check()

    @requires(
        lambda cfg: cfg.page_size == 1, "page_size=1 keeps the split boundary mid-node"
    )
    def test_full_kv_hit_length_counts_the_split_fragment(self):
        """A mid-node partial match splits the node; the matched fragment still
        counts toward full_kv_hit_length (independent of component validators)."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        self._insert(cache, allocator, req_to_token_pool, list(range(1, 9)))
        result = match_prefix(cache, [1, 2, 3, 4, 99])
        self.assertEqual(result.full_kv_hit_length, 4)

    def test_zero_match_result_carries_node_id_handles(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        min_tokens = 2 * ps
        if self.cfg.has_swa:
            min_tokens = max(min_tokens, self.cfg.sliding_window_size + ps)
        seq = self._make_seq(1, (min_tokens + ps - 1) // ps)
        self._insert(cache, allocator, req_to_token_pool, seq)
        result = match_prefix(cache, seq)

        zeroed = zero_match_result(cache, result)

        self.assertEqual(zeroed.device_prefix_len, 0)
        # zeroed results must carry the root's NodeId, not the raw node
        self.assertEqual(zeroed.best_match_node, cache.root_node_handle())
        # The env-gated force-miss path passes the request's extra key.
        salted = zero_match_result(cache, result, extra_key="salt")
        self.assertEqual(salted.best_match_node, cache.root_node_handle())
        self.assertEqual(zeroed.last_device_node, cache.root_node_handle())
        self.assertEqual(zeroed.last_host_node, cache.root_node_handle())
        # and the handles must work with the NodeId-based lock APIs
        lock = cache.inc_lock_ref(zeroed.best_match_node)
        cache.dec_lock_ref(zeroed.best_match_node, lock.to_dec_params())

    @requires_full_swa_ps1_window4
    def test_swa_branch_insert_releases_forward_overshoot(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        branching_seqlen = 8
        forward_len = 20
        tokens = self._make_seq(1, forward_len)
        req, kv_indices = self._make_inflight_req(
            cache, allocator, req_to_token_pool, tokens
        )
        req.swa_branching_seqlen = branching_seqlen

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.checkpoint(req, up_to=forward_len)

        # The branch point and the forward end are both cached.
        self.assertEqual(req.kv.cache_protected_len, forward_len)
        self.assertEqual(match_prefix(cache, tokens).device_prefix_len, forward_len)
        self.assertEqual(
            match_prefix(cache, tokens[:branching_seqlen] + [0]).device_prefix_len,
            branching_seqlen,
        )
        expected_evicted = forward_len - 1 - self.cfg.sliding_window_size
        self.assertEqual(
            req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0]), expected_evicted
        )

        # The cached branch keeps SWA for its last window; the forward overshoot
        # past it is released, and the tree keeps the forward end's live window.
        branch_freed = branching_seqlen - 1 - self.cfg.sliding_window_size
        mapping = allocator.full_to_swa_index_mapping
        self.assertEqual(
            torch.count_nonzero(mapping[kv_indices[:branch_freed]]).item(), 0
        )
        self.assertEqual(
            torch.count_nonzero(
                mapping[kv_indices[branch_freed:branching_seqlen]]
            ).item(),
            branching_seqlen - branch_freed,
        )
        self.assertEqual(
            torch.count_nonzero(
                mapping[kv_indices[branching_seqlen:expected_evicted]]
            ).item(),
            0,
        )
        self.assertEqual(
            torch.count_nonzero(mapping[kv_indices[expected_evicted:]]).item(),
            forward_len - expected_evicted,
        )
        cache.unlock(req.lock)
        cache.sanity_check()

    def _check_branch_checkpoint_keeps_prompt_end(self, *, tail_len, chunked):
        """A prompt that branches below its end must stay matchable at its last
        full page after decode retires the request's own window."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        window_pages = -(-self.cfg.sliding_window_size // ps)
        full_total = allocator.full_available_size()
        swa_total = allocator.swa_available_size()

        # An earlier turn left its prompt end with Full KV but no SWA window.
        shared = self._make_seq(1, window_pages + 1)
        branching_seqlen = len(shared)
        earlier = shared + self._make_seq(1000, window_pages + 1)
        earlier_kv = self._alloc(allocator, len(earlier))
        allocator.free_swa_segment(earlier_kv[:branching_seqlen], start_pos=0)
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", earlier)),
                value=earlier_kv,
                component_evicted_seqlens={ComponentType.SWA: branching_seqlen},
            )
        )

        prompt = (
            shared
            + self._make_seq(2000, 2 * window_pages + 2)
            + list(range(7000, 7000 + tail_len))
        )
        prompt_floor = len(prompt) // ps * ps
        output = self._make_seq(3000, window_pages + 1)
        match = match_prefix(cache, prompt)
        self.assertEqual(match.swa_branching_seqlen, branching_seqlen)

        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, output, allocated=True
        )
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.swa_branching_seqlen = match.swa_branching_seqlen
        req.num_matched_prefix_tokens = match.device_prefix_len
        cache.metrics_collector = mock.Mock()
        chunk_ends = [len(prompt)]
        if chunked:
            chunk_ends.insert(0, branching_seqlen + (window_pages + 1) * ps)
        for end in chunk_ends:
            req.extend_end = end
            req.kv.kv_committed_len = end
            cache.checkpoint(req, up_to=end)
            # Earlier chunks stop at the branch point; the next one inserts the rest.
            protected = end // ps * ps if end == len(prompt) else branching_seqlen
            self.assertEqual(req.kv.cache_protected_len, protected)
            cache.sanity_check()

        # The branch point recomputed the tokens between the SWA match and it.
        cache.metrics_collector.increment_swa_dependency_miss_tokens.assert_called_once_with(
            branching_seqlen - match.device_prefix_len
        )

        # Decode moves past the window, then the request finishes.
        owned = len(prompt) + len(output)
        req.output_ids = array("q", output)
        req.kv.kv_committed_len = owned
        retire_window(req, owned - 1, cache)
        req.finished_reason = FINISH_LENGTH(length=len(output))
        release_kv_cache(req, cache, checkpoint=True)

        follow_up = prompt + self._make_seq(4000, 1)
        self.assertEqual(match_prefix(cache, follow_up).device_prefix_len, prompt_floor)
        sibling = shared + self._make_seq(5000, 1)
        self.assertEqual(
            match_prefix(cache, sibling).device_prefix_len, branching_seqlen
        )

        self.assertEqual(
            allocator.full_available_size() + cache.full_evictable_size(), full_total
        )
        self.assertEqual(
            allocator.swa_available_size() + window_evictable(cache), swa_total
        )
        cache.sanity_check()

    @requires_swa_only
    def test_swa_branch_checkpoint_keeps_prompt_end_window(self):
        self._check_branch_checkpoint_keeps_prompt_end(tail_len=0, chunked=False)

    @requires_swa_only
    def test_swa_branch_checkpoint_keeps_unaligned_prompt_end_window(self):
        # The prompt's last page is partial, as with page_size 256 in serving.
        self._check_branch_checkpoint_keeps_prompt_end(
            tail_len=max(1, self.cfg.page_size // 2), chunked=False
        )

    @requires_swa_only
    def test_swa_branch_checkpoint_keeps_prompt_end_window_across_chunks(self):
        self._check_branch_checkpoint_keeps_prompt_end(
            tail_len=max(1, self.cfg.page_size // 2), chunked=True
        )

    def _check_interior_resume_points(self, *, interval_windows, mode):
        """A prompt span checkpointed as one chunk keeps an SWA window at each
        interval point, so a later prompt that forks between two of them resumes
        from the lower one instead of the previous chunk boundary.

        ``mode``: "chunk" checkpoints the span as an unfinished chunk; "decode"
        then decodes past its windows and finishes; "prefill" releases it
        finished with no decode, as a PD prefill worker does; "optimistic"
        advances its first chunk unpublished (a pending decode bootstrap) and
        checkpoints the second.
        """
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        window_pages = -(-self.cfg.sliding_window_size // ps)
        full_total = allocator.full_available_size()
        swa_total = allocator.swa_available_size()

        prompt = self._make_seq(1, 6 * window_pages)
        # Decode KV is allocated up front only when decode runs.
        output = self._make_seq(9000, window_pages + 1) if mode == "decode" else []
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, output, allocated=True
        )
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.extend_end = len(prompt)
        req.kv.kv_committed_len = len(prompt)
        interval = 2 * window_pages * ps
        cache.metrics_collector = mock.Mock()
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(
            interval if interval_windows else 0
        ):
            if mode == "optimistic":
                req.extend_end = 4 * window_pages * ps
                cache.advance_unpublished_req(req)
                self.assertEqual(req.kv.cache_protected_len, 0)
                req.extend_end = len(prompt)
            if mode != "prefill":
                cache.checkpoint(req, up_to=len(prompt))
            if mode == "decode":
                owned = len(prompt) + len(output)
                req.output_ids = array("q", output)
                req.kv.kv_committed_len = owned
                retire_window(req, owned - 1, cache)
            if mode in ("decode", "prefill"):
                req.finished_reason = FINISH_LENGTH(length=max(1, len(output)))
                release_kv_cache(req, cache, checkpoint=True)

        # Between the 2- and 4-window points, below the span end's kept window.
        fork = 3 * window_pages * ps
        forked = prompt[:fork] + self._make_seq(50000, 1)
        points = cache.metrics_collector.increment_swa_interior_resume_points
        if interval_windows:
            # The 2- and 4-window points; the 6-window one is the span end.
            points.assert_called_once_with(2)
        else:
            points.assert_not_called()
        hit = match_prefix(cache, forked).device_prefix_len
        if mode == "prefill":
            # The final insert keeps every live SWA row either way.
            self.assertEqual(hit, fork)
        elif interval_windows:
            # At least the point below the fork; a paged retention may keep a
            # page more of window behind each point, which can reach the fork.
            self.assertGreaterEqual(hit, fork // interval * interval)
            self.assertLessEqual(hit, fork)
        else:
            self.assertEqual(hit, 0)
        self.assertEqual(
            match_prefix(cache, prompt + self._make_seq(60000, 1)).device_prefix_len,
            len(prompt),
        )
        if mode in ("chunk", "optimistic"):
            # The chunk stays locked by the running request; finish it.
            req.finished_reason = FINISH_LENGTH(length=1)
            release_kv_cache(req, cache, checkpoint=True)
        self.assertEqual(
            allocator.full_available_size() + cache.full_evictable_size(), full_total
        )
        self.assertEqual(
            allocator.swa_available_size() + window_evictable(cache), swa_total
        )
        cache.sanity_check()

    def _check_prefill_first_truncated_prefix(self, *, interval_chunks):
        """PD prefill-first on one pipeline stage: every
        intermediate chunk of a write-through request advances unpublished and
        the whole prompt is published once at the end. A later prompt that
        keeps a prefix ending inside the last chunk resumes from the chunk
        boundary below its end only with interior points; without them it
        falls back to the start."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        window_pages = -(-self.cfg.sliding_window_size // ps)
        chunk = 2 * window_pages * ps
        prompt = self._make_seq(1, 6 * window_pages) + self._make_seq(7000, 1)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, [], allocated=True
        )
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.kv.kv_committed_len = len(prompt)
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval_chunks * chunk):
            for chunk_end in (chunk, 2 * chunk):
                req.extend_end = chunk_end
                cache.advance_unpublished_req(req)
                self.assertEqual(req.kv.cache_protected_len, 0)
            req.extend_end = len(prompt)
            cache.checkpoint(req, up_to=len(prompt))
        truncated = prompt[: 2 * chunk + chunk // 3] + self._make_seq(50000, 1)
        hit = match_prefix(cache, truncated).device_prefix_len
        self.assertEqual(hit, 2 * chunk if interval_chunks else 0)
        replay = prompt + self._make_seq(60000, 1)
        self.assertEqual(
            match_prefix(cache, replay).device_prefix_len,
            len(prompt) // ps * ps,
        )
        req.finished_reason = FINISH_LENGTH(length=1)
        release_kv_cache(req, cache, checkpoint=True)
        cache.sanity_check()

    @requires_swa_only
    def test_swa_prefill_first_truncated_prefix_falls_back_without_points(self):
        self._check_prefill_first_truncated_prefix(interval_chunks=0)

    @requires_swa_only
    def test_swa_prefill_first_truncated_prefix_resumes_at_chunk_point(self):
        self._check_prefill_first_truncated_prefix(interval_chunks=1)

    @requires_swa_only
    def test_swa_chunk_without_interior_resume_points_misses_mid_chunk_fork(self):
        self._check_interior_resume_points(interval_windows=0, mode="chunk")

    @requires_swa_only
    def test_swa_interior_resume_points_in_chunk(self):
        self._check_interior_resume_points(interval_windows=2, mode="chunk")

    @requires_swa_only
    def test_swa_interior_resume_points_survive_decode(self):
        self._check_interior_resume_points(interval_windows=2, mode="decode")

    @requires_swa_only
    def test_swa_decode_without_interior_resume_points_misses_mid_chunk_fork(self):
        self._check_interior_resume_points(interval_windows=0, mode="decode")

    @requires_swa_only
    def test_swa_optimistic_prefill_without_interior_points_misses_fork(self):
        self._check_interior_resume_points(interval_windows=0, mode="optimistic")

    @requires_swa_only
    def test_swa_interior_resume_points_survive_optimistic_prefill(self):
        self._check_interior_resume_points(interval_windows=2, mode="optimistic")

    @requires_swa_only
    def test_swa_interior_resume_points_keep_finished_prefill_rows(self):
        self._check_interior_resume_points(interval_windows=2, mode="prefill")

    @requires_swa_only
    def test_swa_interior_resume_points_skip_retired_windows(self):
        """A finished request whose decode retired its prompt windows publishes
        no interior points at release."""
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ps = self.cfg.page_size
        window_pages = -(-self.cfg.sliding_window_size // ps)
        prompt = self._make_seq(1, 6 * window_pages)
        output = self._make_seq(9000, 2 * window_pages)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, output, allocated=True
        )
        owned = len(prompt) + len(output)
        retire_window(req, owned - 1, cache)
        req.finished_reason = FINISH_LENGTH(length=len(output))
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(2 * window_pages * ps):
            self.assertEqual(cache._interior_resume_points(req, up_to=owned), [])
            release_kv_cache(req, cache, checkpoint=True)
        cache.sanity_check()


define_config_test_classes(UnifiedRadixCacheCoreSuite, globals())


class UnifiedLRUListBoundedRefreshTest(
    UnifiedLRUListBoundedRefreshFixtures, CustomTestCase
):
    components = (ComponentType.FULL, ComponentType.SWA)

    def test_a_split_inside_the_spare_partition_stays_spared(self):
        """A split's new node lands beside its child inside the spare partition and
        stays spared; unspare returns only spared nodes, to the unspared LRU end."""
        root, [a, b, c, other] = self._build_chain([2, 2, 2, 2])
        lru = UnifiedLRUList(ComponentType.SWA, self.components, spare_partition=True)
        for n in (a, b, c):
            lru.insert_mru(n)
        lru.spare(a)
        lru.insert_after(a, other)
        self.assertTrue(lru.is_spared(other))

        def order():
            return [n for n in self._lru_order(lru) if n is not lru.spared]

        lru.unspare(c)
        self.assertEqual(order(), [c, b, a, other])
        lru.unspare(other)
        self.assertEqual(order(), [c, b, other, a])
        self.assertIs(lru.first_unspared(), other)
        lru.unspare(a)
        self.assertFalse(lru.is_spared(a))
        self.assertEqual(order(), [c, b, other, a])

    def test_bounded_refresh_skips_non_included(self):
        root, [a, b, c, d] = self._build_chain([2, 2, 2, 2])
        lru = UnifiedLRUList(ComponentType.SWA, self.components)
        for n in (a, c, d):  # b excluded from LRU (simulated tombstone)
            lru.insert_mru(n)
        self.assertEqual(self._lru_order(lru), [d, c, a])

        included = {a, c, d}
        lru.reset_node_and_window_ancestors_mru(
            d, root, window_size=5, should_include=lambda n: n in included
        )
        # A is not visited because the walk stops at B.
        self.assertEqual(self._lru_order(lru), [d, c, a])

    def test_bounded_refresh_visits_only_until_window_filled(self):
        root, [a, b, c, d] = self._build_chain([3, 3, 3, 3])
        lru = UnifiedLRUList(ComponentType.SWA, self.components)
        for n in (d, c, b, a):
            lru.insert_mru(n)
        self.assertEqual(self._lru_order(lru), [a, b, c, d])

        # D and C move to the head in that order; A and B keep their relative
        # positions.
        lru.reset_node_and_window_ancestors_mru(
            d, root, window_size=5, should_include=lambda _n: True
        )
        self.assertEqual(self._lru_order(lru), [d, c, a, b])

    def test_bounded_refresh_stops_at_root(self):
        root, [a, b] = self._build_chain([1, 1])
        lru = UnifiedLRUList(ComponentType.SWA, self.components)
        for n in (a, b):
            lru.insert_mru(n)
        self.assertEqual(self._lru_order(lru), [b, a])

        # Big window — refresh walks A and B both, then hits root and stops.
        lru.reset_node_and_window_ancestors_mru(
            b, root, window_size=1000, should_include=lambda _n: True
        )
        self.assertEqual(self._lru_order(lru), [b, a])

    def test_bounded_refresh_window_zero_is_noop(self):
        root, [a, b, c] = self._build_chain([2, 2, 2])
        lru = UnifiedLRUList(ComponentType.SWA, self.components)
        for n in (a, b, c):
            lru.insert_mru(n)
        before = self._lru_order(lru)
        lru.reset_node_and_window_ancestors_mru(
            c, root, window_size=0, should_include=lambda _n: True
        )
        self.assertEqual(self._lru_order(lru), before)


class TestHybridPromptWindow(UnifiedRadixCacheCoreFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=64,
        components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
        sliding_window_size=128,
        enable_mamba_extra_buffer=True,
        hybrid_cache_checkpoints_level=2,
        kv_size=1024,
    )

    def _checkpoint(self, cache, req, end):
        req.kv.mamba_last_track_seqlen = end
        cache.checkpoint(req, up_to=end)
        return req.last_node

    def _finish_session(self, cache, allocator, pool, base, output_len):
        prompt = list(range(base, base + 192))
        output = list(range(base + 500, base + 500 + output_len))
        req, _ = self._make_inflight_req(
            cache, allocator, pool, prompt, output, allocated=True
        )
        self._checkpoint(cache, req, 128)
        self._checkpoint(cache, req, len(prompt))
        req.kv.mamba_last_track_seqlen = len(prompt) + len(output)
        req.finished_reason = FINISH_LENGTH(length=len(output))
        release_kv_cache(req, cache, checkpoint=True)
        return prompt + output

    def test_finished_request_end_outranks_its_prompt_end(self):
        """Under window pressure a finished request's continuation must outlive
        its prompt end, which it ranks ahead of once the request moves past it."""
        cache, allocator, pool = build_fixture(self.cfg)
        name = cache.window_sub_pool_of_slot(ComponentType.SWA)
        histories = [
            self._finish_session(cache, allocator, pool, base, 128)
            for base in (10000, 20000)
        ]

        cache.evict_for_alloc(
            KVDemand(window_tokens={name: cache.window_available_size(name) + 64})
        )
        for history in histories:
            hit = match_prefix(cache, history + [3000])
            self.assertEqual(hit.device_prefix_len, len(history))
        cache.sanity_check()


class TestUnifiedMambaLRUMatchRefresh(
    UnifiedMambaLRUMatchRefreshFixtures, CustomTestCase
):
    """A hit refreshes only best_match_node's mamba state, so pressure evicts whole
    cold sessions rather than intermediate states."""

    cfg = CacheConfig(page_size=1, components=(ComponentType.FULL, ComponentType.MAMBA))

    def test_match_refreshes_only_used_node(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)

        def insert(tokens):
            value = allocator.alloc(len(tokens))
            req = self._make_req(req_to_token_pool)
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens)),
                    value=value[: len(tokens)],
                    mamba_value=req.kv.mamba_pool_idx.unsqueeze(0),
                )
            )

        def match_leaf(tokens):
            return match_prefix(cache, tokens).best_match_node

        # Two independent sessions, each a 2-node mamba chain:
        #   root -> a1 -> b1  and  root -> a2 -> b2
        insert([1, 2, 3])
        insert([1, 2, 3, 4, 5, 6])
        insert([7, 8, 9])
        insert([7, 8, 9, 10, 11, 12])

        b1 = match_leaf([1, 2, 3, 4, 5, 6])
        a1 = cache.tree_core.get_parent_node_id(b1)
        b2 = match_leaf([7, 8, 9, 10, 11, 12])
        a2 = cache.tree_core.get_parent_node_id(b2)
        # Session 2 matched last, so session 1's ancestor a1 is older than a2.
        order = self._mamba_lru_mru_to_lru(cache)
        self.assertGreater(order.index(a1), order.index(a2))

        # Re-access session 1: only its consumed leaf b1 moves to MRU; ancestor a1
        # must stay put -- whole-chain reset would bump a1 ahead of a2.
        self.assertEqual(match_leaf([1, 2, 3, 4, 5, 6]), b1)
        order = self._mamba_lru_mru_to_lru(cache)
        self.assertEqual(order[0], b1)
        self.assertGreater(order.index(a1), order.index(a2))


class TestMambaCheckpointGrid(MambaCheckpointGridFixtures, CustomTestCase):
    """A donated mamba checkpoint is only reusable at a depth the tree can name.

    ``tree_page_size`` simulates DCP: it widens the page the tree allocates on
    while ``page_size`` and the mamba chunk grid stay where they are, which is
    exactly the split that lets a checkpoint land between two node boundaries.
    """

    cfg = CacheConfig(
        page_size=32,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=1024,
        max_context_len=1024,
    )

    def test_grid_follows_the_widened_tree_page(self):
        # lcm(chunk=64, tree page=96) is 192. Chunk-only alignment would
        # incorrectly report 256, which is not a radix-node boundary.
        self.assertEqual(
            self._branching_seqlen(tree_page_size=96, full_hit_length=288), 192
        )

    def test_grid_is_the_chunk_size_without_widening(self):
        self.assertEqual(
            self._branching_seqlen(tree_page_size=32, full_hit_length=160), 128
        )


class TestMambaFinishedOvershootCheckpoint(
    MambaFinishedOvershootCheckpointFixtures, CustomTestCase
):
    _rid = 0
    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=64,
        max_context_len=64,
    )

    def test_previous_checkpoint_or_no_donation(self):
        for previous_len, expected_len in ((8, 8), (None, 0), (12, 0)):
            with self.subTest(previous_len=previous_len):
                cache, allocator, pool = build_fixture(
                    self.cfg, mamba_cache_chunk_size=4
                )
                req, tokens = self._build_req(allocator, pool, previous_len)
                previous_slot = req.kv.mamba_ping_pong_track_buffer[
                    req.kv.mamba_next_track_idx
                ].clone()
                req.last_node = cache.root_node_handle()
                finish_req(cache, req, 11)
                match = match_prefix(cache, tokens)
                self.assertEqual(match.device_prefix_len, expected_len)
                if expected_len:
                    node_value = cache.tree_core.get_component_device_value(
                        match.last_device_node, ComponentType.MAMBA
                    )
                    self.assertTrue(
                        torch.equal(
                            node_value.reshape(-1),
                            previous_slot.reshape(-1),
                        )
                    )
                else:
                    self.assertIsNone(req.kv.mamba_pool_idx)
                cache.sanity_check()


class TestMambaCheckpointWithoutStateSlot(
    UnifiedRadixCacheCoreFixtures, CustomTestCase
):
    """A running request's checkpoint no free state slot can take is not
    published: the tree takes nothing, and the request's window retires behind
    its own frontier."""

    # The window of 7 retains 8 rows, two pages.
    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
        sliding_window_size=7,
        enable_mamba_extra_buffer=True,
        kv_size=192,
        max_context_len=192,
    )
    RETAINED = 8

    @staticmethod
    def _take_free_state_slots(pool):
        return pool.state.slots.alloc(pool.state.slots.available_size())

    @staticmethod
    def _window_held(cache, allocator):
        """Window rows only the request holds: its own and those its tree lock
        keeps, while no other holder locks a window."""
        used = allocator.size_swa - allocator.swa_available_size()
        return used - window_evictable(cache)

    def test_the_window_retires_behind_the_requests_frontier(self):
        cache, allocator, pool = build_fixture(self.cfg, mamba_cache_chunk_size=4)
        tokens = list(range(1, 17))
        req, _ = self._make_inflight_req(cache, allocator, pool, tokens, allocated=True)
        req.kv.mamba_last_track_seqlen = len(tokens)
        # No state slot is free, and the tree holds no state to evict.
        self._take_free_state_slots(pool)

        cache.checkpoint(req, up_to=len(tokens))

        self.assertEqual(match_prefix(cache, tokens).device_prefix_len, 0)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        # Rows from 4 are the 8 retained behind row 15, in whole pages.
        sub_pool = cache.window_sub_pools()[0][0]
        self.assertEqual(req.kv.get_evicted_seqlen(sub_pool), 4)
        cache.sanity_check()

    def test_the_locked_segment_stays_within_the_demand(self):
        """Chunk 1's publication fails, chunks 2 and 3 publish and every later
        one fails: the lock keeps chunk 3's leaf and the retained window chunk 2
        published, two retained windows less a page, which with the request's
        own rows stays within its demand."""
        cache, allocator, pool = build_fixture(self.cfg, mamba_cache_chunk_size=4)
        prompt, chunk = 48, 4
        req = self._make_req(pool)
        req.origin_input_ids = array("q", range(1, prompt + 1))
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.output_ids = array("q")
        req.last_node = cache.root_node_handle()
        req.kv.cache_protected_len = 0
        req.lock = None
        req.extra_key = None
        peak = 0
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=chunk,
            _mamba_cache_chunk_size=chunk,
        ):
            for k, start in enumerate(range(0, prompt, chunk)):
                end = start + chunk
                rows = self._alloc(allocator, chunk)
                pool.write((req.kv.req_pool_idx, slice(start, end)), rows)
                req.kv.kv_allocated_len = req.kv.kv_committed_len = end
                req.extend_end = end
                # The chunk tracks its checkpoint at its end.
                position = req.kv.mamba_next_track_idx
                req.kv.mamba_last_track_seqlen = end
                req.kv.mamba_last_track_idx = position
                req.kv.mamba_next_track_idx = pool.get_mamba_ping_pong_other_idx(
                    position
                )
                peak = max(peak, self._window_held(cache, allocator))
                fails = k == 1 or k >= 4
                taken = self._take_free_state_slots(pool) if fails else None
                cache.checkpoint(req, up_to=end)
                if fails:
                    pool.state.slots.free(taken)
                else:
                    # Pin the published state, so no later take evicts it.
                    cache.lock(req.last_node, skip_lock_components=(ComponentType.SWA,))
                peak = max(peak, self._window_held(cache, allocator))
            demand = request_demand(
                prompt,
                1,
                windows={"swa": self.cfg.sliding_window_size},
                page_size=self.cfg.page_size,
                prefill_retire_lag=0,
                eviction_interval=1,
                checkpoint_interval=cache.window_checkpoint_interval(),
                chunk_size=chunk,
            ).window_tokens["swa"]

        self.assertEqual(
            window_protected(cache), 2 * self.RETAINED - self.cfg.page_size
        )
        self.assertLessEqual(peak, demand)


class TestUnifiedRadixCacheInt8MambaCheckpoint(
    UnifiedRadixCacheInt8MambaCheckpointFixtures, CustomTestCase
):
    cfg = CacheConfig(
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        enable_int8_mamba_checkpoint=True,
        mamba_cache_size=8,
        kv_size=64,
        max_context_len=64,
    )

    def test_finished_req_stores_radix_mamba_state_in_int8_pool(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        ckpt_pool = req_to_token_pool.mamba_ckpt_pool
        self.assertIsNotNone(ckpt_pool)
        active_initial = req_to_token_pool.mamba_allocator.available_size()
        ckpt_initial = ckpt_pool.available_size()
        tokens = [1, 2, 3, 4]

        self._finished_req(cache, allocator, req_to_token_pool, tokens)
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), active_initial
        )
        self.assertEqual(ckpt_pool.available_size(), ckpt_initial - 1)
        self.assertEqual(cache.mamba_evictable_size(), 1)

        self._finished_req(cache, allocator, req_to_token_pool, tokens)
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), active_initial
        )
        self.assertEqual(ckpt_pool.available_size(), ckpt_initial - 1)
        self.assertEqual(cache.mamba_evictable_size(), 1)

        result = cache.evict(EvictParams(mamba_num=1))
        self.assertEqual(result.mamba_num_evicted, 1)
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), active_initial
        )
        self.assertEqual(ckpt_pool.available_size(), ckpt_initial)
        self.assertEqual(cache.mamba_evictable_size(), 0)

    def test_full_checkpoint_pool_evicts_a_cached_checkpoint(self):
        """With the checkpoint pool full of cached states and active slots
        free, storing one more checkpoint evicts a cached one first."""
        cache, allocator, req_to_token_pool = build_fixture(
            replace(self.cfg, kv_size=256)
        )
        ckpt_pool = req_to_token_pool.mamba_ckpt_pool
        capacity = ckpt_pool.available_size()

        def finish_and_release(tokens):
            req = self._make_req(req_to_token_pool, tokens)
            kv_indices = allocator.alloc(len(tokens))
            self.assertIsNotNone(kv_indices)
            req_to_token_pool.write(
                (req.kv.req_pool_idx, slice(0, len(tokens))), kv_indices
            )
            req.last_node = cache.root_node_handle()
            finish_req(cache, req, req.owned_kv_len())
            req_to_token_pool.free(req)

        for i in range(capacity):
            finish_and_release([100 + i, 2, 3, 4])
        self.assertEqual(ckpt_pool.available_size(), 0)
        self.assertEqual(cache.mamba_evictable_size(), capacity)
        self.assertGreater(req_to_token_pool.mamba_allocator.available_size(), 0)

        finish_and_release([7, 8, 9, 10])
        self.assertEqual(ckpt_pool.available_size(), 0)
        self.assertEqual(cache.mamba_evictable_size(), capacity)


def _component_with_cache(component_type, cache):
    component = object.__new__(COMPONENT_REGISTRY[FAMILY_OF[component_type]])
    component.cache = cache
    component.tree_core = cache.tree_core
    return component


class TestUnifiedRadixCacheActionRouting(CustomTestCase):
    def test_retraction_uses_engine_transfer_index_domains(self):
        cache = object.__new__(UnifiedRadixCache)
        cache.is_swa_enabled = True
        index_slots(cache, (ComponentType.FULL, ComponentType.SWA))
        cache._sliding_window_size = 3
        cache.tree_core = mock.Mock(page_size=2)
        cache.page_size = 2
        cache.sidecar_pool_specs = ()
        cache.req_to_token_pool = mock.Mock()
        cache.req_to_token_pool.req_to_token = torch.tensor(
            [[1, 2, 3, 4, 5, 0]], dtype=torch.int64
        )
        cache.token_to_kv_pool_allocator = mock.Mock(hands_out_virtual_ids=False)
        # Each window component reads its rows through the storage it lives in.
        storage = mock.Mock()
        storage.window_ids.side_effect = lambda sub_pool, indices: indices + 100
        cache._components_tuple = (
            SimpleNamespace(
                slot=SimpleNamespace(family=TREE_WINDOW, window=3),
                component_type=ComponentType.SWA,
                pool_name=PoolName.SWA,
                storage_and_sub_pool=lambda: (storage, "swa"),
            ),
        )
        req = mock.Mock(rid="req", seqlen=6)
        req.kv.req_pool_idx = 0

        full_indices, transfers = cache._retraction_device_transfers(req)

        self.assertTrue(torch.equal(full_indices, torch.tensor([1, 2, 3, 4, 5, 6])))
        self.assertEqual(len(transfers), 1)
        self.assertEqual(transfers[0].name, PoolName.SWA)
        self.assertTrue(
            torch.equal(
                transfers[0].device_indices,
                torch.tensor([103, 104, 105, 106]),
            )
        )
        storage.window_ids.assert_called_once()
        cache.token_to_kv_pool_allocator.translate_kv_indices_for_transfer.assert_not_called()
        cache.token_to_kv_pool_allocator.translate_loc_from_full_to_swa.assert_not_called()

    def test_backup_publish_node_ids_collects_component_nodes_once(self):
        comp_xfers = {
            ComponentType.SWA: [PoolTransfer(name=PoolName.SWA, nodes_to_load=[3, 4])],
            ComponentType.MAMBA: [
                PoolTransfer(name=PoolName.MAMBA, nodes_to_load=[4, 5])
            ],
        }

        self.assertEqual(
            UnifiedRadixCache._backup_publish_node_ids(7, comp_xfers),
            [3, 4, 5, 7],
        )

    def test_eviction_free_failure_still_drains_actions_in_order(self):
        cache = object.__new__(UnifiedRadixCache)
        first = UpdatePendingBackupOnNodeSplit(
            ack_id=1, old_node_id=1, new_node_id=2, new_child_node_id=1
        )
        second = UpdatePendingBackupOnNodeSplit(
            ack_id=2, old_node_id=3, new_node_id=4, new_child_node_id=3
        )
        result = EvictDeviceLeafResult()
        result.cache_actions.extend([first, second])
        error = RuntimeError("allocator free failed")
        calls = []

        def fail_free(device_frees, host_frees):
            calls.append("free")
            raise error

        cache._free_values = mock.Mock(side_effect=fail_free)
        cache._apply_cache_action = mock.Mock(side_effect=calls.append)
        with self.assertRaises(RuntimeError) as raised:
            cache._apply_eviction_result(result)

        self.assertIs(raised.exception, error)
        cache._free_values.assert_called_once_with(
            result.device_frees, result.host_frees
        )
        self.assertEqual(calls, ["free", first, second])
        self.assertFalse(result.cache_actions)
        cache._apply_cache_actions(result.cache_actions)
        self.assertEqual(cache._apply_cache_action.call_count, 2)

    def test_match_completion_follows_actions_and_preserves_component_order(self):
        # Match completion reads the disaggregation role from the config bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.decoder_swa_bounded_replay = False
        cache.session = mock.Mock()
        cache.session.try_match_prefix.return_value = None
        cache.tree_core = mock.Mock()
        order = mock.Mock()
        cache.linker = order.linker
        cache.token_to_kv_pool_allocator = order.allocator
        cache.kv_storage = lambda: StaticKVStorage(None, order.allocator)
        cache.components = {
            ComponentType.SWA: order.swa,
            ComponentType.FULL: order.full,
            ComponentType.MAMBA: order.mamba,
        }
        index_slots(cache, cache.components)

        def complete_match(params, result):
            return UnifiedRadixCache._finalize_match_result(cache, params, finalized)

        order.complete.side_effect = complete_match
        cache._finalize_match_result = order.complete
        indices = torch.tensor([4, 5])
        for names in (("swa", "full", "mamba"), ("mamba", "swa", "full")):
            cache._components_tuple = tuple(getattr(order, name) for name in names)
            for req in (SimpleNamespace(rid="first"), SimpleNamespace(rid="second")):
                with self.subTest(components=names, req=req.rid):
                    order.reset_mock()
                    params = MatchPrefixParams(
                        key=RadixKey(array("q", [1, 2])), req=req
                    )
                    split = UpdatePendingBackupOnNodeSplit(None, 1, 2, 1)
                    result = MatchResult(
                        indices.numel(),
                        1,
                        1,
                        1,
                        cache_actions=[split, FreeDeviceKV([indices])],
                        last_visited_node_id=1,
                        full_device_match_len=1,
                    )
                    finalized = result._replace(device_prefix_len=1)
                    cache.tree_core.match_prefix.return_value = result
                    for component in cache.components.values():
                        component.finalize_match_result_in_cache.return_value = (
                            finalized
                        )
                    order.linker.match.return_value = finalized

                    self.assertIs(cache.match_prefix(params), finalized)
                    expected = [
                        mock.call.full.apply_component_action(split),
                        mock.call.allocator.free_segment(indices, start_pos=0),
                        mock.call.complete(params, result),
                    ]
                    expected.extend(
                        getattr(mock.call, name).finalize_match_result_in_cache(
                            params, finalized
                        )
                        for name in names
                    )
                    expected.append(mock.call.linker.match(params.key, req, finalized))
                    self.assertEqual(order.mock_calls, expected)
                    received = order.complete.call_args.args
                    self.assertIs(received[0], params)
                    self.assertIs(received[0].req, req)
                    self.assertIs(received[1], result)
                    self.assertEqual(finalized.last_visited_node_id, 1)
                    self.assertEqual(finalized.full_device_match_len, 1)
                    self.assertEqual(result.cache_actions, [])
                    cache._apply_cache_actions(result.cache_actions)
                    self.assertEqual(order.mock_calls, expected)

    def test_chained_replace_write_through_requires_list_order(self):
        # A pending node split twice in one walk emits two chained Replaces:
        # the second one's old_node_id only enters the publish list when the
        # first is applied, so list order is a hard contract.
        def make_cache():
            cache = mock.MagicMock()
            cache.queued_backups = {}
            cache.ongoing_write_through = {7: _OngoingWriteThrough(10, None, [5, 10])}
            cache._replace_pending_write_through_node = lambda *args: (
                UnifiedRadixCache._replace_pending_write_through_node(cache, *args)
            )
            cache.components = {ComponentType.FULL: mock.Mock()}
            return cache

        def apply(cache, action):
            UnifiedRadixCache._apply_cache_action(cache, action)

        first = UpdatePendingBackupOnNodeSplit(
            ack_id=7, old_node_id=10, new_node_id=11, new_child_node_id=10
        )
        second = UpdatePendingBackupOnNodeSplit(
            ack_id=7, old_node_id=11, new_node_id=12, new_child_node_id=11
        )

        cache = make_cache()
        apply(cache, first)
        apply(cache, second)
        self.assertEqual(
            cache.ongoing_write_through[7].publish_node_ids, [5, 12, 11, 10]
        )
        cache.linker.replace_pending_offload_node.assert_has_calls(
            [mock.call(7, 10, [11, 10]), mock.call(7, 11, [12, 11])]
        )
        receiver = cache.components[ComponentType.FULL].apply_component_action
        self.assertEqual(receiver.call_args_list, [mock.call(first), mock.call(second)])
        self.assertEqual(cache.linker.replace_pending_offload_node.call_count, 2)

        # Reversed order silently drops the second fragment, so emission order
        # must be preserved end to end.
        cache = make_cache()
        apply(cache, second)
        apply(cache, first)
        self.assertEqual(cache.ongoing_write_through[7].publish_node_ids, [5, 11, 10])


class TestUnifiedRadixCacheDecoderSwaBoundedReplayHoldBack(
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures, CustomTestCase
):
    def test_match_stops_one_window_short_under_bounded_replay(self):
        cfg = CacheConfig(
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=128,
        )
        for bounded_replay, matched in ((False, 200), (True, 260 - 128)):
            with self.subTest(decoder_swa_bounded_replay=bounded_replay):
                cache, allocator, _ = build_fixture(
                    replace(cfg, decoder_swa_bounded_replay=bounded_replay)
                )
                cached = list(range(1, 201))
                value = allocator.alloc(len(cached))
                self.assertIsNotNone(value)
                cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", cached)), value=value[: len(cached)]
                    )
                )
                # 200 of 260 cached: a plain hit would leave a 60-row extend
                prompt = cached + list(range(1001, 1061))
                self.assertEqual(
                    cache.window_reprefill_tail_tokens(), 128 if bounded_replay else 0
                )
                self.assertEqual(self._matched_len(cache, prompt), matched)

    def test_second_request_hits_replay_trimmed_page_on_device_and_host(self):
        """When prompt_len % page_size < sliding_window_size under bounded replay,
        the second request must hit the replay-trimmed page on device and host."""
        self.cfg = CacheConfig(
            page_size=256,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=128,
            decoder_swa_bounded_replay=True,
            kv_size=2048,
            max_context_len=1024,
        )
        # 836 == 3 * 256 + 68: (836 - 128) // 256 * 256 == 512, one page below 768.
        tokens = list(range(1, 837))
        longer = tokens[:768] + list(range(2001, 2129))
        for pending_bootstrap in (False, True):
            with self.subTest(pending_bootstrap=pending_bootstrap):
                if torch.cuda.is_available():
                    cache, allocator, pool = self._build_hicache_fixture()
                    cache.write_through_threshold = 1
                else:
                    cache, allocator, pool = build_fixture(self.cfg)
                req1, _ = self._make_inflight_req(
                    cache, allocator, pool, tokens, [], allocated=True
                )
                if pending_bootstrap:
                    cache.advance_unpublished_req(req1)
                    req1.prefix_len = req1.extend_end
                else:
                    checkpoint_kv_cache(req1, cache)
                req1.finished_reason = FINISH_LENGTH(length=0)
                release_kv_cache(req1, cache, checkpoint=True)

                self.assertEqual(self._matched_len(cache, tokens), 512)
                self.assertEqual(self._matched_len(cache, longer), 768)

                if torch.cuda.is_available():
                    cache.flush_pending_backups()
                    cache.writing_check(write_back=True)
                    cache.evict(EvictParams(num_tokens=768))
                    req2 = self._make_req(pool)
                    req2.origin_input_ids = array("q", tokens)
                    res = match_kv_cache(req2, cache)
                    self.assertEqual(res.device_prefix_len, 0)
                    self.assertEqual(res.host_hit_length, 512)
                cache.sanity_check()


class TestSwaRetainedWindowEdgeCases(CustomTestCase):
    def test_advance_unpublished_without_window_slots(self):
        from sglang.srt.managers.req import Req

        cfg = CacheConfig(
            components=(ComponentType.FULL,),
            page_size=4,
            sliding_window_size=None,
            kv_size=64,
        )
        cache, allocator, pool = build_fixture(cfg)
        prompt = list(range(1, 21))
        req = Req(
            rid="full-only-unpub",
            origin_input_text="",
            origin_input_ids=list(prompt),
            sampling_params=None,
        )
        pool.alloc([req])
        req.fill_ids = array("q", prompt)
        req.full_untruncated_fill_ids = array("q", prompt)
        req.output_ids = array("q")
        req.kv.kv_committed_len = len(prompt)
        req.kv.kv_allocated_len = len(prompt)
        req.extend_end = len(prompt)
        ids = allocator.alloc(len(prompt))
        pool.write((req.kv.req_pool_idx, slice(0, len(prompt))), ids)
        with (
            envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(8),
        ):
            self.assertEqual(cache._unpublished_retain_ranges(req, len(prompt)), [])
            cache.advance_unpublished_req(req)
        req.finished_reason = FINISH_ABORT()
        release_kv_cache(req, cache, checkpoint=False)
        cache.sanity_check()

    def test_two_window_sizes_concurrent_publisher_does_not_free_tree_rows(self):
        """With two window lengths (16 and 8), retaining behind the larger
        window leaves a surplus prefix on the smaller pool; when a concurrent
        publisher already inserted the prefix, _consume_retained_covers must
        free the request's own surplus rows rather than the tree-rebound row."""
        from sglang.srt.managers.req import Req
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            WindowLayers,
            kv_layer_decls,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        prompt = list(range(100, 180))
        dense = MHAGeometry(
            head_num=2, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=dense,
            windows=(
                WindowLayers(layer_ids=(1,), geometry=dense, window=16),
                WindowLayers(layer_ids=(2,), geometry=dense, window=8),
            ),
        )
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                setup_allocator_context()
                plan = plan_kv_storage(decls, page_size=4)
                sized = size_plan(
                    plan,
                    KVSizingInputs(
                        full_tokens=256,
                        window_tokens=256,
                        state_slots=0,
                        max_running_requests=4,
                        context_len=128,
                        req_to_token_row_width=128,
                        alignment=1,
                    ),
                )
                ctx = UnifiedBuildContext(
                    device="cpu",
                    start_layer=0,
                    end_layer=3,
                    max_num_reqs=4,
                    lazy_compaction=True,
                    enable_memory_saver=False,
                    need_sort=False,
                )
                storage = build_kv_storage(plan, sized, ctx)
                cache = UnifiedRadixCache(
                    CacheInitParams(
                        disable=False,
                        req_to_token_pool=storage.requests,
                        token_to_kv_pool_allocator=storage.allocator,
                        page_size=4,
                        sliding_window_size=16,
                        tree_slots=storage.tree_slots(),
                        tree_core_backend=backend,
                    )
                )

                def make_alloc_req(rid: str) -> Req:
                    r = Req(
                        rid=rid,
                        origin_input_text="",
                        origin_input_ids=list(prompt),
                        sampling_params=None,
                    )
                    storage.requests.alloc([r])
                    r.fill_ids = array("q", prompt)
                    r.full_untruncated_fill_ids = array("q", prompt)
                    r.output_ids = array("q")
                    r.kv.kv_committed_len = len(prompt)
                    r.kv.kv_allocated_len = len(prompt)
                    ids = storage.allocator.alloc(len(prompt))
                    storage.requests.write(
                        (r.kv.req_pool_idx, slice(0, len(prompt))), ids
                    )
                    return r

                with (
                    envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(
                        True
                    ),
                    envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(32),
                ):
                    r_pub = make_alloc_req("pub")
                    r_unpub = make_alloc_req("unpub")
                    r_unpub.extend_end = 64
                    cache.advance_unpublished_req(r_unpub)
                    self.assertEqual(
                        r_unpub.kv.retained_window_ranges("window_8"), [(16, 32)]
                    )
                    # Concurrent publisher inserts the prefix first.
                    r_pub.extend_end = len(prompt)
                    cache.checkpoint(r_pub, up_to=len(prompt))
                    # Now the unpublished request checkpoints over the same prefix.
                    r_unpub.extend_end = len(prompt)
                    cache.checkpoint(r_unpub, up_to=len(prompt))
                    self.assertEqual(r_unpub.kv.retained_window_ranges("window_8"), [])
                    self.assertEqual(r_unpub.kv.retained_window_ranges("window_16"), [])
                    self.assertEqual(storage.accounting_violations(), [])
                    r_pub.finished_reason = FINISH_LENGTH(length=1)
                    r_unpub.finished_reason = FINISH_LENGTH(length=1)
                    release_kv_cache(r_pub, cache, checkpoint=True)
                    release_kv_cache(r_unpub, cache, checkpoint=True)
                self.assertEqual(storage.accounting_violations(), [])
                cache.sanity_check()
                self.assertEqual(
                    match_prefix(cache, prompt).device_prefix_len, len(prompt)
                )


if __name__ == "__main__":
    unittest.main()
