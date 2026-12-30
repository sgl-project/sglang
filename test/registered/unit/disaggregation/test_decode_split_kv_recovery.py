"""Split KV recovery, prefix isolation and distributed decode readiness."""

import tempfile
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from test_decode_split_kv_ranges import (
    _MutableReceiver,
    _RestoreFixture,
)

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import (
    DecodeRequest,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import poll_and_all_reduce
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.common import match_kv_cache, release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import fork_ranks

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


class TestSplitKVRecovery(_RestoreFixture):
    def test_mamba_skips_decode_l3_storage_query(self):
        """Hybrid Mamba caches skip decode-side L3 storage restoration so sparse
        L3 checkpoints are never promised via assume_stored."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        self.cache.enable_storage = True
        req = self._make_req(rid="mamba-no-l3", length=640)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        with (
            patch.object(self.cache, "supports_mamba", return_value=True),
            patch.object(self.cache, "is_backuped", return_value=True),
            patch.object(
                self.cache, "query_storage_hit_length", return_value=256
            ) as mock_l3,
        ):
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=640)
        mock_l3.assert_not_called()
        self.assertEqual(pm.l2_host_hit_length, 128)
        self.assertEqual(pm.l3_storage_hit_length, 0)
        self.assertEqual(pm.decode_prefix_len, 256)
        self.cache.unlock(req.lock)

    def test_checkpoint_and_insert_decline_over_still_locked_tainted_or_quarantined_node(
        self,
    ):
        """While a failed/quarantined load-back node is still locked,
        checkpoint (both unfinished and finished) and insert on an overlapping
        prefix must decline without freeing fresh Prefill pages or overwriting
        req_to_token with tainted/quarantined slots."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)

        # Request A loads [128, 256) and suffers an unquiesced DMA fault; keep
        # dr_a.hicache_restore_lock held so [128, 256) stays locked + tainted + quarantined.
        req_a = self._make_req(rid="taint-holder", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_slots = dr_a.hicache_restored_kv_indices.clone()
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.sync_error = RuntimeError(
            "unquiesced DMA fault"
        )
        self.cache.loading_check()
        self.assertTrue(len(self.cache._tainted_device_nodes) > 0)

        # Concurrent Request B matches [0, 384) -> taint truncation gives L1=128.
        # Prefill transfers fresh valid device pages for [128, 384).
        req_b = self._make_req(rid="fresh-prefill-req", length=384)
        res_b = match_kv_cache(req_b, self.cache, req_b.origin_input_ids)
        self.assertEqual(res_b.device_prefix_len, 128)
        req_b.lock = self.cache.lock(res_b.last_device_node)
        self.pool.alloc([req_b])
        row_b = req_b.kv.req_pool_idx
        self.pool.write((row_b, slice(0, 128)), self.cache.prefix_device_indices(req_b))
        fresh_slots = self.allocator.alloc(256)
        self.assertIsNotNone(fresh_slots)
        self.pool.write((row_b, slice(128, 384)), fresh_slots)
        req_b.kv.kv_allocated_len = 384
        req_b.kv.kv_committed_len = 384
        req_b.kv.protect_prefix(128)
        req_b.fill_ids = list(self.tokens[:384])
        req_b.output_ids = []
        avail_before_ckpt = self.allocator.available_size()

        # Unfinished checkpoint must decline: keep fresh_slots intact & unfreed.
        req_b.finished = lambda: False
        self.cache.checkpoint(req_b, up_to=384)
        self.assertEqual(req_b.kv.cache_protected_len, 128)
        self.assertEqual(self.allocator.available_size(), avail_before_ckpt)
        torch.testing.assert_close(
            self.pool.req_to_token[row_b, 128:384].long(), fresh_slots.long()
        )
        self.assertFalse(
            torch.isin(
                self.pool.req_to_token[row_b, 128:384].long(), tainted_slots.long()
            )
            .any()
            .item()
        )

        # Finished checkpoint must also decline without overwriting req_to_token;
        # release_kv_cache then cleanly frees req_b's own 256 fresh pages.
        req_b.finished = lambda: True
        self.cache.checkpoint(req_b, up_to=384)
        torch.testing.assert_close(
            self.pool.req_to_token[row_b, 128:384].long(), fresh_slots.long()
        )
        release_kv_cache(req_b, self.cache, checkpoint=False)
        self.assertEqual(self.allocator.available_size(), avail_before_ckpt + 256)

        # Now dr_a unlocks -> tainted node is demoted & its 128 slots quarantined.
        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(sum(len(t) for t in self.cache._quarantined_device_slots), 128)
        self.cache.sanity_check()

    def test_l1_follower_waits_for_all_active_batches_and_fails_on_earlier_batch_fault(
        self,
    ):
        """When Batch Gen 1 (Branch A) fails while Batch Gen 2
        (Branch B) succeeds, an L1 follower on Branch A must NOT become READY
        just because latest Gen 2 succeeded."""
        # Seed two distinct branches sharing [0, 128) in L1, each with L2 [128, 256).
        tokens_a = array("q", range(100, 100 + 384))
        tokens_b = tokens_a[:128] + array("q", range(5000, 5000 + 256))

        def seed_branch(toks):
            key = RadixKey(toks[:256])
            slots = self.allocator.alloc(256)
            res = self.cache.insert(InsertParams(key=key, value=slots))
            if res.prefix_len > 0:
                self.allocator.free(slots[: res.prefix_len])
            node = self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
            self._backup(node)

        l1_key = RadixKey(tokens_a[:128])
        l1_slots = self.allocator.alloc(128)
        self.cache.insert(InsertParams(key=l1_key, value=l1_slots))
        l1_node = self.cache.match_prefix(
            MatchPrefixParams(key=l1_key)
        ).last_device_node
        l1_holder = self.cache.lock(l1_node)
        self.addCleanup(self.cache.unlock, l1_holder)

        seed_branch(tokens_a)
        seed_branch(tokens_b)
        self.cache.evict(EvictParams(num_tokens=256))

        def make_branch_req(rid, toks):
            req = Req(
                rid=rid,
                origin_input_text="",
                origin_input_ids=toks[:],
                sampling_params=SamplingParams(max_new_tokens=4),
            )
            res = match_kv_cache(req, self.cache, req.origin_input_ids)
            req.lock = self.cache.lock(res.last_device_node)
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=len(toks))
            return DecodeRequest(
                req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
            )

        # Batch Gen 1 loads Branch A [128, 256).
        dr_a = make_branch_req("branch-a", tokens_a)
        self.assertTrue(dr_a.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(len(self.controller.ack_load_queue), 1)

        # Batch Gen 2 loads Branch B [128, 256).
        dr_b = make_branch_req("branch-b", tokens_b)
        self.assertTrue(dr_b.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(len(self.controller.ack_load_queue), 2)

        # L1 Follower F matches Branch A [0, 256) (L1 hit, needs_local_restore=False)
        # while BOTH Gen 1 and Gen 2 are still in flight.
        dr_f = make_branch_req("follower-a", tokens_a)
        self.assertFalse(dr_f.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_f])
        self.assertEqual(len(dr_f.hicache_load_tokens), 2)

        # Gen 2 (latest) succeeds while Gen 1 is STILL pending -> F MUST wait!
        self.controller.ack_load_queue[1].finish_event.done = True
        self.queue._process_hicache_local_restores([dr_a, dr_b, dr_f])
        self.assertEqual(dr_f.hicache_restore_status, HiCacheRestoreResult.PENDING)

        # Gen 1 now FAILS -> BOTH dr_a AND follower dr_f MUST fail, while
        # unrelated Branch B (dr_b, whose own Gen 2 succeeded) becomes READY!
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.queue._process_hicache_local_restores([dr_a, dr_b, dr_f])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(dr_f.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.READY)

        self.cache.loading_check()
        for dr in (dr_a, dr_b, dr_f):
            self.queue._clean_hicache_prefetch_resources(dr)
            self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_taint_truncation_rematches_best_match_node_and_clamps_branching_seqlen(
        self,
    ):
        """_finalize_match_result inspects BOTH best_match_node and
        last_device_node and performs a real truncated rematch so component
        finalizers and branching_seqlen values are authentic and <= clean_len."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        req_a = self._make_req(rid="taint-rematch-a", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_node = dr_a.hicache_restore_lock.node
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()

        # Verify match_prefix on [0, 384) truncates via full rematch to 128,
        # AND when tree_core reports device_prefix_len=0 with best_match_node
        # pointing through tainted_node (and branching_seqlen=256), the rematch
        # STILL catches tainted_node on best_match_node and truncates cleanly.
        real_match = self.cache.tree_core.match_prefix
        injected_once = [False]

        def wrapped_match(params):
            r = real_match(params)
            if not injected_once[0] and len(params.key) > 128:
                injected_once[0] = True
                return r._replace(
                    device_prefix_len=0,
                    last_device_node=self.cache.tree_core.root_node_handle(),
                    best_match_node=tainted_node,
                    host_hit_length=256,
                    mamba_branching_seqlen=256,
                    swa_branching_seqlen=256,
                )
            return r

        with patch.object(
            self.cache.tree_core, "match_prefix", side_effect=wrapped_match
        ):
            res = self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(self.tokens[:384]))
            )
        self.assertEqual(res.device_prefix_len, 128)
        self.assertEqual(res.host_hit_length, 0)
        self.assertTrue(
            res.mamba_branching_seqlen is None or res.mamba_branching_seqlen <= 128
        )
        self.assertTrue(
            res.swa_branching_seqlen is None or res.swa_branching_seqlen <= 128
        )

        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.cache.sanity_check()

    def test_rust_tree_core_parity_reclaims_tainted_node_with_host_child_and_locked_unrelated_branch(
        self,
    ):
        """Without calling node_by_id (simulating RustTreeCore),
        _reclaim_tainted_device_nodes still demotes an unlocked tainted node
        even when it has host-only children AND an unrelated branch is locked
        (full_protected_size() > 0)."""
        # Branch 1: L1 [0, 128), L2 [128, 256), L2 host-only child [256, 384).
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        # Branch 2: unrelated branch locked so full_protected_size() > 0.
        unrelated_tokens = array("q", range(9000, 9000 + 128))
        unrelated_slots = self.allocator.alloc(128)
        self.cache.insert(
            InsertParams(key=RadixKey(unrelated_tokens), value=unrelated_slots)
        )
        unrelated_node = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(unrelated_tokens))
        ).last_device_node
        unrelated_lock = self.cache.lock(unrelated_node)
        self.assertGreater(self.cache.tree_core.full_protected_size(), 0)

        # Load ONLY [128, 256) on Branch 1 so [128, 256) has host-only child [256, 384).
        req = self._make_req(rid="rust-parity", length=384)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=384)
        self.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
        dr = DecodeRequest(
            req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
        )
        self.queue._process_hicache_local_restores([dr])
        tainted_node = dr.hicache_restore_lock.node
        # Confirm [128, 256) really has a host-only child (num_children == 1).
        self.assertEqual(
            self.cache.tree_core.collect_path_info([tainted_node])[0][-1].num_children,
            1,
        )

        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True

        # Wrap tree_core in a RustTreeCore-like proxy whose external node_by_id
        # raises NotImplementedError (while internal TreeCore methods keep
        # working, matching rust_tree_core/adapter.py) with full_protected_size() > 0!
        real_core = self.cache.tree_core

        class _NoNodeByIdProxy:
            def node_by_id(self, node_id):
                raise NotImplementedError("RustTreeCore has no node_by_id")

            def __getattr__(self, name):
                return getattr(real_core, name)

        self.cache.tree_core = _NoNodeByIdProxy()
        try:
            self.cache.loading_check()
            self.queue._process_hicache_local_restores([dr])
        finally:
            self.cache.tree_core = real_core

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(tainted_node))
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(len(self.cache._tainted_spans), 0)

        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.cache.unlock(unrelated_lock)
        self.cache.sanity_check()

    def test_unbacked_d_leaf_under_tainted_ancestor_reclaimed_via_drop_subtree_no_host(
        self,
    ):
        """An unbacked device-only D-leaf sitting below a tainted parent must be
        dropped via TreeCore.drop_subtree_no_host (not evict_device_leaf with a
        bad kwarg), allowing the tainted parent to demote cleanly on the next pass."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        avail_before = self.allocator.available_size()

        # Load [128, 256) and insert an unbacked device-only child [256, 384)
        # directly on top of it (e.g. a concurrent insert before the failure landed).
        req = self._make_req(rid="unbacked-parent", length=384)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        pm = self.queue._build_decode_prefix_match(req, res, fill_len=384)
        dr = DecodeRequest(
            req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
        )
        self.queue._process_hicache_local_restores([dr])
        tainted_parent = dr.hicache_restore_lock.node

        child_slots = self.allocator.alloc(384)
        self.cache.insert(
            InsertParams(key=RadixKey(self.tokens[:384]), value=child_slots)
        )
        child_node = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        ).last_device_node
        self.assertFalse(self.cache.tree_core.is_backuped(child_node))

        # Fail the parent's DMA; once unlocked, _reclaim_tainted_device_nodes
        # must drop the unbacked child via drop_subtree_no_host and then demote
        # the tainted parent cleanly.
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()
        self.queue._process_hicache_local_restores([dr])

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(tainted_parent))
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(len(self.cache._tainted_spans), 0)
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.assertEqual(self.allocator.available_size(), avail_before)
        self.cache.sanity_check()

    def test_last_visited_node_id_taint_overlap_blocks_match_and_insert(self):
        """When Mamba/SWA checkpoint snapping leaves best_match_node and
        last_device_node before a tainted node, last_visited_node_id must still
        trigger taint truncation on match_prefix and rotation_tail_declined on insert."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        req_a = self._make_req(rid="visited-taint", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm_a
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_node = dr_a.hicache_restore_lock.node
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()

        # Simulate Mamba/SWA snapping best_match_node/last_device_node back to
        # root while last_visited_node_id points to the tainted node at offset 128.
        root_id = self.cache.tree_core.root_node_handle()
        real_match = self.cache.tree_core.match_prefix

        def snapped_match(params):
            r = real_match(params)
            if len(params.key) > 128:
                return r._replace(
                    device_prefix_len=0,
                    last_device_node=root_id,
                    best_match_node=root_id,
                    host_hit_length=0,
                    last_visited_node_id=tainted_node,
                    mamba_branching_seqlen=256,
                )
            return r

        with patch.object(
            self.cache.tree_core, "match_prefix", side_effect=snapped_match
        ):
            # 1) match_prefix must detect tainted_node via last_visited_node_id
            #    and rematch on [:128], clamping mamba_branching_seqlen <= 128.
            mres = self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(self.tokens[:384]))
            )
            self.assertEqual(mres.device_prefix_len, 128)
            self.assertTrue(
                mres.mamba_branching_seqlen is None
                or mres.mamba_branching_seqlen <= 128
            )

            # 2) insert must detect tainted_node via last_visited_node_id and
            #    decline with rotation_tail_declined=True without freeing slots.
            fresh_slots = self.allocator.alloc(384)
            avail_before = self.allocator.available_size()
            ires = self.cache.insert(
                InsertParams(key=RadixKey(self.tokens[:384]), value=fresh_slots)
            )
            self.assertTrue(ires.rotation_tail_declined)
            self.assertEqual(ires.prefix_len, 0)
            self.assertEqual(self.allocator.available_size(), avail_before)
            self.allocator.free(fresh_slots)

        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.cache.sanity_check()

    def _run_two_ranks(self, worker):
        with tempfile.TemporaryDirectory() as directory:
            fork_ranks(worker, args=(directory + "/store",), nprocs=2)

    def test_tp_rank1_storage_failure_aborts_all_ranks_without_exposing_kv(self):
        self._run_two_ranks(_tp_failed_read_worker)

    def test_tp_fallback_consensus_on_l3_query_and_prefetch_error(self):
        self._run_two_ranks(_tp_fallback_consensus_worker)

    def test_tp_round2_consensus_and_deferred_release_false_protection(self):
        self._run_two_ranks(_tp_round2_consensus_and_gate_worker)

    def test_pp_staggered_stage0_admission_does_not_deadlock(self):
        self._run_two_ranks(_pp_staggered_admission_worker)


def _tp_failed_read_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = _RestoreFixture()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        pq = case._make_prealloc_queue()

        for case_idx, (receiver_poll, fail_mode) in enumerate(
            (
                (KVPoll.Transferring, "load_alloc_fail"),
                (KVPoll.Success, "dma_event_fail"),
            )
        ):
            avail_before = case.allocator.available_size()
            req = case._make_req(rid=f"tp-fail-{case_idx}", length=512)
            with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
                pm = pq._match_prefix_and_lock(req)
            case.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
            pq._pre_alloc(
                req, pm.prefix_indices, pm.l1_prefix_len, pm.decode_prefix_len
            )
            req.kv.protect_prefix(pm.decode_prefix_len)
            row = req.kv.req_pool_idx
            dr = DecodeRequest(
                req=req,
                kv_receiver=_MutableReceiver(
                    poll_state=receiver_poll, bootstrap_room=100 + case_idx
                ),
                prefix_match=pm,
            )

            if fail_mode == "load_alloc_fail":
                # Rank 1's controller.load fails while Rank 0 succeeds.
                # Phase B TP consensus must roll back Rank 0 BEFORE start_loading()
                # so neither rank creates asymmetric ack_load_queue entries.
                if rank == 1:
                    with patch.object(case.controller, "load", return_value=None):
                        case.queue._process_hicache_local_restores([dr])
                else:
                    case.queue._process_hicache_local_restores([dr])
                case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
                case.assertEqual(len(case.controller.ack_load_queue), 0)
                case.assertEqual(len(case.cache.ongoing_load_back), 0)
                # Normal cross-rank loading_check works with zero manual workarounds.
                case.cache.loading_check()
            else:
                # Both ranks submit DMA; rank 1's DMA finish_event fails.
                case.queue._process_hicache_local_restores([dr])
                case.assertEqual(len(case.controller.ack_load_queue), 1)
                if rank == 1:
                    case.controller.ack_load_queue[0].finish_event.failed = True
                case.controller.ack_load_queue[0].finish_event.done = True
                # Normal cross-rank loading_check syncs failure and rolls back BOTH ranks.
                case.cache.loading_check()
                case.queue._process_hicache_local_restores([dr])
                case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)

            polls = poll_and_all_reduce(
                [HiCacheRestoreGatedKVReceiver(dr)], dist.group.WORLD
            )
            case.assertEqual(polls, [KVPoll.Failed])

            # Neither rank commits [128, 256) or checkpoints incomplete KV.
            case.assertTrue(torch.all(case.pool.req_to_token[row, 128:256] == 0))
            case.queue._clean_hicache_prefetch_resources(dr)
            release_kv_cache(req, case.cache, checkpoint=False)

            # On a subsequent request, BOTH ranks must have identical L1=128,
            # empty ack_load_queue / ongoing_load_back, and identical free pool.
            probe = case.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(case.tokens[:512]))
            )
            case.assertEqual(probe.device_prefix_len, 128)
            case.assertEqual(probe.host_hit_length, 256)
            case.assertEqual(len(case.controller.ack_load_queue), 0)
            case.assertEqual(len(case.cache.ongoing_load_back), 0)
            case.assertEqual(case.allocator.available_size(), avail_before)
            case.cache.sanity_check()
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _tp_fallback_consensus_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = _RestoreFixture()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 1) Rank 1's query_storage_hit_length raises OSError while Rank 0 hits 256.
        #    Both ranks must converge on l3=0 in _build_decode_prefix_match.
        req1 = case._make_req(rid="tp-l3-query-err", length=640)
        res1 = match_kv_cache(req1, case.cache, req1.origin_input_ids)
        req1.lock = case.cache.lock(res1.last_device_node)
        query_kwargs = (
            {"side_effect": OSError("rank1 storage unreachable")}
            if rank == 1
            else {"return_value": 256}
        )
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "query_storage_hit_length", **query_kwargs),
        ):
            pm1 = case.queue._build_decode_prefix_match(req1, res1, fill_len=640)
        case.assertEqual(pm1.l2_host_hit_length, 128)
        case.assertEqual(pm1.l3_storage_hit_length, 0)
        case.assertEqual(pm1.decode_prefix_len, 256)
        case.cache.unlock(req1.lock)

        # 2) Both ranks select l3=256, then Rank 1's prefetch fails while Rank 0
        #    registers an ongoing prefetch. Both must abandon the attempt and
        #    both ranks must converge on identical decode_prefix_len (with
        #    load_back_threshold re-checked on L2).
        case.cache.load_back_threshold = 200  # L2=128 alone is below threshold!
        req2 = case._make_req(rid="tp-l3-prefetch-err", length=640)
        res2 = match_kv_cache(req2, case.cache, req2.origin_input_ids)
        req2.lock = case.cache.lock(res2.last_device_node)
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "query_storage_hit_length", return_value=256),
        ):
            pm2 = case.queue._build_decode_prefix_match(req2, res2, fill_len=640)
        case.assertEqual(pm2.l2_host_hit_length, 128)
        case.assertEqual(pm2.l3_storage_hit_length, 256)

        prefetch_kwargs = (
            {"side_effect": RuntimeError("rank1 prefetch failed")}
            if rank == 1
            else {"return_value": True}
        )
        with (
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "prefetch_from_storage", **prefetch_kwargs),
            patch.object(case.cache, "has_ongoing_prefetch", return_value=(rank == 0)),
            patch.object(case.cache, "finish") as mock_finish,
        ):
            case.queue._start_hicache_prefetch(req2, pm2)
            mock_finish.assert_called_once_with(
                req2.cache_request_handle, CacheRequestOutcome.ABORT
            )

        case.assertEqual(pm2.l3_storage_hit_length, 0)
        case.assertEqual(pm2.l2_host_hit_length, 0)
        case.assertEqual(pm2.decode_prefix_len, 128)
        case.assertFalse(pm2.prefetch_registered)
        case.cache.unlock(req2.lock)
        case.cache.sanity_check()
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _tp_round2_consensus_and_gate_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = _RestoreFixture()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2

        # 1) Asymmetric L2 (Rank 0: L1=128+L2=128=256 vs Rank 1: L1=128+L2=256=384):
        #    must skip L3 query on BOTH ranks without hanging and converge on 256.
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=(256 if rank == 0 else 384))
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128
        req_asym = case._make_req(rid="tp-asym-l2", length=640)
        res_asym = match_kv_cache(req_asym, case.cache, req_asym.origin_input_ids)
        req_asym.lock = case.cache.lock(res_asym.last_device_node)
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(
                case.cache, "query_storage_hit_length", return_value=256
            ) as mock_q,
        ):
            pm_asym = case.queue._build_decode_prefix_match(
                req_asym, res_asym, fill_len=640
            )
        mock_q.assert_not_called()
        case.assertEqual(pm_asym.decode_prefix_len, 256)
        case.assertEqual(pm_asym.l3_storage_hit_length, 0)
        case.cache.unlock(req_asym.lock)

        # Re-seed identical L1=128, L2=128 on both ranks for subsequent checks.
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 2) Single-rank _storage_hit_query exception inside query_storage_hit_length
        #    must still enter _all_reduce_attn_groups and return 0 on both ranks.
        l2_node = case.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(case.tokens[:256]))
        ).last_host_node
        case.controller.prefetch_rate_limited = MagicMock(return_value=False)
        if rank == 1:
            case.controller._storage_hit_query = MagicMock(
                side_effect=OSError("rank1 backend down")
            )
        else:
            case.controller._storage_hit_query = MagicMock(return_value=(None, 256))
        hit_len = case.cache.query_storage_hit_length(
            l2_node, case.tokens[256:512], last_hash="h"
        )
        case.assertEqual(hit_len, 0)

        # Namespace binding also precedes the collective storage hit decision.
        case.controller._storage_hit_query = MagicMock(return_value=(None, 256))
        with patch.object(
            case.cache,
            "_storage_read_metadata",
            side_effect=ValueError("invalid metadata") if rank == 0 else None,
            return_value=None,
        ):
            case.assertEqual(
                case.cache.query_storage_hit_length(l2_node, case.tokens[256:512]), 0
            )

        # Retry only if capacity was the sole obstacle across all ranks.
        l2_obj = case.cache.tree_core.node_by_id(l2_node)
        host_ref_before = l2_obj.component_data[ComponentType.FULL].host_lock_ref
        case.controller.get_prefetch_submission = MagicMock(return_value=None)
        case.controller.submit_prefetch = MagicMock()
        for limited, failed in ((True, False), (True, True), (False, True)):
            case.controller.prefetch_rate_limited.return_value = limited and rank == 1
            req = case._make_req(rid=f"prefetch-{limited}-{failed}", length=512)
            with patch.object(
                case.cache,
                "_storage_read_metadata",
                side_effect=ValueError("invalid metadata")
                if failed and rank == 0
                else None,
                return_value=None,
            ):
                case.cache.prefetch_from_storage(
                    req.cache_request_handle,
                    l2_node,
                    case.tokens[256:512],
                    last_hash="h",
                    matched_prefix_tokens=case.tokens[:256],
                    storage_hit_end=512,
                )
            case.controller.submit_prefetch.assert_not_called()
            case.assertEqual(
                l2_obj.component_data[ComponentType.FULL].host_lock_ref, host_ref_before
            )
            waiting = [req_asym, req]
            retries = case.cache.storage_prefetch_retries
            case.assertFalse(retries.pop_ready(waiting, interval=1, max_attempts=2))
            case.assertEqual(
                retries.pop_ready(waiting, interval=1, max_attempts=2),
                [] if failed else [(req, 512)],
            )

        # 3a) Under has_collectives, wait.expired takes precedence over
        #     get_prefetch_submission, and submission.decision=None is preserved
        #     distinct from False.
        from sglang.srt.mem_cache.unified_radix_cache import _StoragePrefetchWait

        req_none_sub = case._make_req(rid="tp-sub-none", length=512)
        case.controller.get_prefetch_submission = MagicMock(
            return_value=SimpleNamespace(decision=None)
        )
        case.assertIsNone(
            case.cache.prefetch_from_storage(
                req_none_sub.cache_request_handle,
                l2_node,
                case.tokens[256:512],
                last_hash="h",
                matched_prefix_tokens=case.tokens[:256],
                storage_hit_end=512,
            )
        )
        req_exp = case._make_req(rid="tp-wait-expired", length=512)
        case.cache._storage_prefetch_wait[req_exp.cache_request_handle] = (
            _StoragePrefetchWait(timeout_s=0.0, expired=(rank == 0))
        )
        case.controller.get_prefetch_submission = MagicMock(
            return_value=SimpleNamespace(decision=True)
        )
        case.assertIsNone(
            case.cache.prefetch_from_storage(
                req_exp.cache_request_handle,
                l2_node,
                case.tokens[256:512],
                last_hash="h",
                matched_prefix_tokens=case.tokens[:256],
                storage_hit_end=512,
            )
        )
        case.cache._storage_prefetch_wait.clear()

        # 3b) Step-B2 >= 3 candidates with asymmetric rematch failure on candidate 1:
        #     Candidate 0 loads ancestor A on Rank 0 (fails on Rank 1), syncing
        #     tree_mutated_in_batch=True across ranks. Candidate 1 then hits a
        #     rank-local rematch failure (code=0) on Rank 1 while succeeding on
        #     Rank 0; Candidate 2 (child B on top of A) succeeds on BOTH ranks.
        #     Zero collective deadlock, exact symmetric match_prefix calls, and
        #     Rank 0 retains ancestor A in load_queue for surviving Candidate 2!
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        req_anc = case._make_req(rid="tp-anc-fail", length=384)
        res_anc = match_kv_cache(req_anc, case.cache, req_anc.origin_input_ids)
        req_anc.lock = case.cache.lock(res_anc.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm_anc = case.queue._build_decode_prefix_match(
                req_anc, res_anc, fill_len=384
            )
        req_mid = case._make_req(rid="tp-mid-rematch-fail", length=384)
        res_mid = match_kv_cache(req_mid, case.cache, req_mid.origin_input_ids)
        req_mid.lock = case.cache.lock(res_mid.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm_mid = case.queue._build_decode_prefix_match(
                req_mid, res_mid, fill_len=384
            )
        req_child = case._make_req(rid="tp-child-survive", length=512)
        res_child = match_kv_cache(req_child, case.cache, req_child.origin_input_ids)
        req_child.lock = case.cache.lock(res_child.last_device_node)
        pm_child = case.queue._build_decode_prefix_match(
            req_child, res_child, fill_len=512
        )
        case.assertEqual(pm_anc.decode_prefix_len, 256)
        case.assertEqual(pm_mid.decode_prefix_len, 256)
        case.assertEqual(pm_child.decode_prefix_len, 384)
        dr_anc = DecodeRequest(
            req=req_anc,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_anc,
        )
        dr_mid = DecodeRequest(
            req=req_mid,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_mid,
        )
        dr_child = DecodeRequest(
            req=req_child,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_child,
        )
        match_calls = [0]
        orig_match = case.cache.match_prefix

        def count_match(params):
            match_calls[0] += 1
            # On Rank 1's Step-B2 rematch of candidate 1 (dr_mid), raise so
            # _preflight_hicache_load_back returns code=0 locally while Rank 0
            # gets code=2.
            if (
                rank == 1
                and params.req is not None
                and params.req.rid == "tp-mid-rematch-fail"
                and match_calls[0] > 3
            ):
                raise RuntimeError("rank1 mid rematch failed")
            return orig_match(params)

        orig_load = case.controller.load
        load_calls = [0]

        def rank1_fail_first_load(*args, **kwargs):
            load_calls[0] += 1
            if rank == 1 and load_calls[0] == 1:
                return None
            return orig_load(*args, **kwargs)

        with (
            patch.object(case.cache, "match_prefix", side_effect=count_match),
            patch.object(case.controller, "load", side_effect=rank1_fail_first_load),
        ):
            case.queue._process_hicache_local_restores([dr_anc, dr_mid, dr_child])

        # Both ranks called match_prefix the exact same number of times (zero desync).
        gathered_matches = [None, None]
        dist.all_gather_object(gathered_matches, match_calls[0], group=dist.group.WORLD)
        case.assertEqual(gathered_matches[0], gathered_matches[1])

        case.assertEqual(dr_anc.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(dr_mid.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(dr_child.hicache_restore_status, HiCacheRestoreResult.PENDING)
        case.assertEqual(len(case.controller.ack_load_queue), 1)
        # On Rank 0, ancestor A MUST still be in ack_load_queue[0].node_ids (not rolled back!).
        case.assertGreaterEqual(len(case.controller.ack_load_queue[0].node_ids), 1)
        if rank == 0:
            case.assertEqual(len(case.controller.ack_load_queue[0].node_ids), 2)
        case.controller.ack_load_queue[0].finish_event.done = True
        case.cache.loading_check()
        case.queue._process_hicache_local_restores([dr_child])
        case.assertEqual(dr_child.hicache_restore_status, HiCacheRestoreResult.READY)
        case.assertEqual(len(case.controller.ack_load_queue), 0)
        case.assertEqual(len(case.cache.ongoing_load_back), 0)
        case.queue._clean_hicache_prefetch_resources(dr_anc)
        case.queue._clean_hicache_prefetch_resources(dr_mid)
        case.queue._clean_hicache_prefetch_resources(dr_child)
        case.cache.unlock(req_anc.lock)
        case.cache.unlock(req_mid.lock)
        case.cache.unlock(req_child.lock)
        case.cache.sanity_check()

        # Re-seed identical L1=128, L2=128 on both ranks for subtests 4 & 5.
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 4) Single-rank start_loading() exception must roll back BOTH ranks and
        #    keep ack_load_queue / ongoing_load_back / L1 identical.
        avail_before = case.allocator.available_size()
        req_sl = case._make_req(rid="tp-start-load-exc", length=384)
        res_sl = match_kv_cache(req_sl, case.cache, req_sl.origin_input_ids)
        req_sl.lock = case.cache.lock(res_sl.last_device_node)
        pm_sl = case.queue._build_decode_prefix_match(req_sl, res_sl, fill_len=384)
        dr_sl = DecodeRequest(
            req=req_sl,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_sl,
        )
        if rank == 1:
            with patch.object(
                case.controller,
                "start_loading",
                side_effect=RuntimeError("rank1 start_loading boom"),
            ):
                case.queue._process_hicache_local_restores([dr_sl])
        else:
            case.queue._process_hicache_local_restores([dr_sl])
        case.assertEqual(dr_sl.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(len(case.controller.ack_load_queue), 0)
        case.assertEqual(len(case.cache.ongoing_load_back), 0)
        case.queue._clean_hicache_prefetch_resources(dr_sl)
        case.cache.unlock(req_sl.lock)
        probe_sl = case.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(case.tokens[:384]))
        )
        case.assertEqual(probe_sl.device_prefix_len, 128)
        case.assertEqual(probe_sl.host_hit_length, 128)
        case.cache.loading_check()
        case.cache.sanity_check()

        # 5) Multi-rank deferred_kv_release=False protection (Finding #7):
        #    Rank 0 has (Success, FAILED) while Rank 1 has (Transferring, READY)
        #    with published destination -> MUST stay Transferring until Rank 1's
        #    RDMA reaches Success, then transition to Failed on BOTH ranks.
        receiver = _MutableReceiver(
            poll_state=(KVPoll.Success if rank == 0 else KVPoll.Transferring),
            bootstrap_room=777,
        )
        req_gate = case._make_req(rid="tp-gate-no-defer", length=384)
        dr_gate = DecodeRequest(
            req=req_gate,
            kv_receiver=receiver,
            metadata_buffer_index=0,
            hicache_restore_status=(
                HiCacheRestoreResult.FAILED if rank == 0 else HiCacheRestoreResult.READY
            ),
        )
        tq = case._make_transfer_queue(group=dist.group.WORLD)
        move([dr_gate], tq.queue)
        tq.enable_deferred_kv_release = False

        polls_mid = tq._poll_with_metadata_gate()
        case.assertEqual(polls_mid, [KVPoll.Transferring])

        # Once Rank 1 finishes RDMA, BOTH ranks see KVPoll.Failed.
        receiver.poll_state = KVPoll.Success
        polls_end = tq._poll_with_metadata_gate()
        case.assertEqual(polls_end, [KVPoll.Failed])
        case.assertGreaterEqual(avail_before, 0)
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _check_pp_dual_range_release(rank, group):
    """The stages finish copying on successive ticks, then the metadata arrives."""
    case = _RestoreFixture()
    case.setUp()
    try:
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.pp_size = 2
        case.cache.pp_rank = rank
        dr, _ = case._prealloc_split_req(
            0, ratio=1.0, length=384, poll_state=KVPoll.Success
        )
        dr.metadata_buffer_index = 0
        case.assertEqual(dr.prefix_match.restore_token_count, 128)

        scheduler = SchedulerPPMixin()
        scheduler.pp_group = SimpleNamespace(is_first_rank=rank == 0)
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = group
        scheduler.enable_decode_hicache = True
        scheduler.enable_hisparse = False
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        queue = case._make_transfer_queue(group=group, scheduler=scheduler)
        scheduler.disagg_decode_transfer_queue = queue
        move([dr], queue.queue)
        queue.enable_deferred_kv_release = False
        queue.resolve_deferred_releases = MagicMock()
        queue._unregister_staging_room = MagicMock()
        queue.metadata_buffers = SimpleNamespace(
            bootstrap_room=torch.ones((1, 1), dtype=torch.int64), clear_slot=MagicMock()
        )
        queue._commit_transfer_to_req = queue._commit_hicache_local_restore_to_req

        def receive():
            obj = [None]
            dist.recv_object_list(obj, src=1 - rank)
            return obj[0]

        scheduler._pp_recv_pyobj_from_prev_stage = receive
        with patch("sglang.srt.disaggregation.decode.end_network_transfer"):
            # Delay the last stage's metadata beyond both copies.
            if rank == 1:
                queue.metadata_buffers.bootstrap_room.zero_()
            for tick in range(4):
                if tick == rank + 1:
                    case.controller.ack_load_queue[0].finish_event.done = True
                if tick == 3:
                    queue.metadata_buffers.bootstrap_room.fill_(1)
                agreed = scheduler._pp_pd_get_decode_transferred_ids()
                if rank == 0:
                    case.assertEqual(agreed, {} if tick == 0 else {"0": False})
                dist.send_object_list([agreed], dst=1 - rank)
                if rank == 0:
                    agreed = receive()
                case.assertEqual(agreed, {} if tick < 3 else {"0": False})
                released = scheduler.process_decode_transfer_queue(
                    agreed if rank == 0 else receive()
                )
                if rank == 0:
                    dist.send_object_list([released], dst=1)
                case.assertEqual(len(scheduler.waiting_queue), int(tick == 3))
        case.assertFalse(case.controller.ack_load_queue)
        case.assertFalse(case.cache.ongoing_load_back)
        release_kv_cache(dr.req, case.cache, checkpoint=False)
        case.cache.sanity_check()
    finally:
        case.doCleanups()


def _pp_staggered_admission_worker(rank, store):
    """Verify PP Stage 0 completes decode HiCache admission & local restore
    without blocking on Stage 1 (no synchronous pp_group collectives)."""
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    case = _RestoreFixture()
    try:
        case.setUp()
        # Simulate pure PP=2 (pp_size=2, pp_group=WORLD, intra-stage tp_size=1).
        case.cache.pp_size = 2
        case.cache.pp_rank = rank
        case.cache.pp_group = dist.group.WORLD
        case.cache.tp_group = None
        case.cache.tp_world_size = 1
        case.cache.attn_tp_group = None
        case.cache.attn_cp_group = None
        case.queue.gloo_group = None

        if rank == 0:
            # Stage 1 is parked at the barrier. An empty transfer queue must still
            # retire this stage's host backup before its next request can hit L2.
            l1 = case._insert(128)
            case.addCleanup(case.cache.unlock, case.cache.lock(l1))
            node = case._insert(256)
            action = case.cache.tree_core.build_backup_kv_action(node)
            case.cache._execute_and_commit_kv_backup(action)
            transfer = case._make_transfer_queue()
            write_event = case.controller.ack_write_queue[0].finish_event
            write_event.done = False
            transfer.poll_hicache_transfers_for_pp()
            case.assertEqual(
                case.cache.evict(EvictParams(num_tokens=128)).num_tokens_evicted, 0
            )
            write_event.done = True
            transfer.poll_hicache_transfers_for_pp()
            case.assertEqual(
                case.cache.evict(EvictParams(num_tokens=128)).num_tokens_evicted, 128
            )

            case.cache.enable_storage = True
            req = case._make_req(rid="pp-stage0-req", length=384)
            res = match_kv_cache(req, case.cache, req.origin_input_ids)
            req.lock = case.cache.lock(res.last_device_node)
            with (
                patch.object(case.cache, "is_backuped", return_value=True),
                patch.object(
                    case.cache, "query_storage_hit_length", return_value=256
                ) as mock_l3,
            ):
                pm = case.queue._build_decode_prefix_match(req, res, fill_len=384)
            mock_l3.assert_not_called()
            case.assertEqual(pm.l2_host_hit_length, 128)
            case.assertEqual(pm.l3_storage_hit_length, 0)
            case.queue._start_hicache_prefetch(req, pm)
            dr = DecodeRequest(
                req=req,
                kv_receiver=_MutableReceiver(KVPoll.Success),
                prefix_match=pm,
            )
            case.queue._process_hicache_local_restores([dr])
            case.controller.ack_load_queue[0].finish_event.done = True
            case.queue._process_hicache_local_restores([dr])
            case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
            case.queue._clean_hicache_prefetch_resources(dr)
            case.cache.unlock(req.lock)

        # Stage 1 reaches barrier immediately; Stage 0 reaches it only after
        # completing admission without any pp_group collective.
        dist.barrier(group=dist.group.WORLD)
        groups = [dist.new_group([stage]) for stage in range(2)]
        _check_pp_dual_range_release(rank, groups[rank])
    finally:
        case.doCleanups()
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
