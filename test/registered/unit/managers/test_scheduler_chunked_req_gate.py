"""Regression tests for the SWA chunked-req stash gate (#24252)."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _make_req(
    *,
    req_pool_idx: int,
    fill_ids: list,
    prefix_len: int,
    fill_len: int,
) -> Req:
    req = Req.__new__(Req)
    req.rid = "test-req"
    req.origin_input_ids = array("q", fill_ids)
    req.output_ids = array("q")
    req.full_untruncated_fill_ids = array("q", fill_ids)
    req.prefix_len = prefix_len
    req.extend_end = fill_len
    req.host_hit_length = 0
    req.kv = ReqKvInfo(req_pool_idx=req_pool_idx)
    req.skip_radix_cache_insert = False
    req.pp_linker_verdict_pending = False
    req.finished_reason = None
    req.last_node = None
    req.lock = None
    req.session = None
    req.return_logprob = False
    req.logprob_start_len = -1
    req.positional_embed_overrides = None
    req.extra_key = None
    req.cache_salt = None
    req.media_prefix_identity = EMPTY_MEDIA_PREFIX
    req.kv.mamba_pool_idx = None
    req.sampling_params = SimpleNamespace(max_new_tokens=128, ignore_eos=False)
    return req


def _make_tree_cache() -> BasePrefixCache:
    # The gate under test lives in the scheduler; the cache is a stub.
    return MagicMock(spec=BasePrefixCache)


def _scheduler_for_get_next_batch(*, tree_cache, chunked_req) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s.scheduler_stage_metrics = None
    s.dllm_config = None
    s.dllm_manager = None
    s.enable_hisparse = False
    s.enable_fpm = False
    # Exercise the unconditional scheduler-loop HiCache event-drain point.
    s.enable_hierarchical_cache = True
    s.enable_hicache_storage = False
    s.enable_unified_cache_external_linker = False
    s.last_batch = None
    s.require_mlp_sync = False
    s.spec_algorithm = MagicMock()
    s.server_args = MagicMock()
    s.running_batch = MagicMock()
    s.running_batch.is_empty.return_value = True
    s.running_batch.batch_size.return_value = 0
    s.running_batch.is_prefill_only = False
    s.running_batch.batch_is_full = False
    s.running_batch.reqs = []
    s.prefill_decode_interval = 0
    s._prefill_decode_interval_remaining = 0
    s.get_new_batch_prefill = MagicMock(
        return_value=NextBatchPlan(batch_to_run=None, running_batch=s.running_batch)
    )
    s.dp_attn_adapter = MagicMock()
    s.dp_attn_adapter.maybe_prepare_mlp_sync_batch = MagicMock(
        side_effect=lambda batch, **_: batch
    )
    s.ngram_embedding_manager = MagicMock()
    s.ngram_embedding_manager.prepare_for_forward = MagicMock(
        side_effect=lambda batch, **_: batch
    )
    s.update_running_batch = MagicMock(side_effect=lambda batch: batch)
    tree_cache.check_hicache_events = MagicMock()
    s.tree_cache = tree_cache
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    if chunked_req is not None:
        move([chunked_req], s.chunked_reqs)
    s._pending_chunked_abort_req = None
    s.running_reqs = KeyedReqList(ListKind.DECODING)
    s.invariant_checker = MagicMock()
    return s


class TestStashGatePreservesPrefix(CustomTestCase):
    """The stash gate advances prefix_len iff `fill_len > prefix_len`, i.e. the
    chunk computed new KV; a parked chunk must be left untouched."""

    POOL_IDX = 4
    INITIAL_PREFIX_LEN = 8  # what was really cached last iter
    POST_RESET_FILL_LEN = 32  # length after init_next_round_input rebuilds

    def _build(self, *, fill_len: int):
        enter_scope(self, published_topology())
        cache = _make_tree_cache()
        req = _make_req(
            req_pool_idx=self.POOL_IDX,
            fill_ids=list(range(self.POST_RESET_FILL_LEN)),
            prefix_len=self.INITIAL_PREFIX_LEN,
            fill_len=fill_len,
        )
        s = _scheduler_for_get_next_batch(tree_cache=cache, chunked_req=req)
        return s, req

    def test_parked_chunked_req_keeps_its_prefix(self):
        # A parked chunk has fill_len == prefix_len: no new KV was computed,
        # so the gate must skip stash and leave the prefix intact.
        s, req = self._build(fill_len=self.INITIAL_PREFIX_LEN)

        Scheduler.get_next_batch_to_run(
            s, running_batch=s.running_batch, last_batch=s.last_batch
        )

        self.assertEqual(req.prefix_len, self.INITIAL_PREFIX_LEN)
        s.tree_cache.checkpoint.assert_not_called()

    def test_scheduled_chunked_req_advances_prefix_via_real_stash(self):
        # Symmetric guard against over-gating: when fill_len has advanced past
        # the cached prefix, stash must run and advance prefix_len.
        s, req = self._build(fill_len=self.POST_RESET_FILL_LEN)

        Scheduler.get_next_batch_to_run(
            s, running_batch=s.running_batch, last_batch=s.last_batch
        )

        self.assertEqual(req.prefix_len, self.POST_RESET_FILL_LEN)
        s.tree_cache.checkpoint.assert_called_once_with(
            req, up_to=self.POST_RESET_FILL_LEN
        )


class TestDPPhaseLockstep(CustomTestCase):
    def test_phase_follows_admitted_batches_not_prefill_votes(self):
        """Rejected admissions must leave decode runnable, even after a yes vote."""
        for enabled in (False, True):
            for local_prefill in (False, True):
                for remote_prefill in (False, True):
                    with self.subTest(
                        enabled=enabled, local=local_prefill, remote=remote_prefill
                    ):
                        s = _scheduler_for_get_next_batch(
                            tree_cache=_make_tree_cache(), chunked_req=None
                        )
                        s.dp_phase_lockstep = enabled
                        s.require_mlp_sync = True
                        s.spec_algorithm.is_none.return_value = True
                        s.running_batch.is_empty.return_value = False
                        prefill = MagicMock() if local_prefill else None
                        idle = MagicMock()
                        s.get_new_batch_prefill.return_value = SimpleNamespace(
                            batch_to_run=prefill,
                            running_batch=s.running_batch,
                            delayer_phase_prefill=True,
                        )

                        def sync(batch, need_sync=True):
                            return (
                                idle
                                if need_sync and batch is None and remote_prefill
                                else batch
                            )

                        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = (
                            sync
                        )
                        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = (
                            lambda b: b
                        )
                        plan = s.get_next_batch_to_run(s.running_batch, None)
                        expected = (
                            prefill
                            if local_prefill
                            else (
                                idle if enabled and remote_prefill else s.running_batch
                            )
                        )
                        self.assertIs(plan.batch_to_run, expected)
                        self.assertIs(plan.running_batch, s.running_batch)
                        self.assertEqual(
                            s.update_running_batch.call_count,
                            int(not local_prefill and not (enabled and remote_prefill)),
                        )


if __name__ == "__main__":
    unittest.main()
