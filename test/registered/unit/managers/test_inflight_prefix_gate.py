"""InflightPrefixGate: admission of unpublished prefill spans; no forward pass."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.inflight_prefix_gate import InflightPrefixGate, order_promoted
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import empty_request_lists

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, ids=range(257), **kwargs):
    req = Req(
        rid, "", array("q", ids), SamplingParams(max_new_tokens=1), priority=0, **kwargs
    )
    req.refresh_fill_ids()
    return req


def _gate(**kwargs):
    return InflightPrefixGate(**(dict(page_size=1, is_eagle=False) | kwargs))


def _admit(gate, req, end):
    req.extend_end = end
    gate.admit(req)


def _defer(gate, req, count=1, step=0, **kwargs):
    return gate.should_defer(req, can_run_count=count, current_step=step, **kwargs)


def _state(req):
    return (
        req.inflight_defer_start_step,
        req.inflight_defer_entry_id,
        req.inflight_defer_count,
        req.inflight_resolved_boost,
    )


def _snapshot(node):
    return (
        id(node),
        tuple(node.entries),
        tuple((k, _snapshot(v)) for k, v in node.children.items()),
    )


class _Pool:
    page_size = 1
    device = "cpu"
    pools_share_memory = False

    def target_window_pool(self):
        return None

    def free_segment(self, *args, **kwargs):
        pass

    def free_segments(self, *args, **kwargs):
        pass

    def free_full_segments(self, *args, **kwargs):
        pass


def _cache(page_size=1, is_eagle=False):
    return RadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=_Pool(),
            page_size=page_size,
            is_eagle=is_eagle,
        )
    )


def _publish(req, cache):
    """What checkpoint_kv_cache does for a request the forward just computed."""
    req.kv.req_pool_idx = 0
    pool = Mock()
    pool.req_to_token = torch.arange(len(req.full_untruncated_fill_ids)).reshape(1, -1)
    cache.req_to_token_pool = pool
    cache.token_to_kv_pool_allocator.free_segment = Mock()
    checkpoint_kv_cache(req, cache)


class _Adder:
    """An admission pass that admits nothing: the pass ends before the loop."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.rem_chunk_tokens = None
        self.new_chunked_req = None

    def budget_state(self):
        return AddReqResult.OTHER


class TestInflightPrefixGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        publish = get_context().override_server_args(
            schedule_policy="fcfs",
            page_size=1,
            disaggregation_mode="null",
            disable_overlap_schedule=True,
        )
        publish.install()
        self.addCleanup(reset_context)

    def test_shared_prefix_different_suffix_defers_then_promotes(self):
        leader, follower = _req("L"), _req("F", [*range(256), 999])
        cache, gate = _cache(), _gate()
        _admit(gate, leader, 257)
        # 256 shared tokens are worth a wait when the batch has work...
        self.assertTrue(_defer(gate, follower, count=1))
        self.assertEqual(
            (follower.inflight_defer_start_step, follower.inflight_defer_entry_id),
            (0, gate._req_to_entry["L"].entry_id),
        )
        # ... but not enough to leave an empty batch idle.
        other = _req("O", [*range(256), 998])
        self.assertFalse(_defer(gate, other, count=0))
        self.assertEqual(_state(other), (None, None, 0, False))
        # A second round on the same span keeps counting and keeps the TTL start.
        self.assertTrue(_defer(gate, follower, step=1))
        self.assertEqual(
            (follower.inflight_defer_start_step, follower.inflight_defer_count),
            (0, 2),
        )

        entry_id = gate._req_to_entry["L"].entry_id
        _publish(leader, cache)
        self.assertEqual(leader.kv.cache_protected_len, 257)
        self.assertEqual(gate.prune(), {entry_id})
        self.assertFalse(gate._req_to_entry)
        # The published prefix is now a plain cache hit for the follower.
        follower.init_next_round_input(cache)
        self.assertEqual(follower.prefix_len, 256)

        # What the scheduler does for a follower when its span publishes.
        follower.inflight_resolved_boost = True
        follower.inflight_defer_entry_id = None
        peer, high = _req("peer", [-3, 1]), _req("high", [-4, 1])
        high.priority = 1
        ordered = order_promoted(
            [peer, follower, high], priority_sign=-1, with_priority=True
        )
        self.assertEqual([r.rid for r in ordered], ["high", "F", "peer"])
        self.assertEqual(follower.inflight_defer_entry_id, None)

        # Admission clears the bookkeeping.
        follower.init_next_round_input(cache)
        follower.extend_end = 257
        gate.admit(follower)
        self.assertEqual(_state(follower), (None, None, 0, False))

    def test_cached_prefix_over_32_uses_incremental_nonoverlapping_hits(self):
        leader, f = _req("L"), _req("F", [*range(224), -1])
        gate = _gate(min_saved_tokens_nonempty=96, roi_alpha=0)
        cache = RadixCache.create_simulated()
        cache.insert(InsertParams(key=RadixKey(f.origin_input_ids, limit=64)))
        f.init_next_round_input(cache)
        self.assertEqual(f.prefix_len, 64)
        _admit(gate, leader, 256)
        topology = _snapshot(gate.tree.root)
        leaf = f.last_node
        cache_before = (
            cache.evictable_size(),
            tuple(leaf.key),
            leaf.last_access_time,
            leaf.lock_ref,
        )
        f.host_hit_length = 64
        # 224 matched minus 128 available is exactly the threshold. Count only
        # the contiguous union; an independent 1-token extension breaks the tie.
        for staged, start, length, expected in (
            (True, 64, 64, True),
            (False, 64, 64, True),
            (False, 127, 2, False),
            (False, 128, 1, False),
            (False, 129, 64, True),
            (False, None, 64, True),
        ):
            with self.subTest(staged=staged, start=start, length=length):
                f.host_hit_is_storage, f.storage_hit_start, f.storage_hit_length = (
                    staged,
                    start,
                    length,
                )
                self.assertEqual(_defer(gate, f), expected)
        self.assertFalse(_defer(gate, _req("miss", [-1, -2])))
        self.assertEqual(_snapshot(gate.tree.root), topology)
        self.assertEqual(
            (
                cache.evictable_size(),
                tuple(leaf.key),
                leaf.last_access_time,
                leaf.lock_ref,
            ),
            cache_before,
        )

    def test_chunk_owner_registers_only_committed_pages_and_replaces_old_span(self):
        owner = _req("L", range(420))
        f = _req("F", [*range(128), -1])
        gate = _gate(page_size=16)
        _admit(gate, owner, 128)
        first = gate._req_to_entry["L"]
        self.assertEqual(
            gate.tree.match_prefix(RadixKey(owner.origin_input_ids)), (128, first)
        )
        self.assertTrue(_defer(gate, f))
        # The next chunk replaces the span instead of adding a second one.
        owner.extend_end = 288
        gate.admit(owner)
        self.assertNotIn(first.entry_id, gate.tree._active_entries)
        self.assertEqual(
            gate.tree.match_prefix(RadixKey(owner.origin_input_ids)),
            (288, gate._req_to_entry["L"]),
        )
        # A span shorter than one page is not registered.
        s = _gate(page_size=16)
        short = _req("short", range(15))
        _admit(s, short, 15)
        self.assertFalse(s._req_to_entry or s.tree.root.children)
        # A declined replacement retires its old span without consuming an id.
        g = _gate()
        tiny = _req("tiny", range(3))
        _admit(g, tiny, 3)
        first_id = g._req_to_entry["tiny"].entry_id
        with patch.object(g.tree, "insert", return_value=0):
            _admit(g, tiny, 3)
        self.assertFalse(
            g._req_to_entry or g.tree._active_entries or g.tree.root.children
        )
        _admit(g, tiny, 3)
        self.assertIs(g.tree._active_entries[first_id + 1], g._req_to_entry["tiny"])

        for algo, target, next_target in (
            (SpeculativeAlgorithm.NONE, 32, 64),
            (SpeculativeAlgorithm.EAGLE, 16, 48),
            (SpeculativeAlgorithm.EAGLE3, 16, 48),
        ):
            with self.subTest(algo=algo):
                g = _gate(page_size=16, is_eagle=algo.is_eagle())
                a, b = _req("a"), _req("b", [*range(20), *range(-1, -238, -1)])
                for end in (None, 15):
                    _admit(g, a, end)
                    self.assertFalse(g.tree.root.children)
                _admit(g, a, 32)
                self.assertEqual(g._req_to_entry["a"].aligned_target, target)
                _admit(g, a, 64)
                _admit(g, b, 64)
                a.is_retracted = True
                self.assertFalse(g.prune())
                self.assertEqual(
                    g.tree.match_prefix(RadixKey(b.origin_input_ids)),
                    (next_target, g._req_to_entry["b"]),
                )
                self.assertEqual(len(g._req_to_entry["b"].nodes), 1)
                _admit(g, b, 1)
                self.assertFalse(g.tree.root.children)
                _admit(g, b, 32)
                entry = g._req_to_entry["b"]
                self.assertFalse(g.prune())
                _publish(b, _cache(page_size=16, is_eagle=algo.is_eagle()))
                self.assertEqual((b.prefix_len, b.kv.cache_protected_len), (32, target))
                self.assertEqual(g.prune(), {entry.entry_id})

    def test_empty_nonempty_threshold_ratio_and_wait_cost_boundaries(self):
        for knobs, end, protected, expected in (
            ({"min_saved_tokens_empty": 100}, 99, 0, False),
            ({"min_saved_tokens_empty": 100}, 100, 0, True),
            ({"min_save_ratio": 0.5}, 64, 0, True),
            ({"min_save_ratio": 0.5}, 63, 0, False),
            ({"roi_alpha": 1}, 128, 1, True),
            ({"roi_alpha": 1}, 128, 0, False),
            ({"max_wait_tokens": 127}, 128, 1, True),
            ({"max_wait_tokens": 127}, 128, 0, False),
        ):
            with self.subTest(knobs=knobs, end=end, protected=protected):
                leader, f = _req("L", range(201)), _req("F", range(128))
                leader.kv.cache_protected_len = protected
                g = _gate(
                    **(
                        {
                            "min_saved_tokens_empty": 0,
                            "roi_alpha": 0,
                            "min_save_ratio": 0,
                        }
                        | knobs
                    )
                )
                _admit(g, leader, end)
                self.assertEqual(_defer(g, f, count=0), expected)
        gate = _gate()
        _admit(gate, _req("L", range(201)), 200)
        f = _req("F")
        self.assertFalse(_defer(gate, f, count=0))
        self.assertTrue(_defer(gate, f, count=1))
        f.prefix_len = 200
        gate.min_saved_tokens_nonempty = gate.min_save_ratio = gate.roi_alpha = 0
        self.assertFalse(_defer(gate, f))

    def test_step_ttl_round_limit_and_scan_cap_fail_open(self):
        def decisions():
            g = _gate(max_defer_rounds=2, max_defer_steps=4)
            a, f = _req("a"), _req("f")
            _admit(g, a, 256)
            first = _defer(g, f, check_index=127)
            start = f.inflight_defer_start_step
            old = f.inflight_defer_entry_id
            _admit(g, a, 256)
            second = _defer(g, f)
            new = f.inflight_defer_entry_id
            capped = _defer(g, f)
            other = _req("g")
            return (
                first,
                start,
                second,
                old != new,
                capped,
                f.inflight_defer_count,
                _defer(g, other, step=0),
                _defer(g, other, step=4),
            )

        expected = (True, 0, True, True, False, 2, True, False)
        self.assertEqual(decisions(), expected)
        self.assertEqual(decisions(), expected)
        g = _gate(max_checks_per_step=128)
        _admit(g, _req("L"), 256)
        self.assertTrue(_defer(g, _req("a"), check_index=127))
        self.assertFalse(_defer(g, _req("b"), check_index=128))

    def test_leader_abort_or_retract_unblocks_without_promotion(self):
        for attr, value, published, promote in (
            ("to_finish", FINISH_ABORT(), True, False),
            ("finished_reason", FINISH_ABORT(), True, False),
            ("is_retracted", True, False, False),
            ("retracted_stain", True, True, False),
            ("finished_reason", FINISH_LENGTH(1), False, False),
            ("finished_reason", FINISH_LENGTH(1), True, True),
            (None, None, True, True),  # published, still running
        ):
            with self.subTest(attr=attr, value=value, published=published):
                a, f = _req("a", range(256)), _req("f")
                cache, gate = _cache(), _gate()
                _admit(gate, a, 256)
                entry = gate._req_to_entry[a.rid]
                self.assertTrue(_defer(gate, f))
                if published:
                    a.kv.kv_committed_len = a.kv.kv_allocated_len = 256
                    _publish(a, cache)
                if attr is not None:
                    setattr(a, attr, value)
                if published and a.finished():
                    # The retirer's release: row gone, KV no longer held.
                    a.kv.req_pool_idx = None
                    a.kv.mark_kv_released()
                self.assertEqual(
                    a.kv.cache_protected_len >= entry.aligned_target, published
                )
                self.assertEqual(
                    a.finished() and a.kv.is_kv_released,
                    attr == "finished_reason",
                )
                self.assertFalse(_defer(gate, f))  # already stale before prune
                self.assertEqual(gate.prune(), {entry.entry_id} if promote else set())
                self.assertFalse(
                    gate.tree.root.children
                    or gate.tree._active_entries
                    or gate._req_to_entry
                )

    def test_namespace_logprob_eligibility_boundaries(self):
        g = _gate()
        a = _req("a", extra_key="k", cache_salt="s")
        _admit(g, a, 256)
        for key, salt, logprob, expected in (
            ("k", "t", -1, False),
            ("x", "s", -1, False),
            ("k", "s", 0, False),
            ("k", "s", 127, False),
            ("k", "s", 128, True),
            ("k", "s", -1, True),
        ):
            f = _req("f", extra_key=key, cache_salt=salt, return_logprob=True)
            f.logprob_start_len = logprob
            self.assertEqual(_defer(g, f), expected)
        f.inflight_resolved_boost = True
        f.reset_for_retract()
        self.assertEqual(_state(f), (None, None, 0, False))
        for field, value in (
            ("skip_radix_cache_insert", True),
            ("multimodal_inputs", object()),
            ("input_embeds", []),
            ("positional_embed_overrides", []),
            ("session", object()),
            ("session_id", "s"),
            ("beam_group", object()),
            ("bidir_prefix_len", 0),
            ("is_retracted", True),
            ("retracted_stain", True),
            ("output_ids", array("q", [1])),
            ("origin_input_ids", array("q", [0])),
        ):
            with self.subTest(field=field):
                f = _req("f", extra_key="k", cache_salt="s")
                setattr(f, field, value)
                self.assertFalse(_defer(g, f))
                _admit(g, f, 256)
                self.assertNotIn("f", g._req_to_entry)

    def test_enable_conditions_default_off(self):
        self.assertIs(envs.SGLANG_ENABLE_INFLIGHT_PREFIX_GATE.default, False)
        for enabled, shared, mamba, dllm, role in (
            (False, True, False, None, "prefill"),
            (True, False, False, None, "prefill"),
            (True, True, True, None, "prefill"),
            (True, True, False, object(), "prefill"),
            (True, True, False, None, "decode"),
        ):
            with self.subTest(enabled=enabled, shared=shared, mamba=mamba):
                s = Scheduler.__new__(Scheduler)
                s.tree_cache = Mock(page_size=1)
                s.tree_cache.supports_prefix_sharing.return_value = shared
                s.tree_cache.supports_mamba.return_value = mamba
                s.spec_algorithm = SpeculativeAlgorithm.NONE
                s.dllm_config = dllm
                s.metrics_reporter = SimpleNamespace(
                    enable_metrics=False, is_stats_logging_rank=False
                )
                with (
                    envs.SGLANG_ENABLE_INFLIGHT_PREFIX_GATE.override(enabled),
                    patch.object(
                        Scheduler,
                        "disaggregation_mode",
                        DisaggregationMode(role),
                    ),
                ):
                    s.maybe_init_inflight_prefix_gate()
                self.assertIsNone(s.inflight_prefix_gate)

        s = Scheduler.__new__(Scheduler)
        s.tree_cache = _cache()
        s.spec_algorithm = SpeculativeAlgorithm.NONE
        s.dllm_config = None
        s.metrics_reporter = SimpleNamespace(
            enable_metrics=False, is_stats_logging_rank=False
        )
        with (
            envs.SGLANG_ENABLE_INFLIGHT_PREFIX_GATE.override(True),
            patch.object(Scheduler, "disaggregation_mode", DisaggregationMode.PREFILL),
        ):
            s.maybe_init_inflight_prefix_gate()
        self.assertIsNotNone(s.inflight_prefix_gate)
        with (
            envs.SGLANG_ENABLE_INFLIGHT_PREFIX_GATE.override(True),
            patch.object(Scheduler, "disaggregation_mode", DisaggregationMode.DECODE),
        ):
            s.maybe_init_inflight_prefix_gate()
        self.assertIsNone(s.inflight_prefix_gate)

    def test_pd_unpublished_prefix_waits_for_protected_checkpoint(self):
        for pending in (False, True):
            with self.subTest(pending=pending):
                g = _gate(page_size=16)
                l, f = _req("L"), _req("F")
                _admit(g, l, 255)
                l.pending_bootstrap = pending
                l.prefix_len = 255  # not evidence of publication in either mode
                g.max_wait_tokens = 254
                self.assertFalse(_defer(g, f))
                self.assertEqual(_state(f), (None, None, 0, False))
                g.max_wait_tokens = 255
                self.assertTrue(_defer(g, f))
                if not pending:
                    l.kv.cache_protected_len = 1
                    g.max_wait_tokens = 254
                    self.assertTrue(_defer(g, f))
                l.kv.cache_protected_len = 239
                self.assertEqual(g.prune(), set())
                entry_id = g._req_to_entry[l.rid].entry_id
                l.kv.cache_protected_len = 240
                self.assertEqual(g.prune(), {entry_id})
                self.assertFalse(g._req_to_entry)

        eagle = _gate(page_size=16, is_eagle=True)
        leader = _req("eagle")
        _admit(eagle, leader, 64)
        entry_id = eagle._req_to_entry[leader.rid].entry_id
        leader.kv.cache_protected_len = 47
        self.assertEqual(eagle.prune(), set())
        leader.kv.cache_protected_len = 48
        self.assertEqual(eagle.prune(), {entry_id})

    def test_scheduler_prunes_publishes_and_promotes_before_admission(self):
        s = Scheduler.__new__(Scheduler)
        empty_request_lists(s)
        leader = _req("L")
        follower = _req("F", [*range(256), 999])
        peer, high = _req("peer", [-3, 1]), _req("high", [-4, 1])
        high.priority = 1
        gate = _gate()
        _admit(gate, leader, 257)
        self.assertTrue(_defer(gate, follower, count=1))
        _publish(leader, _cache())

        s.inflight_prefix_gate = gate
        s.tree_cache = _cache()
        s.metrics_reporter = SimpleNamespace(
            enable_metrics=False, is_stats_logging_rank=False
        )
        move([peer, follower, high], s.waiting_queue)
        s.policy = Mock(
            priority_sign=-1,
            _bounded_active=False,
            calc_priority=Mock(side_effect=lambda *a, **k: list(s.waiting_queue)),
            prefill_token_budget=Mock(return_value=None),
        )
        s.enable_priority_scheduling = True
        s.enable_priority_preemption = s.is_hybrid_swa = False
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = Mock(return_value=1024)
        s.grammar_manager = Mock()
        s.grammar_manager.has_waiting_grammars.return_value = False
        s.disagg_prefill_bootstrap_queue = None
        s.prefill_delayer = None
        s.chunked_prefill_size = 128
        s.max_prefill_tokens = 65536
        s.truncation_align_size = None
        s.page_size = 1
        s.processed_tokens_counter = 0
        s.forward_ct = 0
        s.is_mixed_chunk = False
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=SimpleNamespace(), prefill_aware_swa=False
            )
        )
        s.max_prefill_bs = 0
        s.max_running_requests = 1024
        s.new_token_ratio_tracker = SimpleNamespace(current=1)
        s.priority_scheduling_preemption_threshold = 0
        s.enable_lora = False
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
        s.log_schedule_decisions = False
        s.get_prefill_adder_class = lambda: _Adder
        s.running_batch = SimpleNamespace(reqs=[], is_empty=lambda: True)

        batch, _ = s._get_new_batch_prefill_raw(None, s.running_batch)
        self.assertIsNone(batch)
        self.assertTrue(follower.inflight_resolved_boost)
        self.assertIsNone(follower.inflight_defer_entry_id)
        self.assertEqual([r.rid for r in s.waiting_queue], ["high", "F", "peer"])
        self.assertEqual(gate.entry_count(), 0)


if __name__ == "__main__":
    unittest.main()
