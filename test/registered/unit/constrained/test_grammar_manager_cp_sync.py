"""Real Gloo regression for grammar admission across attention DP x CP x TP."""

import datetime
import tempfile
import threading
import unittest
from concurrent.futures import Future
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarCompilationQueueFullError,
    InvalidGrammarObject,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _manager(
    tp_group,
    cp_group,
    cp_size,
    dp_enabled=True,
    pp_rank=0,
    pp_size=1,
    pp_group=None,
):
    parallel = SimpleNamespace(
        attn_dp_enabled=dp_enabled,
        attn_cp_size=cp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        pp_async_batch_depth=0,
    )
    scheduler = SimpleNamespace(
        server_args=None,
        dp_tp_group=tp_group,
        dp_tp_cpu_group=tp_group.cpu_group,
        attn_cp_group=cp_group,
        pp_group=pp_group,
    )
    with (
        patch(
            "sglang.srt.constrained.grammar_manager.get_parallel", return_value=parallel
        ),
        patch(
            "sglang.srt.constrained.grammar_manager.get_serving",
            return_value=SimpleNamespace(skip_tokenizer_init=True),
        ),
    ):
        manager = GrammarManager(scheduler)
    manager.SGLANG_GRAMMAR_POLL_INTERVAL = 0.001
    manager.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 100
    manager.grammar_backend = _Backend()
    return manager


class _Backend:
    def __init__(self):
        self.cache = {}

    def set_cache(self, key, value):
        self.cache[key] = value


class _Request:
    def __init__(self, rid, *, grammar_key=None, require_reasoning=False):
        self.rid = rid
        self.grammar = Future()
        self.grammar_key = grammar_key or ("json", rid)
        self.require_reasoning = require_reasoning
        self.grammar_wait_ct = 0
        self.abort_reason = None
        self.abort_status_code = None

    def finished(self):
        return self.abort_reason is not None

    def set_finish_with_abort(
        self,
        reason,
        status_code=HTTPStatus.BAD_REQUEST,
        err_type="BadRequestError",
    ):
        self.abort_reason = reason
        self.abort_status_code = status_code


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=datetime.timedelta(seconds=45),
    )
    try:
        # Both configurations use 8 ranks, with 4 replicas per DPA shard.
        for cp_size, tp_size in ((4, 1), (2, 2)):
            own_tp = own_cp = own_dp = None
            for dp in range(2):
                ranks = list(range(dp * 4, (dp + 1) * 4))
                group = dist.new_group(ranks, backend="gloo")
                if rank in ranks:
                    own_dp = group
                for cp in range(cp_size):
                    ranks = list(
                        range(dp * 4 + cp * tp_size, dp * 4 + (cp + 1) * tp_size)
                    )
                    group = dist.new_group(ranks, backend="gloo")
                    if rank in ranks:
                        own_tp = SimpleNamespace(
                            cpu_group=group,
                            world_size=tp_size,
                            first_rank=ranks[0],
                            is_first_rank=rank == ranks[0],
                        )
                for tp in range(tp_size):
                    ranks = [dp * 4 + cp * tp_size + tp for cp in range(cp_size)]
                    group = dist.new_group(ranks, backend="gloo")
                    if rank in ranks:
                        own_cp = SimpleNamespace(cpu_group=group, world_size=cp_size)

            manager = _manager(own_tp, own_cp, cp_size)
            requests = [_Request(f"dp{rank // 4}-req{i:02}") for i in range(40)]
            common = {1, 9, 17, 33}
            # Unequal completed Futures, including out-of-order completions.
            local_ready = common | set(range(rank % 4 + 2))
            for i in local_ready:
                requests[i].grammar.set_result(BaseGrammarObject())
            requests[25].grammar.set_result(InvalidGrammarObject("bad schema"))
            # One replica raises while peers succeed; all replicas must abort
            # in lockstep without caching a split outcome.
            if rank % 4 == 3:
                requests[27].grammar.set_exception(
                    RuntimeError("rank-local compiler failure")
                )
            else:
                requests[27].grammar.set_result(BaseGrammarObject())
            # One replica raises while peers are still compiling; all replicas
            # must cancel and abort in lockstep without caching.
            if rank % 4 == 2:
                requests[28].grammar.set_exception(
                    RuntimeError("early rank-local failure")
                )
            requests[29].grammar.set_exception(ValueError("compiler error"))
            requests[35].abort_reason = "cancelled"
            requests[35].grammar = None
            # Only one replica times out. All replicas must reject request32.
            if rank % 4 == 3:
                requests[32].grammar_wait_ct = 99
            manager.grammar_queue = requests[:]
            first = manager.get_ready_grammar_requests()
            expected = sorted(common | {0, 25, 35}) + [27, 28, 29, 32]
            # Every local_ready includes 0 and 1. Other extras differ by rank.
            assert [r.rid for r in first] == [requests[i].rid for i in expected]
            assert all(requests[i].finished() for i in (25, 27, 28, 29, 32, 35))
            assert all(
                isinstance(requests[i].grammar, InvalidGrammarObject)
                for i in (25, 27, 28, 29)
            )
            assert "rank-local compiler failure" in requests[27].abort_reason
            assert "early rank-local failure" in requests[28].abort_reason
            assert "timed out" in requests[32].abort_reason
            # Deterministic InvalidGrammarObject across all peers is cached;
            # rank-local exceptions and timeouts are never cached on any peer.
            assert requests[25].grammar_key in manager.grammar_backend.cache
            for idx in (27, 28, 29, 32):
                assert requests[idx].grammar_key not in manager.grammar_backend.cache

            # The actual next bootstrap operation requires matching ordered IDs
            # and same-length poll arrays. Check both without mocking Gloo.
            ids = [None] * 4
            dist.all_gather_object(ids, [r.rid for r in first], group=own_dp)
            assert ids == [ids[0]] * 4
            polls = torch.ones(len(first), dtype=torch.uint8)
            dist.all_reduce(polls, op=dist.ReduceOp.MIN, group=own_tp.cpu_group)
            dist.all_reduce(polls, op=dist.ReduceOp.MIN, group=own_cp.cpu_group)
            assert polls.tolist() == [1] * len(first)

            # GrammarManager returns ready/failed reqs for the caller to move out.
            returned_ids = {r.rid for r in first}
            remaining = [r for r in manager.grammar_queue if r.rid not in returned_ids]
            manager.grammar_queue = remaining[:]
            for request in remaining:
                if not request.grammar.done():
                    request.grammar.set_result(BaseGrammarObject())
            second = manager.get_ready_grammar_requests()
            assert [r.rid for r in second] == [r.rid for r in remaining]
            returned_ids.update(r.rid for r in second)
            assert len(returned_ids) == 40
            assert len(first) + len(second) == 40
            # DPA shards intentionally use different IDs; synchronizing them
            # together would be incorrect even though their queue lengths match.
            assert all(r.rid.startswith(f"dp{rank // 4}-") for r in first + second)
            assert not manager._resolved_futures

            # Later PP stages receive PP0's admitted indices and still resolve
            # local futures; verify TP/CP outcome agreement while preserving
            # PP0's exact admission order [0, 1, 2] (even when index 1 fails).
            pp_group = SimpleNamespace(recv_object=lambda src, tag: ({0, 1, 2}, set()))
            pp1_mgr = _manager(
                own_tp, own_cp, cp_size, pp_rank=1, pp_size=2, pp_group=pp_group
            )
            pp1_reqs = [_Request(f"dp{rank // 4}-pp1-{i}") for i in range(3)]
            pp1_reqs[0].grammar.set_result(BaseGrammarObject())
            if rank % 4 == 3:
                pp1_reqs[1].grammar.set_exception(
                    RuntimeError("pp1 rank-local failure")
                )
            else:
                pp1_reqs[1].grammar.set_result(BaseGrammarObject())
            pp1_reqs[2].grammar.set_result(InvalidGrammarObject("pp1 bad schema"))
            pp1_mgr.grammar_queue = pp1_reqs[:]
            pp1_out = pp1_mgr.get_ready_grammar_requests()
            assert [r.rid for r in pp1_out] == [
                pp1_reqs[0].rid,
                pp1_reqs[1].rid,
                pp1_reqs[2].rid,
            ]
            assert not pp1_reqs[0].finished()
            assert pp1_reqs[0].grammar_key in pp1_mgr.grammar_backend.cache
            assert pp1_reqs[1].finished()
            assert isinstance(pp1_reqs[1].grammar, InvalidGrammarObject)
            assert "pp1 rank-local failure" in pp1_reqs[1].abort_reason
            # PP0 already admitted and cached index 1, so every PP1+ peer
            # caches the agreed InvalidGrammarObject to keep retry admission
            # paths aligned across stages (avoiding a PP1 recv_object hang).
            assert isinstance(
                pp1_mgr.grammar_backend.cache.get(pp1_reqs[1].grammar_key),
                InvalidGrammarObject,
            )
            assert pp1_reqs[2].finished()
            assert pp1_reqs[2].grammar_key in pp1_mgr.grammar_backend.cache
            assert not pp1_mgr._resolved_futures
            dist.barrier()
    finally:
        dist.destroy_process_group()


class TestGrammarCpSync(unittest.TestCase):
    def test_only_add_cp_sync_when_dpa_excludes_cp(self):
        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        cp = SimpleNamespace(cpu_group=object(), world_size=4)
        self.assertIs(_manager(tp, cp, 4).grammar_sync_cp_group, cp)
        self.assertIsNone(_manager(tp, cp, 1).grammar_sync_cp_group)
        self.assertIsNone(_manager(tp, cp, 4, dp_enabled=False).grammar_sync_cp_group)

    def test_ready_future_resolved_once_across_poll_rounds(self):
        """A ready peer must not repeatedly resolve the same Future while waiting."""
        tp = SimpleNamespace(
            cpu_group=object(), world_size=2, first_rank=0, is_first_rank=True
        )
        mgr = _manager(tp, None, 1, dp_enabled=False)

        class _CountingFuture(Future):
            def __init__(self):
                super().__init__()
                self.result_calls = 0

            def result(self, timeout=None):
                self.result_calls += 1
                return super().result(timeout)

        req = _Request("r0")
        req.grammar = _CountingFuture()
        req.grammar.set_result(BaseGrammarObject())
        mgr.grammar_queue = [req]

        peer_ready = False

        def fake_all_gather(output_list, local_obj, group=None):
            output_list[0] = local_obj
            output_list[1] = ({0} if peer_ready else set(), set(), {}, set())

        with patch(
            "sglang.srt.constrained.grammar_manager.torch.distributed.all_gather_object",
            side_effect=fake_all_gather,
        ):
            self.assertEqual(mgr.get_ready_grammar_requests(), [])
            self.assertEqual(mgr.get_ready_grammar_requests(), [])
            self.assertEqual(req.grammar.result_calls, 1)
            peer_ready = True
            self.assertEqual(mgr.get_ready_grammar_requests(), [req])
        self.assertNotIn(req.grammar, mgr._resolved_futures)
        self.assertEqual(len(mgr._resolved_futures), 0)

    def test_staggered_cacheable_invalid_grammar_waits_for_peer_and_caches(self):
        """A peer that returns InvalidGrammarObject early waits for peers and caches."""
        tp = SimpleNamespace(
            cpu_group=object(), world_size=2, first_rank=0, is_first_rank=True
        )
        mgr = _manager(tp, None, 1, dp_enabled=False)

        req = _Request("r_invalid")
        req.grammar.set_result(InvalidGrammarObject("deterministic invalid schema"))
        mgr.grammar_queue = [req]

        peer_done = False

        def fake_all_gather(output_list, local_obj, group=None):
            output_list[0] = local_obj
            if peer_done:
                output_list[1] = ({0}, set(), {0: "deterministic invalid schema"}, {0})
            else:
                output_list[1] = (set(), set(), {}, set())

        with patch(
            "sglang.srt.constrained.grammar_manager.torch.distributed.all_gather_object",
            side_effect=fake_all_gather,
        ):
            self.assertEqual(mgr.get_ready_grammar_requests(), [])
            self.assertFalse(req.finished())
            self.assertNotIn(req.grammar_key, mgr.grammar_backend.cache)

            peer_done = True
            self.assertEqual(mgr.get_ready_grammar_requests(), [req])
        self.assertTrue(req.finished())
        self.assertIsInstance(req.grammar, InvalidGrammarObject)
        self.assertIn(req.grammar_key, mgr.grammar_backend.cache)
        self.assertEqual(len(mgr._resolved_futures), 0)

    def test_single_rank_compile_exception_does_not_cache(self):
        """With TP=1 and CP=1, compiler exceptions do not cache, and queue
        saturation aborts with HTTP 503."""
        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        for rid, exc, expected_status in (
            ("r_exc", RuntimeError("transient compiler error"), HTTPStatus.BAD_REQUEST),
            (
                "r_qfull",
                GrammarCompilationQueueFullError("Grammar compilation queue is full"),
                HTTPStatus.SERVICE_UNAVAILABLE,
            ),
        ):
            with self.subTest(exc=type(exc).__name__):
                mgr = _manager(tp, None, 1, dp_enabled=False)
                req = _Request(rid)
                req.grammar.set_exception(exc)
                mgr.grammar_queue = [req]

                self.assertEqual(mgr.get_ready_grammar_requests(), [req])
                self.assertTrue(req.finished())
                self.assertIsInstance(req.grammar, InvalidGrammarObject)
                self.assertEqual(req.abort_status_code, expected_status)
                self.assertNotIn(req.grammar_key, mgr.grammar_backend.cache)

    def test_pp0_single_rank_exception_propagates_as_failed_so_both_stages_retry(self):
        """With PP>1 and TP=1/CP=1, a PP0 exception (including queue-full
        rejection) goes via failed so neither stage caches, propagating 503 on
        queue saturation."""
        for rid, exc, expected_status, expected_sent in (
            (
                "r_pp0_exc",
                RuntimeError("pp0 compiler boom"),
                HTTPStatus.BAD_REQUEST,
                [(set(), {0})],
            ),
            (
                "r_pp0_qfull",
                GrammarCompilationQueueFullError("Grammar compilation queue is full"),
                HTTPStatus.SERVICE_UNAVAILABLE,
                [(set(), {0}, set(), {0})],
            ),
        ):
            with self.subTest(exc=type(exc).__name__):
                tp = SimpleNamespace(
                    cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
                )
                sent = []
                pp0_group = SimpleNamespace(
                    send_object=lambda data, dst, async_send, tag: (
                        sent.append(data) or [SimpleNamespace(wait=lambda: None)]
                    )
                )
                pp0 = _manager(
                    tp,
                    None,
                    1,
                    dp_enabled=False,
                    pp_rank=0,
                    pp_size=2,
                    pp_group=pp0_group,
                )
                req0 = _Request(rid)
                req0.grammar.set_exception(exc)
                pp0.grammar_queue = [req0]

                self.assertEqual(pp0.get_ready_grammar_requests(), [req0])
                self.assertTrue(req0.finished())
                self.assertTrue(pp0.should_retire_rejected(req0))
                self.assertEqual(req0.abort_status_code, expected_status)
                self.assertNotIn(req0.grammar_key, pp0.grammar_backend.cache)
                self.assertEqual(sent, expected_sent)

                pp1_group = SimpleNamespace(recv_object=lambda src, tag: sent[0])
                pp1 = _manager(
                    tp,
                    None,
                    1,
                    dp_enabled=False,
                    pp_rank=1,
                    pp_size=2,
                    pp_group=pp1_group,
                )
                req1 = _Request(rid)
                req1.grammar.set_result(BaseGrammarObject())
                pp1.grammar_queue = [req1]

                self.assertEqual(pp1.get_ready_grammar_requests(), [req1])
                self.assertTrue(req1.finished())
                self.assertTrue(pp1.should_retire_rejected(req1))
                self.assertEqual(req1.abort_status_code, expected_status)
                self.assertNotIn(req1.grammar_key, pp1.grammar_backend.cache)

    def test_pp0_entry_cap_skip_prevents_pp1_invalid_cache_split(self):
        """PP0 sends PP sync before mutating its cache, and PP1+ follows PP0's
        admission decision in both directions (skipping when PP0 skipped, and
        admitting when PP0 admitted even if PP1's local cap is tighter)."""

        class _SizedGrammar(BaseGrammarObject):
            def __init__(self, size: int):
                super().__init__()
                self._size = size

            def memory_size_bytes(self):
                return self._size

            def copy(self):
                return _SizedGrammar(self._size)

        events = []

        class _CappedBackend(BaseGrammarBackend):
            def dispatch_json(self, key_string: str) -> BaseGrammarObject:
                return _SizedGrammar(100)

            def set_cache(self, key, value, *, enforce_entry_cap=True):
                events.append(("set_cache", key))
                return super().set_cache(
                    key, value, enforce_entry_cap=enforce_entry_cap
                )

        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        sent = []

        def _send(data, dst, async_send, tag):
            events.append(("send_object", data))
            sent.append(data)
            return [SimpleNamespace(wait=lambda: None)]

        pp0_group = SimpleNamespace(send_object=_send)
        pp0 = _manager(
            tp, None, 1, dp_enabled=False, pp_rank=0, pp_size=2, pp_group=pp0_group
        )
        pp0_backend = _CappedBackend(max_cache_entry_bytes=50)
        self.addCleanup(pp0_backend.executor.shutdown, wait=True)
        pp0.grammar_backend = pp0_backend

        # Direction 1: PP0 skips big (>50) and caches small (<=50); send_object
        # must happen BEFORE PP0 calls set_cache.
        req_big0 = _Request("r_big")
        req_big0.grammar.set_result(_SizedGrammar(100))
        req_small0 = _Request("r_small")
        req_small0.grammar.set_result(_SizedGrammar(20))
        pp0.grammar_queue = [req_big0, req_small0]
        self.assertEqual(pp0.get_ready_grammar_requests(), [req_big0, req_small0])
        self.assertNotIn(req_big0.grammar_key, pp0_backend.cache)
        self.assertIn(req_small0.grammar_key, pp0_backend.cache)
        self.assertEqual(sent, [({0, 1}, set(), {0}, set())])
        self.assertEqual(events[0][0], "send_object")
        self.assertEqual(events[1], ("set_cache", req_small0.grammar_key))

        # Direction 1 + 2 on PP1: PP1 skips caching local error for r_big (PP0
        # skipped it), does NOT mark PP1-local error as PP-agreed rejected, and
        # admits r_small even though PP1's local entry cap (10) < size (20).
        pp1_group = SimpleNamespace(recv_object=lambda src, tag: sent[0])
        pp1 = _manager(
            tp, None, 1, dp_enabled=False, pp_rank=1, pp_size=2, pp_group=pp1_group
        )
        pp1_backend = _CappedBackend(max_cache_entry_bytes=10)
        self.addCleanup(pp1_backend.executor.shutdown, wait=True)
        pp1.grammar_backend = pp1_backend
        req_big1 = _Request("r_big")
        req_big1.grammar.set_exception(RuntimeError("pp1 local failure"))
        req_small1 = _Request("r_small")
        req_small1.grammar.set_result(_SizedGrammar(20))
        pp1.grammar_queue = [req_big1, req_small1]
        self.assertEqual(pp1.get_ready_grammar_requests(), [req_big1, req_small1])
        self.assertTrue(req_big1.finished())
        self.assertFalse(pp1.should_retire_rejected(req_big1))
        self.assertNotIn(req_big1.grammar_key, pp1_backend.cache)
        self.assertIn(req_small1.grammar_key, pp1_backend.cache)

    def test_pp_cold_invalid_grammar_retires_in_lockstep_vs_pp1_local_error(self):
        """Cold deterministic InvalidGrammarObject on PP0 propagates so both
        PP0 and PP1 retire it before queue admission (and cache pp_local_error=False),
        whereas a PP1-only local error caches pp_local_error=True so retries
        keep entering the queue in lockstep with PP0."""
        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        sent = []
        pp0_group = SimpleNamespace(
            send_object=lambda data, dst, async_send, tag: (
                sent.append(data) or [SimpleNamespace(wait=lambda: None)]
            )
        )
        pp0 = _manager(
            tp, None, 1, dp_enabled=False, pp_rank=0, pp_size=2, pp_group=pp0_group
        )
        req_inv0 = _Request("r_det_inv")
        req_inv0.grammar.set_result(InvalidGrammarObject("syntax error"))
        req_ok0 = _Request("r_pp0_ok")
        req_ok0.grammar.set_result(BaseGrammarObject())
        pp0.grammar_queue = [req_inv0, req_ok0]

        self.assertEqual(pp0.get_ready_grammar_requests(), [req_inv0, req_ok0])
        self.assertTrue(pp0.should_retire_rejected(req_inv0))
        self.assertFalse(pp0.should_retire_rejected(req_ok0))
        self.assertFalse(pp0.grammar_backend.cache[req_inv0.grammar_key].pp_local_error)
        self.assertEqual(sent, [({0, 1}, set(), set(), set(), {0})])

        pp1_group = SimpleNamespace(recv_object=lambda src, tag: sent[0])
        pp1 = _manager(
            tp, None, 1, dp_enabled=False, pp_rank=1, pp_size=2, pp_group=pp1_group
        )
        req_inv1 = _Request("r_det_inv")
        req_inv1.grammar.set_result(InvalidGrammarObject("syntax error"))
        req_ok1 = _Request("r_pp0_ok")
        req_ok1.grammar.set_exception(RuntimeError("pp1 rank-local error"))
        pp1.grammar_queue = [req_inv1, req_ok1]

        self.assertEqual(pp1.get_ready_grammar_requests(), [req_inv1, req_ok1])
        self.assertTrue(pp1.should_retire_rejected(req_inv1))
        self.assertFalse(pp1.should_retire_rejected(req_ok1))
        self.assertFalse(pp1.grammar_backend.cache[req_inv1.grammar_key].pp_local_error)
        self.assertTrue(pp1.grammar_backend.cache[req_ok1.grammar_key].pp_local_error)

    def test_reused_client_rid_never_collides_and_pd_decode_retires_rejected(self):
        """Object-identity tracking prevents a new valid Req with a reused rid
        from matching an unconsumed rejection, and PD decode retires rejected
        grammar requests cleanly."""
        from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        mgr = _manager(tp, None, 1, dp_enabled=False)
        rejected = _Request("shared_rid")
        rejected.grammar.set_exception(
            GrammarCompilationQueueFullError("Grammar compilation queue is full")
        )
        mgr.grammar_queue = [rejected]
        self.assertEqual(mgr.get_ready_grammar_requests(), [rejected])

        # A brand-new valid Req reusing the same rid must never match.
        fresh_same_rid = _Request("shared_rid")
        self.assertFalse(mgr.should_retire_rejected(fresh_same_rid))

        # PD decode _get_new_prebuilt_batch consumes should_retire_rejected and
        # retires rejected requests instead of queueing them.
        retired, queued = [], []
        decode_sched = SimpleNamespace(
            grammar_manager=mgr,
            _retire_rejected_grammar_request=lambda r: retired.append(r),
            _add_request_to_queue=lambda r: queued.append(r),
            waiting_queue=[],
        )
        rejected2 = _Request("shared_rid_2")
        rejected2.grammar.set_exception(
            GrammarCompilationQueueFullError("Grammar compilation queue is full")
        )
        mgr.grammar_queue = [rejected2]
        self.assertIsNone(
            SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                decode_sched, SimpleNamespace()
            )
        )
        self.assertEqual(retired, [rejected2])
        self.assertEqual(queued, [])
        self.assertFalse(rejected2.pp_agreed_grammar_rejected)
        self.assertFalse(mgr.should_retire_rejected(rejected2))

    def test_pp1_single_rank_exception_caches_to_match_pp0_admission_path(self):
        """If PP0 already cached a schema and PP1 fails without recovery
        (compiler error or stub backend without sync-compile recovery), PP1
        caches InvalidGrammarObject so retries stay aligned with PP0."""
        for rid, exc, expected_status in (
            (
                "r_pp1_exc",
                RuntimeError("pp1 compiler boom"),
                HTTPStatus.BAD_REQUEST,
            ),
            (
                "r_pp1_qfull_symmetry",
                GrammarCompilationQueueFullError("Grammar compilation queue is full"),
                HTTPStatus.SERVICE_UNAVAILABLE,
            ),
        ):
            with self.subTest(exc=type(exc).__name__):
                tp = SimpleNamespace(
                    cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
                )
                pp1_group = SimpleNamespace(recv_object=lambda src, tag: ({0}, set()))
                pp1 = _manager(
                    tp,
                    None,
                    1,
                    dp_enabled=False,
                    pp_rank=1,
                    pp_size=2,
                    pp_group=pp1_group,
                )
                req = _Request(rid)
                req.grammar.set_exception(exc)
                pp1.grammar_queue = [req]

                self.assertEqual(pp1.get_ready_grammar_requests(), [req])
                self.assertTrue(req.finished())
                self.assertEqual(req.abort_status_code, expected_status)
                self.assertIsInstance(req.grammar, InvalidGrammarObject)
                self.assertIsInstance(
                    pp1.grammar_backend.cache.get(req.grammar_key),
                    InvalidGrammarObject,
                )

    def test_pp1_queue_full_recovers_via_sync_compile_without_poisoning_cache(self):
        """When PP0 admits duplicate keys while PP1's bounded queue is
        saturated, PP1 recovers synchronously once per key and gives each
        request an independent copy without poisoning the cache."""

        copy_calls = [0]

        class _CopyGrammar(BaseGrammarObject):
            def __init__(self, tag: str):
                super().__init__()
                self.tag = tag
                self.reasoning_init = None

            def maybe_init_reasoning(self, require_reasoning: bool):
                self.reasoning_init = require_reasoning

            def copy(self):
                if self.tag == "shared_recover":
                    copy_calls[0] += 1
                return _CopyGrammar(self.tag)

        class _SaturatedSyncBackend(BaseGrammarBackend):
            def __init__(self):
                super().__init__(max_workers=1, max_pending_compilations=1)
                self.started = threading.Event()
                self.release = threading.Event()
                self.sync_compile_count = 0

            def dispatch_json(self, key_string: str) -> BaseGrammarObject:
                if key_string == "blocker":
                    self.started.set()
                    self.release.wait(timeout=5)
                    return _CopyGrammar("blocker")
                self.sync_compile_count += 1
                return _CopyGrammar(key_string)

        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        pp1_group = SimpleNamespace(recv_object=lambda src, tag: ({0, 1, 2}, set()))
        pp1 = _manager(
            tp, None, 1, dp_enabled=False, pp_rank=1, pp_size=2, pp_group=pp1_group
        )
        backend = _SaturatedSyncBackend()
        self.addCleanup(
            lambda: (backend.release.set(), backend.executor.shutdown(wait=True))
        )
        pp1.grammar_backend = backend

        # Saturate PP1's 1-slot queue so all 3 duplicate requests get rejected.
        f_block, _ = backend.get_cached_or_future_value(("json", "blocker"), False)
        self.assertTrue(backend.started.wait(timeout=2))

        shared_key = ("json", "shared_recover")
        reqs = []
        for idx, rr in enumerate((True, False, True)):
            fut, hit = backend.get_cached_or_future_value(shared_key, rr)
            self.assertFalse(hit)
            r = _Request(f"r_rec_{idx}", grammar_key=shared_key, require_reasoning=rr)
            r.grammar = fut
            reqs.append(r)
        pp1.grammar_queue = reqs

        self.assertEqual(pp1.get_ready_grammar_requests(), reqs)
        backend.release.set()
        self.assertEqual(f_block.result(timeout=5).tag, "blocker")
        self.assertEqual(backend.sync_compile_count, 1)
        # Exactly 1 copy per waiting request; cache reuses the pristine template.
        self.assertEqual(copy_calls[0], 3)
        for r, rr in zip(reqs, (True, False, True)):
            self.assertFalse(r.finished())
            self.assertIsInstance(r.grammar, _CopyGrammar)
            self.assertIs(r.grammar.reasoning_init, rr)
        self.assertIsNot(reqs[0].grammar, reqs[1].grammar)
        self.assertIsNot(reqs[1].grammar, reqs[2].grammar)
        self.assertIsInstance(backend.cache.get(shared_key), _CopyGrammar)

    def test_real_gloo_admission_timeout_and_dpa_isolation(self):
        with tempfile.TemporaryDirectory(prefix="grammar-cp-sync-") as folder:
            mp.spawn(_worker, args=(str(Path(folder) / "rdzv"),), nprocs=8, join=True)


if __name__ == "__main__":
    unittest.main()
