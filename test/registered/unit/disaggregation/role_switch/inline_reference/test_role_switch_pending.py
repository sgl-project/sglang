"""Transitional inline parity suite; not evidence of runtime support."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode as Mode
from sglang.srt.disaggregation.role_switch.local import role_switch_pending as pending
from sglang.srt.disaggregation.role_switch.local.io import PdRoleSwitchControlReq
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import _leave_owner_list
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_activation = None


def setUpModule():
    """CI runs this file directly, where pytest's conftest does not load."""
    global _activation
    from unittest.mock import patch

    from sglang.srt.disaggregation.role_switch import bootstrap

    bootstrap.install()
    if _activation is None:
        _activation = patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
            return_value=True,
        )
        _activation.start()


def tearDownModule():
    global _activation
    if _activation is not None:
        _activation.stop()
        _activation = None


setup_module = setUpModule
teardown_module = tearDownModule


def request(rid="r", partial=False, **changes):
    req = MagicMock(
        owner_list=None,
        rid=rid,
        output_ids=[],
        inflight_steps=0,
        origin_input_ids=[1] * 16384,
        metadata_buffer_index=-1,
        dp_rank=0,
        last_node=None,
        lock=None,
        prefix_len=0,
        bootstrap_host=None,
        _pd_decode_owner=None,
    )
    req.kv.holds_kv = partial
    req.kv.holds_mamba = False
    req.to_finish = None
    req.finished_reason = None
    req.sampling_params.max_new_tokens = 256
    req.time_stats.wait_queue_entry_time = 1.0
    for key, value in changes.items():
        setattr(req, key, value)
    return req


def scheduler(mode=Mode.PREFILL):
    s = SimpleNamespace(
        disaggregation_mode=mode,
        page_size=256,
        pending_prefill_queue=IndexedReqList(LocalListKind.PENDING_PREFILL),
        disagg_carry_queue=IndexedReqList(LocalListKind.CARRY),
        waiting_queue=IndexedReqList(ListKind.WAITING),
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        bootstrap=IndexedReqList(ListKind.PD_BOOTSTRAP),
        room_waiters=IndexedReqList(ListKind.PD_ROOM_WAITERS),
        request_retirer=MagicMock(),
        release_prefill_sender=MagicMock(),
        model_config=SimpleNamespace(num_key_value_heads=1),
        max_queued_requests=None,
        processed_tokens_counter=12,
    )

    def original_lists(s):
        return {
            q.kind: q
            for q in (
                s.waiting_queue,
                s.chunked_reqs,
                s.bootstrap,
                s.room_waiters,
                s.pending_prefill_queue,
                s.disagg_carry_queue,
            )
        }

    from sglang.srt.disaggregation.role_switch.local.scheduler_hooks import lists

    s.request_lists = lambda: lists(original_lists, s)
    s.disagg_prefill_bootstrap_queue = SimpleNamespace(
        add=MagicMock(side_effect=lambda req, heads: move([req], s.bootstrap))
    )
    return s


class PendingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(pending, "dsv4_role_switch_enabled", return_value=True)
        )

    def test_readonly_preflight_does_not_move_or_release_requests(self):
        s = scheduler()
        req = request(partial=True)
        move([req], s.chunked_reqs)
        self.assertFalse(pending.can_suspend(s))
        self.assertIs(req.owner_list, s.chunked_reqs)
        s.release_prefill_sender.assert_not_called()
        s.request_retirer.retract.assert_not_called()

    def test_d_arrival_gets_local_bootstrap_room_before_restoration(self):
        from sglang.srt.managers import tokenizer_manager as tm

        manager = SimpleNamespace(fake_bootstrap_room_counter=100)
        cfg = SimpleNamespace(
            disaggregation_mode="decode", disaggregation_transfer_backend="mooncake"
        )
        from sglang.srt.disaggregation.role_switch.local import tokenizer_hooks

        with (
            patch.object(tm, "get_disagg", return_value=cfg),
            patch.object(tokenizer_hooks, "tokenized", wraps=tokenizer_hooks.tokenized),
        ):
            rooms = [
                tokenizer_hooks.tokenized(
                    lambda manager, obj: obj.bootstrap_room,
                    manager,
                    SimpleNamespace(bootstrap_room=None),
                )
                for _ in range(2)
            ]
            self.assertEqual(rooms, [100, 101])
            self.assertEqual(
                tokenizer_hooks.tokenized(
                    lambda manager, obj: obj.bootstrap_room,
                    manager,
                    SimpleNamespace(bootstrap_room=7),
                ),
                7,
            )
        s = scheduler(Mode.DECODE)
        req = request(bootstrap_room=rooms[0])
        pending.enqueue_during_decode(s, req, False)
        pending.restore_prefill(s, "prefill")
        self.assertEqual(req.bootstrap_room, 100)
        self.assertIs(req.owner_list, s.bootstrap)
        from sglang.srt.disaggregation.role_switch import extension

        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
            return_value=False,
        ):
            self.assertIsNone(
                extension.active().create_tokenized_object(
                    manager,
                    SimpleNamespace(bootstrap_room=None),
                    lambda: None,
                )
            )

    def test_rejected_d_intake_is_not_parked(self):
        s = scheduler(Mode.DECODE)
        req = request()
        req.to_finish = MagicMock()
        with (
            patch(
                "sglang.srt.disaggregation.utils.is_unadmitted_reject",
                return_value=True,
            ),
            patch.object(pending, "abort_pending") as abort,
        ):
            self.assertTrue(pending.enqueue_during_decode(s, req, False))
        abort.assert_called_once()
        self.assertEqual(len(s.pending_prefill_queue), 0)

    def test_preflight_rejects_inflight_or_output_bearing_work(self):
        for changes in ({"inflight_steps": 1}, {"output_ids": [1]}):
            s = scheduler()
            move([request(**changes)], s.waiting_queue)
            self.assertFalse(pending.can_suspend(s))

    def test_suspend_preserves_order_identity_and_wait_timestamp(self):
        s = scheduler()
        chunk, waiting, bootstrap = (
            request("unstarted"),
            request("waiting"),
            request("bootstrap"),
        )
        move([chunk], s.waiting_queue)
        move([waiting], s.waiting_queue)
        move([bootstrap], s.bootstrap)
        timestamp = waiting.time_stats.wait_queue_entry_time
        pending.suspend_prefill(s, "decode")
        self.assertEqual(list(s.pending_prefill_queue), [chunk, waiting, bootstrap])
        self.assertIs(waiting.time_stats.wait_queue_entry_time, timestamp)
        s.request_retirer.retract.assert_not_called()
        chunk.reset_for_retract.assert_not_called()
        self.assertEqual(len(s.chunked_reqs), 0)
        self.assertEqual(len(s.waiting_queue), 0)
        self.assertEqual(s.release_prefill_sender.call_count, 3)
        pending.restore_prefill(s, "prefill")
        self.assertEqual(list(s.bootstrap), [chunk, waiting, bootstrap])
        self.assertEqual(len(s.pending_prefill_queue), 0)

    def test_partial_prefill_is_drained_without_admitting_new_work(self):
        """Prepare must complete a started chunk, not suspend and recompute it."""
        from sglang.srt.disaggregation.role_switch.local import scheduler_hooks
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
        )

        s = scheduler()
        s._pd_prefill_quiesced = True
        s._pd_quiesce_expires_at = time.monotonic() + 30
        chunk, waiting = request("partial", partial=True), request("waiting")
        move([chunk], s.chunked_reqs)
        move([waiting], s.waiting_queue)
        with self.assertRaisesRegex(RuntimeError, "Drain"):
            pending.suspend_prefill(s, "decode")
        self.assertEqual(list(s.chunked_reqs), [chunk])
        self.assertEqual(list(s.waiting_queue), [waiting])
        s.request_retirer.retract.assert_not_called()

        def next_chunk(scheduler, prefill_delayer_single_pass, running_batch):
            result = scheduler_hooks.admit(
                lambda *a: self.fail("new work admitted during prepare"),
                SimpleNamespace(),
                waiting,
            )
            self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
            self.assertFalse(result.admitted)
            move([chunk], scheduler.disagg_carry_queue)
            return "finished-chunk", running_batch

        self.assertEqual(
            scheduler_hooks.prefill(next_chunk, s, None, None), ("finished-chunk", None)
        )
        self.assertEqual(list(s.disagg_carry_queue), [chunk])
        self.assertTrue(pending.can_suspend(s))
        pending.suspend_prefill(s, "decode")
        self.assertEqual(list(s.pending_prefill_queue), [waiting])
        s.request_retirer.retract.assert_not_called()

    def test_new_d_work_never_enters_prebuilt_waiting_queue(self):
        s = scheduler(Mode.DECODE)
        req = request()
        self.assertTrue(pending.enqueue_during_decode(s, req, False))
        self.assertEqual(list(s.pending_prefill_queue), [req])
        self.assertEqual(len(s.waiting_queue), 0)
        req.time_stats.set_wait_queue_entry_time.assert_called_once()
        self.assertFalse(pending.enqueue_during_decode(s, request(), True))

    def test_pending_queue_limit_is_enforced(self):
        s = scheduler(Mode.DECODE)
        s.max_queued_requests = 1
        pending.enqueue_during_decode(s, request(), False)
        with patch.object(pending, "abort_pending") as abort:
            pending.enqueue_during_decode(s, request("overflow"), False)
        abort.assert_called_once()
        self.assertEqual(len(s.pending_prefill_queue), 1)

    def test_health_and_fake_warmup_do_not_enter_pending(self):
        from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
        from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

        s = scheduler(Mode.DECODE)
        for req in (
            request(rid=HEALTH_CHECK_RID_PREFIX + "probe"),
            request(bootstrap_host=FAKE_BOOTSTRAP_HOST),
        ):
            self.assertFalse(pending.enqueue_during_decode(s, req, False))
        self.assertFalse(s.pending_prefill_queue)

    def test_pending_default_limit_is_independent_of_public_queue_limit(self):
        s = scheduler(Mode.DECODE)
        self.assertEqual(pending.pending_limit(s), 1024)
        s._pd_pending_max_requests = 1
        pending.enqueue_during_decode(s, request(), False)
        with patch.object(pending, "abort_pending") as abort:
            pending.enqueue_during_decode(s, request("overflow"), False)
        abort.assert_called_once()

    def test_suspend_rejects_overflow_without_moving_requests(self):
        s = scheduler()
        s._pd_pending_max_requests = 1
        move([request("a"), request("b")], s.waiting_queue)
        self.assertFalse(pending.can_suspend(s))
        self.assertEqual(len(s.waiting_queue), 2)
        s.release_prefill_sender.assert_not_called()

    def test_pending_default_timeout_when_global_waiting_timeout_disabled(self):
        from sglang.srt.managers import scheduler as sm

        s = scheduler(Mode.DECODE)
        req = request("expired")
        req.time_stats.wait_queue_entry_time = 1.0
        move([req], s.pending_prefill_queue)
        with (
            patch.object(pending, "dsv4_role_switch_enabled", return_value=True),
            patch.object(
                __import__(
                    "sglang.srt.disaggregation.role_switch.local.scheduler_hooks",
                    fromlist=["get_parallel"],
                ),
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            patch.object(sm.time, "perf_counter", return_value=302),
            patch.object(sm.envs.SGLANG_REQ_WAITING_TIMEOUT, "get", return_value=0),
            patch.object(sm.envs.SGLANG_REQ_RUNNING_TIMEOUT, "get", return_value=0),
        ):
            aborts = sm.Scheduler._poll_timeout_aborts(s)
        self.assertEqual([a.rid for a in aborts], ["expired"])

    def test_pending_timeout_polled_on_rank_zero_only(self):
        from sglang.srt.managers import scheduler as sm

        s = scheduler(Mode.DECODE)
        req = request("expired")
        req.time_stats.wait_queue_entry_time = 1.0
        move([req], s.pending_prefill_queue)
        with (
            patch.object(pending, "dsv4_role_switch_enabled", return_value=True),
            patch.object(sm.envs.SGLANG_REQ_WAITING_TIMEOUT, "get", return_value=5),
            patch.object(sm.envs.SGLANG_REQ_RUNNING_TIMEOUT, "get", return_value=0),
            patch.object(sm.time, "perf_counter", return_value=10),
        ):
            for rank in (0, 1):
                with patch.object(
                    __import__(
                        "sglang.srt.disaggregation.role_switch.local.scheduler_hooks",
                        fromlist=["get_parallel"],
                    ),
                    "get_parallel",
                    return_value=SimpleNamespace(tp_rank=rank),
                ):
                    aborts = sm.Scheduler._poll_timeout_aborts(s)
                self.assertEqual(
                    [a.rid for a in aborts], ["expired"] if rank == 0 else []
                )
                if aborts:
                    self.assertEqual(aborts[0].finished_reason["status_code"], 503)

    def test_restored_prefill_preserves_original_wait_deadline(self):
        from sglang.srt.disaggregation import prefill

        s = scheduler()
        req = request()
        req.time_stats.wait_queue_entry_time = 1.0
        req.prefill_attempt_count = 0
        s.scheduler_stage_metrics = None
        s.waiting_bootstrap_candidates = lambda: (
            prefill.SchedulerDisaggregationPrefillMixin.waiting_bootstrap_candidates(s)
        )
        move([req], s.bootstrap)
        queue = SimpleNamespace(
            queue=s.bootstrap,
            scheduler=s,
            scheduler_stage_metrics=None,
            admit_room_waiters=lambda: None,
            ensure_metadata_buffer=lambda req: True,
        )
        with patch.object(pending, "dsv4_role_switch_enabled", return_value=True):
            prefill.PrefillBootstrapQueue.move_bootstrapped(queue, s.waiting_queue)
        req.time_stats.set_wait_queue_entry_time.assert_not_called()
        self.assertEqual(req.time_stats.wait_queue_entry_time, 1.0)

    def test_local_prefill_never_constructs_sender_or_allocates_metadata(self):
        from sglang.srt.disaggregation import prefill

        req = request()
        queue = SimpleNamespace()
        with (
            patch.object(pending, "dsv4_role_switch_enabled", return_value=True),
            patch.object(
                prefill,
                "get_kv_class",
                side_effect=AssertionError("local sender allocation"),
            ),
        ):
            prefill.PrefillBootstrapQueue.create_sender(queue, req, 1)
        self.assertIsNone(req.disagg_kv_sender)
        self.assertFalse(req.pending_bootstrap)
        req.prefill_attempt_count = 0
        req.time_stats.wait_queue_entry_time = 1.0
        s = scheduler()
        move([req], s.bootstrap)
        queue = SimpleNamespace(
            queue=s.bootstrap,
            scheduler=s,
            scheduler_stage_metrics=None,
            admit_room_waiters=lambda: None,
            ensure_metadata_buffer=MagicMock(
                side_effect=AssertionError("local metadata allocation")
            ),
        )
        with patch.object(pending, "dsv4_role_switch_enabled", return_value=True):
            prefill.PrefillBootstrapQueue.move_bootstrapped(queue, s.waiting_queue)
        self.assertEqual(req.metadata_buffer_index, -1)
        self.assertIs(req.owner_list, s.waiting_queue)
        s.scheduler_stage_metrics = None
        s.waiting_bootstrap_candidates = lambda: (
            prefill.SchedulerDisaggregationPrefillMixin.waiting_bootstrap_candidates(s)
        )
        with patch.object(
            prefill,
            "poll_and_all_reduce_attn_cp_tp_group",
            side_effect=AssertionError("local bootstrap poll"),
        ):
            prefill.SchedulerDisaggregationPrefillMixin.resolve_waiting_queue_bootstrap(
                s
            )

    def test_no_sender_bootstrap_abort_and_checksum_send_are_safe(self):
        from sglang.srt.disaggregation import prefill

        req = request(disagg_kv_sender=None)
        s = scheduler()
        move([req], s.bootstrap)
        queue = SimpleNamespace(queue=s.bootstrap, scheduler=s)
        queue.bootstrap_abort_candidates = lambda: (
            prefill.PrefillBootstrapQueue.bootstrap_abort_candidates(queue)
        )
        prefill.PrefillBootstrapQueue._abort(
            queue,
            SimpleNamespace(
                matches=lambda rid: True, finished_reason={"type": "abort"}
            ),
        )
        s.request_retirer.abort.assert_called_once()
        with patch.object(pending, "dsv4_role_switch_enabled", return_value=True):
            # No checksum computer or metadata storage exists on this fixture.
            prefill.SchedulerDisaggregationPrefillMixin.send_kv(s, req)

    def test_pending_abort_only_rank_zero_sends(self):
        for rank in (0, 2):
            s = scheduler(Mode.DECODE)
            req = request()
            with patch.object(
                pending, "get_parallel", return_value=SimpleNamespace(tp_rank=rank)
            ):
                pending.abort_pending(s, req, finished_reason={"type": "abort"})
            self.assertEqual(s.request_retirer.abort.call_count, int(rank == 0))
            self.assertEqual(s.request_retirer.release.call_count, int(rank != 0))

    def test_abort_queue_matches_only_test_owned_id(self):
        s = scheduler(Mode.DECODE)
        a, b = request("a"), request("b")
        move([a, b], s.pending_prefill_queue)
        with patch.object(pending, "abort_pending") as abort:
            pending.abort_queue(
                s, SimpleNamespace(matches=lambda rid: rid == "a", finished_reason=None)
            )
        abort.assert_called_once_with(s, a, finished_reason=None)

    def test_owner_decode_reserve_accounts_for_pages_and_uneven_budgets(self):
        reqs = [request(str(i)) for i in range(16)]
        self.assertEqual(pending.decode_reserve(reqs, 256), 1024)
        reqs[4].sampling_params.max_new_tokens = 1024
        self.assertEqual(pending.decode_reserve(reqs, 256), 1792)
        reqs[4].origin_input_ids = [1] * 16385
        reqs[4].sampling_params.max_new_tokens = 256
        self.assertEqual(pending.decode_reserve(reqs, 256), 1024)

    def test_reservation_protects_current_chunk_budget_too(self):
        s = scheduler()
        s.token_to_kv_pool_allocator = SimpleNamespace(has_window_pool=True)
        move([request(str(i)) for i in range(15)], s.disagg_carry_queue)
        adder = SimpleNamespace(
            memory_budget=SimpleNamespace(
                total_offset=12, current_offset=8, swa_offset=4
            ),
            kv_awaiting_transfer=False,
        )
        pending.reserve_carry_decode(s, adder)
        self.assertEqual(adder.memory_budget.total_offset, 1036)
        self.assertEqual(adder.memory_budget.current_offset, 1032)
        self.assertEqual(adder.memory_budget.swa_offset, 1028)
        self.assertTrue(adder.kv_awaiting_transfer)

    def test_disabled_layout_keeps_original_paths(self):
        s = scheduler(Mode.DECODE)
        with patch.object(pending, "dsv4_role_switch_enabled", return_value=False):
            self.assertFalse(pending.enqueue_during_decode(s, request(), False))
            self.assertEqual(pending.pending_kinds(s), frozenset())
            pending.suspend_prefill(s, "decode")
            pending.restore_prefill(s, "prefill")
            pending.reserve_carry_decode(s, None)

    def test_idle_exception_is_scoped_to_role_switch_not_flush(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.runtime_context import get_context

        config = get_context().override_server_args(disable_overlap_schedule=True)
        config.install()
        self.addCleanup(config.restore)

        s = scheduler(Mode.DECODE)
        move([request()], s.pending_prefill_queue)
        s.running_batch = MagicMock()
        s.running_batch.is_empty.return_value = True
        s.last_batch = None
        s._pp_microbatches_drained = lambda: True
        s.uocr_runtime = None
        s.decode_offload_manager = None
        s.enable_hierarchical_cache = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        self.assertFalse(Scheduler.is_fully_idle(s))
        self.assertFalse(Scheduler.is_fully_idle(s, ignore_waiting=True))
        excluded = pending.pending_kinds(s) | {
            LocalListKind.CARRY,
            LocalListKind.PAUSED_DECODE,
        }
        self.assertTrue(Scheduler.is_fully_idle(s, exclude_busy_kinds=excluded))
        # D waiting means READY KV and must never be ignored.
        move([request("ready", partial=True)], s.waiting_queue)
        self.assertFalse(Scheduler.is_fully_idle(s, exclude_busy_kinds=excluded))
        # A GPU batch still blocks even with all waiting work isolated.
        move(list(s.waiting_queue), s.disagg_carry_queue)
        s.running_batch.is_empty.return_value = False
        self.assertFalse(Scheduler.is_fully_idle(s, exclude_busy_kinds=excluded))

    def test_local_retry_does_not_requeue_twice_after_core_bootstrap_fallback(self):
        from sglang.srt.disaggregation.role_switch.local.prefill_hooks import retry

        for fallback in ("bootstrap", "waiting"):
            with self.subTest(fallback=fallback):
                s = scheduler()
                s.disagg_prefill_bootstrap_queue.queue = s.bootstrap
                req = request()
                move([req], s.waiting_queue)

                def original(scheduler, req):
                    req.pending_bootstrap = True
                    if fallback == "bootstrap":
                        move([req], scheduler.bootstrap)
                    return "retried"

                self.assertEqual(retry(original, s, req), "retried")
                self.assertIs(req.owner_list, s.bootstrap)
                self.assertEqual(list(s.bootstrap), [req])
                self.assertFalse(req.pending_bootstrap)
                self.assertFalse(s.waiting_queue)

    def test_local_complete_parks_only_final_chunk_not_inflight_chunked_req(self):
        from sglang.srt.disaggregation.role_switch.local.prefill_hooks import complete

        # Final-chunk completion (process_batch_result_disagg_prefill): the
        # request is not the chunked_req and is not pending bootstrap, so it is
        # parked on the carry queue and consumed.
        s = scheduler()
        req = request(bootstrap_host="10.0.0.1")
        req.pending_bootstrap = False
        s.chunked_req = None
        move([req], s.waiting_queue)
        self.assertTrue(complete(lambda sched, r: None, s, req))
        self.assertIs(req.owner_list, s.disagg_carry_queue)
        s.release_prefill_sender.assert_called_once()

        # In-flight chunked_req (process_prefill_chunk): the return value is
        # ignored there, so parking would strand a live chunk. It must not move.
        s = scheduler()
        chunk = request(rid="chunk", bootstrap_host="10.0.0.1")
        chunk.pending_bootstrap = False
        s.chunked_req = chunk
        move([chunk], s.chunked_reqs)
        self.assertIsNone(complete(lambda sched, r: None, s, chunk))
        self.assertIs(chunk.owner_list, s.chunked_reqs)
        s.release_prefill_sender.assert_not_called()

        # Parked bootstrap resolution (handle_pending_bootstrap): pending is
        # still set, so it must not be re-parked.
        s = scheduler()
        parked = request(rid="parked", bootstrap_host="10.0.0.1")
        parked.pending_bootstrap = True
        s.chunked_req = None
        move([parked], s.disagg_carry_queue)
        self.assertIsNone(complete(lambda sched, r: None, s, parked))
        self.assertIs(parked.owner_list, s.disagg_carry_queue)
        s.release_prefill_sender.assert_not_called()

    def test_d_arrivals_broadcast_aborts_forward_without_object_gather(self):
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_dp_distribute as distribute,
        )
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )

        new_work, owner_abort = object(), object()
        group = SimpleNamespace(
            rank=2, ranks=[0, 1, 2, 3], cpu_group=object(), world_size=4
        )
        parallel = SimpleNamespace(attn_dp_enabled=True, tp_group=group)
        with (
            patch.object(distribute, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.disaggregation.role_switch.local.scheduler_hooks.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=parallel,
            ),
            patch("sglang.srt.utils.broadcast_pyobj", return_value=[new_work]),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=AssertionError("decode must not gather objects"),
            ),
        ):
            from sglang.srt.disaggregation.role_switch.local import scheduler_hooks

            receiver = SimpleNamespace()
            owner = SimpleNamespace(_pd_outgoing_aborts=[])
            scheduler_hooks._receivers[id(receiver)] = (receiver, owner)
            result = SchedulerRequestReceiver._broadcast_reqs_across_ranks(
                receiver, [], [owner_abort]
            )
        self.assertEqual(result, [new_work])
        self.assertEqual(owner._pd_outgoing_aborts, [owner_abort])

    def test_abort_vs_park_race_does_not_double_retire_or_strand(self):
        # #52654/#53037: an abort landing while a prefill is being parked must
        # retire the request exactly once and never leave a live sender behind.
        from sglang.srt.disaggregation.role_switch.local.prefill_hooks import (
            abort,
            complete,
        )

        s = scheduler()
        req = request(rid="race", bootstrap_host="10.0.0.1")
        req.pending_bootstrap = False
        req.disagg_kv_sender = MagicMock()
        s.chunked_req = None
        move([req], s.waiting_queue)
        # Park first (final-chunk completion), then an abort lands for the same
        # rid while it sits on the carry queue.
        self.assertTrue(complete(lambda sched, r: None, s, req))
        self.assertIs(req.owner_list, s.disagg_carry_queue)
        queue = SimpleNamespace(queue=s.disagg_carry_queue, scheduler=s)
        abort(
            lambda q, recv: None,
            queue,
            SimpleNamespace(
                matches=lambda rid: rid == "race",
                finished_reason={"type": "abort"},
            ),
        )
        # The real request was retired via the abort hook; the no-op original
        # leaves the queue list intact (the core _abort owns removal).
        s.request_retirer.abort.assert_called_once()
        s.request_retirer.abort.assert_called_once_with(
            req, finished_reason={"type": "abort"}
        )

    def test_release_vs_late_snapshot_does_not_resurrect_lease(self):
        # #53037: a snapshot that arrives after the controller released a lease
        # must not make the instance look quiesced again. The control plane owns
        # the lease; a late prepare for the aborted lease is rejected.
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_control as control,
        )

        s = SimpleNamespace(_pd_prefill_quiesced=False, _pd_quiesce_lease="")
        with (
            patch.object(control, "local_role_switch_enabled", return_value=True),
            patch.object(control, "publish_local_snapshot"),
        ):
            expiry = time.monotonic() + 10
            self.assertTrue(
                control.handle_local_control(
                    s,
                    PdRoleSwitchControlReq(
                        control_id="id",
                        operation="prepare",
                        lease_id="a",
                        expires_at=expiry,
                    ),
                ).success
            )
            self.assertTrue(control.prefill_quiesced(s))
            # Release the lease; a late prepare reusing the aborted lease must
            # not resurrect quiescence.
            control.handle_local_control(
                s,
                PdRoleSwitchControlReq(
                    control_id="id",
                    operation="abort",
                    lease_id="a",
                    expires_at=expiry,
                ),
            )
            self.assertFalse(control.prefill_quiesced(s))
            self.assertFalse(
                control.handle_local_control(
                    s,
                    PdRoleSwitchControlReq(
                        control_id="id",
                        operation="prepare",
                        lease_id="a",
                        expires_at=expiry,
                    ),
                ).success
            )
            self.assertFalse(control.prefill_quiesced(s))

    def test_d_to_p_stale_carry_release_is_idempotent(self):
        # P->D releases non-owner replicas; D->P cleanup stays idempotent.
        from sglang.srt.disaggregation.role_switch.local.role_switch_dsv4 import (
            release_drained_carry,
        )

        s = scheduler(Mode.DECODE)
        req = request(rid="carry", bootstrap_host="10.0.0.1")
        move([req], s.disagg_carry_queue)
        with (
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_config.dsv4_role_switch_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_dsv4.live_owner_rids",
                return_value=set(),
            ),
        ):
            release_drained_carry(s, "prefill")
            s.request_retirer.release.assert_called_once_with(req, checkpoint=False)
            req.finish_outside_step.assert_called_once()
            # A repeated D->P release with an empty carry is a true no-op.
            parked = IndexedReqList(LocalListKind.CARRY)
            move([req], parked)
            release_drained_carry(s, "prefill")
            self.assertEqual(s.request_retirer.release.call_count, 1)

    def test_incremental_fresh_owners_keep_round_robin_cursor_across_flips(self):
        # Owner cursor persists across flips; P->D releases non-owner replicas.
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_dp_distribute as distribute,
        )

        width = 4
        rounds = [["a", "b"], ["c"], ["d", "e", "f"]]
        expected = {
            "a": 0,
            "b": 1,
            "c": 2,
            "d": 3,
            "e": 0,
            "f": 1,
        }
        schedulers = {}
        for rank in range(width):
            s = scheduler(Mode.DECODE)
            s.request_retirer.release.side_effect = lambda req, **kwargs: (
                _leave_owner_list(req)
            )
            schedulers[rank] = s
        owners_seen = {}
        with (
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_speculative.validate_carry"
            ),
            patch.object(distribute, "_maybe_connect_detok"),
        ):
            for fresh_ids in rounds:
                round_reqs = {}
                for rank in range(width):
                    s = schedulers[rank]
                    fresh = [request(rid=rid, partial=True) for rid in fresh_ids]
                    round_reqs[rank] = fresh
                    for req in fresh:
                        move([req], s.disagg_carry_queue)
                    parallel = SimpleNamespace(
                        attn_dp_size=width,
                        attn_dp_rank=rank,
                        tp_rank=rank,
                    )
                    before_releases = s.request_retirer.release.call_count
                    with patch.object(
                        distribute, "get_parallel", return_value=parallel
                    ):
                        distribute._distribute_and_reinject(s)
                    for req in fresh:
                        seen = owners_seen.setdefault(req.rid, set())
                        seen.add(req._pd_decode_owner)
                        if expected[req.rid] == rank:
                            req.finish_outside_step.assert_not_called()
                        else:
                            req.finish_outside_step.assert_called_once()
                    released = [
                        call.args[0].rid
                        for call in s.request_retirer.release.call_args_list[
                            before_releases:
                        ]
                    ]
                    self.assertEqual(
                        released,
                        [rid for rid in fresh_ids if expected[rid] != rank],
                    )
                    s.request_retirer.abort.assert_not_called()
                # Ranks agree on owners; only owner copies move to waiting.
                for rid in fresh_ids:
                    self.assertEqual(owners_seen[rid], {expected[rid]})
                seen_rids = list(owners_seen)
                for rank in range(width):
                    s = schedulers[rank]
                    waiting = {req.rid for req in s.waiting_queue}
                    carried = {req.rid for req in s.disagg_carry_queue}
                    self.assertEqual(carried, set())
                    for rid in seen_rids:
                        self.assertEqual(rid in waiting, expected[rid] == rank)
                    self.assertEqual(
                        s._pd_decode_owner_cursor,
                        len(seen_rids) % width,
                    )
                    self.assertEqual(
                        s.request_retirer.release.call_count,
                        sum(1 for rid in seen_rids if expected[rid] != rank),
                    )
            # Repeating P->D on an empty carry queue is a no-op.
            for rank in range(width):
                s = schedulers[rank]
                calls = s.request_retirer.release.call_count
                with patch.object(
                    distribute,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        attn_dp_size=width,
                        attn_dp_rank=rank,
                        tp_rank=rank,
                    ),
                ):
                    distribute._distribute_and_reinject(s)
                self.assertEqual(s.request_retirer.release.call_count, calls)
                s.request_retirer.abort.assert_not_called()


if __name__ == "__main__":
    unittest.main()
