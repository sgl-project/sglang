"""DP routing reservations survive every report until the scheduler takes delivery."""

import asyncio
import sys
import time
import unittest
from array import array
from contextlib import ExitStack, closing
from functools import partial
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.serving_hook import handle_load_balance_method
from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.entrypoints import v1_loads
from sglang.srt.environ import envs
from sglang.srt.managers import data_parallel_controller as dpc
from sglang.srt.managers import io_struct as io
from sglang.srt.managers import load_snapshot as snapshots
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_receiver
from sglang.srt.managers.scheduler_components.inflight_steps import (
    InflightStep,
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_context, get_disagg, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, prepare_server_args
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import FakeReq, empty_request_lists

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _req(rid, n=1, pin=None, *, embeds=None, embedding=False):
    fields = dict(
        rid=rid,
        input_text=None,
        input_ids=None if n is None else array("i", [1]) * n,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        routed_dp_rank=pin,
    )
    if embedding:
        return io.TokenizedEmbeddingReqInput(**fields)
    return io.TokenizedGenerateReqInput(
        **fields,
        input_embeds=embeds,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


class _Worker(list):
    closed = False

    def send(self, data, **kwargs):
        self.send_pyobj(io.msgpack_decode(data))

    def send_pyobj(self, obj, **kwargs):
        if self.closed:
            raise zmq.Again()
        self.append(obj)


class _Reports:
    loads = ()
    reads = 0

    def read_all(self):
        self.reads += 1
        return self.loads


def _controller(method="prefill_tokens", reader=None, **overrides):
    ports = SimpleNamespace(scheduler_input_ipc_name="", tokenizer_ipc_name="")
    with (
        get_context().override_server_args(
            dp_size=2, load_balance_method=method, **overrides
        ) as args,
        patch.object(dpc.zmq, "Context"),
        patch.object(dpc, "get_zmq_socket", return_value=_Worker()),
        patch.object(
            dpc, "create_load_snapshot_reader", return_value=reader or _Reports()
        ),
        patch.object(dpc.DataParallelController, "launch_dp_schedulers"),
    ):
        ctl = dpc.DataParallelController(args, ports, None)
    ctl.workers = [_Worker() for _ in ctl.workers]
    return ctl


def _report(*report, rank=0):
    from sglang.srt.managers.prefill_tokens_lb import PrefillLoadSnapshot

    return PrefillLoadSnapshot(dp_rank=rank, timestamp=report[0], prefill_lb=report)


def _batch_gen(*reqs):
    return io.BatchTokenizedGenerateReqInput(batch=list(reqs))


def _batch_embed(*reqs):
    return io.BatchTokenizedEmbeddingReqInput(batch=list(reqs))


class TestPrefillRouting(CustomTestCase):
    def test_method_selection(self):
        args = prepare_server_args(
            ["--model-path", "dummy", "--load-balance-method", "prefill_tokens"]
        )
        method = dpc.LoadBalanceMethod.from_str
        self.assertIs(
            method(args.load_balance_method), dpc.LoadBalanceMethod.PREFILL_TOKENS
        )
        with self.assertRaises(ValueError):
            method("prefill_token")
        for mode in ("null", "decode", "prefill"):
            args = ServerArgs(model_path="dummy", disaggregation_mode=mode)
            handle_load_balance_method(args)
            self.assertEqual(
                resolution_result(args, "load_balance_method"),
                "follow_bootstrap_room" if mode == "prefill" else "round_robin",
            )

    def test_stock_refresh_throttle(self):
        for method in ("total_tokens", "total_requests"):
            ctl = _controller(method)
            reader = ctl.load_snapshot_reader
            reader.loads = [
                snapshots.LoadSnapshot(
                    dp_rank=0, timestamp=1, num_running_reqs=4, num_total_tokens=50
                )
            ]
            ctl._last_refresh_time = time.perf_counter() + 100
            ctl._request_dispatcher(_req("burst", 10))
            self.assertIs(type(ctl.dp_budget), dpc.DPBudget)
            self.assertEqual((reader.reads, ctl.dp_budget.total_requests), (0, [1, 0]))
            ctl._last_refresh_time = 0
            ctl._request_dispatcher(_req("next", 20))
            self.assertEqual((reader.reads, ctl.dp_budget.total_requests), (1, [4, 1]))

    def test_only_intake_retires_dispatches(self):
        ctl = _controller()
        reader, budget = ctl.load_snapshot_reader, ctl.dp_budget
        reader.loads = [_report(1, 0, 0, 0, 0)]
        ctl._request_dispatcher(_req("first", 65536))
        # A fresh idle report can race a send still in the socket.
        reader.loads = [_report(2, 0, 0, 0, 0)]
        ctl._request_dispatcher(_req("second", 15, 0))
        self.assertEqual(budget.score(0)[:2], (65551, 2))
        budget.update_budget([_report(5, 1, 65536, 8, 1)])
        self.assertEqual(budget.score(0)[:2], (23, 2))
        ctl.dispatching(_req("third", 7, 0))
        for report in (
            snapshots.LoadSnapshot(dp_rank=0),
            _report(5, 1, 65536, 0, 0),
            _report(4, 1, 65536, 0, 0),
            _report(6, 0, 65536, 0, 0),
            _report(7, 1, 65535, 0, 0),
            _report(8, 4, 65558, 0, 0),
            _report(9, 3, 65559, 0, 0),
        ):
            budget.update_budget([report])
            self.assertEqual(budget.score(0)[:2], (30, 3))
        latest = _report(10, 3, 65558, 0, 0)
        latest.timestamp = 5  # Same timestamp as the last accepted report.
        budget.update_budget([latest])
        self.assertEqual(budget.score(0)[:2], (0, 0))

    def test_impossible_report_cannot_acknowledge_a_future_send(self):
        ctl = _controller()
        ctl.load_snapshot_reader.loads = [_report(7, 1, 10, 0, 0)]
        ctl._request_dispatcher(_req("user", 10))
        ctl.refresh_load_budget()
        self.assertEqual(ctl.dp_budget.score(0)[:2], (10, 1))

    def test_token_then_request_then_rotating_tie(self):
        ctl = _controller()
        send = ctl._request_dispatcher
        send(_req("first", 1))
        reader = ctl.load_snapshot_reader
        reader.loads = [_report(1, 1, 1, 0, 0)]
        send(_req("tie", 3))  # cursor favors rank 1
        for rid in "abc":
            send(_req(rid, 1, 0))
        reader.loads = [_report(2, 4, 4, 3, 3), _report(1, 1, 3, 3, 1, rank=1)]
        send(_req("fewer", 1))  # rank 1 despite cursor favoring rank 0
        send(_req("shorter", 9))
        self.assertEqual(
            [[r.rid for r in w] for w in ctl.workers],
            [["first", "a", "b", "c", "shorter"], ["tie", "fewer"]],
        )

    def test_unsent_requests_leave_no_reservations(self):
        ctl = _controller()
        ctl.workers[0].closed = True
        for pin in (0, None):
            with self.assertRaises(zmq.Again):
                ctl.dispatching(_req("failed", 7, pin))
        ctl._draining_slots = {0}
        for pin in (-1, 0, 2):
            with self.assertRaises(dpc.DPRoutingUnavailable):
                ctl.dispatching(_req("bad", 7, pin))
        ctl._request_dispatcher(_batch_gen(_req("draining", 7, 0), _req("ok", 5)))
        self.assertEqual(ctl.send_to_tokenizer[0].rid, "draining")
        ctl.update_active_ranks(io.ActiveRanksOutput(status=[True, False]))
        with self.assertRaises(dpc.DPRoutingUnavailable):
            ctl.dispatching(_req("none"))
        self.assertEqual(
            [ctl.dp_budget.score(i)[:2] for i in range(2)], [(0, 0), (5, 1)]
        )


def _scheduler(**kwargs):
    """Exercise the real queue owners, load inquirer, receiver and result publication."""
    s = Mock(
        scheduler_stage_metrics=None,
        recv_skipper=None,
        scripted_scheduler_hook=None,
        input_blocker=None,
        mm_receiver=None,
        max_recv_per_poll=-1,
        model_config=SimpleNamespace(is_multimodal=False),
        rust_server=None,
        max_total_num_tokens=100000,
        kv_shard_widening=1,
        tp_worker=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        running_batch=ScheduleBatch(reqs=[]),
        last_batch=None,
        chunked_req=None,
        inflight_steps=InflightSteps(),
        pause_state=PauseState(),
        gracefully_exit=False,
        enable_unified_memory=False,
        enable_staging=False,
        enable_fpm=False,
        disaggregation_mode=current_disaggregation_mode(),
    )
    empty_request_lists(s)
    s.request_lists = partial(Scheduler.request_lists, s)
    s.process_batch_result = partial(Scheduler.process_batch_result, s)
    s.publish_load_snapshot = partial(Scheduler.publish_load_snapshot, s)
    s.reports = []
    s.load_snapshot_writer = SimpleNamespace(
        publish_interval=1, publish_counter=0, write=s.reports.append
    )
    s.tree_cache = SimpleNamespace(
        waiting_storage_span=lambda handle: handle,
        storage_metrics_collector=None,
        flush_pending_backups=lambda: None,
    )
    s.get_max_running_requests.return_value = 8
    s.pool_stats_observer.get_pool_stats.return_value.get_kv_token_stats.return_value = (
        0,
        0.0,
    )
    s.metrics_reporter.stats = SchedulerStats()
    s.metrics_reporter.recent_cache_hit_rate = 0.25
    s.schedule_planner.waiting_queue_prefix_matched.return_value = True
    if s.disaggregation_mode == DisaggregationMode.PREFILL:
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(
            room_waiters=IndexedReqList(
                ListKind.PD_ROOM_WAITERS, req_of=lambda pair: pair[0]
            ),
            queue=IndexedReqList(ListKind.PD_BOOTSTRAP),
            move_bootstrapped=lambda queue: [],
            num_reserved_reqs=0,
        )
    for name, value in kwargs.items():
        setattr(s, name, value)
    Scheduler.init_load_inquirer(s)
    Scheduler.init_request_receiver(s)
    return s


def _prompt(n, prefix=0, span=None):
    return FakeReq(
        seqlen=n, num_matched_prefix_tokens=prefix, cache_request_handle=span
    )


def _batch(req, tokens, mode=ForwardMode.EXTEND, replay=0):
    return ScheduleBatch(
        reqs=[req],
        forward_mode=mode,
        prefill_stats=PrefillStats(tokens, 0, 0, None, 1, log_replay_tokens=replay),
    )


class TestPrefillFeedback(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(
            self,
            published_topology(
                dp_size=2, load_balance_method="prefill_tokens", ranks={"dp_rank": 0}
            ),
        )

    def test_intake_precedes_rejection_and_preserves_public_receipts(self):
        ctl = _controller()
        ctl._last_refresh_time = time.perf_counter() + 100
        batch = _batch_gen(
            _req("HEALTH_CHECK_c"), _req("p", 5, 1), _req("a", 2), _req("b", 3)
        )
        embeds = _batch_embed(
            _req("x", 3, 0, embedding=True), _req("y", 4, embedding=True)
        )
        send = ctl._request_dispatcher
        send(_req("HEALTH_CHECK_a"))
        send(_batch_gen(_req("HEALTH_CHECK_b", 8, 1)))
        send(_batch_embed(_req("HEALTH_CHECK_e", 2, 1, embedding=True)))
        send(batch)
        send(_req("rows", None, 0, embeds=[[1.0]] * 7))
        send(_req("embed", 3, embedding=True))
        send(embeds)
        send(_req("empty", 0, embeds=[[1.0]]))
        send(io.AbortReq(rid="rows"))
        self.assertEqual(ctl.load_snapshot_reader.reads, 5)

        def reject(items):
            s.publish_load_snapshot(force=True)
            return []

        # The public counter tracks only pins, including pinned health checks.
        for rank, tokens, public in ((0, 15, (2, 10)), (1, 12, (3, 15))):
            with get_parallel().override(dp_rank=rank):
                self.assertEqual(ctl.dp_budget.score(rank)[:2], (tokens, 4))
                s = _scheduler(input_blocker=SimpleNamespace(handle=reject))
                raw = [*ctl.workers[rank], zmq.Again()]
                with patch.object(request_receiver, "sock_recv", side_effect=raw):
                    self.assertEqual(s.request_receiver.recv_requests(), [])
                (report,) = s.reports
                self.assertEqual(report.prefill_lb, (1, 4, tokens, 0, 0))
                observed = report.total_received_reqs, report.total_received_tokens
                self.assertEqual(observed, public)
                ctl.dp_budget.update_budget([report])
                self.assertEqual(ctl.dp_budget.score(rank)[:2], (0, 0))

        # The same accounting also works if the receiver takes an unsplit batch.
        s = _scheduler()
        s.request_receiver._count_received([batch, embeds])
        s.publish_load_snapshot(force=True)
        self.assertEqual(s.reports[0].prefill_lb, (1, 5, 17, 0, 0))

    def test_result_publication_order(self):
        for mode, loop, early, expected in (
            ("null", Scheduler.event_loop_normal, False, [65536, 11]),
            ("null", Scheduler.event_loop_overlap, False, [65547, 11]),
            ("null", Scheduler.event_loop_overlap, True, [65536, 11]),
            ("prefill", Scheduler.event_loop_normal_disagg_prefill, False, [65536, 11]),
            (
                "prefill",
                Scheduler.event_loop_overlap_disagg_prefill,
                False,
                [65547, 11],
            ),
        ):
            with (
                self.subTest(loop=loop.__name__, early=early),
                get_disagg().override(disaggregation_mode=mode),
            ):
                s = _scheduler()
                a, b = FakeReq(), FakeReq()
                batches = iter([_batch(a, 65536), _batch(b, 9, replay=2), None])

                def plan(**kwargs):
                    batch = next(batches)
                    if batch is None:
                        s.gracefully_exit = True
                    else:
                        if batch.reqs == [b]:
                            # No publication on a cold overlap launch.
                            self.assertEqual(len(s.reports), int(expected[0] == 65536))
                        move(batch.reqs, s.prefill_launched_reqs)
                    return NextBatchPlan(
                        batch_to_run=batch, running_batch=s.running_batch
                    )

                s.get_next_batch_to_run = s.get_next_disagg_prefill_batch_to_run = plan
                s.should_process_last_batch_early = lambda last: (
                    last is not None and early
                )
                s.ngram_embedding_manager.prepare_for_forward = lambda b, **kw: b
                s._is_continuous_input_polling_enabled.return_value = False
                s._is_transfer_wait_polling_enabled.return_value = False
                s._is_hicache_wait_polling_enabled.return_value = False
                loop(s)
                self.assertEqual([r.prefill_lb[3] for r in s.reports], expected)
                s.publish_load_snapshot(force=True)
                self.assertEqual(s.reports[-1].prefill_lb[3], 0)

    def test_chunk_tail_and_distinct_live_rows(self):
        s = _scheduler()
        req = FakeReq(
            seqlen=8192, prefix_len=0, kv=SimpleNamespace(kv_allocated_len=2048)
        )
        move([req], s.chunked_reqs)
        s.chunked_req = req
        first = _batch(req, 2048)
        s.process_batch_result(first, None)
        self.assertEqual(s.reports[-1].prefill_lb[3:], (8192, 1))

        req.prefix_len, req.kv.kv_allocated_len = 2048, 4096
        s.inflight_steps.push(InflightStep(_batch(req, 2048), None))
        s.process_batch_result(first, None)
        self.assertEqual(s.reports[-1].prefill_lb[3:], (8192, 1))
        s.inflight_steps.popleft()
        # A skipped or stalled chunk has no step to add.
        req.prefix_len = 4096
        s.publish_load_snapshot(force=True)
        self.assertEqual(s.reports[-1].prefill_lb[3:], (4096, 1))
        # A cached first chunk skips its 4K hit, and its own 2K allocation
        # appears only as step work.
        req.kv.kv_allocated_len = 6144
        s.process_batch_result(_batch(req, 2048), None)
        self.assertEqual(s.reports[-1].prefill_lb[3:], (4096, 1))
        s.chunked_req = None
        move([req], s.running_reqs)
        s.running_batch = _batch(req, 2048)
        s.inflight_steps.push(InflightStep(_batch(req, 100, ForwardMode.DECODE), None))
        s.process_batch_result(s.running_batch.copy(), None)
        self.assertEqual(s.reports[-1].prefill_lb[3:], (2048, 1))

    def test_only_prefill_rows_contribute_compute(self):
        s = _scheduler()
        req = FakeReq()
        for mode in (
            ForwardMode.IDLE,
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.EXTEND,
        ):
            batch = _batch(req, 17, mode)
            if mode == ForwardMode.EXTEND:
                batch.prefill_stats = None  # converted decode
            s.process_batch_result(batch, None)
            self.assertEqual(s.reports[-1].prefill_lb[3], 0)
        mixed = _batch(req, 9, ForwardMode.MIXED, replay=2)
        mixed.extend_num_tokens = 39
        s.process_batch_result(mixed, None)
        self.assertEqual(s.reports[-1].prefill_lb[3], 11)

    def test_pd_room_requeue_timeout_and_cache_credits(self):
        with get_disagg().override(disaggregation_mode="prefill"):
            s = _scheduler()

            queues = s.disagg_prefill_bootstrap_queue
            cold, cached = _prompt(80), _prompt(100, 20, (10, 40))
            move([(cold, 1), (cached, 1)], queues.room_waiters)
            move([_prompt(100, 10)], queues.queue)
            move([_prompt(100, 50)], s.waiting_queue)
            # Transfer holds a live request but has no prefill compute left.
            move([_prompt(65536)], s.disagg_prefill_transfer_queue)

            def check(waiting, work, live):
                load = s.publish_load_snapshot(force=True)
                self.assertEqual(load.num_waiting_uncached_tokens, waiting)
                self.assertEqual(s.reports[-1].prefill_lb[3:], (work, live))

            check(140, 260, 5)
            move([cold], queues.queue)
            check(200, 260, 5)
            queues.room_waiters._leave([cached])  # timed out before bootstrap
            check(200, 200, 4)

    def test_incompatible_modes(self):
        for overrides, error in (
            (dict(elastic_ep_backend="mooncake"), "elastic EP"),
            (dict(pp_size=2), "pp-size"),
            (dict(disaggregation_mode="decode"), "PD decode"),
            (dict(enable_pd_role_switch=True), "role switching"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                _controller(**overrides)
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self.assertRaisesRegex(ValueError, "RUST_SERVER"),
        ):
            _controller()
        with (
            envs.SGLANG_USE_MLX.override(True),
            self.assertRaisesRegex(ValueError, "MLX"),
        ):
            _controller()
        with self.assertRaisesRegex(ValueError, "dLLM"):
            _scheduler(dllm_config=object())
        with self.assertRaisesRegex(ValueError, "OCR"):
            _scheduler(uocr_runtime=object())
        with self.assertRaisesRegex(RuntimeError, "snapshot writer"):
            _scheduler(load_snapshot_writer=None)

    def test_disabled_path(self):
        name = "sglang.srt.managers.prefill_tokens_lb"
        self.assertEqual(sys.getsizeof(snapshots.LoadSnapshot()), 336)
        self.assertEqual(
            snapshots.snapshot_encoder.encode(snapshots.LoadSnapshot()), b"\xde\x00\x00"
        )
        with patch.dict(sys.modules):
            sys.modules.pop(name, None)
            for method in (
                "round_robin",
                "follow_bootstrap_room",
                "total_tokens",
                "total_requests",
            ):
                ctl = _controller(method)
                self.assertIs(
                    ctl.refresh_load_budget.__func__,
                    dpc.DataParallelController.refresh_load_budget,
                )
                with get_parallel().override(load_balance_method=method):
                    s = _scheduler()
                    self.assertIs(
                        type(s.request_receiver),
                        request_receiver.SchedulerRequestReceiver,
                    )
                    s.process_batch_result(_batch(FakeReq(), 7), None)
                    self.assertEqual(len(s.reports), 1)
                    self.assertIs(type(s.reports[0]), snapshots.LoadSnapshot)
            with get_parallel().override(num_dp_ranks=1):
                self.assertIs(
                    type(_scheduler().request_receiver),
                    request_receiver.SchedulerRequestReceiver,
                )
            self.assertNotIn(name, sys.modules)

    def test_only_attention_dp_leader_publishes_feedback(self):
        for world_rank in (2, 3):
            with published_topology(
                tp_size=4,
                attn_dp_size=2,
                load_balance_method="prefill_tokens",
                ranks={"world_rank": world_rank, "dp_rank": 1},
            ):
                if world_rank == 2:
                    s = _scheduler()
                    s.publish_load_snapshot(force=True)
                    self.assertEqual(s.reports[0].dp_rank, 1)
                    self.assertEqual(s.reports[0].prefill_lb, (1, 0, 0, 0, 0))
                else:
                    s = _scheduler(load_snapshot_writer=None)
                    self.assertIs(
                        type(s.request_receiver),
                        request_receiver.SchedulerRequestReceiver,
                    )

    def test_snapshot_round_trip(self):
        for zmq_mode, workers in ((False, 1), (True, 1), (True, 8)):
            with (
                self.subTest(zmq=zmq_mode, workers=workers),
                TemporaryDirectory() as directory,
                envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.override(zmq_mode),
                get_context().override_server_args(
                    dp_size=2,
                    load_balance_method="PREFILL_TOKENS",
                    tokenizer_worker_num=workers,
                ),
                patch.object(
                    snapshots, "shm_path_for", return_value=directory + "/loads"
                ),
                ExitStack() as stack,
            ):
                ports = SimpleNamespace(
                    instance_id=directory,
                    load_collector_ipc_name=f"ipc://{directory}/pull",
                )
                callers = [
                    "DataParallelController",
                    "TokenizerManager",
                    "MultiTokenizerRouter",
                ]
                owners = [name for name in callers if snapshots.zmq_reader_owner(name)]
                self.assertEqual(owners, callers[:1] if zmq_mode else [])
                reader, frontend = [
                    stack.enter_context(
                        closing(snapshots.create_load_snapshot_reader(ports, caller))
                    )
                    for caller in callers[:2]
                ]
                ctl = _controller(reader=reader)
                writer = stack.enter_context(
                    closing(snapshots.create_load_snapshot_writer(ports, 2, 0))
                )
                s = _scheduler(load_snapshot_writer=writer)
                ctl.dispatching(_req("a", 100))
                ctl.dispatching(_req("b", 50, pin=0))
                s.request_receiver._count_received(ctl.workers[0][:1])
                s.publish_load_snapshot(force=True)  # skip the intermediate report
                s.request_receiver._count_received(ctl.workers[0][1:])
                move([_prompt(100, 75)], s.waiting_queue)
                deadline = time.monotonic() + 5
                while True:
                    public = s.publish_load_snapshot(force=True)
                    ctl.refresh_load_budget()
                    if ctl.dp_budget.score(0)[:2] == (25, 1):
                        break
                    if time.monotonic() >= deadline:
                        self.fail(
                            "controller did not receive cumulative private feedback"
                        )
                    time.sleep(0.01)

                load = frontend.read(0)
                self.assertIs(type(load), snapshots.LoadSnapshot)
                self.assertEqual(
                    (load.total_received_reqs, load.total_received_tokens), (1, 50)
                )
                self.assertNotIn("prefill_lb", load.to_dict())
                pushed = snapshots.PushedToRanks(2)
                pushed.add([*ctl.workers[0], _req("in transit", 40, 0)])
                tm = SimpleNamespace(
                    load_snapshot_reader=frontend,
                    all_pushed_to_ranks=pushed,
                    unsent_to_ranks=None,
                    auto_create_handle_loop=lambda: None,
                    metrics_collector=None,
                )
                tm.get_loads = partial(TokenizerControlMixin.get_loads, tm)
                with patch.object(v1_loads, "_accelerator_name", return_value=None):
                    result = asyncio.run(v1_loads.get_loads(tokenizer_manager=tm))
                load.num_unreceived_reqs = 1
                load.num_unreceived_uncached_tokens = 30
                self.assertEqual(result["loads"], [load.to_dict()])
                prom = asyncio.run(
                    v1_loads.get_loads(tokenizer_manager=tm, format="prometheus")
                )
                self.assertEqual(
                    prom.body, v1_loads._format_loads_prometheus([load]).body
                )
                self.assertNotIn(b"prefill_lb", prom.body)
                self.assertIs(type(public), snapshots.LoadSnapshot)


if __name__ == "__main__":
    unittest.main()
