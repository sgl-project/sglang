"""Reserve raw inputs until scheduler intake, then charge only remaining prefill work."""

import unittest
from array import array
from types import SimpleNamespace as NS
from unittest.mock import patch

import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import data_parallel_controller as dpc
from sglang.srt.managers import io_struct as io
from sglang.srt.managers import prefill_tokens_lb as lb
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.inflight_steps import InflightStep
from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _req(rid, n=1, pin=None):
    return io.TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=array("i", [1]) * n,
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        routed_dp_rank=pin,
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
        self.append(obj.rid)


def _controller():
    ports = NS(scheduler_input_ipc_name="", tokenizer_ipc_name="")
    with (
        get_context().override_server_args(
            dp_size=2, load_balance_method="prefill_tokens"
        ) as args,
        patch.object(dpc.zmq, "Context"),
        patch.object(dpc, "get_zmq_socket"),
        patch.object(dpc, "create_load_snapshot_reader"),
        patch.object(dpc.DataParallelController, "launch_dp_schedulers"),
    ):
        ctl = dpc.DataParallelController(args, ports, None)
    ctl.workers = [_Worker(), _Worker()]
    return ctl


def _report(seq, reqs, tokens, work=0, live=0):
    return lb.PrefillLoadSnapshot(dp_rank=0, prefill_lb=(seq, reqs, tokens, work, live))


class TestPrefillRouting(CustomTestCase):
    def test_token_then_request_then_rotating_tie(self):
        ctl = _controller()
        send = ctl.dispatching
        send(_req("first", 10))
        ctl.dp_budget.update_budget([_report(1, 1, 10)])
        send(_req("tie", 3))  # Both idle, cursor favors rank 1.
        for rid in "abc":
            send(_req(rid, pin=0))
        send(_req("fewer"))  # Equal tokens, rank 1 has fewer requests.
        send(_req("shorter"))  # Rank 0 has more requests but fewer tokens.
        self.assertEqual(ctl.workers[0], ["first", "a", "b", "c", "shorter"])
        self.assertEqual(ctl.workers[1], ["tie", "fewer"])

    def test_only_intake_retires_dispatches(self):
        ctl = _controller()

        def check(report, expected):
            ctl.dp_budget.update_budget([report])
            self.assertEqual(ctl.dp_budget.score(0)[:2], expected)

        ctl.dispatching(_req("first", 10))
        ctl.dispatching(_req("second", 5, pin=0))
        check(_report(1, 0, 0), (15, 2))  # Idle while both are in transit.
        check(_report(3, 1, 10, work=2, live=1), (7, 2))

        future = _report(8, 3, 22)
        for report in (
            _report(3, 1, 10),  # Duplicate sequence.
            _report(2, 1, 10),  # Out of order.
            _report(4, 0, 10),  # Request count regressed.
            _report(5, 1, 9),  # Token count regressed.
            _report(6, 2, 16),  # More tokens than sent.
            _report(7, 3, 15),  # More requests than sent.
            future,
        ):
            check(report, (7, 2))
        ctl.dispatching(_req("third", 7, pin=0))
        check(future, (14, 3))  # Still invalid after sending the third request.
        check(_report(9, 3, 22), (0, 0))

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
        ctl.update_active_ranks(io.ActiveRanksOutput(status=[True, False]))
        with self.assertRaises(dpc.DPRoutingUnavailable):
            ctl.dispatching(_req("none"))
        for rank in range(2):
            self.assertEqual(ctl.dp_budget.score(rank)[:2], (0, 0))


class TestPrefillFeedback(CustomTestCase):
    def test_chunk_tail_and_distinct_live_rows(self):
        req = NS(seqlen=8192, prefix_len=2048, kv=NS(kv_allocated_len=4096))
        load = LoadSnapshot(num_waiting_uncached_tokens=6144)
        queues = {ListKind.CHUNKED: [req]}
        scheduler = NS(chunked_req=req, inflight_steps=[], request_lists=lambda: queues)
        self.assertEqual(lb._outstanding(scheduler, load, None), (4096, 1))

        def batch(mode, tokens, replay=0):
            stats = PrefillStats(tokens, 0, 0, None, 1, log_replay_tokens=replay)
            return ScheduleBatch(reqs=[req], forward_mode=mode, prefill_stats=stats)

        for mode in (ForwardMode.DECODE, ForwardMode.IDLE):
            self.assertEqual(lb._step_tokens(batch(mode, 17)), 0)
        mixed = batch(ForwardMode.MIXED, 9, replay=2)
        mixed.extend_num_tokens = 39  # Includes decode rows.
        scheduler.inflight_steps = [InflightStep(mixed, None)]
        popped = batch(ForwardMode.EXTEND, 2048)
        self.assertEqual(
            lb._outstanding(scheduler, load, popped), (4096 + 2048 + 11, 1)
        )

    def test_pd_room_waiters_and_cache_credits(self):
        cold = NS(seqlen=40, num_matched_prefix_tokens=0, cache_request_handle=None)
        cached = NS(seqlen=100, num_matched_prefix_tokens=20, cache_request_handle=1)
        scheduler = NS(
            chunked_req=None,
            inflight_steps=[],
            load_inquirer=NS(get_waiting_storage_span={1: (10, 40)}.get),
            request_lists=lambda: {
                ListKind.PD_ROOM_WAITERS: [cold, cached],
                ListKind.PD_SENDING: [NS()],
                ListKind.DEFERRED: [NS(), NS()],
            },
        )
        load = LoadSnapshot(recent_cache_hit_rate=0.25)
        # The cold waiter gets the hit-rate estimate, the cached one skips [0, 40).
        self.assertEqual(lb._outstanding(scheduler, load, None), (90, 3))


if __name__ == "__main__":
    unittest.main()
