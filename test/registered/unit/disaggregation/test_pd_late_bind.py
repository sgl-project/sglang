"""PD prefill late binding of the decode engine (SGLANG_PD_LATE_BIND).

The engine holds a prefill request's stream until the scheduler streams its bind
chunk, so every request the engine holds must get one, and only once.
"""

import asyncio
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.disaggregation import late_bind
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _server_args(**overrides):
    fields = dict(disaggregation_mode="prefill", optimistic_prefill_attempts=1)
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _obj(room=7, host="10.0.0.1"):
    return SimpleNamespace(bootstrap_room=room, bootstrap_host=host)


def _req(rid, *, stream=True):
    req = Req(rid, "", [1, 2, 3, 4], SamplingParams(), stream=stream)
    req.pending_bootstrap = True
    return req


@contextmanager
def _prefill_server(*, late_bind_on, optimistic_prefill_attempts=1):
    with (
        envs.SGLANG_PD_LATE_BIND.override(late_bind_on),
        published_topology(
            disaggregation_mode="prefill",
            optimistic_prefill_attempts=optimistic_prefill_attempts,
        ),
    ):
        yield


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.output_streamer = SimpleNamespace(stream_output=Mock())
        self.streams = []
        self.current_stream = "default"
        self.send_kv = Mock(
            side_effect=lambda req: self.streams.append(self.current_stream)
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            late_bind_send_stream="side"
        )

        @contextmanager
        def use_stream(stream):
            self.current_stream = stream
            try:
                yield
            finally:
                self.current_stream = "default"

        self.device_module = SimpleNamespace(stream=use_stream)


class TestPdLateBind(CustomTestCase):
    def test_engine_holds_only_a_streamed_request_with_a_decode_peer_to_bind(self):
        with envs.SGLANG_PD_LATE_BIND.override(True):
            self.assertTrue(
                late_bind.engine_waits_for_bind(server_args=_server_args(), obj=_obj())
            )
            for server_args, obj in (
                # Without optimistic prefill the request would wait for its own
                # bootstrap, which waits for the hold.
                (_server_args(optimistic_prefill_attempts=0), _obj()),
                (_server_args(disaggregation_mode="decode"), _obj()),
                (_server_args(), _obj(room=[1, 2], host=["a", "b"])),
                (_server_args(), _obj(room=None)),
                (_server_args(), _obj(host=None)),
                (_server_args(), _obj(host=FAKE_BOOTSTRAP_HOST)),
            ):
                with self.subTest(server_args=server_args, obj=obj):
                    self.assertFalse(
                        late_bind.engine_waits_for_bind(
                            server_args=server_args, obj=obj
                        )
                    )
        self.assertFalse(
            late_bind.engine_waits_for_bind(server_args=_server_args(), obj=_obj())
        )

    def test_hold_returns_after_the_first_output_and_replays_it(self):
        events = []

        async def outputs():
            for i in range(3):
                events.append(f"produce {i}")
                yield i

        async def held(generator):
            stream = await late_bind.hold_until_first_output(generator)
            events.append("returned")
            return [item async for item in stream]

        self.assertEqual(asyncio.run(held(outputs())), [0, 1, 2])
        self.assertEqual(events, ["produce 0", "returned", "produce 1", "produce 2"])

        async def no_outputs():
            return
            yield

        self.assertEqual(asyncio.run(held(no_outputs())), [])

    def test_bind_chunk_goes_out_once_per_request_waiting_for_its_decode_peer(self):
        scheduler = _Scheduler()
        reqs = {
            rid: _req(rid, stream=rid != "not_streamed")
            for rid in ("waiting", "bootstrapped", "not_streamed", "done", "aborted")
        }
        reqs["bootstrapped"].pending_bootstrap = False
        reqs["done"].finished_reason = FINISH_LENGTH(length=0)
        reqs["aborted"].finished_reason = FINISH_ABORT()
        stream = scheduler.output_streamer.stream_output

        scheduler.late_bind_signal(list(reqs.values()))
        stream.assert_called_once_with([reqs["waiting"]], False, None)
        # A request that yields and parks again keeps its decode peer.
        scheduler.late_bind_signal([reqs["waiting"]])
        stream.assert_called_once()

    def test_bootstrap_queue_binds_requests_that_may_not_prefill_before_bootstrap(
        self,
    ):
        for late_bind_on in (False, True):
            with self.subTest(late_bind_on=late_bind_on):
                queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
                queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
                queue.room_waiters = IndexedReqList(ListKind.PD_ROOM_WAITERS)
                queue.pp_size = 1
                queue.scheduler_stage_metrics = None
                queue.scheduler = SimpleNamespace(
                    attn_cp_cpu_group=None,
                    attn_tp_cpu_group=None,
                    processed_tokens_counter=0,
                    late_bind_signal=Mock(),
                )
                eligible, retracted = _req("eligible"), _req("retracted")
                retracted.is_retracted = True
                eligible.metadata_buffer_index = 0
                for req in (eligible, retracted):
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.Bootstrapping
                    )
                move([eligible, retracted], queue.queue)
                queue.can_prefill_before_bootstrap = lambda req: True
                waiting = IndexedReqList(ListKind.WAITING)
                with _prefill_server(late_bind_on=late_bind_on):
                    moved = queue.move_bootstrapped(
                        waiting, polls=[KVPoll.Bootstrapping] * 2
                    )

                self.assertEqual(moved, [eligible])
                signal = queue.scheduler.late_bind_signal
                if late_bind_on:
                    signal.assert_called_once_with([retracted])
                else:
                    signal.assert_not_called()

    def test_parked_kv_is_sent_from_the_side_stream_only_under_late_binding(self):
        for late_bind_on, optimistic, expected in (
            (False, 1, "default"),
            (True, 0, "default"),
            (True, 1, "side"),
        ):
            with self.subTest(late_bind_on=late_bind_on, optimistic=optimistic):
                scheduler = _Scheduler()
                req = _req("parked")
                with _prefill_server(
                    late_bind_on=late_bind_on,
                    optimistic_prefill_attempts=optimistic,
                ):
                    scheduler._send_parked_kv(req)
                scheduler.send_kv.assert_called_once_with(req)
                self.assertEqual(scheduler.streams, [expected])


if __name__ == "__main__":
    unittest.main()
