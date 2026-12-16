"""PD prefill late binding of the decode engine (SGLANG_ENABLE_PD_LATE_BIND).

The engine holds a prefill request's stream until the scheduler streams its bind
chunk, so every request the engine holds must get one, and only once.
"""

import asyncio
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import late_bind, prefill
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _obj(room=7, host="10.0.0.1"):
    return SimpleNamespace(bootstrap_room=room, bootstrap_host=host)


def _req(rid, *, stream=True):
    req = Req(rid, "", [1, 2, 3, 4], SamplingParams(), stream=stream)
    req.pending_bootstrap = True
    return req


@contextmanager
def _server(*, late_bind_on=True, disaggregation_mode="prefill", optimistic=1):
    with (
        envs.SGLANG_ENABLE_PD_LATE_BIND.override(late_bind_on),
        published_topology(
            disaggregation_mode=disaggregation_mode,
            optimistic_prefill_attempts=optimistic,
        ),
    ):
        yield


async def _outputs(events, n=3):
    for i in range(n):
        events.append(f"produce {i}")
        yield i


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, send_stream="side"):
        self.output_streamer = SimpleNamespace(stream_output=Mock())
        self.streams = []
        self.current_stream = "default"
        self.send_kv = Mock(
            side_effect=lambda req: self.streams.append(self.current_stream)
        )
        self.disagg_prefill_late_bind_send_stream = send_stream

        @contextmanager
        def use_stream(stream):
            self.current_stream = stream
            try:
                yield
            finally:
                self.current_stream = "default"

        self.device_module = SimpleNamespace(stream=use_stream)


def _accumulator(*, force):
    return _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.PREFILL,
        default_stream_interval=4,
        default_force_stream_interval=1,
        force=force,
        build_request_stats=lambda req: None,
        output_sink=OutputSink.DETOKENIZER,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version=None,
    )


class TestPdLateBind(CustomTestCase):
    def test_engine_and_scheduler_read_the_same_resolved_switch(self):
        # Both read the published (resolved) args, so a request the engine
        # holds always gets its bind chunk, also when resolution changed the
        # raw --optimistic-prefill-attempts (PP, HiCache, prefill_complete).
        for late_bind_on, mode, optimistic, expected in (
            (True, "prefill", 1, True),
            (True, "prefill", 0, False),
            (True, "decode", 1, False),
            (False, "prefill", 1, False),
        ):
            with self.subTest(late_bind_on=late_bind_on, mode=mode, opt=optimistic):
                with _server(
                    late_bind_on=late_bind_on,
                    disaggregation_mode=mode,
                    optimistic=optimistic,
                ):
                    self.assertEqual(late_bind.late_binds(), expected)
                    self.assertEqual(late_bind.engine_waits_for_bind(_obj()), expected)

    def test_engine_holds_only_a_request_with_a_decode_peer_to_bind(self):
        with _server():
            for obj in (
                _obj(room=[1, 2], host=["a", "b"]),
                _obj(room=None),
                _obj(host=None),
                _obj(host=FAKE_BOOTSTRAP_HOST),
            ):
                with self.subTest(obj=obj):
                    self.assertFalse(late_bind.engine_waits_for_bind(obj))

    def test_hold_returns_after_the_first_output_and_replays_it(self):
        events = []

        async def held(generator):
            stream = await late_bind.hold_until_first_output(generator)
            events.append("returned")
            return [item async for item in stream]

        self.assertEqual(asyncio.run(held(_outputs(events))), [0, 1, 2])
        self.assertEqual(events, ["produce 0", "returned", "produce 1", "produce 2"])

        async def no_outputs():
            return
            yield

        self.assertEqual(asyncio.run(held(no_outputs())), [])

    def test_maybe_hold_until_bind_serves_callers_that_bypass_the_engine(self):
        # Dynamo's native /generate handler streams from the tokenizer manager
        # directly and publishes the bootstrap info when this returns.
        for late_bind_on, expected in (
            (True, ["produce 0", "returned", "produce 1"]),
            (False, ["returned", "produce 0", "produce 1"]),
        ):
            with self.subTest(late_bind_on=late_bind_on):
                events = []

                async def run():
                    stream = await late_bind.maybe_hold_until_bind(
                        _obj(), _outputs(events, n=2)
                    )
                    events.append("returned")
                    return [item async for item in stream]

                with _server(late_bind_on=late_bind_on):
                    self.assertEqual(asyncio.run(run()), [0, 1])
                self.assertEqual(events, expected)

    def test_bootstrap_queue_decides_late_binding_once_for_the_scheduler(self):
        for late_bind_on, optimistic, expected in (
            (True, 1, True),
            (True, 0, False),
            (False, 1, False),
        ):
            with self.subTest(late_bind_on=late_bind_on, optimistic=optimistic):
                queue = SimpleNamespace(scheduler=_Scheduler(send_stream=None))
                with _server(late_bind_on=late_bind_on, optimistic=optimistic):
                    PrefillBootstrapQueue._init_late_bind(queue)
                self.assertEqual(queue.late_bind_enabled, expected)
                self.assertEqual(queue.scheduler.disagg_prefill_late_bind, expected)

    def test_unified_memory_sends_parked_kv_on_the_schedule_stream(self):
        # Page moves run on the schedule stream, so a side-stream send could
        # read page ids a queued move is about to vacate.
        for unified, expected in ((False, "side"), (True, None)):
            with self.subTest(unified=unified):
                queue = SimpleNamespace(scheduler=_Scheduler(send_stream=None))
                with (
                    _server(),
                    patch.object(prefill.torch.cuda, "is_available", lambda: True),
                    patch.object(prefill.torch.cuda, "Stream", lambda: "side"),
                    patch.object(
                        prefill,
                        "get_memory",
                        lambda: SimpleNamespace(enable_unified_memory=unified),
                    ),
                ):
                    PrefillBootstrapQueue._init_late_bind(queue)
                self.assertTrue(queue.scheduler.disagg_prefill_late_bind)
                self.assertEqual(
                    queue.scheduler.disagg_prefill_late_bind_send_stream, expected
                )

    def test_the_old_switch_name_still_turns_late_binding_on(self):
        # Published cookbook recipes set SGLANG_PD_LATE_BIND.
        with (
            patch.dict(os.environ, {"SGLANG_PD_LATE_BIND": "1"}),
            published_topology(
                disaggregation_mode="prefill", optimistic_prefill_attempts=1
            ),
        ):
            os.environ.pop("SGLANG_ENABLE_PD_LATE_BIND", None)
            self.assertTrue(late_bind.late_binds())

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
        stream.assert_called_once_with([reqs["waiting"]], False, None, force=True)
        # A request that yields and parks again keeps its decode peer.
        scheduler.late_bind_signal([reqs["waiting"]])
        stream.assert_called_once()

    def test_forced_chunk_ignores_stream_interval_and_stop_string_prefixes(self):
        # Held back, the bind chunk would leave the request waiting for its
        # bootstrap until it timed out.
        no_output = _req("no_output")
        stop_prefix = _req("stop_prefix")
        stop_prefix.output_ids = [5]
        stop_prefix.check_match_stop_str_prefix = lambda: True
        for force, expected in ((False, []), (True, ["no_output", "stop_prefix"])):
            with self.subTest(force=force):
                acc = _accumulator(force=force)
                for req in (no_output, stop_prefix):
                    req.send_token_offset = 0
                    acc.accept(req=req)
                self.assertEqual(acc.rids, expected)

    def test_bootstrap_queue_binds_requests_that_may_not_prefill_before_bootstrap(
        self,
    ):
        for late_bind_on in (False, True):
            with self.subTest(late_bind_on=late_bind_on):
                queue = SimpleNamespace(
                    queue=IndexedReqList(ListKind.PD_BOOTSTRAP),
                    room_waiters=IndexedReqList(ListKind.PD_ROOM_WAITERS),
                    pp_size=1,
                    scheduler_stage_metrics=None,
                    late_bind_enabled=late_bind_on,
                    scheduler=SimpleNamespace(
                        attn_cp_cpu_group=None,
                        attn_tp_cpu_group=None,
                        processed_tokens_counter=0,
                        late_bind_signal=Mock(),
                    ),
                    can_prefill_before_bootstrap=lambda req: True,
                    ensure_metadata_buffer=lambda req: True,
                )
                eligible, retracted = _req("eligible"), _req("retracted")
                retracted.is_retracted = True
                for req in (eligible, retracted):
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.Bootstrapping
                    )
                move([eligible, retracted], queue.queue)
                waiting = IndexedReqList(ListKind.WAITING)
                moved = PrefillBootstrapQueue.move_bootstrapped(
                    queue, waiting, polls=[KVPoll.Bootstrapping] * 2
                )

                self.assertEqual(moved, [eligible])
                signal = queue.scheduler.late_bind_signal
                if late_bind_on:
                    signal.assert_called_once_with([retracted])
                else:
                    signal.assert_not_called()

    def test_parked_kv_goes_to_the_side_stream_unless_its_row_was_rebound(self):
        # A rebound row was rewritten on the current stream, so its reads must
        # follow that write there.
        for send_stream, rebound, expected in (
            (None, False, "default"),
            ("side", False, "side"),
            ("side", True, "default"),
        ):
            with self.subTest(send_stream=send_stream, rebound=rebound):
                scheduler = _Scheduler(send_stream)
                req = _req("parked")
                req.kv.cache_protected_len = 4 if rebound else 2
                scheduler._send_parked_kv(req, protected_len=2)
                scheduler.send_kv.assert_called_once_with(req)
                self.assertEqual(scheduler.streams, [expected])


if __name__ == "__main__":
    unittest.main()
