"""A pipeline-parallel engine must pause and update weights without a cross-stage hang.

Every PP stage handles the same inputs, relayed from the previous stage. A
weight-update control (the NCCL group init and destroy, the broadcast) waits for
every stage, so a stage must relay it before handling it. A pause must wait
until no micro-batch is in flight: a stage that stops scheduling while the next
stage still waits for its micro-batch output hangs both. Only the first stage
replies, so the stages agree on a weight-update result before replying.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler_pp_mixin  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    DestroyWeightsUpdateGroupReqInput,
    FlushCacheReqInput,
    InitWeightsUpdateGroupReqInput,
    PauseGenerationReqInput,
    UpdateWeightsFromDistributedReqInput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components import (  # noqa: E402
    weight_updater as scheduler_weight_updater,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.model_runner_components import (  # noqa: E402
    weight_updater as runner_weight_updater,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PP_LOOP_SIZE = 2


class _Req:
    def __init__(self, rid, finished=False):
        self.rid, self._finished = rid, finished
        self.kv = SimpleNamespace(req_pool_idx=None)

    def finished(self):
        return self._finished


class _Batch:
    def __init__(self, reqs=()):
        self.reqs = list(reqs)

    def is_empty(self):
        return not self.reqs


def _stage(events, *, is_last_rank=False):
    """A SchedulerPPMixin stage with its loop state and I/O recorded in ``events``."""
    stage = SchedulerPPMixin()
    stage.pp_loop_size = PP_LOOP_SIZE
    stage._pp_deferred_requests = []
    stage.mbs = [None] * PP_LOOP_SIZE
    stage.running_mbs = [_Batch() for _ in range(PP_LOOP_SIZE)]
    stage.last_mbs = [None] * PP_LOOP_SIZE
    stage.mb_metadata = [None] * PP_LOOP_SIZE
    stage.last_rank_comm_queue = []
    stage.pp_outputs = None
    stage.chunked_req = None
    stage.send_req_work = stage.send_proxy_work = stage.send_output_work = []
    stage.world_group = SimpleNamespace(cpu_group="world-cpu")
    stage.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
    stage._pp_commit_comm_work = lambda work: None
    stage.process_input_requests = lambda reqs: events.append(
        ("handle", [type(r).__name__ for r in reqs])
    )

    def send(reqs, async_send):
        events.append(("relay", [type(r).__name__ for r in reqs]))
        return []

    def pause_generation(req):
        events.append(("pause", req.mode, [r.rid for r in stage.running_batch.reqs]))

    stage._pp_send_pyobj_to_next_stage = send
    stage.pause_generation = pause_generation
    return stage


def _tick(stage, times=1):
    for _ in range(times):
        stage._pp_finish_pause()


class TestWeightUpdateControlsAreRelayedFirst(CustomTestCase):
    def test_a_cross_stage_control_is_relayed_before_it_is_handled(self):
        controls = [
            InitWeightsUpdateGroupReqInput(
                master_address="127.0.0.1",
                master_port=1,
                rank_offset=1,
                world_size=3,
                group_name="g",
            ),
            DestroyWeightsUpdateGroupReqInput(group_name="g"),
            UpdateWeightsFromDistributedReqInput(
                names=["w"], dtypes=["bfloat16"], shapes=[[1]], group_name="g"
            ),
        ]
        for control in controls:
            with self.subTest(control=type(control).__name__):
                events = []
                _stage(events)._pp_process_input_requests([control])
                self.assertEqual(
                    [kind for kind, *_ in events], ["relay", "handle"], events
                )

    def test_other_inputs_are_handled_before_they_are_relayed(self):
        """The order upstream: handling may change what the next stage needs."""
        events = []
        _stage(events)._pp_process_input_requests([FlushCacheReqInput()])
        self.assertEqual([kind for kind, *_ in events], ["handle", "relay"])

    def test_the_last_stage_handles_without_relaying(self):
        events = []
        _stage(events, is_last_rank=True)._pp_process_input_requests(
            [DestroyWeightsUpdateGroupReqInput(group_name="g")]
        )
        self.assertEqual([kind for kind, *_ in events], ["handle"])


class TestPauseWaitsForTheMicroBatchesInFlight(CustomTestCase):
    def setUp(self):
        barrier = mock.patch.object(
            scheduler_pp_mixin.torch.distributed,
            "barrier",
            side_effect=lambda group: self.events.append(("barrier", group)),
        )
        barrier.start()
        self.addCleanup(barrier.stop)
        self.events = []

    def test_a_pause_and_the_inputs_after_it_wait_for_two_loops(self):
        stage = _stage(self.events)
        flush, pause, destroy = (
            FlushCacheReqInput(),
            PauseGenerationReqInput(mode="in_place"),
            DestroyWeightsUpdateGroupReqInput(group_name="g"),
        )

        stage._pp_dispatch_input_requests([flush, pause, destroy])
        self.assertEqual(self.events, [("handle", ["FlushCacheReqInput"])])
        self.assertIs(stage._pp_pause_request, pause)

        # An input received while the pause waits queues behind it.
        stage._pp_dispatch_input_requests([FlushCacheReqInput()])
        _tick(stage, 2 * PP_LOOP_SIZE - 1)
        self.assertEqual(len(self.events), 1, "the pause ran before the stages drained")

        stage.running_batch = _Batch()
        _tick(stage)
        self.assertEqual(
            self.events[1:],
            [
                ("barrier", "world-cpu"),
                ("pause", "in_place", []),
                (
                    "handle",
                    ["DestroyWeightsUpdateGroupReqInput", "FlushCacheReqInput"],
                ),
            ],
        )
        self.assertIsNone(stage._pp_pause_request)

    def test_a_retract_pause_retracts_every_micro_batch(self):
        """pause_generation retracts running_batch only; the PP stage holds a
        running batch per micro-batch, plus the last results and a chunked prefill."""
        stage = _stage(self.events)
        shared, done = _Req("shared"), _Req("done", finished=True)
        stage.running_mbs = [_Batch([shared, _Req("a")]), _Batch([done])]
        stage.last_mbs = [_Batch([shared, _Req("b")]), None]
        stage.chunked_req = _Req("chunked")

        stage._pp_dispatch_input_requests([PauseGenerationReqInput(mode="retract")])
        _tick(stage, 2 * PP_LOOP_SIZE)

        pauses = [event for event in self.events if event[0] == "pause"]
        self.assertEqual(
            pauses, [("pause", "retract", ["shared", "a", "b", "chunked"])]
        )
        self.assertTrue(all(batch.is_empty() for batch in stage.running_mbs))
        self.assertEqual(stage.last_mbs, [None] * PP_LOOP_SIZE)


class TestDrainCheck(CustomTestCase):
    def _drained(self, **state):
        stage = SimpleNamespace(
            _pp_pause_request=None,
            pp_outputs=None,
            last_rank_comm_queue=[],
            last_mbs=[None] * PP_LOOP_SIZE,
            running_mbs=[_Batch()],
            mbs=[None],
        )
        for name, value in state.items():
            setattr(stage, name, value)
        with mock.patch(
            "sglang.srt.managers.scheduler.get_parallel",
            return_value=SimpleNamespace(pp_size=2),
        ):
            return Scheduler._pp_microbatches_drained(stage)

    def test_an_idle_engine_is_drained(self):
        self.assertTrue(self._drained())

    def test_work_in_flight_is_not_drained(self):
        held = _Req("held")
        held.kv.req_pool_idx = 3
        cases = {
            "pending pause": {"_pp_pause_request": PauseGenerationReqInput()},
            "outputs to relay": {"pp_outputs": object()},
            "outputs to send": {"last_rank_comm_queue": [object()]},
            "finished prefill holding KV": {"last_mbs": [_Batch([held]), None]},
        }
        for name, state in cases.items():
            with self.subTest(name):
                self.assertFalse(self._drained(**state))


class TestStagesAgreeOnTheResult(CustomTestCase):
    def _agree(self, results, pp_size=2):
        def all_gather_object(out, value, group):
            out[:] = results

        with (
            mock.patch.object(
                scheduler_weight_updater,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=pp_size),
            ),
            mock.patch.object(
                scheduler_weight_updater,
                "get_world_group",
                return_value=SimpleNamespace(cpu_group="world-cpu"),
            ),
            mock.patch.object(
                scheduler_weight_updater.torch.distributed,
                "get_world_size",
                return_value=len(results),
            ),
            mock.patch.object(
                scheduler_weight_updater.torch.distributed,
                "all_gather_object",
                side_effect=all_gather_object,
            ),
        ):
            manager = scheduler_weight_updater.SchedulerWeightUpdaterManager.__new__(
                scheduler_weight_updater.SchedulerWeightUpdaterManager
            )
            return manager._pp_weight_update_result(*results[0])

    def test_a_failure_on_a_later_stage_fails_the_first(self):
        ok, message = self._agree([(True, "ok"), (False, "out of memory")])
        self.assertFalse(ok)
        self.assertEqual(message, "rank 1: out of memory")

    def test_every_stage_succeeding_keeps_the_message(self):
        self.assertEqual(self._agree([(True, "ok"), (True, "ok")]), (True, "ok"))

    def test_without_pp_nothing_is_exchanged(self):
        self.assertEqual(self._agree([(False, "x")], pp_size=1), (False, "x"))


class TestUpdateGroupRanks(CustomTestCase):
    def test_each_stage_takes_its_own_ranks(self):
        """Ranks past the trainer's: stage-major, then TP, so no two GPUs share one."""
        ranks = []
        for pp_rank in range(2):
            for tp_rank in range(2):
                updater = runner_weight_updater.WeightUpdater.__new__(
                    runner_weight_updater.WeightUpdater
                )
                # A frozen dataclass: set its fields as its __init__ would.
                object.__setattr__(updater, "tp_rank", tp_rank)
                object.__setattr__(updater, "_model_update_group", {})
                parallel = SimpleNamespace(pp_rank=pp_rank, tp_size=2)
                with (
                    mock.patch.object(
                        runner_weight_updater, "get_parallel", return_value=parallel
                    ),
                    mock.patch.object(
                        runner_weight_updater.torch.distributed,
                        "is_initialized",
                        return_value=True,
                    ),
                    mock.patch.object(
                        runner_weight_updater,
                        "init_custom_process_group",
                        side_effect=lambda **kwargs: ranks.append(kwargs["rank"]),
                    ),
                ):
                    updater.init_weights_update_group("127.0.0.1", 1, 1, 5, "g")
        self.assertEqual(ranks, [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
