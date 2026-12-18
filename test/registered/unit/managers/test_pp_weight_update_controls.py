"""A pipeline-parallel engine must update weights without a cross-stage hang.

Every PP stage handles the same inputs, relayed from the previous stage. A
weight-update control (the NCCL group init and destroy, the broadcast) waits for
every stage, so a stage must relay it before handling it. Only the first stage
replies, so the stages agree on a weight-update result before replying.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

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
from sglang.srt.managers.scheduler_components.pause_state import (  # noqa: E402
    PauseState,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.model_runner_components import (  # noqa: E402
    weight_updater as runner_weight_updater,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PP_LOOP_SIZE = 2


class _StopLoop(Exception):
    pass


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


def _control(kind):
    return {
        "init": InitWeightsUpdateGroupReqInput(
            master_address="127.0.0.1",
            master_port=1,
            rank_offset=1,
            world_size=3,
            group_name="g",
        ),
        "destroy": DestroyWeightsUpdateGroupReqInput(group_name="g"),
        "update": UpdateWeightsFromDistributedReqInput(
            names=["w"], dtypes=["bfloat16"], shapes=[[1]], group_name="g"
        ),
    }[kind]


def _names(reqs):
    return [type(req).__name__ for req in reqs]


def _stage(events, arrivals, *, is_last_rank=False):
    """A PP stage whose received inputs, handling and relays are recorded in ``events``."""
    stage = Scheduler.__new__(Scheduler)
    stage.pp_loop_size = PP_LOOP_SIZE
    stage.mbs = [None] * PP_LOOP_SIZE
    stage.last_mbs = [None] * PP_LOOP_SIZE
    stage.running_mbs = [_Batch() for _ in range(PP_LOOP_SIZE)]
    stage.mb_metadata = [None] * PP_LOOP_SIZE
    stage.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=is_last_rank)
    stage.pause_state = PauseState()
    stage.uocr_runtime = None
    stage.send_req_work = []
    stage.request_receiver = SimpleNamespace(
        recv_requests=lambda local_reqs=None: arrivals.pop(0)
    )
    stage.metrics_reporter = mock.Mock()
    stage.invariant_checker = mock.Mock()
    stage.init_pp_loop_state = mock.Mock()
    stage.increment_scheduler_iterations = mock.Mock(side_effect=[None, _StopLoop])
    stage.get_next_batch_to_run = lambda running_batch, last_batch: SimpleNamespace(
        running_batch=running_batch, batch_to_run=None
    )
    stage._pp_commit_comm_work = mock.Mock()
    stage._pp_commit_proxy_send_work = mock.Mock()
    stage._pp_commit_send_output_work_and_preprocess_output_tensors = mock.Mock(
        return_value=(None, None, mock.Mock())
    )
    stage._pp_process_batch_result = mock.Mock()

    def handle(reqs):
        if reqs:
            events.append(("handle", _names(reqs)))

    def relay(reqs):
        events.append(("relay", _names(reqs)))
        return []

    stage.process_input_requests = handle
    stage._pp_send_reqs_to_next_stage = relay
    return stage


def _run_one_iteration(stage):
    parallel = SimpleNamespace(
        pp_size=2, pp_rank=1, pp_async_batch_depth=0, attn_tp_rank=0, attn_cp_rank=0
    )
    with (
        mock.patch("sglang.srt.managers.scheduler.get_parallel", return_value=parallel),
        mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_parallel", return_value=parallel
        ),
    ):
        try:
            SchedulerPPMixin.event_loop_pp.__wrapped__(stage)
        except _StopLoop:
            return
    raise AssertionError("the loop must run until intake stops it")


class TestWeightUpdateControlsAreRelayedFirst(CustomTestCase):
    def test_a_cross_stage_control_is_relayed_before_it_is_handled(self):
        for kind in ("init", "destroy", "update"):
            with self.subTest(kind):
                events = []
                control = _control(kind)
                _run_one_iteration(_stage(events, [[control]]))
                self.assertEqual(
                    events,
                    [("relay", _names([control])), ("handle", _names([control]))],
                )

    def test_other_inputs_are_handled_before_they_are_relayed(self):
        """The order upstream: handling may change what the next stage needs."""
        events = []
        _run_one_iteration(_stage(events, [[FlushCacheReqInput()]]))
        self.assertEqual(
            events,
            [("handle", ["FlushCacheReqInput"]), ("relay", ["FlushCacheReqInput"])],
        )

    def test_the_last_stage_handles_without_relaying(self):
        events = []
        _run_one_iteration(_stage(events, [[_control("destroy")]], is_last_rank=True))
        self.assertEqual(events, [("handle", ["DestroyWeightsUpdateGroupReqInput"])])

    def test_a_control_held_behind_a_pause_is_relayed_when_it_is_dispatched(self):
        events = []
        stage = _stage(events, [[]])
        stage.pause_state.take_inputs(
            [PauseGenerationReqInput(mode="retract"), _control("update")],
            stop_at_pause=True,
        )
        _run_one_iteration(stage)
        self.assertEqual(
            events,
            [
                ("relay", []),
                (
                    "handle",
                    ["PauseGenerationReqInput", "UpdateWeightsFromDistributedReqInput"],
                ),
            ],
        )

    def test_a_control_held_while_a_micro_batch_is_in_flight_is_only_relayed(self):
        events = []
        stage = _stage(
            events, [[PauseGenerationReqInput(mode="retract"), _control("init")]]
        )
        stage.mbs = [None, _Batch([_Req("in flight")])]
        _run_one_iteration(stage)
        self.assertEqual(
            events,
            [("relay", ["PauseGenerationReqInput", "InitWeightsUpdateGroupReqInput"])],
        )
        self.assertTrue(stage.pause_state.holds_inputs())


class TestDrainCheck(CustomTestCase):
    def _drained(self, **state):
        stage = SimpleNamespace(
            pause_state=PauseState(),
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
        holding = PauseState()
        holding.take_inputs([PauseGenerationReqInput()], stop_at_pause=True)
        cases = {
            "held pause": {"pause_state": holding},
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
