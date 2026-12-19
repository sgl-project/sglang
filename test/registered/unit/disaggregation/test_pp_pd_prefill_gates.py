"""SGLANG_PP_PD_SEND_ON_TRANSFER_INFO and SGLANG_PP_PD_EARLY_RELAY: how the PP PD
prefill loop resolves them, and where a PP stage builds a parked request's last send."""

import logging
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_LOGGER = "sglang.srt.managers.scheduler_pp_mixin"


@pytest.fixture(autouse=True)
def _context():
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()


def _policy(policy):
    return get_context().override_server_args(
        disaggregation_decode_allocation_policy=policy,
        disaggregation_transfer_backend="mooncake",
    )


def _stage(pp_rank=0):
    """The loop's view of one stage: its PP group and its decision fields."""
    stage = SimpleNamespace(
        pp_group=SimpleNamespace(cpu_group=object(), is_first_rank=pp_rank == 0),
        disagg_pp_send_on_transfer_info=False,
    )
    stage.resolve = MethodType(SchedulerPPMixin._pp_pd_resolve_prefill_gates, stage)
    return stage


def _resolve(stage, peer_votes):
    """Resolve on ``stage`` (PP rank 0) while the later stages vote ``peer_votes``."""

    def all_gather_object(votes, mine, group):
        votes[:] = [mine, *peer_votes]

    with get_parallel().override(
        pp_size=1 + len(peer_votes), attn_tp_rank=0, attn_cp_rank=0
    ), patch("torch.distributed.all_gather_object", side_effect=all_gather_object):
        return stage.resolve()


@pytest.mark.parametrize("send", [False, True])
@pytest.mark.parametrize("relay", [False, True])
def test_gates_engage_when_every_stage_asks(send, relay, caplog):
    stage = _stage()
    with _policy("just_in_time"), envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(
        send
    ), envs.SGLANG_PP_PD_EARLY_RELAY.override(relay), caplog.at_level(
        logging.INFO, logger=_LOGGER
    ):
        relay_on = _resolve(stage, [(send, None, relay)] * 3)
    assert relay_on is relay
    assert stage.disagg_pp_send_on_transfer_info is send
    lines = [r.getMessage() for r in caplog.records]
    assert any(
        "SGLANG_PP_PD_SEND_ON_TRANSFER_INFO engaged" in line for line in lines
    ) is send
    assert any("SGLANG_PP_PD_EARLY_RELAY engaged" in line for line in lines) is relay
    assert not any("inactive" in line for line in lines)


def test_send_gate_needs_deferred_decode_allocation(caplog):
    stage = _stage()
    with _policy("early"), envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(
        True
    ), caplog.at_level(logging.INFO, logger=_LOGGER):
        _resolve(stage, [(True, None, False)])
    assert stage.disagg_pp_send_on_transfer_info is False
    [line] = [r.getMessage() for r in caplog.records]
    assert "set but inactive" in line and "stage 0: needs" in line
    assert "just_in_time" in line


def test_a_stage_without_the_gate_keeps_every_stage_off(caplog):
    stage = _stage()
    with _policy("just_in_time"), envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(
        True
    ), envs.SGLANG_PP_PD_EARLY_RELAY.override(True), caplog.at_level(
        logging.INFO, logger=_LOGGER
    ):
        relay_on = _resolve(stage, [(True, None, True), (False, None, False)])
    assert stage.disagg_pp_send_on_transfer_info is False
    assert relay_on is False
    lines = [r.getMessage() for r in caplog.records]
    assert any("stage 2: not set" in line for line in lines)
    assert any("EARLY_RELAY set but inactive (not set on stages [2])" in line for line in lines)


def test_a_peer_blocker_keeps_every_stage_off():
    stage = _stage()
    with _policy("just_in_time"), envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(
        True
    ):
        _resolve(stage, [(True, "needs the mooncake transfer backend", False)])
    assert stage.disagg_pp_send_on_transfer_info is False


def test_later_stages_resolve_alike_but_stay_quiet(caplog):
    stage = _stage(pp_rank=1)
    with _policy("just_in_time"), envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(
        True
    ), caplog.at_level(logging.INFO, logger=_LOGGER):
        _resolve(stage, [(True, None, False)])
    assert stage.disagg_pp_send_on_transfer_info is True
    assert caplog.records == []


def _parked_result_scheduler(steps, pp_send):
    """A prefill scheduler finishing one parked request whose step carries an
    auxiliary output, recording the order of its sends."""
    host_output = SimpleNamespace(tensor=torch.tensor([1.0]))
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([7]),
        next_draft_input=None,
        copy_done=SimpleNamespace(synchronize=Mock()),
        auxiliary_host_output=host_output,
    )
    sender = SimpleNamespace(
        signal_decode_readiness=steps.signal_decode_readiness,
        _next_send_wait_event=None,
    )
    req = FakeReq(
        rid="parked",
        output_ids=[],
        finished_len=None,
        to_finish=None,
        finished_reason=None,
        discard_output_reason=None,
        pending_bootstrap=True,
        bootstrap_host="decode",
        sampling_params=SimpleNamespace(max_new_tokens=1),
        return_logprob=False,
        return_sampling_mask=False,
        grammar=None,
        disagg_kv_sender=sender,
        time_stats=MagicMock(),
    )
    batch = SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
        is_prefill_only=False,
    )
    processor = SimpleNamespace(
        move_logprobs_to_cpu=Mock(),
        consume_auxiliary_output=steps.consume_auxiliary_output,
        snapshot_auxiliary_output_starts=Mock(
            side_effect=SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts
        ),
        _maybe_collect_customized_info=Mock(),
    )
    wait_event = object()
    built_with = []

    def send_on_transfer_info(r):
        built_with.append(r.disagg_kv_sender._next_send_wait_event)
        r.kv_sent_on_transfer_info = True
        steps.send_kv_on_transfer_info(r)

    scheduler = SimpleNamespace(
        batch_result_processor=processor,
        spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
        tree_cache=object(),
        disagg_prefill_transfer_queue=IndexedReqList(ListKind.PD_SENDING),
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        checkpoint_disagg_prefill=Mock(),
        disagg_prefill_early_send_on=False,
        disagg_prefill_result_wait_event=wait_event,
        disagg_prefill_bootstrap_queue=SimpleNamespace(readiness_pacer=None),
        disagg_pp_send_on_transfer_info=pp_send,
        disagg_pp_parked_sends_built=0,
        send_kv=steps.send_kv,
        send_kv_on_transfer_info=Mock(side_effect=send_on_transfer_info),
        metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
        maybe_send_health_check_signal=Mock(),
        disaggregation_mode=DisaggregationMode.PREFILL,
        transfer_backend=TransferBackend.MOONCAKE,
    )
    scheduler._can_send_kv_on_transfer_info = MethodType(
        SchedulerDisaggregationPrefillMixin._can_send_kv_on_transfer_info, scheduler
    )
    move([req], scheduler.prefill_launched_reqs)
    return scheduler, batch, result, req, host_output, wait_event, built_with


def test_pp_builds_a_parked_send_after_the_aux_row_with_the_wait_event():
    steps = Mock()
    with _policy("just_in_time"), get_parallel().override(pp_size=2):
        scheduler, batch, result, req, host_output, wait_event, built_with = (
            _parked_result_scheduler(steps, pp_send=True)
        )
        SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
            scheduler, batch, result
        )
    assert steps.mock_calls == [
        call.signal_decode_readiness(),
        call.consume_auxiliary_output(batch, host_output, [0]),
        call.send_kv_on_transfer_info(req),
    ]
    # The send waits for the forward its row may have been rebound to.
    assert built_with == [wait_event]
    assert req.pending_bootstrap and req.kv_sent_on_transfer_info
    assert scheduler.disagg_pp_parked_sends_built == 1
    assert list(scheduler.disagg_prefill_transfer_queue) == [req]


def test_pp_without_the_gate_builds_no_parked_send():
    steps = Mock()
    with _policy("just_in_time"), get_parallel().override(pp_size=2):
        scheduler, batch, result, req, host_output, _, built_with = (
            _parked_result_scheduler(steps, pp_send=False)
        )
        SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
            scheduler, batch, result
        )
    assert steps.mock_calls == [
        call.signal_decode_readiness(),
        call.consume_auxiliary_output(batch, host_output, [0]),
    ]
    assert built_with == []
    assert req.pending_bootstrap and not req.kv_sent_on_transfer_info
    assert scheduler.disagg_pp_parked_sends_built == 0


def test_pp_size_1_keeps_building_the_parked_send_in_place():
    steps = Mock()
    with _policy("just_in_time"):
        scheduler, batch, result, req, host_output, _, built_with = (
            _parked_result_scheduler(steps, pp_send=False)
        )
        SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
            scheduler, batch, result
        )
    assert steps.mock_calls == [
        call.send_kv_on_transfer_info(req),
        call.signal_decode_readiness(),
        call.consume_auxiliary_output(batch, host_output, [0]),
    ]
    assert built_with == [None]
    assert scheduler.disagg_pp_parked_sends_built == 0


def test_the_prefill_loop_keeps_running_under_dynamic_grad_mode():
    """The gate helpers sit next to the loop; the loop, like the other PP loops,
    still runs under DynamicGradMode, and the helpers do not."""
    for loop in ("event_loop_pp", "event_loop_pp_disagg_decode"):
        assert hasattr(getattr(SchedulerPPMixin, loop), "__wrapped__"), loop
    assert hasattr(SchedulerPPMixin.event_loop_pp_disagg_prefill, "__wrapped__")
    assert not hasattr(SchedulerPPMixin._pp_pd_resolve_prefill_gates, "__wrapped__")
