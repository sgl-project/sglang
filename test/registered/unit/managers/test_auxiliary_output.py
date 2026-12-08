from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, call

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskOutput,
    SamplingMaskStatus,
)
from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.srt.managers.utils import GenerationBatchResult, get_logprob_from_pp_outputs
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.frozen_kv_mtp_info import FrozenKVMTPDraftInput
from sglang.srt.speculative.spec_info import (
    SpecInput,
    SpecInputType,
    SpeculativeAlgorithm,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@dataclass
class HostOutput:
    values: torch.Tensor
    consumed: object = None

    def consume(self, batch, commits):
        self.consumed = (batch, commits)


class DeviceOutput:
    def __init__(self, values: torch.Tensor):
        self.values = values
        self.copy_count = 0

    def copy_to_host(self, copy_tensor):
        self.copy_count += 1
        return HostOutput(copy_tensor(self.values))

    def to_pp_tensors(self):
        return {"values": self.values}


class HostOnlyDeviceOutput:
    def __init__(self, values: torch.Tensor):
        self.values = values

    def copy_to_host(self, copy_tensor):
        return HostOutput(copy_tensor(self.values))


class Observer:
    def __init__(self):
        self.received_tensors = None

    def from_pp_tensors(self, tensors):
        self.received_tensors = tensors
        return DeviceOutput(tensors["values"])


class CopyDone:
    def __init__(self):
        self.record_count = 0

    def record(self):
        self.record_count += 1


def setup_function(_):
    # The code under test reads its config from the bags.
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test")


def teardown_function(_):
    reset_context()


def test_pipeline_sampling_mask_round_trip_without_logprobs():
    sampling_output = SamplingMaskOutput(
        token_ids=torch.tensor([[3, 5]], dtype=torch.int32),
        lengths=torch.tensor([2], dtype=torch.int32),
        selected_logprobs=torch.tensor([-0.5]),
        support_logprobs=torch.tensor([[-0.5, -1.0]]),
        statuses=torch.tensor([SamplingMaskStatus.OK], dtype=torch.int32),
    )
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None, sampling_mask_output=sampling_output
        ),
        next_token_ids=torch.tensor([3]),
    )
    payload = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, SimpleNamespace(return_logprob=False)
    )
    output, _, _ = get_logprob_from_pp_outputs(PPProxyTensors(payload))
    for name in (
        "token_ids",
        "lengths",
        "selected_logprobs",
        "support_logprobs",
        "statuses",
    ):
        torch.testing.assert_close(
            getattr(output.sampling_mask_output, name), getattr(sampling_output, name)
        )


def test_auxiliary_host_outputs_are_owned_by_each_generation_result():
    logits_output = LogitsProcessorOutput(next_token_logits=None)
    first_device = DeviceOutput(torch.tensor([1.0]))
    logits_output.auxiliary_device_output = first_device
    first = GenerationBatchResult(
        logits_output=logits_output,
        next_token_ids=torch.tensor([1]),
        copy_done=CopyDone(),
    )
    first.copy_to_cpu(return_logprob=False)

    second_device = DeviceOutput(torch.tensor([2.0]))
    logits_output.auxiliary_device_output = second_device
    second = GenerationBatchResult(
        logits_output=logits_output,
        next_token_ids=torch.tensor([2]),
        copy_done=CopyDone(),
    )
    second.copy_to_cpu(return_logprob=False)

    assert first.auxiliary_host_output.values.tolist() == [1.0]
    assert second.auxiliary_host_output.values.tolist() == [2.0]
    assert first_device.copy_count == second_device.copy_count == 1


@pytest.mark.parametrize(
    "with_auxiliary_output, bootstrap_host, send_follows_consumption",
    [
        (True, "decode-host", True),
        # A request prefill answers by itself: no decode reads its row, and
        # the consumer's additions are for its client, not for the row.
        (True, None, False),
        (False, "decode-host", False),
    ],
)
def test_disaggregated_prefill_consumes_auxiliary_output_after_commit(
    with_auxiliary_output, bootstrap_host, send_follows_consumption
):
    host_output = HostOutput(torch.tensor([1.0])) if with_auxiliary_output else None
    copy_done = SimpleNamespace(synchronize=Mock())
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([7]),
        next_draft_input=None,
        copy_done=copy_done,
        auxiliary_host_output=host_output,
    )
    req = FakeReq(
        output_ids=[],
        finished_len=None,
        to_finish=None,
        finished_reason=None,
        discard_output_reason=None,
        pending_bootstrap=False,
        bootstrap_host=bootstrap_host,
        sampling_params=SimpleNamespace(max_new_tokens=1),
        return_logprob=False,
        return_sampling_mask=False,
        grammar=None,
        time_stats=SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_prefill_transfer_queue_entry_time=Mock(),
        ),
    )
    batch = SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )
    snapshot_auxiliary_output_starts = Mock(
        side_effect=SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts
    )
    steps = Mock()
    processor = SimpleNamespace(
        move_logprobs_to_cpu=Mock(),
        consume_auxiliary_output=steps.consume_auxiliary_output,
        snapshot_auxiliary_output_starts=snapshot_auxiliary_output_starts,
        _maybe_collect_customized_info=Mock(),
    )
    scheduler = SimpleNamespace(
        batch_result_processor=processor,
        spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
        tree_cache=object(),
        disagg_prefill_transfer_queue=IndexedReqList(ListKind.PD_SENDING),
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        checkpoint_disagg_prefill=Mock(),
        disagg_prefill_early_send_on=False,
        send_kv=steps.send_kv,
        metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
        maybe_send_health_check_signal=Mock(),
        disaggregation_mode=DisaggregationMode.PREFILL,
        transfer_backend=TransferBackend.MOONCAKE,
    )

    move([req], scheduler.prefill_launched_reqs)
    SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
        scheduler,
        batch,
        result,
    )

    assert req.output_ids == [7]
    scheduler.checkpoint_disagg_prefill.assert_called_once_with(req)
    copy_done.synchronize.assert_called_once_with()
    snapshot_auxiliary_output_starts.assert_called_once_with(batch, result)
    # The final send writes the request's customized_info for decode, which
    # the consumer of the auxiliary output may add to.
    final_send = call.send_kv(req)
    consumption = call.consume_auxiliary_output(batch, host_output, [0])
    if send_follows_consumption:
        assert steps.mock_calls == [consumption, final_send]
    elif with_auxiliary_output:
        assert steps.mock_calls == [final_send, consumption]
    else:
        assert steps.mock_calls == [final_send]
    scheduler.maybe_send_health_check_signal.assert_called_once_with()


def test_pipeline_parallel_auxiliary_output_round_trip():
    device_output = DeviceOutput(torch.tensor([1.0, 2.0]))
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            auxiliary_device_output=device_output,
        ),
        next_token_ids=torch.tensor([7]),
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    observer = Observer()
    receiver = object.__new__(Scheduler)
    receiver.pp_group = SimpleNamespace(is_first_rank=True)
    receiver.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(sampling_observer=observer)
    )
    receiver.future_map = SimpleNamespace(stash=Mock())

    output_result = Scheduler._pp_prep_batch_result(
        receiver,
        batch,
        PPBatchMetadata(can_run_cuda_graph=True),
        PPProxyTensors(tensors),
    )

    assert set(observer.received_tensors) == {"values"}
    assert torch.equal(observer.received_tensors["values"], device_output.values)
    assert output_result.logits_output.auxiliary_device_output is not device_output
    assert torch.equal(output_result.auxiliary_host_output.values, device_output.values)
    assert all("sampling_observer_output" not in key for key in tensors)
    receiver.future_map.stash.assert_called_once()


@pytest.mark.parametrize("dsa_topk_indices", [None, torch.tensor([[2, 5, 7]])])
def test_pipeline_parallel_dsa_seed_round_trip(dsa_topk_indices):
    draft_input = EagleDraftInput(
        topk_p=torch.tensor([[0.8, 0.2]]),
        topk_index=torch.tensor([[11, 13]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
        dsa_topk_indices=dsa_topk_indices,
    )
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([17]),
        next_draft_input=draft_input,
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
        spec_info=None,
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    if dsa_topk_indices is None:
        assert "draft_dsa_topk_indices" not in tensors
    else:
        assert torch.equal(tensors["draft_dsa_topk_indices"], dsa_topk_indices)

    receiver = object.__new__(Scheduler)
    receiver.pp_group = SimpleNamespace(is_first_rank=False)
    receiver.future_map = SimpleNamespace(stash=Mock())
    Scheduler._pp_prep_batch_result(
        receiver,
        batch,
        PPBatchMetadata(can_run_cuda_graph=True),
        PPProxyTensors(tensors),
    )

    if dsa_topk_indices is None:
        assert batch.spec_info.dsa_topk_indices is None
    else:
        assert torch.equal(batch.spec_info.dsa_topk_indices, dsa_topk_indices)


def test_pipeline_parallel_eagle_draft_full_round_trip_and_future_map_stash():
    topk_p = torch.tensor([[0.7, 0.3], [0.6, 0.4]]).t()  # non-contiguous
    topk_index = torch.tensor([[11, 13], [19, 23]])
    hidden_states = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    dsa_topk_indices = torch.tensor([[2, 5, 7], [1, 3, 9]])
    draft_probs = torch.tensor([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])

    draft_input = EagleDraftInput(
        topk_p=topk_p,
        topk_index=topk_index,
        hidden_states=hidden_states,
        dsa_topk_indices=dsa_topk_indices,
        draft_probs=draft_probs,
    )
    next_token_ids = torch.tensor([17, 29])
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=next_token_ids,
        next_draft_input=draft_input,
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3, 4]),
        input_ids=torch.tensor([5, 6]),
        spec_info=None,
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    assert tensors["draft_topk_p"].is_contiguous()
    assert torch.equal(tensors["draft_topk_p"], topk_p)
    assert torch.equal(tensors["draft_topk_index"], topk_index)
    assert torch.equal(tensors["draft_hidden_states"], hidden_states)
    assert torch.equal(tensors["draft_dsa_topk_indices"], dsa_topk_indices)
    assert "draft_draft_probs" not in tensors

    receiver = object.__new__(Scheduler)
    receiver.pp_group = SimpleNamespace(is_first_rank=False)
    receiver.future_map = SimpleNamespace(stash=Mock())
    Scheduler._pp_prep_batch_result(
        receiver,
        batch,
        PPBatchMetadata(can_run_cuda_graph=True),
        PPProxyTensors(tensors),
    )

    assert isinstance(batch.spec_info, EagleDraftInput)
    assert torch.equal(batch.spec_info.topk_p, topk_p)
    assert torch.equal(batch.spec_info.topk_index, topk_index)
    assert torch.equal(batch.spec_info.hidden_states, hidden_states)
    assert torch.equal(batch.spec_info.dsa_topk_indices, dsa_topk_indices)
    assert batch.spec_info.draft_probs is None
    assert torch.equal(batch.spec_info.bonus_tokens, next_token_ids.to(torch.int64))
    assert batch.spec_info.num_tokens_per_req == 1
    assert batch.spec_info.num_tokens_for_logprob_per_req == 1

    receiver.future_map.stash.assert_called_once()
    stashed_indices, stashed_payload = receiver.future_map.stash.call_args.args
    assert torch.equal(stashed_indices, batch.req_pool_indices)
    assert torch.equal(stashed_payload.bonus_tokens, next_token_ids.to(torch.int64))
    assert torch.equal(stashed_payload.topk_p, topk_p)
    assert torch.equal(stashed_payload.topk_index, topk_index)
    assert torch.equal(stashed_payload.hidden_states, hidden_states)
    assert stashed_payload.draft_probs is None
    assert torch.equal(stashed_payload.dsa_topk_indices, dsa_topk_indices)

    # Also verify against a real FutureMap with rejection sampling enabled:
    # draft_probs_buf must stay unallocated on non-last PP ranks.
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            speculative_algorithm="EAGLE3",
            speculative_use_rejection_sampling=True,
            disable_overlap_schedule=True,
            pp_size=2,
        ),
        role="test",
    )
    real_fm_batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3, 4]),
        input_ids=torch.tensor([5, 6]),
        spec_info=None,
    )
    real_receiver = object.__new__(Scheduler)
    real_receiver.pp_group = SimpleNamespace(is_first_rank=False)
    real_receiver.future_map = FutureMap(
        device=torch.device("cpu"),
        spec_algo=SpeculativeAlgorithm.EAGLE3,
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((16, 4), dtype=torch.int32),
            req_generation=torch.zeros((16,), dtype=torch.int64),
        ),
        needs_cpu_seq_lens=True,
        needs_confidence_relay=False,
    )
    Scheduler._pp_prep_batch_result(
        real_receiver,
        real_fm_batch,
        PPBatchMetadata(can_run_cuda_graph=True),
        PPProxyTensors(tensors),
    )
    assert real_receiver.future_map.draft_probs_buf is None
    assert torch.equal(
        real_receiver.future_map.dsa_topk_indices_buf[real_fm_batch.req_pool_indices],
        dsa_topk_indices,
    )


def test_pipeline_parallel_eagle_draft_without_hidden_states():
    draft_input = EagleDraftInput(
        topk_p=torch.tensor([[0.9, 0.1]]),
        topk_index=torch.tensor([[4, 8]]),
        hidden_states=None,
    )
    next_token_ids = torch.tensor([42])
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=next_token_ids,
        next_draft_input=draft_input,
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.STANDALONE,
        return_logprob=False,
        req_pool_indices=torch.tensor([1]),
        input_ids=torch.tensor([2]),
        spec_info=None,
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    assert "draft_hidden_states" not in tensors
    assert torch.equal(tensors["draft_topk_p"], draft_input.topk_p)
    assert torch.equal(tensors["draft_topk_index"], draft_input.topk_index)

    receiver = object.__new__(Scheduler)
    receiver.pp_group = SimpleNamespace(is_first_rank=False)
    receiver.future_map = SimpleNamespace(stash=Mock())
    Scheduler._pp_prep_batch_result(
        receiver,
        batch,
        PPBatchMetadata(can_run_cuda_graph=True),
        PPProxyTensors(tensors),
    )

    assert isinstance(batch.spec_info, EagleDraftInput)
    assert batch.spec_info.hidden_states is None
    assert torch.equal(batch.spec_info.topk_p, draft_input.topk_p)
    assert torch.equal(batch.spec_info.topk_index, draft_input.topk_index)
    assert torch.equal(batch.spec_info.bonus_tokens, next_token_ids.to(torch.int64))
    stashed_payload = receiver.future_map.stash.call_args.args[1]
    assert stashed_payload.hidden_states is None


def test_pipeline_parallel_eagle_draft_excludes_stage_local_fields():
    assert EagleDraftInput.pp_relay_field_names() == (
        "topk_p",
        "topk_index",
        "hidden_states",
        "dsa_topk_indices",
    )

    draft_input = EagleDraftInput(
        topk_p=torch.tensor([[0.8, 0.2]]),
        draft_probs=torch.tensor([[0.1, 0.9]]),
        bonus_tokens=torch.tensor([99]),
        kv_indptr=torch.tensor([0, 4]),
        kv_indices=torch.tensor([1, 2, 3, 4]),
        window_kv_indptr=torch.tensor([0, 2]),
        window_kv_indices=torch.tensor([3, 4]),
        future_indices=torch.tensor([7]),
    )
    next_token_ids = torch.tensor([123])
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=next_token_ids,
        next_draft_input=draft_input,
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
        spec_info=None,
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    for excluded in (
        "draft_bonus_tokens",
        "draft_draft_probs",
        "draft_kv_indptr",
        "draft_kv_indices",
        "draft_window_kv_indptr",
        "draft_window_kv_indices",
        "draft_future_indices",
    ):
        assert excluded not in tensors

    # Even if stage-local or metadata keys are injected into the tensor map,
    # deserialization ignores them and binds bonus_tokens strictly from
    # next_token_ids without colliding with explicit constructor kwargs or
    # injecting tensors into non-tensor metadata fields.
    poisoned = {
        **tensors,
        "draft_bonus_tokens": torch.tensor([999]),
        "draft_draft_probs": torch.tensor([[0.5, 0.5]]),
        "draft_kv_indptr": torch.tensor([0, 1]),
        "draft_future_indices": torch.tensor([88]),
        "draft_num_tokens_per_req": torch.tensor([99]),
        "draft_num_tokens_for_logprob_per_req": torch.tensor([99]),
        "draft_cuda_graph_compatible": torch.tensor([0]),
        "draft_capture_hidden_mode": torch.tensor([0]),
        "draft_future_dsa_topk_indices_available": torch.tensor([1]),
    }
    rebuilt = EagleDraftInput.from_pp_tensor_dict(
        poisoned, bonus_tokens=next_token_ids.to(torch.int64)
    )
    assert rebuilt is not None
    assert torch.equal(rebuilt.bonus_tokens, next_token_ids.to(torch.int64))
    assert rebuilt.draft_probs is None
    assert rebuilt.kv_indptr is None
    assert rebuilt.kv_indices is None
    assert rebuilt.window_kv_indptr is None
    assert rebuilt.window_kv_indices is None
    assert rebuilt.future_indices is None
    assert rebuilt.num_tokens_per_req == 1
    assert rebuilt.num_tokens_for_logprob_per_req == 1
    assert rebuilt.cuda_graph_compatible is True
    assert rebuilt.future_dsa_topk_indices_available is False

    # A stub carrying only bonus_tokens emits no PP relay keys and returns None.
    stub = EagleDraftInput(bonus_tokens=torch.tensor([5]))
    assert stub.to_pp_tensor_dict() == {}
    assert EagleDraftInput.from_pp_tensor_dict({}, bonus_tokens=next_token_ids) is None


def test_pipeline_parallel_eagle_draft_subclass_auto_relays_extra_tensor():
    @dataclass
    class CustomEagleDraftInput(EagleDraftInput):
        extra_seed: Optional[torch.Tensor] = None
        derived: Optional[torch.Tensor] = field(init=False, default=None)

        def __post_init__(self):
            super().__post_init__()
            self.derived = torch.tensor([123])

    assert CustomEagleDraftInput.pp_relay_field_names() == (
        "topk_p",
        "topk_index",
        "hidden_states",
        "dsa_topk_indices",
        "extra_seed",
    )

    extra_seed = torch.tensor([[10, 20, 30]])
    draft_input = CustomEagleDraftInput(
        topk_p=torch.tensor([[0.6, 0.4]]),
        topk_index=torch.tensor([[1, 2]]),
        extra_seed=extra_seed,
    )
    next_token_ids = torch.tensor([55])
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=next_token_ids,
        next_draft_input=draft_input,
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([0]),
        input_ids=torch.tensor([1]),
        spec_info=None,
    )

    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    assert "draft_extra_seed" in tensors
    assert "draft_derived" not in tensors
    assert torch.equal(tensors["draft_extra_seed"], extra_seed)

    rebuilt = CustomEagleDraftInput.from_pp_tensor_dict(
        tensors, bonus_tokens=next_token_ids
    )
    assert isinstance(rebuilt, CustomEagleDraftInput)
    assert torch.equal(rebuilt.extra_seed, extra_seed)
    assert torch.equal(rebuilt.topk_p, draft_input.topk_p)
    assert torch.equal(rebuilt.bonus_tokens, next_token_ids)
    assert torch.equal(rebuilt.derived, torch.tensor([123]))

    # Verify FrozenKVMTPDraftInput subclass compatibility as well.
    frozen_input = FrozenKVMTPDraftInput(
        topk_p=torch.tensor([[0.5, 0.5]]),
        topk_index=torch.tensor([[3, 4]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
    )
    frozen_tensors = frozen_input.to_pp_tensor_dict()
    rebuilt_frozen = FrozenKVMTPDraftInput.from_pp_tensor_dict(
        frozen_tensors, bonus_tokens=next_token_ids
    )
    assert isinstance(rebuilt_frozen, FrozenKVMTPDraftInput)
    assert rebuilt_frozen.spec_input_type == SpecInputType.FROZEN_KV_MTP_DRAFT
    assert torch.equal(rebuilt_frozen.topk_p, frozen_input.topk_p)


def test_pipeline_parallel_eagle_draft_multi_stage_non_destructive_read():
    draft_input = EagleDraftInput(
        topk_p=torch.tensor([[0.8, 0.2]]),
        topk_index=torch.tensor([[11, 13]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
        draft_probs=torch.tensor([[0.2, 0.8]]),
        dsa_topk_indices=torch.tensor([[2, 5]]),
    )
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([17]),
        next_draft_input=draft_input,
    )
    batch_stage0 = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
        spec_info=None,
    )
    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch_stage0
    )
    expected_draft_keys = {k for k in tensors if k.startswith("draft_")}
    assert expected_draft_keys == {
        "draft_topk_p",
        "draft_topk_index",
        "draft_hidden_states",
        "draft_dsa_topk_indices",
    }

    # Simulate PP >= 3: intermediate stage 1 reads pp_outputs.tensors and then
    # forwards the same dict to stage 2.
    for _stage in (1, 2):
        stage_batch = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            return_logprob=False,
            req_pool_indices=torch.tensor([3]),
            input_ids=torch.tensor([5]),
            spec_info=None,
        )
        receiver = object.__new__(Scheduler)
        receiver.pp_group = SimpleNamespace(is_first_rank=False)
        receiver.future_map = SimpleNamespace(stash=Mock())
        Scheduler._pp_prep_batch_result(
            receiver,
            stage_batch,
            PPBatchMetadata(can_run_cuda_graph=True),
            PPProxyTensors(tensors),
        )
        assert expected_draft_keys.issubset(tensors.keys())
        assert isinstance(stage_batch.spec_info, EagleDraftInput)
        assert stage_batch.spec_info.draft_probs is None
        assert torch.equal(
            stage_batch.spec_info.dsa_topk_indices, draft_input.dsa_topk_indices
        )


def test_pipeline_parallel_spec_relay_verify_skips_draft_tensors():
    draft_input = EagleDraftInput(
        topk_p=torch.tensor([[0.8, 0.2]]),
        topk_index=torch.tensor([[11, 13]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
        draft_probs=torch.tensor([[0.2, 0.8]]),
        dsa_topk_indices=torch.tensor([[2, 5]]),
        bonus_tokens=torch.tensor([17]),
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
        spec_info=None,
    )
    sender = object.__new__(Scheduler)
    sender._pp_spec_relay = True

    # Verify round (accept_lens is not None): earlier stages return early in
    # _pp_prep_batch_result, so no draft_* tensors should be shipped.
    verify_result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([17]),
        next_draft_input=draft_input,
        accept_lens=torch.tensor([2], dtype=torch.int32),
        new_seq_lens=torch.tensor([12], dtype=torch.int64),
    )
    verify_tensors = Scheduler._pp_prepare_tensor_dict(sender, verify_result, batch)
    assert "spec_accept_lens" in verify_tensors
    assert "spec_new_seq_lens" in verify_tensors
    assert "spec_bonus_tokens" in verify_tensors
    assert not any(k.startswith("draft_") for k in verify_tensors)

    # Non-verify round (accept_lens is None): relayable draft_* tensors are
    # still emitted as usual (while draft_probs remains excluded).
    prefill_result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([17]),
        next_draft_input=draft_input,
        accept_lens=None,
    )
    prefill_tensors = Scheduler._pp_prepare_tensor_dict(sender, prefill_result, batch)
    assert {k for k in prefill_tensors if k.startswith("draft_")} == {
        "draft_topk_p",
        "draft_topk_index",
        "draft_hidden_states",
        "draft_dsa_topk_indices",
    }


def test_pipeline_parallel_non_eagle_draft_input_not_serialized_as_eagle():
    dflash_input = DFlashDraftInputV2(
        topk_p=torch.tensor([[0.5]]),
        topk_index=torch.tensor([[1]]),
        bonus_tokens=torch.tensor([7]),
        new_seq_lens=torch.tensor([10]),
        hidden_states=torch.tensor([[1.0]]),
    )

    @dataclass
    class DummySpecInput(SpecInput):
        topk_p: torch.Tensor = None
        topk_index: torch.Tensor = None
        hidden_states: torch.Tensor = None

        def __post_init__(self):
            super().__init__(SpecInputType.UNO_DRAFT)

    dummy_input = DummySpecInput(
        topk_p=torch.tensor([[0.5]]),
        topk_index=torch.tensor([[1]]),
        hidden_states=torch.tensor([[1.0]]),
    )
    eagle_input = EagleDraftInput(
        topk_p=torch.tensor([[0.5]]),
        topk_index=torch.tensor([[1]]),
        hidden_states=torch.tensor([[1.0]]),
    )

    for draft_input, algo in (
        (dflash_input, SpeculativeAlgorithm.DFLASH),
        (dflash_input, SpeculativeAlgorithm.DSPARK),
        (dummy_input, SpeculativeAlgorithm.UNO),
        (eagle_input, SpeculativeAlgorithm.DSPARK),
    ):
        result = GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.tensor([7]),
            next_draft_input=draft_input,
        )
        batch = SimpleNamespace(
            spec_algorithm=algo,
            return_logprob=False,
            req_pool_indices=torch.tensor([3]),
            input_ids=torch.tensor([5]),
            seq_lens=torch.tensor([10]),
            spec_info=None,
        )
        tensors = Scheduler._pp_prepare_tensor_dict(
            object.__new__(Scheduler), result, batch
        )
        assert not any(k.startswith("draft_") for k in tensors)

        if algo in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK):
            receiver = object.__new__(Scheduler)
            receiver.pp_group = SimpleNamespace(is_first_rank=False)
            receiver.future_map = SimpleNamespace(stash=Mock())
            output_result = Scheduler._pp_prep_batch_result(
                receiver,
                batch,
                PPBatchMetadata(can_run_cuda_graph=True),
                PPProxyTensors(tensors),
            )
            assert isinstance(batch.spec_info, DFlashDraftInputV2)
            assert output_result.next_draft_input is batch.spec_info
            assert torch.equal(
                batch.spec_info.bonus_tokens, torch.tensor([7], dtype=torch.int64)
            )
            receiver.future_map.stash.assert_called_once()


def test_pipeline_parallel_auxiliary_output_stays_packed_before_first_rank():
    device_output = DeviceOutput(torch.tensor([1.0]))
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            auxiliary_device_output=device_output,
        ),
        next_token_ids=torch.tensor([7]),
    )
    batch = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_logprob=False,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
    )
    tensors = Scheduler._pp_prepare_tensor_dict(
        object.__new__(Scheduler), result, batch
    )
    receiver = object.__new__(Scheduler)
    receiver.pp_group = SimpleNamespace(is_first_rank=False)
    receiver.future_map = SimpleNamespace(stash=Mock())

    output_result = Scheduler._pp_prep_batch_result(
        receiver,
        batch,
        PPBatchMetadata(can_run_cuda_graph=False),
        PPProxyTensors(tensors),
    )

    assert output_result.logits_output is None
    assert any("sampling_observer_output" in key for key in tensors)


def test_auxiliary_output_snapshot_uses_visible_request_lengths():
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(output_ids=[10, 11, 12], finished_len=2),
            SimpleNamespace(output_ids=[20], finished_len=None),
        ]
    )
    result = SimpleNamespace(auxiliary_host_output=None)

    assert (
        SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts(batch, result)
        is None
    )

    result.auxiliary_host_output = object()

    assert SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts(
        batch, result
    ) == [2, 1]


def test_auxiliary_commit_uses_the_scheduler_visible_prefix():
    req = SimpleNamespace(output_ids=[10, 11, 12], finished_len=2)

    commits = SchedulerBatchResultProcessor._build_auxiliary_commits(
        SimpleNamespace(reqs=[req]),
        output_starts=[1],
    )

    assert commits[0].output_index == 1
    assert commits[0].token_ids == (11,)


def test_auxiliary_commit_discards_samples_outside_the_visible_output():
    req = SimpleNamespace(output_ids=[10], finished_len=None)

    commits = SchedulerBatchResultProcessor._build_auxiliary_commits(
        SimpleNamespace(reqs=[req]),
        output_starts=[1],
    )

    assert commits == [None]


def test_auxiliary_output_consumes_only_newly_visible_tokens():
    req = SimpleNamespace(output_ids=[10, 11, 12], finished_len=2)
    output = Mock()
    batch = SimpleNamespace(reqs=[req])

    SchedulerBatchResultProcessor.consume_auxiliary_output(
        batch,
        output,
        output_starts=[1],
    )

    commits = output.consume.call_args.args[1]
    assert commits[0].output_index == 1
    assert commits[0].token_ids == (11,)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
