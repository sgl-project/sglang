"""Unit tests for ModelRunner.forward_observer and its auxiliary-output lifecycle."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.auxiliary_output import CompositeHostAuxiliaryOutput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@dataclass
class DeviceOutput:
    values: torch.Tensor

    def copy_to_host(self, copy_tensor):
        return SimpleNamespace(values=copy_tensor(self.values), consume=Mock())


@pytest.mark.parametrize("has_sampling_output", [False, True])
def test_forward_outputs_are_copied_to_the_host(has_sampling_output):
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            auxiliary_device_output=(
                DeviceOutput(torch.tensor([2.0])) if has_sampling_output else None
            ),
        ),
        next_token_ids=torch.tensor([7]),
        copy_done=Mock(),
        forward_auxiliary_output=DeviceOutput(torch.tensor([1.0])),
    )

    result.copy_to_cpu(return_logprob=False)

    host_output = result.auxiliary_host_output
    if has_sampling_output:
        assert isinstance(host_output, CompositeHostAuxiliaryOutput)
        assert [output.values.tolist() for output in host_output.outputs] == [
            [1.0],
            [2.0],
        ]
    else:
        assert host_output.values.tolist() == [1.0]
    assert result.forward_auxiliary_output is None
    assert result.logits_output.auxiliary_device_output is None


@pytest.mark.parametrize("has_forward_output", [False, True])
def test_scheduler_copies_forward_output_for_non_overlap_results(has_forward_output):
    event = object()
    scheduler = object.__new__(Scheduler)
    scheduler.device_module = SimpleNamespace(Event=Mock(return_value=event))
    result = SimpleNamespace(
        logits_output=SimpleNamespace(auxiliary_device_output=None),
        forward_auxiliary_output=object() if has_forward_output else None,
        auxiliary_host_output=None,
        copy_done=None,
        copy_to_cpu=Mock(),
    )
    batch = SimpleNamespace(return_logprob=False, return_hidden_states=False)

    with published_topology():
        Scheduler._copy_auxiliary_output_to_cpu(scheduler, batch, result)

    if has_forward_output:
        assert result.copy_done is event
        result.copy_to_cpu.assert_called_once_with(
            return_logprob=False,
            return_hidden_states=False,
        )
    else:
        assert result.copy_done is None
        result.copy_to_cpu.assert_not_called()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
