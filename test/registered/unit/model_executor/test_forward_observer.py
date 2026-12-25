"""Unit tests for ModelRunner.forward_observer and its auxiliary-output lifecycle."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.auxiliary_output import CompositeHostAuxiliaryOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.test.ci.ci_register import register_cpu_ci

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


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
