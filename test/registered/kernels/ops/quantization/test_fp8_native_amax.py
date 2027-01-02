import os
import subprocess
import sys

import pytest

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

_CPU_CHECK = r"""
import importlib
from types import SimpleNamespace
from unittest import mock

import torch

with (
    mock.patch("sglang.srt.utils.is_hip", return_value=True),
    mock.patch(
        "torch.cuda.get_device_properties",
        # aiter also reads the processor count when it is imported.
        return_value=SimpleNamespace(gcnArchName="gfx942", multi_processor_count=304),
    ),
):
    kernels = importlib.import_module("sglang.kernels.ops.quantization.fp8_kernel")


class ValueOnlyReduction:
    def __init__(self, tensor):
        self.tensor = tensor

    def amax(self, *args, **kwargs):
        return self.tensor.amax(*args, **kwargs)

    def max(self, *args, **kwargs):
        raise AssertionError("index-producing max reduction was used")


x = torch.tensor([[1.0, -3.0, 2.0], [0.0, 0.0, 0.0]])
output = torch.empty_like(x, dtype=kernels.fp8_dtype)
scale = torch.empty((2, 1), dtype=torch.float32)
original_abs = torch.Tensor.abs
with mock.patch.object(
    torch.Tensor,
    "abs",
    lambda self: ValueOnlyReduction(original_abs(self)),
):
    kernels._native_dynamic_per_token_quant_fp8(output, x, scale)

expected_scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / kernels.fp8_max
torch.testing.assert_close(scale, expected_scale)
"""


def test_native_fp8_fallback_uses_value_only_reduction():
    result = subprocess.run(
        [sys.executable, "-c", _CPU_CHECK],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
