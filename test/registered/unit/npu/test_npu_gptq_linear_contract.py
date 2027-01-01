from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.quantization.gptq_kernels import (
    GPTQLinearAscendKernel,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _pack_last_axis(values, bits):
    lanes = 32 // bits
    shifts = torch.arange(lanes, dtype=torch.int64) * bits
    return (values.to(torch.int64).unflatten(-1, (-1, lanes)) << shifts).sum(-1).int()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_gptq_linear_loads_offsets_per_group_and_output_column(
    dtype, bits, checkpoint_format
):
    input_size, output_size, group_size = 256, 128, 128
    midpoint = 1 << (bits - 1)
    levels = 1 << bits
    checkpoint_adjustment = int(checkpoint_format == "gptq")
    inputs = torch.arange(input_size)[:, None]
    outputs = torch.arange(output_size)[None, :]
    weights = (3 * inputs + 5 * outputs) % levels
    zeros = (7 * torch.arange(2)[:, None] + 3 * outputs) % (
        levels - checkpoint_adjustment
    ) + checkpoint_adjustment

    layer = torch.nn.Module()
    layer.qweight = torch.nn.Parameter(
        _pack_last_axis(weights.T, bits).T.contiguous(), requires_grad=False
    )
    layer.qzeros = torch.nn.Parameter(
        _pack_last_axis(zeros - checkpoint_adjustment, bits), requires_grad=False
    )
    layer.scales = torch.nn.Parameter(
        torch.full((2, output_size), 0.5, dtype=dtype), requires_grad=False
    )
    kernel = GPTQLinearAscendKernel(
        SimpleNamespace(
            weight_bits=bits, group_size=group_size, checkpoint_format=checkpoint_format
        )
    )
    repacked = torch.zeros((input_size, output_size // 8), dtype=torch.int32)
    with patch.object(
        torch.ops.npu,
        "npu_convert_weight_to_int4pack",
        return_value=repacked,
        create=True,
    ) as pack:
        kernel.process_weights_after_loading(layer)

    torch.testing.assert_close(layer.qzeros, (midpoint - zeros).to(dtype))
    if bits == 4:
        pack.assert_called_once()
        torch.testing.assert_close(pack.call_args.args[0], (weights - midpoint).int())
        assert layer.qweight.data_ptr() == repacked.data_ptr()
    else:
        pack.assert_not_called()
        torch.testing.assert_close(layer.qweight, (weights - midpoint).to(torch.int8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
