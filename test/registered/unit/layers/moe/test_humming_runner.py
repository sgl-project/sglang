"""CPU coverage for Humming routing metadata, scale plumbing, and workspace reuse."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
pytest.importorskip("humming")

from sglang.srt.layers.moe.moe_runner import humming  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def runner_module(monkeypatch):
    monkeypatch.setattr(humming.HummingMethod, "may_process_input", Mock())
    return humming


def make_runner(module):
    runner = object.__new__(module.HummingRunnerCore)
    runner.num_experts = 3
    runner.activation = "silu"
    runner.swiglu_limit = None
    runner.config = SimpleNamespace(params_dtype=torch.bfloat16)
    runner.layer = SimpleNamespace(
        hidden_size=256,
        intermediate_size_per_partition=128,
        params_dtype=torch.bfloat16,
        humming_metas={},
    )
    for sublayer in ("w13", "w2"):
        runner.layer.humming_metas[sublayer] = SimpleNamespace(
            a_dtype=module.dtypes.float8e4m3,
            c_dtype=module.dtypes.bfloat16,
            input_quant_mode=module.InputQuantizationMode.DynamicGroup,
            input_scale_name=f"{sublayer}_input_scale",
            input_scale_2_name=f"{sublayer}_input_scale_2",
            check_device=Mock(),
        )
    return runner


def _byte_range(tensor):
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _overlaps(first, second):
    first_start, first_end = _byte_range(first)
    second_start, second_end = _byte_range(second)
    return first_start < second_end and second_start < first_end


@pytest.mark.parametrize(
    "gemm_type_name", ["INDEXED", "GROUPED_CONTIGUOUS", "GROUPED_MASKED"]
)
@pytest.mark.parametrize(
    "gate_up_dtype,down_dtype",
    [
        ("bfloat16", "bfloat16"),
        ("float8e4m3", "float8e4m3"),
        ("float8e4m3", "bfloat16"),
        ("bfloat16", "float4e2m1"),
    ],
)
def test_workspace_buffers_keep_producer_and_consumer_apart(
    runner_module, gemm_type_name, gate_up_dtype, down_dtype
):
    runner = make_runner(runner_module)
    for sublayer, dtype in (("w13", gate_up_dtype), ("w2", down_dtype)):
        runner.layer.humming_metas[sublayer].a_dtype = getattr(
            runner_module.dtypes, dtype
        )
    gemm_type = getattr(runner_module.HummingGemmType, gemm_type_name)
    is_masked = gemm_type == runner_module.HummingGemmType.GROUPED_MASKED
    num_tokens = 5
    num_rows = runner.num_experts * num_tokens if is_masked else num_tokens
    inputs = torch.ones(num_rows, 256, dtype=torch.bfloat16)
    routes = torch.zeros(num_tokens, 2, dtype=torch.int32)

    metas, required = runner.get_buffer_metas(inputs, routes, gemm_type)
    buffers = runner.prepare_buffers(inputs, routes, gemm_type)

    for name in required:
        assert tuple(buffers[name].shape) == tuple(metas[name]["shape"])
        assert buffers[name].dtype == metas[name]["dtype"]
    # Each stage reads the previous buffer while it writes the next one.
    for producer, consumer in zip(required, required[1:]):
        assert not _overlaps(buffers[producer], buffers[consumer])

    if is_masked:
        # The masked path returns down_output; "output" only aliases it.
        assert "output" not in required
        assert buffers["output"].shape == buffers["down_output"].shape
        assert buffers["output"].data_ptr() == buffers["down_output"].data_ptr()
    else:
        assert required[-1] == "output"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
