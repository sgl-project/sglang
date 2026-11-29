from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4_dspark
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("case", ["bf16", "strided", "fp32-output", "arch22", "v4"])
def test_dspark_wo_a_npu_projection(case, monkeypatch):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    import torch_npu

    tokens, heads, head_dim = 16, 8, 64
    groups, rank = 2, 48
    input_dim = heads * head_dim // groups
    stride = 2 if case == "strided" else 1
    attn_output = (torch.arange(tokens * stride * heads * head_dim) % 5 - 2).to(
        torch.bfloat16
    )
    attn_output = attn_output.view(tokens * stride, heads, head_dim).npu()[::stride]
    weight = (torch.arange(groups * rank * input_dim) % 7 - 3).to(torch.bfloat16)
    weight = weight.view(groups, rank, input_dim).npu()
    layer = SimpleNamespace(
        n_local_groups=groups,
        o_lora_rank=rank,
        wo_a=SimpleNamespace(weight=weight.flatten(0, 1)),
        is_dsv41=case != "v4",
    )
    output_dtype = torch.float32 if case == "fp32-output" else torch.bfloat16
    if case == "arch22":
        monkeypatch.setattr(deepseek_v4_dspark, "is_npu_arch35", lambda: False)

    expected = torch.einsum(
        "tgd,grd->tgr",
        attn_output.view(tokens, groups, input_dim).float(),
        weight.float(),
    ).to(output_dtype)
    with patch.object(
        torch_npu,
        "npu_transpose_batchmatmul",
        wraps=torch_npu.npu_transpose_batchmatmul,
    ) as bmm:
        actual = deepseek_v4_dspark.DSparkAttention._project_wo_a(
            layer, attn_output, output_dtype, ForwardMode.DECODE
        )
    if case == "bf16":
        bmm.assert_called_once()
        assert actual.is_contiguous()
    else:
        bmm.assert_not_called()
    assert actual.shape == (tokens, groups, rank)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
