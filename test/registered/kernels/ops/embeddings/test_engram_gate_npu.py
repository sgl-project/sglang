from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("tokens,dim", [(256, 5120), (320, 4096)])
def test_engram_gate_matches_torch_on_ascend_950(tokens, dim):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    torch.manual_seed(42)
    x = torch.randn(tokens, 4, dim, dtype=torch.bfloat16).npu()
    kv = torch.randn(tokens, 5 * dim, dtype=torch.bfloat16).npu()
    q_weight = torch.randn(4, dim, dtype=torch.bfloat16).npu()
    k_weight = torch.randn(4, dim, dtype=torch.float32).npu()
    image_token_id = -1
    input_ids = torch.arange(tokens, dtype=torch.int64, device="npu")
    input_ids[::5] = image_token_id
    x[1].zero_()
    args = (kv, q_weight, k_weight, 1e-6, 1e-6, input_ids, image_token_id)

    reference_input = x.transpose(1, 2).contiguous().transpose(1, 2)
    reference = engram.engram_gate(reference_input, *args)
    with patch.object(
        engram, "fused_engram_gate", wraps=engram.fused_engram_gate
    ) as fused:
        result = engram.engram_gate(x, *args)
        fused.assert_called_once()
    torch.testing.assert_close(
        result.float(), reference.float(), rtol=1 / 128, atol=3e-4
    )
    mask = input_ids == image_token_id
    assert torch.equal(
        result[mask].cpu().view(torch.int16), x[mask].cpu().view(torch.int16)
    )
