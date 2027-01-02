import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="extra-b", runner_config="8-gpu-h200")


@pytest.mark.parametrize("rows", [5, 6, 24, 48])
@pytest.mark.parametrize("heads", [16, 64])
def test_wo_a_hopper_token_major(rows, heads):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul

    torch.manual_seed(831)
    x = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    o = x[:, :16].view(rows, 2, 4096)
    w = torch.randn(2, 1024, 4096, device="cuda", dtype=o.dtype)
    ref = torch.einsum("tgd,grd->tgr", o, w)
    actual = _apply_wo_a_bf16_matmul(
        o, w, is_decode=False, is_target_verify=True, fast_path=True
    )
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
