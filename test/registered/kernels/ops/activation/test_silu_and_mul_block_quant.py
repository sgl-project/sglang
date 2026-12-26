import sys

import pytest
import torch

from sglang.kernels.ops.activation.silu_and_mul_block_quant import (
    silu_and_mul_block_quant_two_group,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton FP8 kernel"
)


def _reference_two_group(
    x: torch.Tensor,
    routed_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, two_k = x.shape
    k = two_k // 2
    gate = x[:, :k].float()
    up = x[:, k:].float()
    activated_gate = gate * torch.sigmoid(gate)
    if routed_limit is not None:
        activated = activated_gate.clamp(max=routed_limit) * up.clamp(
            min=-routed_limit, max=routed_limit
        )
    else:
        activated = activated_gate * up
    dtype_max = float(torch.finfo(x.dtype).max)
    activated = activated.clamp(-dtype_max, dtype_max).to(x.dtype).float()

    padded = torch.zeros((rows, 256), device=x.device, dtype=torch.float32)
    padded[:, :k] = activated
    grouped = padded.view(rows, 2, 128)
    absmax = grouped.abs().amax(dim=-1).clamp(min=1e-10)
    scales = absmax / 448.0
    q = (grouped / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(rows, 256)[:, :k], scales


@pytest.mark.parametrize("up_val", [300.0, -300.0])
@pytest.mark.parametrize("group_idx", [0, 1])
def test_fp16_overflow_no_sign_flip_or_nan(up_val: float, group_idx: int) -> None:
    k = 192
    x = torch.ones((4, 2 * k), device="cuda", dtype=torch.float16)
    col = 0 if group_idx == 0 else 128
    x[0, col] = 300.0
    x[0, k + col] = up_val

    out, scales = silu_and_mul_block_quant_two_group(x)

    assert torch.isfinite(scales).all()
    expected_scale = 65504.0 / 448.0
    assert scales[0, group_idx].item() == pytest.approx(expected_scale, rel=1e-5)
    expected_q = 448.0 if up_val > 0 else -448.0
    assert out[0, col].float().item() == expected_q
    dequant_g0 = out[0, :128].float() * scales[0, 0]
    dequant_g1 = out[0, 128:].float() * scales[0, 1]
    assert torch.isfinite(dequant_g0).all()
    assert torch.isfinite(dequant_g1).all()


def test_bf16_large_value_not_clipped_and_overflow_safe() -> None:
    k = 192
    # 300 * 300 = 90000 exceeds FP16 max (65504) and must remain unclipped in BF16.
    x = torch.ones((4, 2 * k), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 300.0
    x[0, k] = 300.0

    out, scales = silu_and_mul_block_quant_two_group(x)

    expected_scale = 90000.0 / 448.0
    assert scales[0, 0].item() == pytest.approx(expected_scale, rel=1e-2)
    assert out[0, 0].float().item() == 448.0
    assert torch.isfinite(out[0, :128].float() * scales[0, 0]).all()

    # Finite BF16 inputs whose product exceeds BF16 max must clamp cleanly.
    x_ovf = torch.ones((4, 2 * k), device="cuda", dtype=torch.bfloat16)
    x_ovf[0, 0] = 2.0e19
    x_ovf[0, k] = -2.0e19

    out_ovf, scales_ovf = silu_and_mul_block_quant_two_group(x_ovf)

    assert torch.isfinite(scales_ovf).all()
    assert out_ovf[0, 0].float().item() == -448.0
    assert torch.isfinite(out_ovf[0, :128].float() * scales_ovf[0, 0]).all()

    # Infinite inputs saturate to dtype max rather than producing NaN neighbors.
    x_inf = torch.ones((4, 2 * k), device="cuda", dtype=torch.float16)
    x_inf[0, 0] = 10.0
    x_inf[0, k] = float("inf")

    out_inf, scales_inf = silu_and_mul_block_quant_two_group(x_inf)

    assert torch.isfinite(scales_inf).all()
    assert out_inf[0, 0].float().item() == 448.0
    assert torch.isfinite(out_inf[0, :128].float() * scales_inf[0, 0]).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("routed_limit", [None, 7.0])
def test_clean_inputs_match_reference(
    dtype: torch.dtype, routed_limit: float | None
) -> None:
    k = 192
    torch.manual_seed(0)
    x = (torch.randn((8, 2 * k), device="cuda") * 2.0).to(dtype)

    out, scales = silu_and_mul_block_quant_two_group(x, routed_limit=routed_limit)
    ref_out, ref_scales = _reference_two_group(x, routed_limit=routed_limit)

    scale_rtol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(scales, ref_scales, rtol=scale_rtol, atol=1e-5)
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=0.125, atol=1.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("routed_limit", [None, 7.0])
@pytest.mark.parametrize("nan_in_up", [False, True])
def test_propagates_input_nan(
    dtype: torch.dtype, routed_limit: float | None, nan_in_up: bool
) -> None:
    k = 192
    x = torch.ones((4, 2 * k), device="cuda", dtype=dtype)
    x[0, k if nan_in_up else 0] = float("nan")

    out, scales = silu_and_mul_block_quant_two_group(x, routed_limit=routed_limit)

    assert torch.isnan(out[0, 0].float()).item()
    assert torch.isfinite(scales[0, 0]).item()
    assert torch.isfinite(out[0, 1:128].float() * scales[0, 0]).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
