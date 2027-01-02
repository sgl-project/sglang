"""Batch-invariance tests for FP8 linear dispatch under deterministic mode."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_quant_fp8,
    static_quant_fp8,
)
from sglang.srt.batch_invariant_ops import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    is_batch_invariant_mode_enabled,
)
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    apply_fp8_linear_bmm_flashinfer,
    apply_fp8_linear_deterministic,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
register_cuda_ci(est_time=25, stage="base-b", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="FP8 linear batch-invariance tests require CUDA SM89+",
)


@pytest.fixture
def batch_invariant_mode():
    was_enabled = is_batch_invariant_mode_enabled()
    enable_batch_invariant_mode()
    try:
        yield
    finally:
        if not was_enabled:
            disable_batch_invariant_mode()


def _make_channelwise_fp8_weights(n: int, k: int, seed: int = 0):
    torch.manual_seed(seed)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        .mul_(32)
        .to(torch.float8_e4m3fn)
        .t()
    )
    weight_scale = torch.rand((n,), dtype=torch.float32, device="cuda") * 0.05 + 0.01
    return weight, weight_scale


def _make_per_tensor_fp8_weights(n: int, k: int, seed: int = 0):
    torch.manual_seed(seed)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        .mul_(32)
        .to(torch.float8_e4m3fn)
        .t()
    )
    weight_scale = torch.tensor(0.02, dtype=torch.float32, device="cuda")
    input_scale = torch.tensor(0.025, dtype=torch.float32, device="cuda")
    return weight, weight_scale, input_scale


def _assert_close_to_fp32_reference(
    actual: torch.Tensor,
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> None:
    reference = (
        (qinput.float() @ weight.float()) * x_scale.float() * weight_scale.float()
    )
    if bias is not None:
        reference = reference + bias.float()
    relative_rmse = (
        actual.float() - reference
    ).square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-8)
    assert relative_rmse < 0.005, f"relative_rmse={relative_rmse:.6f}"


@pytest.mark.parametrize("n,k", [(2048, 2048), (6144, 2048), (1536, 3072)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_apply_fp8_linear_dynamic_per_token_is_batch_invariant(
    batch_invariant_mode, n: int, k: int, with_bias: bool
):
    """Online dynamic per-token FP8 linear must be accurate and batch-invariant."""
    torch.manual_seed(11)
    weight, weight_scale = _make_channelwise_fp8_weights(n, k, seed=13)
    bias = torch.randn((n,), dtype=torch.bfloat16, device="cuda") if with_bias else None

    full_x = torch.randn((256, k), dtype=torch.bfloat16, device="cuda")
    full_out = apply_fp8_linear(
        input=full_x,
        weight=weight,
        weight_scale=weight_scale,
        input_scale=None,
        bias=bias,
        use_per_token_if_dynamic=True,
    )

    # Verify numerical accuracy against an FP32 dequantized reference GEMM.
    qinput, x_scale = sglang_per_token_quant_fp8(full_x)
    _assert_close_to_fp32_reference(
        full_out, qinput, weight, x_scale, weight_scale, bias=bias
    )

    # Test single-row, tile-boundary transitions (16, 17, 63, 64, 65, 127, 128, 129), and shuffled order.
    for slice_m in (1, 7, 16, 17, 32, 63, 64, 65, 127, 128, 129):
        sub_out = apply_fp8_linear(
            input=full_x[:slice_m].contiguous(),
            weight=weight,
            weight_scale=weight_scale,
            input_scale=None,
            bias=bias,
            use_per_token_if_dynamic=True,
        )
        torch.testing.assert_close(sub_out, full_out[:slice_m], rtol=0, atol=0)

    perm = torch.randperm(256, device="cuda")
    perm_out = apply_fp8_linear(
        input=full_x[perm].contiguous(),
        weight=weight,
        weight_scale=weight_scale,
        input_scale=None,
        bias=bias,
        use_per_token_if_dynamic=True,
    )
    torch.testing.assert_close(perm_out, full_out[perm], rtol=0, atol=0)


@pytest.mark.parametrize("with_bias", [False, True])
def test_apply_fp8_linear_static_per_tensor_is_batch_invariant(
    batch_invariant_mode, with_bias: bool
):
    """Static per-tensor FP8 linear (direct, deterministic helper & FlashInfer BMM) must be accurate and batch-invariant."""
    n, k = 2048, 2048
    weight, weight_scale, input_scale = _make_per_tensor_fp8_weights(n, k, seed=23)
    bias = torch.randn((n,), dtype=torch.bfloat16, device="cuda") if with_bias else None
    full_x = torch.randn((160, k), dtype=torch.bfloat16, device="cuda")
    qinput, x_scale = static_quant_fp8(full_x, input_scale, repeat_scale=False)

    for fn in (
        lambda x: apply_fp8_linear(
            input=x,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=input_scale,
            bias=bias,
        ),
        lambda x: apply_fp8_linear_deterministic(
            input=x,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=input_scale,
            bias=bias,
        ),
        lambda x: apply_fp8_linear_bmm_flashinfer(
            input=x,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=input_scale,
            bias=bias,
        ),
    ):
        full_out = fn(full_x)
        _assert_close_to_fp32_reference(
            full_out, qinput, weight, x_scale, weight_scale, bias=bias
        )
        for slice_m in (1, 16, 17, 32, 64, 127, 128, 129):
            sub_out = fn(full_x[:slice_m].contiguous())
            torch.testing.assert_close(sub_out, full_out[:slice_m], rtol=0, atol=0)


def test_non_deterministic_mode_bypasses_deterministic_triton_path(monkeypatch):
    """Default non-deterministic mode must not route through _triton_scaled_mm_deterministic."""
    was_enabled = is_batch_invariant_mode_enabled()
    disable_batch_invariant_mode()
    try:
        called = 0

        def fail_if_called(*args, **kwargs):
            nonlocal called
            called += 1
            raise AssertionError("deterministic path should not be called")

        monkeypatch.setattr(
            fp8_utils, "_triton_scaled_mm_deterministic", fail_if_called
        )
        weight, weight_scale = _make_channelwise_fp8_weights(2048, 2048, seed=31)
        x = torch.randn((32, 2048), dtype=torch.bfloat16, device="cuda")
        out = apply_fp8_linear(
            input=x,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=None,
            use_per_token_if_dynamic=True,
        )
        assert called == 0
        assert out.shape == (32, 2048)
    finally:
        if was_enabled:
            enable_batch_invariant_mode()


def test_apply_fp8_linear_deterministic_cuda_graph_replay(batch_invariant_mode):
    """CUDA graph capture and replay must match eager output bit-for-bit."""
    weight, weight_scale = _make_channelwise_fp8_weights(2048, 2048, seed=37)
    bias = torch.randn((2048,), dtype=torch.bfloat16, device="cuda")
    x = torch.randn((16, 2048), dtype=torch.bfloat16, device="cuda")

    def run():
        return apply_fp8_linear(
            input=x,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=None,
            bias=bias,
            use_per_token_if_dynamic=True,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()

    graph.replay()
    before = actual.clone()
    x.copy_(torch.randn_like(x))
    graph.replay()
    expected = run()
    assert not torch.equal(actual, before)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Decode graph replay (M=16) must also match a larger eager prefill batch (M=256).
    prefill_x = torch.randn((256, 2048), dtype=torch.bfloat16, device="cuda")
    prefill_x[:16].copy_(x)
    prefill_out = apply_fp8_linear(
        input=prefill_x,
        weight=weight,
        weight_scale=weight_scale,
        input_scale=None,
        bias=bias,
        use_per_token_if_dynamic=True,
    )
    torch.testing.assert_close(actual, prefill_out[:16], rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
