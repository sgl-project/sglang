"""Batch-invariance tests for FP8 linear dispatch under deterministic mode."""

from __future__ import annotations

import pytest
import torch

from sglang.srt.batch_invariant_ops import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    is_batch_invariant_mode_enabled,
)
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    apply_fp8_linear_bmm_flashinfer,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)):
    pytest.skip(
        "FP8 linear batch-invariance tests require CUDA SM89+",
        allow_module_level=True,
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


@pytest.mark.parametrize("n,k", [(2048, 2048), (6144, 2048), (1536, 3072)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_apply_fp8_linear_dynamic_per_token_is_batch_invariant(
    batch_invariant_mode, n: int, k: int, with_bias: bool
):
    """Online dynamic per-token FP8 linear must produce identical rows across M."""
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

    # Test single-row, block_m boundary transitions (16, 17, 128, 129), and shuffled order.
    for slice_m in (1, 7, 16, 17, 32, 64, 128, 129):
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
    """Static per-tensor FP8 linear (direct & FlashInfer BMM entrypoints) must be batch-invariant."""
    n, k = 2048, 2048
    weight, weight_scale, input_scale = _make_per_tensor_fp8_weights(n, k, seed=23)
    bias = torch.randn((n,), dtype=torch.bfloat16, device="cuda") if with_bias else None
    full_x = torch.randn((160, k), dtype=torch.bfloat16, device="cuda")

    for fn in (
        lambda x: apply_fp8_linear(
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
        for slice_m in (1, 16, 17, 128, 129):
            sub_out = fn(full_x[:slice_m].contiguous())
            torch.testing.assert_close(sub_out, full_out[:slice_m], rtol=0, atol=0)
