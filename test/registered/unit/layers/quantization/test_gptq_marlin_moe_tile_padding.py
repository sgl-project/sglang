"""CUDA kernel verification for GPTQ/AutoRound Marlin MoE intermediate tile padding."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.gptq.gptq import (
    GPTQMarlinConfig,
    GPTQMarlinMoEMethod,
)
from sglang.srt.layers.quantization.marlin_utils import check_marlin_supported
from sglang.srt.layers.quantization.utils import get_scalar_types
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_, scalar_types = get_scalar_types()


def _pack_gptq_int4(unpacked_int4: torch.Tensor) -> torch.Tensor:
    """Pack [E, K, N] uint4 values (in 0..15) along dim 1 into int32 [E, K//8, N]."""
    e, k, n = unpacked_int4.shape
    grouped = unpacked_int4.view(e, k // 8, 8, n).to(torch.int32)
    shifts = (
        torch.arange(8, device=unpacked_int4.device, dtype=torch.int32).view(1, 1, 8, 1)
        * 4
    )
    return (grouped << shifts).sum(dim=2, dtype=torch.int32)


def _dequant_gptq_int4(
    qweight: torch.Tensor, scales: torch.Tensor, group_size: int
) -> torch.Tensor:
    """Dequantize [E, K//8, N] packed uint4b8 weights with [E, G, N] scales -> [E, K, N]."""
    e, k8, n = qweight.shape
    shifts = (
        torch.arange(8, device=qweight.device, dtype=torch.int32).view(1, 1, 8, 1) * 4
    )
    unpacked = ((qweight.unsqueeze(2) >> shifts) & 0xF).reshape(
        e, k8 * 8, n
    ).float() - 8.0
    if group_size == -1:
        return unpacked * scales.float()
    return unpacked * scales.float().repeat_interleave(group_size, dim=1)


@pytest.mark.parametrize(
    "hidden_size,intermediate_size,group_size",
    [
        (256, 160, 32),
        (256, 320, 64),
        (256, 160, -1),
    ],
)
def test_gptq_marlin_moe_tile_padding_matches_reference(
    hidden_size: int, intermediate_size: int, group_size: int
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not check_marlin_supported(scalar_types.uint4b8, group_size, has_zp=False):
        pytest.skip("Marlin unsupported on this device")

    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_experts = 4
    top_k = 2
    num_tokens = 6

    x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) * 0.25
    router_logits = torch.randn(
        num_tokens, num_experts, device=device, dtype=torch.float32
    )
    topk_weights, topk_ids = torch.topk(
        torch.softmax(router_logits, dim=-1), k=top_k, dim=-1
    )
    topk_weights = topk_weights.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    w13_int = torch.randint(
        0,
        16,
        (num_experts, hidden_size, 2 * intermediate_size),
        device=device,
        dtype=torch.int32,
    )
    w2_int = torch.randint(
        0,
        16,
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.int32,
    )
    g13 = hidden_size // group_size if group_size > 0 else 1
    g2 = intermediate_size // group_size if group_size > 0 else 1
    w13_scales = (
        torch.rand(num_experts, g13, 2 * intermediate_size, device=device, dtype=dtype)
        * 0.04
        + 0.01
    )
    w2_scales = (
        torch.rand(num_experts, g2, hidden_size, device=device, dtype=dtype) * 0.04
        + 0.01
    )

    w13_qweight = _pack_gptq_int4(w13_int)
    w2_qweight = _pack_gptq_int4(w2_int)

    # FP32 reference before Marlin repack/padding
    w13_fp = _dequant_gptq_int4(w13_qweight, w13_scales, group_size)
    w2_fp = _dequant_gptq_int4(w2_qweight, w2_scales, group_size)
    ref = torch.zeros(num_tokens, hidden_size, device=device, dtype=torch.float32)
    for t in range(num_tokens):
        for slot in range(top_k):
            e = int(topk_ids[t, slot])
            w = float(topk_weights[t, slot])
            h1 = x[t].float() @ w13_fp[e]
            gate, up = h1.split(intermediate_size, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            ref[t] += w * (act @ w2_fp[e])

    quant_config = GPTQMarlinConfig(
        weight_bits=4,
        group_size=group_size,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={},
        full_config={},
    )
    method = GPTQMarlinMoEMethod(quant_config)
    layer = torch.nn.Module()
    layer.moe_tp_size = 1
    layer.intermediate_size_per_partition = intermediate_size
    layer.scheme = None
    moe_cfg = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size,
        activation="silu",
        is_gated=True,
    )
    with patch(
        "sglang.srt.hardware_backend.gpu.quantization.gptq_kernels.get_moe_runner_backend",
        return_value=SimpleNamespace(is_auto=lambda: True),
    ):
        method.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=dtype,
        )
        layer.to(device)
        layer.w13_qweight.data.copy_(w13_qweight)
        layer.w2_qweight.data.copy_(w2_qweight)
        layer.w13_scales.data.copy_(w13_scales)
        layer.w2_scales.data.copy_(w2_scales)
        method.create_moe_runner(layer, moe_cfg)
        method.process_weights_after_loading(layer)

        dispatch = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=router_logits,
            ),
        )
        out = method.apply(layer, dispatch).hidden_states

    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=5e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
