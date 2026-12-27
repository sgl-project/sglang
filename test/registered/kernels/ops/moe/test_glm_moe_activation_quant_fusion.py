# SPDX-License-Identifier: Apache-2.0
"""Check clamped BF16 SwiGLU and FP8 dispatch at the Triton GEMM boundary."""

import sys
from importlib import import_module
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
from sglang.kernels.ops.quantization.per_token_group_quant import per_token_group_quant
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.mark.parametrize(
    "tokens,tma,down_group,fused",
    [
        (20000, False, 128, True),  # 160,000 routed rows, 1,024 gate/up columns
        (1024, False, 128, True),
        (1024, True, 128, True),
        (1023, False, 128, False),
        (1008, True, 128, False),
        (1024, False, 64, False),
    ],
)
def test_triton_down_input(monkeypatch, tokens, tma, down_group, fused):
    runner = import_module("sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe")
    activation = import_module("sglang.kernels.ops.activation.silu_and_mul_clamp")
    quantize = Mock(wraps=activation.silu_and_mul_contig_post_quant)
    monkeypatch.setattr(activation, "silu_and_mul_contig_post_quant", quantize)
    runtime = Mock()
    runtime.moe.enable_fused_moe_sum_all_reduce = False
    monkeypatch.setattr(runner, "get_exec", lambda: runtime)
    monkeypatch.setattr(runner, "is_batch_invariant_mode_enabled", lambda: False)
    experts, topk, hidden = 8, 8, 128
    rows = tokens * topk
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(tokens, 1)
    w1 = x.new_empty((experts, 1024, hidden), dtype=torch.float8_e4m3fn)
    w2 = x.new_empty((experts, hidden, 512), dtype=torch.float8_e4m3fn)

    # Stub only the GEMMs. Exercise the real activation, quantization and dispatch.
    gate_up = None

    def gemm(a, w, bias, out, scale, *args, **kwargs):
        nonlocal gate_up
        if w is w1:
            out.normal_(std=12)
            out[0, 0] = -float("inf")
            out[0, 512] = 1.0
            out[rows:].fill_(float("nan"))
            gate_up = out
            return
        assert w is w2
        reference = x.new_empty((gate_up.shape[0], 512))
        silu_and_mul_clamp(gate_up, reference, 10)
        if fused:
            assert a.dtype == torch.float8_e4m3fn
            expected, scales = per_token_group_quant(reference, group_size=128)
            assert torch.equal(a.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(scale, scales)
        elif tma:
            # The ordinary TMA path quantizes only valid sorted rows.
            expected, scales = per_token_group_quant(reference[:rows], group_size=128)
            assert torch.equal(a[:rows].view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(scale[:rows], scales)
        else:
            assert scale is None
            torch.testing.assert_close(a, reference, rtol=0, atol=0, equal_nan=True)
        out.zero_()

    monkeypatch.setattr(runner, "invoke_fused_moe_kernel", gemm)
    block = 16
    sorted_ids = (
        torch.arange(rows, device="cuda", dtype=torch.int32)
        .view(tokens, topk)
        .t()
        .contiguous()
    )
    # The TMA cases use whole blocks so valid expert rows form a prefix.
    blocks = (tokens + block - 1) // block
    if tma:
        sorted_ids = torch.nn.functional.pad(
            sorted_ids.flatten(), (0, (experts + 1) * (block - 1)), value=rows
        )
    runner._fused_moe_kernel_sequence(
        x,
        w1,
        w2,
        torch.ones_like(ids, dtype=torch.float32),
        ids,
        sorted_ids.flatten(),
        torch.arange(experts, device="cuda", dtype=torch.int32).repeat_interleave(
            blocks
        ),
        torch.tensor([rows], device="cuda", dtype=torch.int32),
        {"BLOCK_SIZE_M": block},
        None,
        tma,
        False,
        b1=None,
        b2=None,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        w1_scale=None,
        w2_scale=None,
        w1_zp=None,
        w2_zp=None,
        a1_scale=None,
        a2_scale=None,
        block_shape=[128, 128],
        w2_block_shape=[128, down_group],
        activation="silu",
        is_gated=True,
        no_combine=True,
        inplace=False,
        apply_router_weight_on_input=False,
        routed_scaling_factor=None,
        gemm1_alpha=None,
        gemm1_limit=None,
        filter_expert=False,
        swiglu_limit=10.0,
    )
    assert quantize.call_count == int(fused)


if __name__ == "__main__":
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
