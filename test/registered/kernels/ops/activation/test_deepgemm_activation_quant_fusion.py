# SPDX-License-Identifier: Apache-2.0
"""Preserve the BF16 activation boundary when fusing DeepGEMM's down quantizer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.activation.silu_and_mul_clamp import (
    silu_and_mul_clamp,
    silu_and_mul_contig_post_quant,
)
from sglang.kernels.ops.moe.ep_moe_kernels import tma_align_input_scale
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    sglang_per_token_group_quant_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize(
    "rows,intermediate_size,expected",
    [
        (8192, 256, True),
        (32768, 512, True),
        (65536, 1536, True),
        (262144, 2048, True),
        (294912, 512, True),
        (65536, 8192, True),
        (65537, 4096, False),
        (294912, 8192, False),
        (0, 512, False),
        (4, 512, False),
        (8191, 512, False),
        (294913, 512, False),
        (8192, 128, False),
        (8192, 768, False),
        (8192, 16384, False),
    ],
)
def test_automatic_shape_selection_and_fallback(rows, intermediate_size, expected):
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        _is_fused_activation_quant_shape,
    )

    assert _is_fused_activation_quant_shape(rows, intermediate_size) is expected


@pytest.mark.parametrize(
    "rows,intermediate_size,expected",
    [
        (2047, 640, False),
        (2048, 640, True),
        (114432, 640, True),
        (687872, 640, True),
        (8192, 128, False),
        (8192, 384, False),
        (8192, 512, True),
        (32769, 2560, True),
        (65536, 8192, True),
        (65537, 8192, False),
        (1 << 20, 256, True),
        ((1 << 20) + 1, 256, False),
    ],
)
def test_dense_activation_quant_shape(rows, intermediate_size, expected):
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        _is_dense_activation_quant_shape,
    )

    assert _is_dense_activation_quant_shape(rows, intermediate_size) is expected


def _reference(x, limit=10.0):
    activated = torch.empty(
        (x.shape[0], x.shape[1] // 2), device=x.device, dtype=x.dtype
    )
    if limit is None:
        silu_and_mul(x, activated)
    else:
        silu_and_mul_clamp(x, activated, limit)
    q, scale = sglang_per_token_group_quant_fp8(activated, 128)
    return q, tma_align_input_scale(scale)


@pytest.mark.parametrize(
    "rows,expanded,limit,intermediate,expect_fused",
    [
        pytest.param(8192, False, 10.0, 256, True, id="contiguous"),
        pytest.param(8192, True, 10.0, 256, True, id="expanded-router-weights"),
        pytest.param(8192, False, 8.0, 256, False, id="unsupported-clamp"),
        pytest.param(8192, False, None, 640, True, id="dense"),
        pytest.param(8192, True, None, 640, True, id="dense-expanded"),
        pytest.param(8192, False, None, 2560, True, id="dense-wide"),
        pytest.param(8192, False, None, 384, False, id="dense-fallback"),
        pytest.param(114432, False, None, 640, True, id="dense-large"),
        pytest.param(32, False, None, 640, False, id="dense-small-batch"),
    ],
)
def test_runner_down_quantization(
    monkeypatch, rows, expanded, limit, intermediate, expect_fused
):
    from sglang.kernels.ops.moe import ep_moe_kernels
    from sglang.srt.layers.moe.moe_runner import deep_gemm as dg
    from sglang.srt.layers.moe.utils import MoeA2ABackend

    hidden = 128
    if limit is None:
        expect_fused = expect_fused and torch.cuda.get_device_capability() == (9, 0)
    fp8 = torch.float8_e4m3fn
    gate_up = torch.randn(rows, 2 * intermediate, device="cuda", dtype=torch.bfloat16)
    expected_q, expected_scale = _reference(gate_up, limit)
    runner_input = dg.DeepGemmRunnerInput(
        hidden_states=torch.empty((rows, hidden), device="cuda", dtype=fp8),
        hidden_states_scale=torch.ones((rows, 1), device="cuda"),
        m_indices=torch.zeros(rows, device="cuda", dtype=torch.int32),
        use_masked_gemm=False,
    )
    quant = dg.DeepGemmMoeQuantInfo(
        w13_weight=torch.empty((1, 2 * intermediate, hidden), device="cuda", dtype=fp8),
        w2_weight=torch.empty((1, hidden, intermediate), device="cuda", dtype=fp8),
        use_fp8=True,
    )
    state = {
        "all_tokens": rows,
        "hidden_states_device": gate_up.device,
        "hidden_states_shape": (rows, hidden),
        "deepep_v2_expanded": expanded,
    }
    if expanded:
        weights = torch.linspace(0.0, 1.0, rows, device="cuda")
        state["topk_weights"] = weights
        expected_scale = expected_scale * weights[:, None]

    # Substitute the two GEMMs at the boundaries, keeping the actual runner
    # dispatch, activation, quantization, layout, and row weighting on GPU.
    def grouped_gemm(inputs, weight, output, indices, **recipes):
        if weight[0] is quant.w13_weight:
            output.copy_(gate_up)
        else:
            q, scale = inputs
            assert scale.stride() == (1, rows)
            assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
            assert torch.equal(scale, expected_scale)

    gemm = Mock(side_effect=grouped_gemm)
    align = Mock(wraps=tma_align_input_scale)
    quantize = Mock(wraps=dg.per_token_group_quant)
    monkeypatch.setattr(dg, "per_token_group_quant", quantize)
    monkeypatch.setattr(dg.deep_gemm_wrapper, "grouped_gemm_nt_f8f8bf16_contig", gemm)
    monkeypatch.setattr(dg.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
    monkeypatch.setattr(dg.deep_gemm_wrapper, "DEEPGEMM_NEED_TMA_ALIGNED_SCALES", True)
    monkeypatch.setattr(ep_moe_kernels, "tma_align_input_scale", align)
    monkeypatch.setattr(dg, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    monkeypatch.setattr(dg, "get_parallel", lambda: SimpleNamespace(tp_group=None))
    monkeypatch.setattr(dg, "is_allocation_symmetric", lambda: False)

    runner = dg.DeepGemmRunnerCore(dg.MoeRunnerConfig(swiglu_limit=limit))
    runner.run(runner_input, quant, state)
    assert gemm.call_count == 2
    dense_calls = [
        call
        for call in quantize.call_args_list
        if call.kwargs.get("silu_and_mul_mode") == "dense"
    ]
    assert len(dense_calls) == int(limit is None and expect_fused)
    # Gate/up scales always go through alignment. Only the fallback also
    # aligns down scales; the fused kernel writes the layout directly.
    assert align.call_count == (1 if expect_fused else 2)
    assert state.get("deepep_v2_weight_prefused", False) is expanded


def _fused(x, *, tma_aligned=True, rows_per_cta=None):
    rows, width = x.shape
    hidden = width // 2
    if rows_per_cta is None:
        rows_per_cta = 4 if hidden <= 2048 else 2 if hidden <= 4096 else 1
    q = torch.empty((rows, hidden), device=x.device, dtype=torch.float8_e4m3fn)
    scale = create_per_token_group_quant_fp8_output_scale(
        q.shape, x.device, 128, tma_aligned, tma_aligned, False
    )
    silu_and_mul_contig_post_quant(
        x,
        q,
        scale,
        128,
        swiglu_limit=10.0,
        round_to_bf16=True,
        rows_per_cta=rows_per_cta,
    )
    return q, scale


@pytest.mark.parametrize("rows", [1, 17, 1024, 4237])
@pytest.mark.parametrize("hidden", [256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 8192])
@pytest.mark.parametrize("tma_aligned", [False, True])
def test_bitwise_matches_deepgemm_reference(rows, hidden, tma_aligned):
    # FP32-only fusion changes the scale and FP8 bins near BF16 round boundaries.
    torch.manual_seed(42)
    x = (
        torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 12
    ).contiguous()
    expected_q, expected_s = _reference(x)
    actual_q, actual_s = _fused(x, tma_aligned=tma_aligned)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)
    if tma_aligned:
        assert actual_s.stride(0) == 1
        assert actual_s.stride(1) % 4 == 0


@pytest.mark.parametrize("rows", [8192, 32768])
@pytest.mark.parametrize(
    "intermediate_size", [512, 1024, 1536, 2048, 2560, 3072, 4096, 8192]
)
def test_prefill_shapes_match_deepgemm_reference(rows, intermediate_size):
    # Match the benchmark's large-row workloads, including every CTA branch.
    # This is the local post-SwiGLU MoE width, not model hidden_size.
    torch.manual_seed(43)
    x = torch.randn(
        rows, 2 * intermediate_size, device="cuda", dtype=torch.bfloat16
    ).mul_(12)
    expected_q, expected_s = _reference(x)
    actual_q, actual_s = _fused(x)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)
    assert actual_s.stride(0) == 1
    assert actual_s.stride(1) % 4 == 0


@pytest.mark.parametrize("rows_per_cta", [1, 2, 4, 8])
def test_tail_rows_are_not_dropped(rows_per_cta):
    torch.manual_seed(7)
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    expected_q, expected_s = _reference(x)
    actual_q, actual_s = _fused(x, rows_per_cta=rows_per_cta)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)


def test_zero_and_nan_padding_matches_separate_kernels():
    x = torch.zeros(17, 1024, device="cuda", dtype=torch.bfloat16)
    x[1].fill_(float("nan"))
    expected_q, expected_s = _reference(x)
    actual_q, actual_s = _fused(x)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)


@pytest.mark.parametrize("intermediate_size", [512, 2560, 8192])
@pytest.mark.parametrize("tma_aligned", [False, True])
def test_negative_infinite_gate_preserves_nan(intermediate_size, tma_aligned):
    # Unlike NaN inputs clamped by SwiGLU, a -inf gate produces a NaN
    # during SiLU itself. These are real rows, not unused expert padding.
    x = torch.ones(17, 2 * intermediate_size, device="cuda", dtype=torch.bfloat16)
    rows = [0, 5, 8]
    columns = [0, 127, intermediate_size - 1]
    x[rows, columns] = -float("inf")
    x[5, intermediate_size + 127] = -1
    expected_q, expected_s = _reference(x)
    actual_q, actual_s = _fused(x, tma_aligned=tma_aligned)
    assert torch.isnan(expected_q.float()[rows, columns]).all()
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s.view(torch.int32), expected_s.view(torch.int32))


@pytest.mark.parametrize("round_to_bf16", [False, True])
def test_single_row_contiguous_scale_view(round_to_bf16):
    torch.manual_seed(23)
    x = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
    expected_q = torch.empty(1, 512, device="cuda", dtype=torch.float8_e4m3fn)
    expected_s = torch.empty(1, 4, device="cuda", dtype=torch.float32)
    actual_q = torch.empty_like(expected_q)
    storage = torch.full((2, 8), -12345.0, device="cuda", dtype=torch.float32)
    actual_s = storage[1:2, :4]
    assert actual_s.is_contiguous() and actual_s.stride() == (8, 1)
    for q, scale in [(expected_q, expected_s), (actual_q, actual_s)]:
        silu_and_mul_contig_post_quant(
            x, q, scale, 128, swiglu_limit=10.0, round_to_bf16=round_to_bf16
        )
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)
    assert torch.all(storage[0] == -12345.0)
    assert torch.all(storage[1, 4:] == -12345.0)


@pytest.mark.parametrize("strides", [(2, 33), (1, 8)])
def test_invalid_column_major_scale_strides_are_rejected(strides):
    x = torch.ones(17, 1024, device="cuda", dtype=torch.bfloat16)
    q = torch.empty(17, 512, device="cuda", dtype=torch.float8_e4m3fn)
    storage = torch.empty(256, device="cuda", dtype=torch.float32)
    scale = storage.as_strided((17, 4), strides)
    assert not scale.is_contiguous()
    with pytest.raises(RuntimeError, match="invalid FP32 scale strides"):
        silu_and_mul_contig_post_quant(x, q, scale, 128)


def test_empty_input_does_not_launch_an_empty_grid():
    q, scale = _fused(torch.empty(0, 1024, device="cuda", dtype=torch.bfloat16))
    assert q.shape == (0, 512) and scale.shape == (0, 4)


@pytest.mark.parametrize("intermediate_size", [512, 2048, 2560, 3072, 4096, 8192])
def test_graph_replay_uses_new_input(intermediate_size):
    torch.manual_seed(8)
    x = torch.randn(1025, 2 * intermediate_size, device="cuda", dtype=torch.bfloat16)
    _fused(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_q, actual_s = _fused(x)
    x.normal_()
    graph.replay()
    expected_q, expected_s = _reference(x)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)


def test_existing_fp32_precision_default_is_unchanged():
    torch.manual_seed(19)
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(17, 512, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.empty(17, 4, device="cuda", dtype=torch.float32)
    silu_and_mul_contig_post_quant(x, out, scale, 128, swiglu_limit=10.0)
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(max=10).float()
    up = up.clamp(-10, 10).float()
    activated = gate * torch.sigmoid(gate) * up
    expected_s = activated.reshape(17, 4, 128).abs().amax(-1).clamp_min(1e-10) / 448
    # Rounding the activation to BF16 before absmax violates this FP32 contract.
    torch.testing.assert_close(scale, expected_s, rtol=2e-6, atol=1e-10)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
