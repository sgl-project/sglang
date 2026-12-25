import math

import pytest

# TODO: use interface in cpu.py
import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.amx_utils import CPUQuantMethod
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

kernel = torch.ops.sgl_kernel

torch.manual_seed(1183)

dtype = torch.bfloat16
prepack = True
alpha = 1.702
limit = 7.0

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import (
    BLOCK_K,
    BLOCK_N,
    MXFP4QuantizeUtil,
    factor_for_scale,
    fp8_max,
    fp8_min,
    fp8_w8a8_linear_reference,
    native_fp8_fused_moe,
    precision,
    scaled_weight,
    torch_naive_fused_moe,
    torch_naive_fused_moe_gptoss,
    torch_w8a8_per_column_fused_moe,
    unpack_and_dequant_awq,
)

register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")


def run_fused_experts(
    a,
    w1,
    w2,
    topk_weight,
    topk_ids,
    *,
    quant=CPUQuantMethod.UNQUANT,
    w1_scale=None,
    w2_scale=None,
    w1_zp=None,
    w2_zp=None,
    block_size=None,
    w1_bias=None,
    w2_bias=None,
    alpha=None,
    limit=None,
    is_vnni=True,
    activation=None,
    inplace=False,
):
    return kernel.fused_experts_cpu(
        a,
        w1,
        w2,
        topk_weight,
        topk_ids.to(torch.int32),
        inplace,
        quant,
        w1_scale,
        w2_scale,
        w1_zp,
        w2_zp,
        block_size,
        w1_bias,
        w2_bias,
        alpha,
        limit,
        is_vnni,
        activation,
    )


def make_routing(m, e, topk, dtype, renormalize=False, score=None, return_score=False):
    if score is None:
        score = torch.randn((m, e), dtype=dtype)
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    if renormalize:
        topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True)
    if return_score:
        return topk_weight, topk_ids, score
    return topk_weight, topk_ids


def make_bf16_weights(e, out_dim, in_dim, with_bias=False):
    weight = torch.randn((e, out_dim, in_dim), dtype=dtype) / 10

    if not with_bias:
        return weight

    bias = torch.randn((e, out_dim), dtype=torch.float32) / 10
    return weight, bias


def make_int8_weights(e, out_dim, in_dim, int8_max=127, int8_min=-128):
    weight_fp32 = (torch.rand((e, out_dim, in_dim), dtype=torch.float32) - 0.5) * 2
    weight = (weight_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)
    return weight


def make_fp8_weights(e, out_dim, in_dim):
    weight_fp32 = torch.randn(e, out_dim, in_dim)
    weight = (
        (weight_fp32 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)
    )

    weight_s = (
        torch.rand(e, math.ceil(out_dim / BLOCK_N), math.ceil(in_dim / BLOCK_K))
        * factor_for_scale
    )

    weight_scaled = scaled_weight(weight, weight_s)
    return weight, weight_s, weight_scaled


@pytest.mark.parametrize(
    "m,n,k,topk", [(0, 128, 128, 2), (1, 128, 256, 2), (37, 256, 128, 2)]
)
def test_fp8_w8a8_routed_experts(m, n, k, topk):
    e = 3
    x = torch.randn(m, k, dtype=torch.bfloat16) / math.sqrt(k)
    if m > 1:
        x[0].zero_()
        x[-1, 0] = 4
    weights = [
        (torch.randn(e, rows, cols) * 8).to(torch.float8_e4m3fn)
        for rows, cols in ((2 * n, k), (k, n))
    ]
    scales = [
        torch.rand(e, w.shape[1] // 128, w.shape[2] // 128) * 0.1 for w in weights
    ]
    packed = []
    for w, s in zip(weights, scales):
        per_expert = [
            kernel.fp8_linear_prepack_cpu(wi, si, [128, 128], False)
            for wi, si in zip(w, s)
        ]
        if per_expert[0][0].ndim != 4:
            pytest.skip("native AMX-FP8 BRGEMM is unavailable")
        packed.append(tuple(torch.stack(values) for values in zip(*per_expert)))
    routing_weights, ids = make_routing(m, e, topk, dtype=torch.bfloat16)
    actual = run_fused_experts(
        x,
        packed[0][0],
        packed[1][0],
        routing_weights,
        ids,
        quant=CPUQuantMethod.FP8,
        w1_scale=packed[0][1],
        w2_scale=packed[1][1],
        block_size=[128, 128],
    )
    expected = torch.zeros(m, topk, k, dtype=torch.bfloat16)
    for expert in range(e):
        tokens, slots = torch.where(ids == expert)
        if tokens.numel() == 0:
            continue
        gate_up = fp8_w8a8_linear_reference(
            x[tokens], weights[0][expert], scales[0][expert]
        )
        gate, up = gate_up.float().chunk(2, dim=-1)
        hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
        down = fp8_w8a8_linear_reference(hidden, weights[1][expert], scales[1][expert])
        expected[tokens, slots] = (
            down.float() * routing_weights[tokens, slots, None]
        ).bfloat16()
    expected = expected.float().sum(dim=1).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.08)
    if m:
        with pytest.raises(RuntimeError, match="no bias or clamp"):
            run_fused_experts(
                x,
                packed[0][0],
                packed[1][0],
                routing_weights,
                ids,
                quant=CPUQuantMethod.FP8,
                w1_scale=packed[0][1],
                w2_scale=packed[1][1],
                block_size=[128, 128],
                limit=2.0,
            )


def test_fp8_w8a8_moe_pack_dispatch_and_reload():
    method = Fp8MoEMethod(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    layer = torch.nn.Module()
    layer.moe_runner_config = MoeRunnerConfig(params_dtype=torch.bfloat16)
    original = {}
    for name, shape in (("w13", (2, 256, 128)), ("w2", (2, 128, 128))):
        weight = (torch.randn(shape) * 8).to(torch.float8_e4m3fn)
        scales = torch.rand(shape[0], shape[1] // 128, shape[2] // 128) * 0.1
        original[name] = (weight.clone(), scales.clone())
        setattr(
            layer, f"{name}_weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        setattr(
            layer,
            f"{name}_weight_scale_inv",
            torch.nn.Parameter(scales, requires_grad=False),
        )

    probe, _ = kernel.fp8_linear_prepack_cpu(
        layer.w13_weight[0], layer.w13_weight_scale_inv[0], [128, 128], False
    )
    native = method._pack_cpu_fp8_w8a8_experts(layer)
    assert native == (probe.ndim == 4)
    if native:
        method.moe_runner_config = layer.moe_runner_config
        x = torch.randn(4, 128, dtype=torch.bfloat16) / math.sqrt(128)
        routing_weights, ids = make_routing(4, 2, 2, dtype=torch.bfloat16)
        dispatch = StandardDispatchOutput(
            x, None, StandardTopKOutput(routing_weights, ids, torch.empty(4, 2))
        )
        actual = method.apply(layer, dispatch).hidden_states
        expected = run_fused_experts(
            x,
            layer.w13_weight,
            layer.w2_weight,
            routing_weights,
            ids,
            quant=CPUQuantMethod.FP8,
            w1_scale=layer.w13_weight_scale_inv,
            w2_scale=layer.w2_weight_scale_inv,
            block_size=[128, 128],
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        method.restore_weights_before_loading(layer)

    for name, (weight, scales) in original.items():
        torch.testing.assert_close(
            getattr(layer, f"{name}_weight").view(torch.uint8),
            weight.view(torch.uint8),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            getattr(layer, f"{name}_weight_scale_inv"), scales, atol=0, rtol=0
        )
    layer.moe_runner_config.swiglu_limit = 1.0
    assert not method._pack_cpu_fp8_w8a8_experts(layer)


def make_mxfp4_weights(e, out_dim, in_dim, dtype, with_bias=False):
    weight_bf16 = torch.randn((e, out_dim, in_dim), dtype=dtype) / 10
    weight_q, weight_s = MXFP4QuantizeUtil.quantize(weight_bf16)
    weight_s = weight_s.reshape(e, out_dim, in_dim // 32)
    weight_dq = MXFP4QuantizeUtil.dequantize(weight_q, dtype, weight_s)

    weight_packed, weight_s_packed, _ = kernel.convert_mxfp4_weight_packed(
        weight_q, weight_s, CPUQuantMethod.MXFP4_W4A16
    )

    if not with_bias:
        return weight_dq, weight_packed, weight_s_packed

    bias = torch.randn((e, out_dim), dtype=torch.float32) / 10
    return weight_dq, bias, weight_packed, weight_s_packed


class TestFusedExperts:
    def test_unsupported_activation_is_rejected(self):
        m, n, k, e, topk = 2, 32, 32, 4, 2
        a = torch.randn((m, k), dtype=dtype) / 10
        w1 = make_bf16_weights(e, 2 * n, k)
        w2 = make_bf16_weights(e, k, n)
        topk_weights, topk_ids = make_routing(m, e, topk, dtype=dtype)
        packed_w1 = kernel.convert_weight_packed(w1) if prepack else w1
        packed_w2 = kernel.convert_weight_packed(w2) if prepack else w2

        with pytest.raises(RuntimeError, match="Unsupported activation"):
            run_fused_experts(
                a,
                packed_w1,
                packed_w2,
                topk_weights,
                topk_ids,
                quant=CPUQuantMethod.UNQUANT,
                is_vnni=prepack,
                activation="relu",
            )

    @pytest.mark.parametrize("m", [2, 114])
    @pytest.mark.parametrize("n", [32])
    @pytest.mark.parametrize("k", [32])
    @pytest.mark.parametrize("e", [4])
    @pytest.mark.parametrize("topk", [2])
    @pytest.mark.parametrize("renormalize", [False, True])
    @pytest.mark.parametrize("activation", ["silu", "gelu"])
    def test_bf16_moe(self, m, n, k, e, topk, renormalize, activation):
        a = torch.randn((m, k), dtype=dtype) / 10
        w1 = make_bf16_weights(e, 2 * n, k)
        w2 = make_bf16_weights(e, k, n)
        topk_weights, topk_ids, score = make_routing(
            m,
            e,
            topk,
            dtype=dtype,
            renormalize=renormalize,
            return_score=True,
        )
        torch_output = torch_naive_fused_moe(
            a, w1, w2, score, topk, renormalize, activation=activation
        )

        packed_w1 = kernel.convert_weight_packed(w1) if prepack else w1
        packed_w2 = kernel.convert_weight_packed(w2) if prepack else w2
        fused_output = run_fused_experts(
            a,
            packed_w1,
            packed_w2,
            topk_weights,
            topk_ids,
            quant=CPUQuantMethod.UNQUANT,
            is_vnni=prepack,
            activation=activation,
            inplace=True,
        )

        atol = rtol = precision[torch_output.dtype]
        torch.testing.assert_close(torch_output, fused_output, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("m", [2, 96])
    @pytest.mark.parametrize("n", [32])
    @pytest.mark.parametrize("k", [32])
    @pytest.mark.parametrize("e", [4])
    @pytest.mark.parametrize("topk", [2])
    @pytest.mark.parametrize("renormalize", [False, True])
    def test_bf16_moe_relu2(self, m, n, k, e, topk, renormalize):
        a = torch.randn((m, k), dtype=dtype) / 10
        w1 = make_bf16_weights(e, n, k)
        w2 = make_bf16_weights(e, k, n)
        topk_weights, topk_ids, score = make_routing(
            m,
            e,
            topk,
            dtype=dtype,
            renormalize=renormalize,
            return_score=True,
        )
        torch_output = torch_naive_fused_moe(
            a, w1, w2, score, topk, renormalize, activation="relu2"
        )

        packed_w1 = kernel.convert_weight_packed(w1) if prepack else w1
        packed_w2 = kernel.convert_weight_packed(w2) if prepack else w2
        fused_output = run_fused_experts(
            a,
            packed_w1,
            packed_w2,
            topk_weights,
            topk_ids,
            quant=CPUQuantMethod.UNQUANT,
            is_vnni=prepack,
            activation="relu2",
            inplace=True,
        )

        atol = rtol = precision[torch_output.dtype]
        torch.testing.assert_close(torch_output, fused_output, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "quant",
        [
            CPUQuantMethod.INT8_W8A8,
            CPUQuantMethod.INT4_W4A8,
            CPUQuantMethod.FP8,
            CPUQuantMethod.MXFP4_W4A16,
            CPUQuantMethod.MXFP4_W4A8_INT8,
        ],
    )
    def test_relu2_rejects_quantized_methods(self, quant):
        m, n, k, e, topk = 2, 32, 32, 4, 2
        a = torch.randn((m, k), dtype=dtype) / 10
        w1 = make_bf16_weights(e, n, k)
        w2 = make_bf16_weights(e, k, n)
        topk_weights, topk_ids = make_routing(m, e, topk, dtype=dtype)

        with pytest.raises(RuntimeError):
            run_fused_experts(
                a,
                w1,
                w2,
                topk_weights,
                topk_ids,
                quant=quant,
                is_vnni=False,
                activation="relu2",
            )

    @pytest.mark.parametrize("m", [1, 32])
    @pytest.mark.parametrize("n", [128, 64])
    @pytest.mark.parametrize("k", [128, 64])
    @pytest.mark.parametrize("e", [4])
    @pytest.mark.parametrize("topk", [2])
    @pytest.mark.parametrize("renormalize", [False])
    def test_bf16_moe_bias(self, m, n, k, e, topk, renormalize):
        a = torch.randn((m, k), dtype=dtype) / 10
        w1, w1_b = make_bf16_weights(e, 2 * n, k, with_bias=True)
        w2, w2_b = make_bf16_weights(e, k, n, with_bias=True)
        topk_weight, topk_ids = make_routing(
            m, e, topk, dtype=dtype, renormalize=renormalize
        )
        torch_output = torch_naive_fused_moe_gptoss(
            a,
            w1,
            w2,
            w1_b,
            w2_b,
            topk_weight,
            topk_ids,
            renormalize,
            alpha,
            limit,
            e,
        )
        packed_w1 = kernel.convert_weight_packed(w1)
        packed_w2 = kernel.convert_weight_packed(w2)
        fused_output = run_fused_experts(
            a,
            packed_w1,
            packed_w2,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.UNQUANT,
            w1_bias=w1_b,
            w2_bias=w2_b,
            alpha=alpha,
            limit=limit,
            is_vnni=True,
            inplace=False,
        )
        atol = rtol = precision[torch_output.dtype]
        torch.testing.assert_close(torch_output, fused_output, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("M", [1, 39])
    @pytest.mark.parametrize("N", [128])
    @pytest.mark.parametrize("K", [256])
    @pytest.mark.parametrize("E", [8])
    @pytest.mark.parametrize("topk", [3])
    def test_int8_moe(self, M, N, K, E, topk):
        # Initialize int8 quantization parameters
        int8_factor_for_scale = 1e-2
        int8_max = 127
        int8_min = -128

        # Input tensor
        # M * K
        a = torch.randn((M, K), dtype=dtype) / math.sqrt(K)

        # Generate int8 weights
        w1 = make_int8_weights(E, 2 * N, K, int8_max=int8_max, int8_min=int8_min)
        w2 = make_int8_weights(E, K, N, int8_max=int8_max, int8_min=int8_min)

        # Generate scale for each column (per-column quantization)
        w1_s = torch.rand(E, 2 * N) * int8_factor_for_scale
        w2_s = torch.rand(E, K) * int8_factor_for_scale

        # Calculate routing
        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype)

        ref_out = torch_w8a8_per_column_fused_moe(
            a, w1, w2, w1_s, w2_s, topk_weight, topk_ids, topk
        )

        inplace = True
        packed_w1 = kernel.convert_weight_packed(w1) if prepack else w1
        packed_w2 = kernel.convert_weight_packed(w2) if prepack else w2
        out = run_fused_experts(
            a,
            packed_w1,
            packed_w2,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.INT8_W8A8,
            w1_scale=w1_s,
            w2_scale=w2_s,
            is_vnni=prepack,
            inplace=inplace,
        )

        atol = rtol = precision[ref_out.dtype]
        # Increase the tolerance for large input shapes
        if M > 35:
            atol = rtol = 0.02
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("M", [2, 121])
    @pytest.mark.parametrize("N", [352, 512])
    @pytest.mark.parametrize("K", [256, 320])
    @pytest.mark.parametrize("E", [8])
    @pytest.mark.parametrize("topk", [4])
    @pytest.mark.parametrize("activation", ["silu", "gelu"])
    def test_fp8_moe(self, M, N, K, E, topk, activation):
        a = torch.randn(M, K, dtype=dtype) / math.sqrt(K)

        w1, w1s, w1_scaled = make_fp8_weights(E, 2 * N, K)
        w2, w2s, w2_scaled = make_fp8_weights(E, K, N)

        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype)

        w1 = kernel.convert_weight_packed(w1)
        w2 = kernel.convert_weight_packed(w2)

        ref_out = native_fp8_fused_moe(
            a, w1_scaled, w2_scaled, topk_weight, topk_ids, topk, activation=activation
        )
        out = run_fused_experts(
            a,
            w1,
            w2,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.FP8,
            w1_scale=w1s,
            w2_scale=w2s,
            block_size=[BLOCK_N, BLOCK_K],
            is_vnni=True,
            activation=activation,
            inplace=False,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(ref_out.bfloat16(), out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("m", [1, 32])
    @pytest.mark.parametrize("n", [128, 64])
    @pytest.mark.parametrize("k", [128, 64])
    @pytest.mark.parametrize("e", [4])
    @pytest.mark.parametrize("topk", [2])
    @pytest.mark.parametrize("renormalize", [False])
    def test_fp8_moe_bias(self, m, n, k, e, topk, renormalize):
        a = torch.randn((m, k), dtype=dtype) / 10

        w1, w1s, w1_scaled = make_fp8_weights(e, 2 * n, k)
        w2, w2s, w2_scaled = make_fp8_weights(e, k, n)
        w1_b = torch.randn((e, 2 * n), dtype=torch.float32) / 10

        w2_b = torch.randn((e, k), dtype=torch.float32) / 10

        w1_scaled = w1_scaled.to(dtype)
        w2_scaled = w2_scaled.to(dtype)

        topk_weight, topk_ids = make_routing(
            m, e, topk, dtype=dtype, renormalize=renormalize
        )

        ref_out = torch_naive_fused_moe_gptoss(
            a,
            w1_scaled,
            w2_scaled,
            w1_b,
            w2_b,
            topk_weight,
            topk_ids,
            renormalize,
            alpha,
            limit,
            e,
        )

        w1 = kernel.convert_weight_packed(w1)
        w2 = kernel.convert_weight_packed(w2)

        out = run_fused_experts(
            a,
            w1,
            w2,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.FP8,
            w1_scale=w1s,
            w2_scale=w2s,
            block_size=[BLOCK_N, BLOCK_K],
            w1_bias=w1_b,
            w2_bias=w2_b,
            alpha=alpha,
            limit=limit,
            is_vnni=True,
            inplace=False,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(ref_out.bfloat16(), out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("M", [2, 121])
    @pytest.mark.parametrize("N", [352, 512])
    @pytest.mark.parametrize("K", [256, 320])
    @pytest.mark.parametrize("E", [8])
    @pytest.mark.parametrize("topk", [4])
    @pytest.mark.parametrize("activation", ["silu", "gelu"])
    def test_mxfp4_moe(self, M, N, K, E, topk, activation):
        a = torch.randn(M, K, dtype=dtype) / 10

        w1dq, w1_packed, w1s_packed = make_mxfp4_weights(E, 2 * N, K, dtype=dtype)
        w2dq, w2_packed, w2s_packed = make_mxfp4_weights(E, K, N, dtype=dtype)

        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype)

        ref_out = native_fp8_fused_moe(
            a,
            w1dq.float(),
            w2dq.float(),
            topk_weight,
            topk_ids,
            topk,
            activation=activation,
        )
        out = run_fused_experts(
            a,
            w1_packed,
            w2_packed,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A16,
            w1_scale=w1s_packed,
            w2_scale=w2s_packed,
            is_vnni=True,
            activation=activation,
            inplace=False,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(ref_out.bfloat16(), out, atol=atol, rtol=rtol)

    def test_mxfp4_moe_rejects_wrong_scale_shape(self):
        """A packed MXFP4 scale that lacks a group per 32 weights must be rejected."""
        M, N, K, E, topk = 2, 352, 256, 8, 4
        a = torch.randn(M, K, dtype=dtype) / 10
        _, w1_packed, w1s_packed = make_mxfp4_weights(E, 2 * N, K, dtype=dtype)
        _, w2_packed, w2s_packed = make_mxfp4_weights(E, K, N, dtype=dtype)
        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype)

        with pytest.raises(RuntimeError, match="one scale per 32 weights"):
            run_fused_experts(
                a,
                w1_packed,
                w2_packed,
                topk_weight,
                topk_ids,
                quant=CPUQuantMethod.MXFP4_W4A16,
                w1_scale=w1s_packed[..., :-1].contiguous(),
                w2_scale=w2s_packed,
                is_vnni=True,
                activation="silu",
                inplace=False,
            )

    @pytest.mark.parametrize("m", [1, 32])
    @pytest.mark.parametrize("n", [128, 64])
    @pytest.mark.parametrize("k", [128, 64])
    @pytest.mark.parametrize("e", [4])
    @pytest.mark.parametrize("topk", [2])
    @pytest.mark.parametrize("renormalize", [False])
    def test_mxfp4_moe_bias(self, m, n, k, e, topk, renormalize):
        a = torch.randn((m, k), dtype=dtype) / 10
        w1dq, w1_b, w1_packed, w1s_packed = make_mxfp4_weights(
            e, 2 * n, k, dtype=dtype, with_bias=True
        )
        w2dq, w2_b, w2_packed, w2s_packed = make_mxfp4_weights(
            e, k, n, dtype=dtype, with_bias=True
        )
        topk_weight, topk_ids = make_routing(
            m, e, topk, dtype=dtype, renormalize=renormalize
        )
        torch_output = torch_naive_fused_moe_gptoss(
            a,
            w1dq,
            w2dq,
            w1_b,
            w2_b,
            topk_weight,
            topk_ids,
            renormalize,
            alpha,
            limit,
            e,
        )

        fused_output = run_fused_experts(
            a,
            w1_packed,
            w2_packed,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A16,
            w1_scale=w1s_packed,
            w2_scale=w2s_packed,
            w1_bias=w1_b,
            w2_bias=w2_b,
            alpha=alpha,
            limit=limit,
            is_vnni=True,
            inplace=False,
        )
        atol = rtol = precision[torch_output.dtype]
        torch.testing.assert_close(torch_output, fused_output, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("m", [1, 4, 32])
    @pytest.mark.parametrize("activation", ["silu", "gelu", "swiglu"])
    def test_mxfp4_w4a8_int8_moe(self, m, activation):
        e, n, k, topk = 4, 640, 640, 2
        with_bias = activation == "swiglu"
        a = torch.randn((m, k), dtype=dtype) / 10
        w1_u8 = torch.randint(0, 256, (e, 2 * n, k // 2), dtype=torch.uint8)
        w1_s = torch.randint(123, 127, (e, 2 * n, k // 32), dtype=torch.uint8)
        w2_u8 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8)
        w2_s = torch.randint(123, 127, (e, k, n // 32), dtype=torch.uint8)
        w1_b = torch.randn(e, 2 * n, dtype=torch.float32) * 0.05 if with_bias else None
        w2_b = torch.randn(e, k, dtype=torch.float32) * 0.05 if with_bias else None
        topk_weight, topk_ids = make_routing(m, e, topk, dtype=dtype)

        w1_p16, w1_s16, _ = kernel.convert_mxfp4_weight_packed(
            w1_u8, w1_s, CPUQuantMethod.MXFP4_W4A16
        )
        w2_p16, w2_s16, _ = kernel.convert_mxfp4_weight_packed(
            w2_u8, w2_s, CPUQuantMethod.MXFP4_W4A16
        )
        ref_out = run_fused_experts(
            a,
            w1_p16,
            w2_p16,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A16,
            w1_scale=w1_s16,
            w2_scale=w2_s16,
            w1_bias=w1_b,
            w2_bias=w2_b,
            alpha=alpha if with_bias else None,
            limit=limit if with_bias else None,
            is_vnni=True,
            activation=activation,
            inplace=False,
        )

        w1_p8, w1_cs, w1_sh = kernel.convert_mxfp4_weight_packed(
            w1_u8, w1_s, CPUQuantMethod.MXFP4_W4A8_INT8
        )
        w2_p8, w2_cs, w2_sh = kernel.convert_mxfp4_weight_packed(
            w2_u8, w2_s, CPUQuantMethod.MXFP4_W4A8_INT8
        )
        out = run_fused_experts(
            a,
            w1_p8,
            w2_p8,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A8_INT8,
            w1_scale=w1_cs,
            w2_scale=w2_cs,
            w1_zp=w1_sh,
            w2_zp=w2_sh,
            w1_bias=w1_b,
            w2_bias=w2_b,
            alpha=alpha if with_bias else None,
            limit=limit if with_bias else None,
            is_vnni=True,
            activation=activation,
            inplace=False,
        )
        rel_l2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm()
        assert rel_l2 < 0.03, f"MXFP4_W4A8_INT8 rel_l2={rel_l2:.5f} exceeds 0.03"

    def test_mxfp4_w4a8_int8_zero_group_high_scale(self):
        e, m, n, k, topk = 2, 4, 64, 128, 2
        a = torch.randn((m, k), dtype=dtype) / 10
        w1_u8 = torch.randint(0, 256, (e, 2 * n, k // 2), dtype=torch.uint8)
        w1_s = torch.randint(113, 116, (e, 2 * n, k // 32), dtype=torch.uint8)
        w2_u8 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8)
        w2_s = torch.randint(113, 116, (e, k, n // 32), dtype=torch.uint8)

        # Put all-zero groups (+/-0 nibbles) with scale 127 (>> e_max ~115).
        w1_u8[:, :, :16] = 0x80
        w1_s[:, :, 0] = 127
        w2_u8[:, :, :16] = 0x08
        w2_s[:, :, 0] = 127

        topk_weight, topk_ids = make_routing(m, e, topk, dtype=dtype)

        w1_p16, w1_s16, _ = kernel.convert_mxfp4_weight_packed(
            w1_u8, w1_s, CPUQuantMethod.MXFP4_W4A16
        )
        w2_p16, w2_s16, _ = kernel.convert_mxfp4_weight_packed(
            w2_u8, w2_s, CPUQuantMethod.MXFP4_W4A16
        )
        ref_out = run_fused_experts(
            a,
            w1_p16,
            w2_p16,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A16,
            w1_scale=w1_s16,
            w2_scale=w2_s16,
            is_vnni=True,
            activation="silu",
            inplace=False,
        )

        w1_p8, w1_cs, w1_sh = kernel.convert_mxfp4_weight_packed(
            w1_u8, w1_s, CPUQuantMethod.MXFP4_W4A8_INT8
        )
        w2_p8, w2_cs, w2_sh = kernel.convert_mxfp4_weight_packed(
            w2_u8, w2_s, CPUQuantMethod.MXFP4_W4A8_INT8
        )
        assert int(w1_sh.max()) <= 48 and int(w2_sh.max()) <= 48
        out = run_fused_experts(
            a,
            w1_p8,
            w2_p8,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.MXFP4_W4A8_INT8,
            w1_scale=w1_cs,
            w2_scale=w2_cs,
            w1_zp=w1_sh,
            w2_zp=w2_sh,
            is_vnni=True,
            activation="silu",
            inplace=False,
        )
        rel_l2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm()
        assert rel_l2 < 0.03, f"MXFP4_W4A8_INT8 rel_l2={rel_l2:.5f} exceeds 0.03"

    @pytest.mark.parametrize("M", [1, 6, 1024])
    @pytest.mark.parametrize("N", [512])
    @pytest.mark.parametrize("K", [256])
    @pytest.mark.parametrize("E", [8])
    @pytest.mark.parametrize("topk", [4])
    @pytest.mark.parametrize("activation", ["silu", "gelu"])
    @pytest.mark.parametrize("group_size", [32, 64, 128])
    def test_int4_moe(self, M, N, K, E, topk, activation, group_size):
        a = torch.rand(M, K, dtype=dtype) / math.sqrt(K)

        awq_w13_weight = torch.randint(-127, 128, (E, K, 2 * N // 8)).to(torch.int)
        awq_w13_zero = torch.randint(0, 10, (E, K // group_size, 2 * N // 8)).to(
            torch.int
        )
        awq_w13_scales = (
            torch.rand(E, int(K // group_size), 2 * N) * factor_for_scale
        ).to(torch.bfloat16)

        awq_w2_weight = torch.randint(-127, 128, (E, N, K // 8)).to(torch.int)
        awq_w2_zero = torch.randint(0, 10, (E, N // group_size, K // 8)).to(torch.int)
        awq_w2_scales = (torch.rand(E, int(N // group_size), K) * factor_for_scale).to(
            torch.bfloat16
        )
        bf16_w13_weight = []
        bf16_w2_weight = []
        for i in range(E):
            bf16_w13_weight_i, _ = unpack_and_dequant_awq(
                awq_w13_weight[i], awq_w13_zero[i], awq_w13_scales[i], 4, group_size
            )
            bf16_w2_weight_i, _ = unpack_and_dequant_awq(
                awq_w2_weight[i], awq_w2_zero[i], awq_w2_scales[i], 4, group_size
            )
            bf16_w13_weight.append(bf16_w13_weight_i)
            bf16_w2_weight.append(bf16_w2_weight_i)
        bf16_w13_weight = torch.stack(bf16_w13_weight).detach()
        bf16_w2_weight = torch.stack(bf16_w2_weight).detach()

        score = torch.rand((M, E), dtype=dtype)
        if M > 128:
            score.fill_(-1)
            score[:, :topk] = torch.arange(topk, 0, -1, dtype=dtype)

        ref_out = torch_naive_fused_moe(
            a,
            bf16_w13_weight,
            bf16_w2_weight,
            score,
            topk,
            False,
            activation=activation,
        )
        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype, score=score)
        awq_w13_weight_pack, awq_w13_zero_pack, awq_w13_scales_pack = (
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                awq_w13_weight, awq_w13_zero, awq_w13_scales, 0
            )
        )
        awq_w2_weight_pack, awq_w2_zero_pack, awq_w2_scales_pack = (
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                awq_w2_weight, awq_w2_zero, awq_w2_scales, 0
            )
        )

        out = run_fused_experts(
            a,
            awq_w13_weight_pack,
            awq_w2_weight_pack,
            topk_weight,
            topk_ids,
            quant=CPUQuantMethod.INT4_W4A8,
            w1_scale=awq_w13_scales_pack,
            w2_scale=awq_w2_scales_pack,
            w1_zp=awq_w13_zero_pack,
            w2_zp=awq_w2_zero_pack,
            is_vnni=True,
            activation=activation,
            inplace=False,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(ref_out.bfloat16(), out, atol=atol, rtol=rtol)

        # bf16 routing weights are converted to float like in the other quant methods.
        topk_weight_bf16 = topk_weight.to(torch.bfloat16)
        outs = [
            run_fused_experts(
                a,
                awq_w13_weight_pack,
                awq_w2_weight_pack,
                weights,
                topk_ids,
                quant=CPUQuantMethod.INT4_W4A8,
                w1_scale=awq_w13_scales_pack,
                w2_scale=awq_w2_scales_pack,
                w1_zp=awq_w13_zero_pack,
                w2_zp=awq_w2_zero_pack,
                is_vnni=True,
                inplace=False,
            )
            for weights in (topk_weight_bf16, topk_weight_bf16.float())
        ]
        torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)

    @pytest.mark.parametrize(
        "quant",
        [
            CPUQuantMethod.FP8,
            CPUQuantMethod.MXFP4_W4A16,
            CPUQuantMethod.MXFP4_W4A8_INT8,
            CPUQuantMethod.UNQUANT,
        ],
    )
    @pytest.mark.parametrize("M", [2, 35])
    def test_moe_swiglu_limit(self, quant, M):
        N, K, E, topk = 64, 128, 4, 2
        swiglu_limit = 10.0
        # Scale a so ic0 = a @ w1^T spans beyond [-10, 10] while w2 keeps output O(1).
        a = torch.randn(M, K, dtype=dtype) * 1.5
        topk_weight, topk_ids = make_routing(M, E, topk, dtype=dtype)

        w1_zp = w2_zp = None
        if quant == CPUQuantMethod.FP8:
            w1, w1s, w1_ref = make_fp8_weights(E, 2 * N, K)
            w2, w2s, w2_ref = make_fp8_weights(E, K, N)
            # Keep w2 small so final output magnitude stays within bfloat16 precision.
            w2s = w2s * 0.05
            w2_ref = w2_ref * 0.05
            w1 = kernel.convert_weight_packed(w1)
            w2 = kernel.convert_weight_packed(w2)
            block_size = [BLOCK_N, BLOCK_K]
        elif quant in (CPUQuantMethod.MXFP4_W4A16, CPUQuantMethod.MXFP4_W4A8_INT8):
            w1_q, w1_s = MXFP4QuantizeUtil.quantize(
                torch.randn((E, 2 * N, K), dtype=dtype)
            )
            w1_s = w1_s.reshape(E, 2 * N, K // 32)
            w1_ref = MXFP4QuantizeUtil.dequantize(w1_q, dtype, w1_s)
            w2_q, w2_s = MXFP4QuantizeUtil.quantize(
                torch.randn((E, K, N), dtype=dtype) * 0.005
            )
            w2_s = w2_s.reshape(E, K, N // 32)
            w2_ref = MXFP4QuantizeUtil.dequantize(w2_q, dtype, w2_s)
            w1, w1s, w1_zp = kernel.convert_mxfp4_weight_packed(w1_q, w1_s, quant)
            w2, w2s, w2_zp = kernel.convert_mxfp4_weight_packed(w2_q, w2_s, quant)
            if quant == CPUQuantMethod.MXFP4_W4A16:
                w1_zp = w2_zp = None
            block_size = None
        else:
            w1_ref = torch.randn((E, 2 * N, K), dtype=dtype)
            w2_ref = make_bf16_weights(E, K, N) * 0.05
            w1 = kernel.convert_weight_packed(w1_ref)
            w2 = kernel.convert_weight_packed(w2_ref)
            w1s = w2s = block_size = None

        a_rep = a.view(M, 1, K).repeat(1, topk, 1).reshape(-1, K).float()
        ref_out = torch.zeros(M * topk, K, dtype=torch.float32)
        flat_ids = topk_ids.view(-1)
        for i in range(E):
            mask = flat_ids == i
            if mask.sum():
                ic0 = a_rep[mask] @ w1_ref[i].float().t()
                gate, up = ic0[..., :N], ic0[..., N:]
                ic1 = (
                    (
                        torch.nn.functional.silu(gate.clamp(max=swiglu_limit))
                        * up.clamp(min=-swiglu_limit, max=swiglu_limit)
                    )
                    .to(dtype)
                    .float()
                )
                ref_out[mask] = ic1 @ w2_ref[i].float().t()
        ref_out = (
            (ref_out.view(M, topk, K) * topk_weight.view(M, topk, 1).float())
            .sum(dim=1)
            .to(dtype)
        )

        out = run_fused_experts(
            a,
            w1,
            w2,
            topk_weight,
            topk_ids,
            quant=quant,
            w1_scale=w1s,
            w2_scale=w2s,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            block_size=block_size,
            limit=swiglu_limit,
            is_vnni=True,
            activation="silu",
            inplace=False,
        )

        if quant == CPUQuantMethod.MXFP4_W4A8_INT8:
            rel_l2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm()
            assert rel_l2 < 0.03, f"MXFP4_W4A8_INT8 rel_l2={rel_l2:.5f} exceeds 0.03"
        else:
            atol = rtol = precision[dtype]
            torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
