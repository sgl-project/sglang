import math

import pytest

# TODO: use interface in cpu.py
import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.amx_utils import CPUQuantMethod

kernel = torch.ops.sgl_kernel

torch.manual_seed(1183)

dtype = torch.bfloat16
prepack = True
alpha = 1.702
limit = 7.0

from sglang.srt.configs.bailing_moe_v2 import BailingMoeV2Config
from sglang.srt.models.bailing_moe import BailingMoESparseMoeBlock
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import (
    BLOCK_K,
    BLOCK_N,
    MXFP4QuantizeUtil,
    factor_for_scale,
    fp8_max,
    fp8_min,
    native_fp8_fused_moe,
    precision,
    scaled_weight,
    torch_naive_fused_moe,
    torch_naive_fused_moe_gptoss,
    torch_w8a8_per_column_fused_moe,
    unpack_and_dequant_awq,
)
from sglang.test.test_utils import published_topology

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
            CPUQuantMethod.FP8_W8A16,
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
            quant=CPUQuantMethod.FP8_W8A16,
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
            quant=CPUQuantMethod.FP8_W8A16,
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
        "quant,activation",
        [
            (CPUQuantMethod.INT4_W4A8, "gelu"),
            (CPUQuantMethod.MXFP4_W4A8_INT8, "silu"),
            (CPUQuantMethod.FP8_W8A16, "silu"),
        ],
    )
    def test_w4a8_moe_skewed_prefill(self, quant, activation):
        """Exercise hot-expert splitting, LPT snake-fold (n > num_threads), Stage 2 pre-unpack
        (mixed BRGEMM + small-M experts), and multi-KB accumulation (K > 512)."""
        torch.manual_seed(42)
        E, topk, N, K, M = 64, 4, 64, 1024, 320
        dtype = torch.bfloat16
        a = torch.randn((M, K), dtype=dtype) * 0.1

        # Expert 0 gets all M=320 tokens (10 BLOCK_M blocks > split_thresh), experts 1..31 get ~29
        # tokens each (BRGEMM, b2_slot >= 0), and experts 32..63 get 1 token each (small-M,
        # b2_slot < 0 -> nullptr B_tmp); total ranges > num_threads exercises LPT snake-fold.
        row_idx = torch.arange(M, dtype=torch.int32)
        topk_ids = torch.empty((M, topk), dtype=torch.int32)
        topk_ids[:, 0] = 0
        topk_ids[:, 1] = 1 + (row_idx % 31)
        topk_ids[:, 2] = 1 + ((row_idx + 1) % 31)
        topk_ids[:, 3] = torch.where(
            row_idx < 32, 32 + row_idx, 1 + ((row_idx + 2) % 31)
        )
        topk_weight = torch.full((M, topk), 1.0 / topk, dtype=torch.float32)

        block_size = None
        if quant == CPUQuantMethod.INT4_W4A8:
            gs = 32
            w1 = torch.randint(-128, 128, (E, K // 8, 2 * N), dtype=torch.int32)
            w2 = torch.randint(-128, 128, (E, N // 8, K), dtype=torch.int32)
            z1 = torch.full((E, K // gs, 2 * N // 8), 0x77777777, dtype=torch.int32)
            z2 = torch.full((E, N // gs, K // 8), 0x77777777, dtype=torch.int32)
            s1 = (torch.rand((E, K // gs, 2 * N)) * 0.05 + 0.01).to(dtype)
            s2 = (torch.rand((E, N // gs, K)) * 0.05 + 0.01).to(dtype)
            w1p, z1p, s1p = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                w1, z1, s1, 1, is_symmetric=True
            )
            w2p, z2p, s2p = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                w2, z2, s2, 1, is_symmetric=True
            )
        elif quant == CPUQuantMethod.FP8_W8A16:
            block_size = [128, 128]
            w1 = torch.randn((E, 2 * N, K)).clamp(-4, 4).to(torch.float8_e4m3fn)
            w2 = torch.randn((E, K, N)).clamp(-4, 4).to(torch.float8_e4m3fn)
            s1 = torch.rand((E, (2 * N + 127) // 128, (K + 127) // 128)) * 0.01
            s2 = torch.rand((E, (K + 127) // 128, (N + 127) // 128)) * 0.01
            w1p = torch.ops.sgl_kernel.convert_weight_packed(w1)
            w2p = torch.ops.sgl_kernel.convert_weight_packed(w2)
            s1p, s2p, z1p, z2p = s1, s2, None, None
        else:
            w1 = torch.randint(0, 256, (E, 2 * N, K // 2), dtype=torch.uint8)
            w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
            s1 = torch.randint(120, 130, (E, 2 * N, K // 32), dtype=torch.uint8)
            s2 = torch.randint(120, 130, (E, K, N // 32), dtype=torch.uint8)
            w1p, s1p, z1p = torch.ops.sgl_kernel.convert_mxfp4_weight_packed(
                w1, s1, int(quant)
            )
            w2p, s2p, z2p = torch.ops.sgl_kernel.convert_mxfp4_weight_packed(
                w2, s2, int(quant)
            )

        out = run_fused_experts(
            a,
            w1p,
            w2p,
            topk_weight,
            topk_ids,
            quant=quant,
            w1_scale=s1p,
            w2_scale=s2p,
            w1_zp=z1p,
            w2_zp=z2p,
            block_size=block_size,
            is_vnni=True,
            activation=activation,
            inplace=False,
        )
        # Strict bit-exact batch invariance against M=1 row-by-row execution for W4A8;
        # FP8 W8A16 compares BRGEMM (prefill) against tinygemm (M=1) within BF16 tolerance.
        tol = 1e-2 if quant == CPUQuantMethod.FP8_W8A16 else 0
        for row in (0, 1, 31, 32, 159, 319):
            ref = run_fused_experts(
                a[row : row + 1],
                w1p,
                w2p,
                topk_weight[row : row + 1],
                topk_ids[row : row + 1],
                quant=quant,
                w1_scale=s1p,
                w2_scale=s2p,
                w1_zp=z1p,
                w2_zp=z2p,
                block_size=block_size,
                is_vnni=True,
                activation=activation,
                inplace=False,
            )
            torch.testing.assert_close(out[row : row + 1], ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "quant",
        [
            CPUQuantMethod.FP8_W8A16,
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
        if quant == CPUQuantMethod.FP8_W8A16:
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


@pytest.mark.parametrize("block_cls", [BailingMoESparseMoeBlock, DeepseekV2MoE])
def test_routed_scaling_factor(block_cls):
    """An expert block scales its routed output by routed_scaling_factor exactly once."""

    def run(factor):
        config = BailingMoeV2Config(
            hidden_size=64,
            num_attention_heads=1,
            moe_intermediate_size=64,
            num_experts=32,
            num_shared_experts=1,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=factor,
            moe_router_enable_expert_bias=True,
            # The names DeepSeek uses for the same settings.
            n_routed_experts=32,
            n_shared_experts=1,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
        )
        torch.set_default_dtype(dtype)
        try:
            block = block_cls(layer_id=0, config=config)
        finally:
            torch.set_default_dtype(torch.float32)
        generator = torch.Generator().manual_seed(0)
        for name, param in block.named_parameters():
            if "shared" in name or "bias" in name:
                param.data.zero_()
            else:
                param.data.normal_(0, 0.1, generator=generator)
        for module in block.modules():
            if hasattr(module, "quant_method"):
                module.quant_method.process_weights_after_loading(module)
        return block(x.clone()).float()

    x = torch.randn(8, 64, dtype=dtype)
    with (
        published_topology(device="cpu"),
        get_parallel().override(tp_group=None, attn_tp_group=None),
        torch.no_grad(),
    ):
        torch.testing.assert_close(run(2.5), 2.5 * run(1.0), atol=0.02, rtol=0.02)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
