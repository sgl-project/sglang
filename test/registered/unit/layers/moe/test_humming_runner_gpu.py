"""GPU numerical regressions for the Humming two-GEMM MoE runner."""

import json
import math
import unittest

import torch

from sglang.srt.layers.moe.moe_runner import humming as humming_runner
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestHummingRunnerGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def test_indexed_two_gemms_with_different_m_tiles(self):
        if get_device_sm() != 90:
            self.skipTest("Distinct WGMMA M tiles require SM90")
        self._check_indexed_two_gemms(static_scales=False)

    def test_indexed_two_gemms_with_static_scales(self):
        # Secondary input scales need block-scaled MMA (SM100+), so SM90
        # covers the static per-tensor scales of both GEMMs.
        if get_device_sm() != 90:
            self.skipTest("Static WGMMA regression targets SM90")
        self._check_indexed_two_gemms(static_scales=True)

    def test_indexed_two_gemms_with_secondary_scales(self):
        if get_device_sm() // 10 not in (10, 11):
            self.skipTest("Secondary-scale UMMA regression requires SM100/SM110 family")
        self._check_indexed_two_gemms(static_scales=False, secondary_scales=True)

    def _check_indexed_two_gemms(self, static_scales, secondary_scales=False):
        from humming.schema import HummingInputSchema, HummingWeightSchema
        from humming.utils.weight import dequantize_weight

        torch.manual_seed(42)
        num_experts, hidden_size, intermediate_size = 4, 512, 256
        num_tokens, top_k = 128, 2
        layer = torch.nn.Module()
        layer.hidden_size = hidden_size
        layer.intermediate_size_per_partition = intermediate_size
        layer.params_dtype = torch.bfloat16
        layer.register_buffer(
            "locks", torch.zeros(2048, dtype=torch.int32, device="cuda")
        )
        weight_schema = HummingWeightSchema(
            b_dtype="float4e2m1", bs_dtype="float8e8m0", weight_scale_group_size=32
        )
        input_schema = HummingInputSchema(
            a_dtype="float8e4m3",
            input_scale_group_size=128,
            input_scale_dtype="float32",
        )
        reference_weights = {}
        for sublayer, shape_n, shape_k in (
            ("w13", intermediate_size * 2, hidden_size),
            ("w2", hidden_size, intermediate_size),
        ):
            sublayer_input_schema = input_schema
            if secondary_scales:
                sublayer_input_schema = HummingInputSchema(
                    a_dtype="float8e4m3",
                    input_quant_mode="static_tensor_dynamic_group",
                    input_scale_group_size=32,
                    input_scale_dtype="float8e8m0",
                )
                layer.register_buffer(
                    f"{sublayer}_input_scale_2",
                    torch.tensor([0.7 if sublayer == "w13" else 1.3], device="cuda"),
                )
            elif static_scales:
                sublayer_input_schema = HummingInputSchema(
                    a_dtype="float8e4m3",
                    input_quant_mode="static_tensor",
                    input_scale_dtype="float32",
                )
                layer.register_buffer(
                    f"{sublayer}_input_scale",
                    torch.tensor([0.02 if sublayer == "w13" else 0.125], device="cuda"),
                )
            weights = torch.randn(
                num_experts, shape_n, shape_k, device="cuda", dtype=torch.bfloat16
            )
            weights /= math.sqrt(shape_k)
            tensors = weight_schema.quant_tensor(weights, weight_schema, torch.bfloat16)
            reference_weights[sublayer] = dequantize_weight(
                tensors["weight"],
                tensors.get("weight_scale"),
                tensors.get("zero_point"),
                tensors.get("weight_scale_2"),
                weight_schema.b_dtype,
                packed=True,
            )
            for name, tensor in tensors.items():
                layer.register_parameter(
                    f"{sublayer}_{name}",
                    torch.nn.Parameter(tensor, requires_grad=False),
                )
            humming_runner.HummingMethod.prepare_layer_meta(
                layer=layer,
                shape_n=shape_n,
                shape_k=shape_k,
                weight_schema=weight_schema,
                input_schema=sublayer_input_schema,
                num_experts=num_experts,
                torch_dtype=torch.bfloat16,
                sublayer_name=sublayer,
                tensors=tensors,
            )
            humming_runner.HummingMethod.transform_humming_layer(
                layer, sublayer_name=sublayer
            )

        runner = humming_runner.HummingRunnerCore(
            MoeRunnerConfig(
                num_experts=num_experts,
                num_local_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size,
                top_k=top_k,
                params_dtype=torch.bfloat16,
                activation="silu",
                gate_up_interleaved=False,
            )
        )
        runner.layer = layer
        compute_config = {"gemm_type": "indexed", "use_f16_accum": False}
        configs = {
            "compute_config": compute_config,
            "compute_config_str": json.dumps(compute_config),
        }
        if secondary_scales:
            for sublayer in ("w13", "w2"):
                meta = layer.humming_metas[sublayer]
                self.assertTrue(meta.use_block_scaled_mma)
                self.assertTrue(meta.has_input_scale_2)
                tuning = [
                    [lo, hi, {**selected, "use_stream_k": False}]
                    for lo, hi, selected in humming_runner.HummingMethod.get_default_tuning_configs(
                        layer, gemm_type="indexed", sublayer_name=sublayer
                    )
                ]
                configs[f"{sublayer}_tuning_config"] = tuning
                configs[f"{sublayer}_tuning_config_str"] = json.dumps(tuning)
        else:
            # Fix distinct legal M tiles: heuristics may choose the same tile on H100.
            for sublayer, block_m in (("w13", 32), ("w2", 48)):
                selected = {
                    "mma_type": "wgmma",
                    "block_shape": (block_m, 128, 128),
                    "warp_shape": (block_m, 32, 128),
                    "num_stages": 3,
                    "use_warp_spec": True,
                    "use_tma": True,
                    "use_tma_a": False,
                    "use_tma_as": False,
                    "use_tma_as2": False,
                    "use_tma_c": False,
                    # Direct output gives deterministic eager/graph comparisons.
                    "use_stream_k": False,
                }
                tuning = [[0, 1 << 30, selected]]
                configs[f"{sublayer}_tuning_config"] = tuning
                configs[f"{sublayer}_tuning_config_str"] = json.dumps(tuning)
        runner.humming_gemm_configs["indexed"] = configs
        inputs = torch.randn(
            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        topk_ids = torch.randint(
            num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
        )
        topk_weights = torch.softmax(
            torch.randn(num_tokens, top_k, device="cuda"), dim=-1
        )

        def quantize_reference(values, sublayer):
            if static_scales:
                scale = getattr(layer, f"{sublayer}_input_scale")
                return (values.float() / scale).clamp(-448, 448).to(
                    torch.float8_e4m3fn
                ).float() * scale
            if secondary_scales:
                grouped = values.float().reshape(*values.shape[:-1], -1, 32)
                secondary = getattr(layer, f"{sublayer}_input_scale_2")
                raw_scale = (
                    grouped.abs().amax(dim=-1, keepdim=True) / 448.0
                ).clamp_min(1e-30)
                # E8M0 group scales round up to the next power of two.
                scale = (
                    torch.exp2(torch.ceil(torch.log2(raw_scale / secondary)))
                    * secondary
                )
                return (
                    (grouped / scale).to(torch.float8_e4m3fn).float() * scale
                ).reshape_as(values)
            grouped = values.float().reshape(*values.shape[:-1], -1, 128)
            scales = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0
            return (
                (grouped / scales).to(torch.float8_e4m3fn).float() * scales
            ).reshape_as(values)

        if secondary_scales:
            for sublayer, width in (("w13", hidden_size), ("w2", intermediate_size)):
                probe = inputs[:, :width].contiguous()
                _, group_scale, secondary = runner._prepare_input(
                    probe, sublayer_name=sublayer
                )
                expected_secondary = getattr(layer, f"{sublayer}_input_scale_2")
                torch.testing.assert_close(secondary, expected_secondary)
                raw_scale = (
                    probe.float().reshape(num_tokens, -1, 32).abs().amax(dim=-1) / 448.0
                ).clamp_min(1e-30)
                expected_exponents = (
                    torch.ceil(torch.log2(raw_scale / expected_secondary)) + 127
                ).to(torch.uint8)
                torch.testing.assert_close(
                    group_scale.view(torch.uint8).reshape_as(expected_exponents),
                    expected_exponents,
                    rtol=0,
                    atol=0,
                )

        quantized_inputs = quantize_reference(inputs, "w13")
        reference = torch.zeros_like(inputs, dtype=torch.float32)
        for expert in range(num_experts):
            tokens, slots = torch.where(topk_ids == expert)
            gate_up = (
                quantized_inputs[tokens] @ reference_weights["w13"][expert].T
            ).to(torch.bfloat16)
            gate, up = gate_up.chunk(2, dim=-1)
            activated = (torch.nn.functional.silu(gate.float()) * up.float()).to(
                torch.bfloat16
            )
            down_input = quantize_reference(activated, "w2")
            down_output = (down_input @ reference_weights["w2"][expert].T).to(
                torch.bfloat16
            )
            reference.index_add_(
                0, tokens, down_output.float() * topk_weights[tokens, slots, None]
            )
        reference = reference.to(torch.bfloat16)

        actual = runner._run_indexed_gemm(inputs, topk_weights, topk_ids)
        self.assertTrue(torch.isfinite(actual).all().item())
        relative_error = (
            actual.float() - reference.float()
        ).norm() / reference.float().norm()
        self.assertLess(relative_error.item(), 0.035)

        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            captured = runner._run_indexed_gemm(inputs, topk_weights, topk_ids)
        graph.replay()
        torch.testing.assert_close(captured, actual, rtol=0, atol=0)

    def test_fused_activation_quant_bitwise_parity(self):
        from humming.layer import HummingMethod
        from humming.schema import HummingInputSchema, HummingWeightSchema
        from sgl_kernel import gelu_and_mul, silu_and_mul

        from sglang.kernels.ops.moe.fused_moe_triton_kernels import act_and_mul_triton

        torch.manual_seed(7)
        num_rows, intermediate = 512, 256
        hidden = 512
        sm = get_device_sm()
        cases = [
            ("silu", None, "float8e4m3", 128, "float32"),
            ("gelu", None, "float8e4m3", 128, "float32"),
            ("silu", 7.0, "float8e4m3", 128, "float32"),
            ("silu", None, "bfloat16", 0, None),
            ("gelu", None, "bfloat16", 0, None),
        ]
        if sm // 10 in (10, 11):
            cases.extend(
                [
                    ("silu", None, "float8e4m3", 32, "float8e8m0"),
                    ("silu", 7.0, "float8e4m3", 32, "float8e8m0"),
                    ("gelu", None, "float8e4m3", 32, "float8e8m0"),
                    ("silu", None, "float4e2m1", 32, "float8e8m0"),
                ]
            )

        gate_up = (
            torch.randn(num_rows, intermediate * 2, device="cuda", dtype=torch.bfloat16)
            * 1.5
        )
        weight_schema = HummingWeightSchema(
            b_dtype="float4e2m1", bs_dtype="float8e8m0", weight_scale_group_size=32
        )

        for act, swiglu_limit, a_dtype, gsize, s_dtype in cases:
            with self.subTest(
                act=act, swiglu_limit=swiglu_limit, a_dtype=a_dtype, gsize=gsize
            ):
                layer = torch.nn.Module()
                layer.hidden_size = hidden
                layer.intermediate_size_per_partition = intermediate
                layer.params_dtype = torch.bfloat16
                layer.register_buffer(
                    "locks", torch.zeros(2048, dtype=torch.int32, device="cuda")
                )
                input_schema = (
                    HummingInputSchema(a_dtype="bfloat16")
                    if a_dtype == "bfloat16"
                    else HummingInputSchema(
                        a_dtype=a_dtype,
                        input_scale_group_size=gsize,
                        input_scale_dtype=s_dtype,
                    )
                )
                w = torch.randn(
                    2, hidden, intermediate, device="cuda", dtype=torch.bfloat16
                )
                tensors = weight_schema.quant_tensor(w, weight_schema, torch.bfloat16)
                for name, tensor in tensors.items():
                    layer.register_parameter(
                        f"w2_{name}", torch.nn.Parameter(tensor, requires_grad=False)
                    )
                HummingMethod.prepare_layer_meta(
                    layer=layer,
                    shape_n=hidden,
                    shape_k=intermediate,
                    weight_schema=weight_schema,
                    input_schema=input_schema,
                    num_experts=2,
                    torch_dtype=torch.bfloat16,
                    sublayer_name="w2",
                    tensors=tensors,
                )
                HummingMethod.transform_humming_layer(layer, sublayer_name="w2")
                config = MoeRunnerConfig(
                    num_experts=2,
                    num_local_experts=2,
                    hidden_size=hidden,
                    intermediate_size_per_partition=intermediate,
                    top_k=2,
                    params_dtype=torch.bfloat16,
                    activation=act,
                    swiglu_limit=swiglu_limit,
                )
                runner = humming_runner.HummingRunnerCore(config)
                runner.layer = layer

                # Reference unfused path
                act_buf = torch.empty(
                    num_rows, intermediate, device="cuda", dtype=torch.bfloat16
                )
                if act == "silu" and swiglu_limit is not None:
                    act_and_mul_triton(
                        gateup_output=gate_up,
                        down_input=act_buf,
                        config={},
                        activation="silu",
                        swiglu_limit=float(swiglu_limit),
                    )
                elif act == "silu":
                    silu_and_mul(gate_up, act_buf)
                else:
                    gelu_and_mul(gate_up, act_buf)

                ref_out, ref_scale, ref_scale2 = runner._prepare_input(
                    act_buf, sublayer_name="w2"
                )

                # Fused path
                fused_buf = torch.empty_like(ref_out)
                buf_key = (
                    "activation_output"
                    if a_dtype == "bfloat16"
                    else "quanted_down_input"
                )
                fused_out, fused_scale, fused_scale2 = runner._prepare_down_input(
                    {"gate_up_output": gate_up, buf_key: fused_buf}
                )

                self.assertIsNone(fused_scale2)
                self.assertIsNone(ref_scale2)
                torch.testing.assert_close(
                    fused_out.view(torch.uint8),
                    ref_out.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                if ref_scale is not None:
                    torch.testing.assert_close(
                        fused_scale.view(torch.uint8),
                        ref_scale.view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )

    def test_mxfp8_and_mxfp4_fused_indexed_and_grouped_gemms(self):
        if get_device_sm() // 10 not in (10, 11):
            self.skipTest(
                "Native MXFP8/MXFP4 UMMA regression requires SM100/SM110 family"
            )
        from humming.schema import HummingInputSchema, HummingWeightSchema
        from humming.utils.weight import dequantize_weight

        torch.manual_seed(123)
        num_experts, hidden_size, intermediate_size = 4, 512, 256
        num_tokens, top_k = 64, 2
        weight_schema = HummingWeightSchema(
            b_dtype="float4e2m1", bs_dtype="float8e8m0", weight_scale_group_size=32
        )

        for a_dtype, act, swiglu_limit in (
            ("float8e4m3", "silu", None),
            ("float8e4m3", "silu", 7.0),
            ("float8e4m3", "gelu", None),
            ("float4e2m1", "silu", None),
            ("bfloat16", "silu", None),
        ):
            with self.subTest(a_dtype=a_dtype, act=act, swiglu_limit=swiglu_limit):
                layer = torch.nn.Module()
                layer.hidden_size = hidden_size
                layer.intermediate_size_per_partition = intermediate_size
                layer.params_dtype = torch.bfloat16
                layer.register_buffer(
                    "locks", torch.zeros(2048, dtype=torch.int32, device="cuda")
                )
                input_schema = (
                    HummingInputSchema(a_dtype="bfloat16")
                    if a_dtype == "bfloat16"
                    else HummingInputSchema(
                        a_dtype=a_dtype,
                        input_scale_group_size=32,
                        input_scale_dtype="float8e8m0",
                    )
                )
                reference_weights = {}
                for sublayer, shape_n, shape_k in (
                    ("w13", intermediate_size * 2, hidden_size),
                    ("w2", hidden_size, intermediate_size),
                ):
                    weights = torch.randn(
                        num_experts,
                        shape_n,
                        shape_k,
                        device="cuda",
                        dtype=torch.bfloat16,
                    ) / math.sqrt(shape_k)
                    tensors = weight_schema.quant_tensor(
                        weights, weight_schema, torch.bfloat16
                    )
                    reference_weights[sublayer] = dequantize_weight(
                        tensors["weight"],
                        tensors.get("weight_scale"),
                        tensors.get("zero_point"),
                        tensors.get("weight_scale_2"),
                        weight_schema.b_dtype,
                        packed=True,
                    )
                    for name, tensor in tensors.items():
                        layer.register_parameter(
                            f"{sublayer}_{name}",
                            torch.nn.Parameter(tensor, requires_grad=False),
                        )
                    humming_runner.HummingMethod.prepare_layer_meta(
                        layer=layer,
                        shape_n=shape_n,
                        shape_k=shape_k,
                        weight_schema=weight_schema,
                        input_schema=input_schema,
                        num_experts=num_experts,
                        torch_dtype=torch.bfloat16,
                        sublayer_name=sublayer,
                        tensors=tensors,
                    )
                    humming_runner.HummingMethod.transform_humming_layer(
                        layer, sublayer_name=sublayer
                    )

                config = MoeRunnerConfig(
                    num_experts=num_experts,
                    num_local_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size,
                    top_k=top_k,
                    params_dtype=torch.bfloat16,
                    activation=act,
                    swiglu_limit=swiglu_limit,
                )
                runner = humming_runner.HummingRunnerCore(config)
                runner.layer = layer

                inputs = torch.randn(
                    num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
                )
                topk_ids = torch.randint(
                    num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
                )
                topk_weights = torch.softmax(
                    torch.randn(num_tokens, top_k, device="cuda"), dim=-1
                )

                # Reference in FP32 using the same quantized inputs as the runner
                e2m1_lut = torch.tensor(
                    [
                        0.0,
                        0.5,
                        1.0,
                        1.5,
                        2.0,
                        3.0,
                        4.0,
                        6.0,
                        -0.0,
                        -0.5,
                        -1.0,
                        -1.5,
                        -2.0,
                        -3.0,
                        -4.0,
                        -6.0,
                    ],
                    device="cuda",
                    dtype=torch.float32,
                )

                def dequant_act(
                    values, sublayer, cur_dtype=a_dtype, cur_runner=runner, lut=e2m1_lut
                ):
                    if cur_dtype == "bfloat16":
                        return values.float()
                    q_val, q_scale, _ = cur_runner._prepare_input(
                        values, sublayer_name=sublayer
                    )
                    scale = torch.exp2(
                        q_scale.view(torch.uint8).float() - 127.0
                    ).unsqueeze(-1)
                    if cur_dtype == "float8e4m3":
                        vals = q_val.float()
                    else:
                        raw = q_val.view(torch.uint8)
                        lo = lut[(raw & 0xF).long()]
                        hi = lut[((raw >> 4) & 0xF).long()]
                        vals = torch.stack((lo, hi), dim=-1).flatten(-2)
                    return (
                        vals.reshape(*values.shape[:-1], -1, 32) * scale
                    ).reshape_as(values)

                quantized_inputs = dequant_act(inputs, "w13")
                reference = torch.zeros_like(inputs, dtype=torch.float32)
                for expert in range(num_experts):
                    tokens, slots = torch.where(topk_ids == expert)
                    gate_up = (
                        quantized_inputs[tokens]
                        @ reference_weights["w13"][expert].float().T
                    ).to(torch.bfloat16)
                    gate, up = gate_up.chunk(2, dim=-1)
                    if act == "silu":
                        g, u = gate.float(), up.float()
                        if swiglu_limit is not None:
                            g = g.clamp(max=swiglu_limit)
                            u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
                        activated = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
                    else:
                        activated = (
                            torch.nn.functional.gelu(gate.float()) * up.float()
                        ).to(torch.bfloat16)
                    down_in = dequant_act(activated, "w2")
                    down_output = (
                        down_in @ reference_weights["w2"][expert].float().T
                    ).to(torch.bfloat16)
                    reference.index_add_(
                        0,
                        tokens,
                        down_output.float() * topk_weights[tokens, slots, None],
                    )
                reference = reference.to(torch.bfloat16)

                tol = 0.035
                actual_idx = runner._run_indexed_gemm(inputs, topk_weights, topk_ids)
                self.assertTrue(torch.isfinite(actual_idx).all().item())
                rel_idx = (
                    actual_idx.float() - reference.float()
                ).norm() / reference.float().norm()
                self.assertLess(rel_idx.item(), tol)

                actual_grp = runner._run_grouped_contiguous_gemm(
                    inputs, topk_weights, topk_ids
                )
                self.assertTrue(torch.isfinite(actual_grp).all().item())
                rel_grp = (
                    actual_grp.float() - reference.float()
                ).norm() / reference.float().norm()
                self.assertLess(rel_grp.item(), tol)

                # CUDA Graph capture & replay parity
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    captured = runner._run_indexed_gemm(inputs, topk_weights, topk_ids)
                graph.replay()
                torch.testing.assert_close(captured, actual_idx, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
