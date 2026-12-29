# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

"""Tests for Arm64 dynamic INT8 and unquantized BF16 experts."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")

import itertools
import math
import platform
import unittest
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers import neon_utils
from sglang.srt.layers.amx_utils import CPUQuantMethod
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.cpu_graph_runner import register_fake_ops
from sglang.srt.runtime_context import get_context
from sglang.test.cpu_test_utils import (
    precision,
    torch_naive_moe,
    torch_w8a8_per_column_fused_moe,
)
from sglang.test.test_utils import CustomTestCase

kernel = torch.ops.sgl_kernel
IS_ARM64 = platform.machine().lower() in ("aarch64", "arm64")

torch.manual_seed(128)


class TestFusedExpertsInt8(CustomTestCase):
    M = [1, 6, 32, 64]
    N = [256, 512]
    K = [256, 512]
    E = [8]
    topk = [4]

    def _int8_moe(self, M, N, K, E, topk):
        dtype = torch.bfloat16
        # Arm64 INT8 MoE currently uses the unpacked, out-of-place path.
        prepack = not IS_ARM64

        int8_factor_for_scale = 1e-2
        int8_max = 127
        int8_min = -128

        a = torch.randn((M, K), dtype=dtype) / math.sqrt(K)

        w1_fp32 = (torch.rand((E, 2 * N, K), dtype=torch.float32) - 0.5) * 2
        w1 = (w1_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        w2_fp32 = (torch.rand((E, K, N), dtype=torch.float32) - 0.5) * 2
        w2 = (w2_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        w1_s = torch.rand(E, 2 * N, device=w1_fp32.device) * int8_factor_for_scale
        w2_s = torch.rand(E, K, device=w2_fp32.device) * int8_factor_for_scale

        score = torch.randn((M, E), dtype=dtype)
        score = torch.softmax(score, dim=-1, dtype=torch.float32)
        topk_weight, topk_ids = torch.topk(score, topk)

        ref_out = torch_w8a8_per_column_fused_moe(
            a, w1, w2, w1_s, w2_s, topk_weight, topk_ids, topk
        )

        inplace = not IS_ARM64
        packed_w1 = kernel.convert_weight_packed(w1) if prepack else w1
        packed_w2 = kernel.convert_weight_packed(w2) if prepack else w2
        out = kernel.fused_experts_cpu(
            a,
            packed_w1,
            packed_w2,
            topk_weight,
            topk_ids.to(torch.int32),
            inplace,
            CPUQuantMethod.INT8_W8A8,
            w1_s,
            w2_s,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            prepack,
        )

        atol = rtol = precision[ref_out.dtype]
        if IS_ARM64:
            atol = rtol = 0.03
        elif M > 35:
            atol = rtol = 0.02
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

    def test_int8_moe(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.E,
            self.topk,
        ):
            with self.subTest(
                M=params[0],
                N=params[1],
                K=params[2],
                E=params[3],
                topk=params[4],
            ):
                self._int8_moe(*params)


@unittest.skipUnless(
    IS_ARM64 and torch.cpu.get_capabilities().get("bf16"),
    "requires an Arm CPU with BF16 instructions",
)
class TestFusedExpertsBF16(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )

    def make_layer(self, dtype=torch.bfloat16, intermediate=96, activation="silu"):
        layer = torch.nn.Module()
        layer.num_experts = 4
        layer.moe_ep_size = 1
        layer.moe_runner_config = MoeRunnerConfig(top_k=2, activation=activation)
        method = UnquantizedFusedMoEMethod()
        method.moe_runner_config = layer.moe_runner_config
        method.create_weights(layer, layer.num_experts, 64, intermediate, dtype)
        rng = torch.Generator().manual_seed(17)
        for weight in layer.parameters():
            weight.normal_(std=0.1, generator=rng)
        return layer, method

    def make_dispatch(self, num_tokens):
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(num_tokens, 64, dtype=torch.bfloat16, generator=rng)
        logits = torch.randn(num_tokens, 4, generator=rng)
        weights, ids = logits.softmax(-1).topk(2)
        weights /= weights.sum(-1, keepdim=True)
        if num_tokens > 1:
            # One fully dropped token and one token with a remaining local expert.
            ids[0, :] = -1
            ids[1, 0] = -1
        return StandardDispatchOutput(
            x, None, StandardTopKOutput(weights, ids.to(torch.int32), logits)
        )

    def reference(self, dispatch, w13, w2):
        x = dispatch.hidden_states
        weights, ids, _ = dispatch.topk_output
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(w13.shape[0]):
            rows, slots = torch.where(ids == expert)
            partial = torch_naive_moe(
                x[rows], w13[expert], w2[expert], None, None, torch.float32
            )
            result.index_add_(0, rows, partial * weights[rows, slots, None])
        return result.to(x.dtype)

    def test_forward(self):
        layer, method = self.make_layer()
        w13, w2 = layer.w13_weight.clone(), layer.w2_weight.clone()
        self.assertFalse(method.weights_packed_for_neon_bf16)
        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        self.assertEqual(layer.neon_moe_activation, "silu")

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            for tokens in (0, 1, 7):
                with self.subTest(tokens=tokens):
                    dispatch = self.make_dispatch(tokens)
                    expected = self.reference(dispatch, w13, w2)
                    out = method.forward_cpu(layer, dispatch).hidden_states
                    torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)
        calls = sum(
            event.count
            for event in prof.key_averages()
            if event.key == "sgl_kernel::fused_experts_cpu"
        )
        self.assertEqual(calls, 3)

    def test_unpacked_layer_uses_native_moe(self):
        layer, method = self.make_layer(intermediate=48)
        method.process_weights_after_loading(layer)
        self.assertFalse(method.weights_packed_for_neon_bf16)
        dispatch = self.make_dispatch(1)
        expected = self.reference(dispatch, layer.w13_weight, layer.w2_weight)
        with patch.object(kernel, "fused_experts_cpu") as fused:
            out = method.forward_cpu(layer, dispatch).hidden_states
        fused.assert_not_called()
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)

    def test_bf16_dispatch_requires_packed_weights(self):
        layer, method = self.make_layer()
        dispatch = self.make_dispatch(7)
        weights, ids, _ = dispatch.topk_output
        x = dispatch.hidden_states
        original_input = x.clone()
        expected = self.reference(dispatch, layer.w13_weight, layer.w2_weight)

        def run(mode, *, inplace=False):
            return kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                weights,
                ids.long(),
                inplace=inplace,
                moe_comp_method=mode,
                w1_scale=None,
                w2_scale=None,
                w1_zero=None,
                w2_zero=None,
                block_size=None,
                w1_bias=None,
                w2_bias=None,
                alpha=None,
                limit=None,
                is_vnni=method.weights_packed_for_neon_bf16,
            )

        for inplace in (False, True):
            with self.assertRaisesRegex(RuntimeError, "requires prepacked weights"):
                run(CPUQuantMethod.UNQUANT, inplace=inplace)
        self.assertTrue(torch.equal(x, original_input))

        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        out = run(CPUQuantMethod.UNQUANT)
        self.assertNotEqual(out.data_ptr(), x.data_ptr())
        self.assertTrue(torch.equal(x, original_input))
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)
        out = run(CPUQuantMethod.UNQUANT, inplace=True)
        self.assertEqual(out.data_ptr(), x.data_ptr())
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)
        with self.assertRaisesRegex(
            RuntimeError, "Unsupported Arm MoE computation method"
        ):
            run(CPUQuantMethod.FP8_W8A16)

    def test_prepack_tensor_layout(self):
        weight = torch.arange(-256, 256, dtype=torch.float32).to(torch.bfloat16)
        weight = weight.view(2, 32, 8)
        # Pack four input channels at a time from each group of eight output rows.
        tiles = [
            expert[row : row + 8, col : col + 4]
            for expert in weight
            for row in range(0, weight.size(1), 8)
            for col in range(0, weight.size(2), 4)
        ]
        expected = torch.stack(tiles).view_as(weight)
        packed = neon_utils.prepack_moe_weight(weight)
        self.assertTrue(torch.equal(packed, expected))

    def test_apply_top1_router_weight_on_input(self):
        layer, method = self.make_layer()
        layer.moe_runner_config.top_k = 1
        layer.moe_runner_config.apply_router_weight_on_input = True
        dispatch = self.make_dispatch(1)
        x = dispatch.hidden_states
        logits = dispatch.topk_output.router_logits
        weights, ids = logits.softmax(-1).topk(1)
        dispatch = StandardDispatchOutput(
            x, None, StandardTopKOutput(weights, ids.int(), logits)
        )

        # The single expert receives a scaled input and has unit output weight.
        expert = ids.item()
        expected = torch_naive_moe(
            x * weights.to(x.dtype),
            layer.w13_weight[expert],
            layer.w2_weight[expert],
            None,
            None,
        )
        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        out = method.forward_cpu(layer, dispatch).hidden_states
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)

    def test_neon_packing_state_is_per_method(self):
        layer, method = self.make_layer()
        _, other = self.make_layer()
        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        self.assertFalse(other.weights_packed_for_neon_bf16)
        self.assertIsNone(method.moe_runner_config.layer)
        self.assertIsNone(method._torch_compile_forward(num_tokens=1))
        self.assertIsNotNone(other._torch_compile_forward(num_tokens=1))

    def test_compile_single_token(self):
        layer, method = self.make_layer()
        dispatch = self.make_dispatch(1)
        expected = self.reference(dispatch, layer.w13_weight, layer.w2_weight)
        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        method.enter_torch_compile(num_tokens=1)
        self.addCleanup(method.leave_torch_compile)
        register_fake_ops(tp_size=1)
        compiled = torch.compile(method, backend="eager", fullgraph=True)
        torch.testing.assert_close(
            compiled(layer, dispatch).hidden_states, expected, atol=0.03, rtol=0.03
        )

    @patch("sglang.srt.layers.neon_utils._WEIGHT_BLOCK_BYTES", 1)
    def test_restore_before_partial_reload(self):
        layer, method = self.make_layer()
        original_params = [(w, w.data_ptr()) for w in layer.parameters()]
        for weight, _ in original_params:
            weight.weight_loader = torch.Tensor.copy_
        canonical = [w.clone() for w in layer.parameters()]
        with patch.object(
            neon_utils, "prepack_moe_weight", wraps=neon_utils.prepack_moe_weight
        ) as prepack:
            method.process_weights_after_loading(layer)
            packed = [w.clone() for w in layer.parameters()]
            method.process_weights_after_loading(layer)
        packed_experts = []
        for call in prepack.call_args_list:
            (block,) = call.args
            self.assertLess(block.shape[0], layer.num_experts)
            packed_experts.extend(expert.data_ptr() for expert in block)
        self.assertCountEqual(
            packed_experts,
            [expert.data_ptr() for weight, _ in original_params for expert in weight],
        )
        for weight, expected in zip(layer.parameters(), packed):
            self.assertTrue(torch.equal(weight, expected))
        method.restore_weights_before_loading(layer)
        for weight, expected in zip(layer.parameters(), canonical):
            self.assertTrue(torch.equal(weight, expected))

        self.assertFalse(method.weights_packed_for_neon_bf16)
        self.assertIsNotNone(method._torch_compile_forward(num_tokens=1))
        dispatch = self.make_dispatch(1)
        expected = self.reference(dispatch, *canonical)
        out = method.forward_cpu(layer, dispatch).hidden_states
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)

        layer.w2_weight[0].neg_()
        dispatch = self.make_dispatch(7)
        expected = self.reference(dispatch, layer.w13_weight, layer.w2_weight)
        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        for weight, (original, ptr) in zip(layer.parameters(), original_params):
            self.assertIs(weight, original)
            self.assertEqual(weight.data_ptr(), ptr)
            self.assertIs(weight.weight_loader, torch.Tensor.copy_)
        out = method.forward_cpu(layer, dispatch).hidden_states
        torch.testing.assert_close(out, expected, atol=0.03, rtol=0.03)

    @patch("sglang.srt.layers.neon_utils._WEIGHT_BLOCK_BYTES", 1)
    def test_prepack_failure_allows_retry(self):
        layer, method = self.make_layer()
        canonical = [w.clone() for w in layer.parameters()]
        prepack = neon_utils.prepack_moe_weight

        def fail_in_w2(block):
            if block.shape[1:] == layer.w2_weight.shape[1:] and block.storage_offset():
                raise RuntimeError("injected W2 packing failure")
            return prepack(block)

        with patch.object(neon_utils, "prepack_moe_weight", side_effect=fail_in_w2):
            with self.assertRaisesRegex(RuntimeError, "injected W2 packing failure"):
                method.process_weights_after_loading(layer)
        self.assertFalse(method.weights_packed_for_neon_bf16)
        for weight, original in zip(layer.parameters(), canonical):
            self.assertTrue(torch.equal(weight, original))

        method.process_weights_after_loading(layer)
        self.assertTrue(method.weights_packed_for_neon_bf16)
        dispatch = self.make_dispatch(7)
        actual = method.forward_cpu(layer, dispatch).hidden_states
        expected = self.reference(dispatch, *canonical)
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)

    def test_unsupported_layers_keep_canonical_weights(self):
        for options in (
            {"dtype": torch.float32},
            {"intermediate": 31},
            {"activation": "situ"},
        ):
            with self.subTest(**options):
                layer, method = self.make_layer(**options)
                canonical = [w.clone() for w in layer.parameters()]
                method.process_weights_after_loading(layer)
                self.assertFalse(method.weights_packed_for_neon_bf16)
                for weight, expected in zip(layer.parameters(), canonical):
                    self.assertTrue(torch.equal(weight, expected))


if __name__ == "__main__":
    unittest.main()
