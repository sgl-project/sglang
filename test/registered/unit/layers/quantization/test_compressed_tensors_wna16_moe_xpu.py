"""CPU coverage for the XPU W4A16 MoE path of CompressedTensorsWNA16TritonMoE.

The int4 grouped GEMM itself needs an XPU, so CI cannot execute it. What is
checkable on CPU is the weight encoding conversion the kernel requires and
*when* the scheme routes to it instead of the Triton kernel.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import sys  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization.compressed_tensors.schemes import (  # noqa: E402
    CompressedTensorsWNA16TritonMoE,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (  # noqa: E402
    compressed_tensors_wNa16_moe as schemes_wna16,
)

HIDDEN = 256
INTERMEDIATE = 128
GROUP = 128
EXPERTS = 2


def _scheme():
    scheme = CompressedTensorsWNA16TritonMoE.__new__(CompressedTensorsWNA16TritonMoE)
    scheme.group_size = GROUP
    scheme.sym = True
    scheme.actorder = None
    scheme.strategy = "group"
    scheme.packed_factor = 8
    scheme.moe_runner_config = types.SimpleNamespace(
        activation="silu",
        is_gated=True,
        routed_scaling_factor=None,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        swiglu_limit=None,
    )
    return scheme


def _layer():
    torch.manual_seed(0)
    layer = types.SimpleNamespace()
    layer.w13_weight_packed = torch.nn.Parameter(
        torch.randint(
            0, 1 << 30, (EXPERTS, HIDDEN // 8, 2 * INTERMEDIATE), dtype=torch.int32
        ),
        requires_grad=False,
    )
    layer.w2_weight_packed = torch.nn.Parameter(
        torch.randint(
            0, 1 << 30, (EXPERTS, INTERMEDIATE // 8, HIDDEN), dtype=torch.int32
        ),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.rand(EXPERTS, HIDDEN // GROUP, 2 * INTERMEDIATE, dtype=torch.float16)
        + 0.5,
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.rand(EXPERTS, INTERMEDIATE // GROUP, HIDDEN, dtype=torch.float16) + 0.5,
        requires_grad=False,
    )
    return layer


class TestWNA16MoEXPUConversion(CustomTestCase):
    def _convert(self, *, is_xpu, is_triton):
        scheme = _scheme()
        layer = _layer()
        originals = (
            layer.w13_weight_packed.detach().clone(),
            layer.w2_weight_packed.detach().clone(),
            layer.w13_weight_scale.detach().clone(),
            layer.w2_weight_scale.detach().clone(),
        )
        backend = types.SimpleNamespace(is_triton=lambda: is_triton)
        with (
            mock.patch.object(schemes_wna16, "_is_xpu", is_xpu),
            mock.patch.object(schemes_wna16, "get_moe_runner_backend", lambda: backend),
        ):
            scheme.process_weights_after_loading(layer)
        return layer, originals

    def test_xpu_converts_codes_and_scales_for_sgl_kernel(self):
        layer, (w13, w2, s13, s2) = self._convert(is_xpu=True, is_triton=False)
        self.assertEqual(layer.w13_weight_packed.dtype, torch.uint8)
        self.assertEqual(layer.w2_weight_packed.dtype, torch.uint8)
        self.assertTrue(
            torch.equal(
                layer.w13_weight_packed,
                w13.transpose(1, 2).contiguous().view(torch.uint8) ^ 0x88,
            )
        )
        self.assertTrue(
            torch.equal(
                layer.w2_weight_packed,
                w2.transpose(1, 2).contiguous().view(torch.uint8) ^ 0x88,
            )
        )
        self.assertEqual(layer.w13_weight_scale.dtype, torch.bfloat16)
        self.assertEqual(layer.w2_weight_scale.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(
                layer.w13_weight_scale,
                s13.transpose(1, 2).contiguous().to(torch.bfloat16),
            )
        )
        self.assertTrue(
            torch.equal(
                layer.w2_weight_scale,
                s2.transpose(1, 2).contiguous().to(torch.bfloat16),
            )
        )

    def test_flipped_codes_match_offset8_dequant(self):
        """sgl_kernel decodes signed two's complement; code ^ 8 == code - 8 mod 16."""
        codes = torch.arange(16, dtype=torch.int32)
        flipped = ((codes.to(torch.uint8) ^ 0x88) & 0x0F).to(torch.int32)
        signed = torch.where(flipped >= 8, flipped - 16, flipped)
        self.assertTrue(torch.equal(signed, codes - 8))

    def test_triton_backend_keeps_triton_layout(self):
        layer, (w13, w2, s13, s2) = self._convert(is_xpu=True, is_triton=True)
        self.assertEqual(layer.w13_weight_packed.dtype, torch.uint8)
        self.assertTrue(
            torch.equal(
                layer.w13_weight_packed,
                w13.transpose(1, 2).contiguous().view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                layer.w2_weight_packed,
                w2.transpose(1, 2).contiguous().view(torch.uint8),
            )
        )
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float16)
        self.assertEqual(layer.w2_weight_scale.dtype, torch.float16)

    def test_non_xpu_keeps_triton_layout(self):
        layer, (w13, w2, s13, s2) = self._convert(is_xpu=False, is_triton=False)
        self.assertTrue(
            torch.equal(
                layer.w13_weight_packed,
                w13.transpose(1, 2).contiguous().view(torch.uint8),
            )
        )
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float16)

    def test_xpu_apply_weights_calls_sgl_kernel(self):
        scheme = _scheme()
        layer = types.SimpleNamespace(
            w13_weight_packed=torch.zeros(
                EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8
            ),
            w2_weight_packed=torch.zeros(
                EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8
            ),
            w13_weight_scale=torch.ones(
                EXPERTS, 2 * INTERMEDIATE, HIDDEN // GROUP, dtype=torch.bfloat16
            ),
            w2_weight_scale=torch.ones(
                EXPERTS, HIDDEN, INTERMEDIATE // GROUP, dtype=torch.bfloat16
            ),
        )
        scheme.runner = mock.Mock()
        hidden = torch.zeros(3, HIDDEN, dtype=torch.bfloat16)
        topk_output = (
            torch.ones(3, 2),
            torch.zeros(3, 2, dtype=torch.int32),
            None,
        )
        dispatch_output = types.SimpleNamespace(
            hidden_states=hidden, topk_output=topk_output
        )
        sentinel = object()
        fused = mock.Mock(return_value=sentinel)
        fake_sgl_kernel = types.ModuleType("sgl_kernel")
        fake_sgl_kernel.fused_experts = fused

        class _CombineInput:
            def __init__(self, hidden_states):
                self.hidden_states = hidden_states

        fake_dispatcher = types.ModuleType("sglang.srt.layers.moe.token_dispatcher")
        fake_dispatcher.StandardCombineInput = _CombineInput
        backend = types.SimpleNamespace(is_triton=lambda: False)
        with (
            mock.patch.object(schemes_wna16, "_is_xpu", True),
            mock.patch.object(schemes_wna16, "get_moe_runner_backend", lambda: backend),
            mock.patch.dict(
                sys.modules,
                {
                    "sgl_kernel": fake_sgl_kernel,
                    "sglang.srt.layers.moe.token_dispatcher": fake_dispatcher,
                },
            ),
        ):
            out = scheme.apply_weights(layer, dispatch_output)

        self.assertIs(out.hidden_states, sentinel)
        scheme.runner.run.assert_not_called()
        args = fused.call_args.args
        kwargs = fused.call_args.kwargs
        self.assertIs(args[0], hidden)
        self.assertIs(args[1], layer.w13_weight_packed)
        self.assertIs(args[2], layer.w2_weight_packed)
        self.assertIs(args[3], topk_output[0])
        self.assertIs(args[4], topk_output[1])
        self.assertTrue(kwargs["use_int4_w4a16"])
        self.assertIs(kwargs["w1_scale"], layer.w13_weight_scale)
        self.assertIs(kwargs["w2_scale"], layer.w2_weight_scale)
        self.assertEqual(kwargs["activation"], "silu")


if __name__ == "__main__":
    unittest.main()
