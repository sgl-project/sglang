"""CPU regression coverage for the optional ModelOpt B12x W4A4 path."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe.moe_runner import flashinfer_b12x as b12x
from sglang.test.test_utils import CustomTestCase


def _layer(tp=2):
    width = 512 // tp

    def weight(shape):
        return SimpleNamespace(
            shape=shape, dtype=torch.uint8, is_cuda=True, device=torch.device("cuda:0")
        )

    return SimpleNamespace(
        is_draft=False,
        moe_ep_size=1,
        moe_tp_size=tp,
        moe_runner_config=SimpleNamespace(
            intermediate_size_per_partition=width,
            top_k=8,
            activation="silu",
            is_gated=True,
            no_combine=False,
            apply_router_weight_on_input=False,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        ),
        w13_weight=weight((256, 2 * width, 1024)),
        w2_weight=weight((256, 2048, width // 2)),
        w13_input_scale=torch.tensor([[0.125, 0.25], [0.5, 0.25]]),
        w2_input_scale=torch.tensor([0.25, 0.125]),
        w13_weight_scale_2=torch.full((256, 2), 0.25),
        g1_alphas=torch.full((256,), 0.125),
        g1_alphas_up=torch.full((256,), 0.125),
        g2_alphas=torch.full((256,), 0.0625),
        w13_blockscale_swizzled=object(),
        w2_blockscale_swizzled=object(),
    )


class TestModelOptB12x(CustomTestCase):
    def test_modelopt_dispatch_falls_back_to_cutlass(self):
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )

        layer = _layer()
        layer._mega_moe_nvfp4 = False
        layer._cutlass_swiglu_params = (None, None, None)
        layer.w13_input_scale_quant = torch.tensor(2.0)
        layer.w2_input_scale_quant = torch.tensor(4.0)
        method = SimpleNamespace(
            _moe_runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
            moe_runner_config=layer.moe_runner_config,
            runner=Mock(),
        )
        dispatch = object()
        apply = ModelOptNvFp4FusedMoEMethod.apply
        self.assertIs(apply(method, layer, dispatch), method.runner.run.return_value)
        layer._b12x_moe = Mock()
        layer._b12x_moe.try_run.return_value = None
        self.assertIs(apply(method, layer, dispatch), method.runner.run.return_value)
        output = torch.ones(1, 2048, dtype=torch.bfloat16)
        layer._b12x_moe.try_run.return_value = output
        self.assertIs(apply(method, layer, dispatch).hidden_states, output)
        self.assertEqual(method.runner.run.call_count, 2)

    def test_disabled_or_out_of_range(self):
        for minimum in (0, -1, 8193):
            self.assertIsNone(b12x.B12xMoE.maybe_create(_layer(), minimum))

    def test_eligibility(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
            for tp in (1, 2):
                self.assertTrue(b12x._supported(_layer(tp)))
            for field, value in (("is_draft", True), ("moe_ep_size", 2)):
                layer = _layer()
                setattr(layer, field, value)
                self.assertFalse(b12x._supported(layer))
            for field, value in (
                ("top_k", 4),
                ("activation", "relu2"),
                ("is_gated", False),
                ("apply_router_weight_on_input", True),
                ("no_combine", True),
                ("swiglu_limit", 7.0),
                ("intermediate_size_per_partition", 512),
            ):
                layer = _layer()
                setattr(layer.moe_runner_config, field, value)
                self.assertFalse(b12x._supported(layer))
            layer = _layer()
            layer.g1_alphas_up[0] *= 2
            self.assertFalse(b12x._supported(layer))
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            self.assertFalse(b12x._supported(_layer()))

    def test_scales_fallback_and_output_ownership(self):
        layer = _layer()
        with patch.object(b12x, "_mma_scale", side_effect=lambda s: s):
            op = b12x.B12xMoE(layer, 256)
        dispatch = SimpleNamespace(
            hidden_states_scale=None,
            topk_output=SimpleNamespace(
                topk_ids=torch.zeros(256, 8, dtype=torch.int32),
                topk_weights=torch.ones(256, 8),
            ),
        )
        for n in (0, 255, 8193):
            dispatch.hidden_states = torch.empty(n, 1, dtype=torch.bfloat16)
            self.assertIsNone(op.try_run(layer, dispatch))
        dispatch.hidden_states = torch.empty(256, 1, dtype=torch.bfloat16)
        dispatch.hidden_states_scale = torch.ones(1)
        self.assertIsNone(op.try_run(layer, dispatch))
        dispatch.hidden_states_scale = None
        scratch = torch.ones_like(dispatch.hidden_states)
        wrapper = Mock()
        wrapper.run.return_value = scratch
        with (
            patch.object(torch.cuda, "current_stream", return_value=1) as stream,
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ) as capturing,
            patch.object(op, "_make_wrapper", return_value=wrapper) as make,
        ):
            self.assertIsNone(op.try_run(layer, dispatch))
            capturing.return_value = False
            out = op.try_run(layer, dispatch)
            scratch.zero_()
            self.assertTrue(out.eq(1).all())
            capturing.return_value = True
            self.assertIsNotNone(op.try_run(layer, dispatch))
            stream.return_value = 2
            self.assertIsNone(op.try_run(layer, dispatch))
            make.assert_called_once()
        args = wrapper.run.call_args.kwargs
        for name, value in (
            ("input_global_scale", 0.5),
            ("fc2_input_scale", 0.25),
            ("w1_alpha", 0.25),
            ("w2_alpha", 0.0625),
        ):
            torch.testing.assert_close(args[name], torch.full((256,), value))


if __name__ == "__main__":
    unittest.main()
