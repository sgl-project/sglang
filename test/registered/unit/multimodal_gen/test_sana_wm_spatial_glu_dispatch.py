# SPDX-License-Identifier: Apache-2.0
"""Exercise SANA-WM model dispatch in a Blackwell diffusion runtime."""

import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.models.dits.sana_blocks import layers as wm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-diffusion", runner_config="4-gpu-b200")


class TestSanaWMSpatialGLUDispatch(unittest.TestCase):
    @torch.inference_mode()
    def test_preserves_module_overrides_and_hooks(self):
        module = wm.GLUMBConvTemp(8, 16).cuda().bfloat16()
        # Exercise the real size gate. A hook can change the tensor before GLU.
        x = torch.randn((1, 32, 512, 1024), device="cuda", dtype=torch.bfloat16)
        with patch.object(
            wm.diffusion_ops, "sana_wm_spatial_glu", side_effect=AssertionError
        ) as kernel:

            def negate(_module, _args, value):
                return -value

            for layer in (module.depth_conv, module.depth_conv.conv):
                with layer.register_forward_hook(negate):
                    expected = wm.diffusion_ops.fused_bias_glu(
                        module.depth_conv(x), None
                    )
                    actual = module._depthwise_glu(x, ("test",))
                    self.assertTrue(
                        torch.equal(
                            actual.view(torch.int16), expected.view(torch.int16)
                        )
                    )
                original = layer.forward
                with patch.object(layer, "forward", lambda v: -original(v)):
                    expected = wm.diffusion_ops.fused_bias_glu(
                        module.depth_conv(x), None
                    )
                    actual = module._depthwise_glu(x, ("test",))
                    self.assertTrue(
                        torch.equal(
                            actual.view(torch.int16), expected.view(torch.int16)
                        )
                    )
            kernel.assert_not_called()

    def test_grad_and_compiled_model_use_reference(self):
        module = wm.GLUMBConvTemp(8, 16).cuda().bfloat16()
        x = torch.randn((1, 8, 5, 7), device="cuda", dtype=torch.bfloat16)
        with patch.object(
            module, "_depthwise_glu", side_effect=AssertionError
        ) as fused:
            x.requires_grad_()
            y = module._spatial_glu(x)
            expected = module._spatial_glu_reference(x)
            (a,) = torch.autograd.grad(y.sum(), x)
            (b,) = torch.autograd.grad(expected.sum(), x)
            self.assertTrue(torch.equal(a, b))
            with torch.inference_mode():
                run = torch.compile(
                    module._spatial_glu, backend="eager", fullgraph=True
                )
                self.assertTrue(torch.equal(run(x), module._spatial_glu_reference(x)))
            fused.assert_not_called()

    @torch.inference_mode()
    def test_dispatches_fused_kernel_on_sm100_and_sm103(self):
        module = wm.GLUMBConvTemp(8, 16).cuda().bfloat16()
        x = torch.randn((1, 32, 512, 1024), device="cuda", dtype=torch.bfloat16)
        expected = wm.diffusion_ops.fused_bias_glu(module.depth_conv(x), None)

        for cc, should_fuse in (((10, 0), True), ((10, 3), True), ((9, 0), False)):
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cc),
                patch.object(
                    wm.diffusion_ops,
                    "sana_wm_spatial_glu",
                    wraps=wm.diffusion_ops.sana_wm_spatial_glu,
                ) as kernel,
            ):
                actual = module._depthwise_glu(x, ("sm_gate_test", cc))
                self.assertEqual(kernel.called, should_fuse)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )


if __name__ == "__main__":
    unittest.main()
