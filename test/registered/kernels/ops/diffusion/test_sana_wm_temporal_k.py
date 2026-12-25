"""Dense SANA-WM temporal K filtering, packed projections, and repeated graph inputs."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.models.dits.sana_blocks import attention as wm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestSanaWMTemporalK(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("Requires a Blackwell SM10x GPU")
        self.model = wm.BidirectionalGDNUCPESinglePathLiteLA.__new__(
            wm.BidirectionalGDNUCPESinglePathLiteLA
        )
        torch.nn.Module.__init__(self.model)
        self.gate = BitExactFusionGate("test temporal K", per_signature=True)
        self.enterContext(patch.object(wm, "_SANA_WM_TEMPORAL_K", self.gate))

    @torch.inference_mode()
    def test_changed_weights_and_strided_k_graph(self):
        for batch, frames, height, width, channels in (
            (1, 1, 2, 3, 33),
            (2, 2, 2, 3, 127),
            (2, 7, 2, 4, 2240),
        ):
            for projections in (1, 3):
                with self.subTest(frames=frames, projections=projections):
                    shape = (frames, height, width)
                    storage = torch.empty(
                        (batch, frames * height * width, projections, channels),
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    x = storage[:, :, projections // 2, :]
                    conv = wm._ShortConvolution(channels, 4).cuda().bfloat16()
                    x.normal_()
                    conv.weight.normal_()
                    # Warm up on eager data, then capture at the same input and weight addresses.
                    self.model._dense_temporal_k(x, conv, shape)
                    self.assertFalse(self.gate.disabled)
                    self.assertTrue(self.gate.verified_sigs)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = self.model._dense_temporal_k(x, conv, shape)
                    for seed in (7, 233, 7):
                        rng = torch.Generator(device=x.device).manual_seed(seed)
                        storage.normal_(generator=rng)
                        conv.weight.normal_(generator=rng)
                        expected = self.model._temporal_short_conv(x, conv, shape)
                        direct = diffusion_ops.sana_wm_bidirectional_short_conv(
                            x, conv.weight, shape
                        )
                        graph.replay()
                        self.assertTrue(
                            torch.equal(
                                direct.view(torch.int16),
                                expected.contiguous().view(torch.int16),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                output.view(torch.int16), direct.view(torch.int16)
                            )
                        )
                        self.assertTrue(output.is_contiguous())

    @torch.inference_mode()
    def test_module_forward_hooks_keep_original_calls(self):
        x = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)
        conv = wm._ShortConvolution(32, 4).cuda().bfloat16()
        calls = []
        handle = conv.register_forward_hook(
            lambda module, args, result: calls.append(args[0].shape)
        )
        self.addCleanup(handle.remove)
        got = self.model._dense_temporal_k(x, conv, (2, 2, 2))
        self.assertEqual(len(calls), 2)
        self.assertFalse(self.gate.verified_sigs)
        self.assertTrue(
            torch.equal(got, self.model._temporal_short_conv(x, conv, (2, 2, 2)))
        )

    @torch.inference_mode()
    def test_global_hooks_and_instance_forward_see_both_directions(self):
        x = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)
        conv = wm._ShortConvolution(32, 4).cuda().bfloat16()
        shape = (2, 2, 2)
        module = torch.nn.modules.module
        for hook in (
            module.register_module_forward_pre_hook,
            module.register_module_forward_hook,
        ):
            with self.subTest(hook=hook.__name__):
                calls = []
                with hook(lambda layer, *_: calls.append(layer)):
                    got = self.model._dense_temporal_k(x, conv, shape)
                self.assertEqual(calls, [conv, conv])
                self.assertFalse(self.gate.verified_sigs)
                self.assertTrue(
                    torch.equal(got, self.model._temporal_short_conv(x, conv, shape))
                )

        forward = conv.forward
        calls = []

        def adjusted(x):
            calls.append(x.shape)
            y, state = forward(x)
            return y + 1, state

        conv.forward = adjusted
        got = self.model._dense_temporal_k(x, conv, shape)
        self.assertEqual(len(calls), 2)
        self.assertFalse(self.gate.verified_sigs)
        self.assertTrue(
            torch.equal(got, self.model._temporal_short_conv(x, conv, shape))
        )


if __name__ == "__main__":
    unittest.main()
