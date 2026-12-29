# SPDX-License-Identifier: Apache-2.0
"""Lossless Wan normalization post-ops, dtype boundaries, and CUDA replay."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt as wan
from sglang.kernels.ops.diffusion import wan_norm_silu_post
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def reference(x, gamma, bias, scale):
    return F.silu(F.normalize(x, dim=1) * scale * gamma + bias)


class TestWanNormSiLUPost(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("NVIDIA CUDA required")
        torch.manual_seed(1729)

    def assertBitsEqual(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.stride(), expected.stride())
        bits = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
        self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)))

    @staticmethod
    def module(channels=64, *, bias=False, dtype=torch.bfloat16):
        gamma = torch.nn.Parameter(
            torch.randn(channels, 1, 1, 1, device="cuda", dtype=dtype)
        )
        offset = torch.nn.Parameter(torch.randn_like(gamma)) if bias else 0.0
        norm = SimpleNamespace(gamma=gamma, bias=offset, scale=channels**0.5)
        return wan.FusedWanRMSNormSiLU(norm, VaeFastPathGate())

    @torch.inference_mode()
    def test_autocast_promotion_layout_and_affine(self):
        for dtype in (torch.bfloat16, torch.float32):
            for affine in (torch.bfloat16, torch.float32):
                for layout in (torch.contiguous_format, torch.channels_last_3d):
                    for bias in (False, True):
                        with self.subTest(
                            dtype=dtype, affine=affine, layout=layout, bias=bias
                        ):
                            module = self.module(bias=bias, dtype=affine)
                            x = torch.randn(
                                2, 64, 3, 8, 12, device="cuda", dtype=dtype
                            ).to(memory_format=layout)
                            original = x.clone()
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                expected = reference(
                                    x, module.gamma, module.bias, module.scale
                                )
                                actual = module(x)
                                self.assertBitsEqual(actual, expected)
                                self.assertTrue(module._post_gate.verified)
                                self.assertFalse(module._post_gate.disabled)
                                x.add_(0.125)
                                self.assertBitsEqual(
                                    module(x),
                                    reference(
                                        x, module.gamma, module.bias, module.scale
                                    ),
                                )
                            self.assertTrue(torch.equal(original + 0.125, x))

    @torch.inference_mode()
    def test_bf16_chain_outside_autocast_rounds_every_op(self):
        # 96 channels: the scale is not a BF16 value, and aten multiplies by it in FP32
        for layout in (torch.contiguous_format, torch.channels_last_3d):
            for bias in (False, True):
                with self.subTest(layout=layout, bias=bias):
                    module = self.module(96, bias=bias)
                    x = torch.randn(
                        2, 96, 3, 8, 12, device="cuda", dtype=torch.bfloat16
                    ).to(memory_format=layout)
                    for _ in range(2):
                        expected = reference(x, module.gamma, module.bias, module.scale)
                        self.assertEqual(expected.dtype, torch.bfloat16)
                        self.assertBitsEqual(module(x), expected)
                        self.assertTrue(module._post_gate.verified)
                        self.assertFalse(module._post_gate.disabled)
                        x.mul_(3.0)

    @torch.inference_mode()
    def test_deferred_conv_bias_precedes_lossless_norm_post_ops(self):
        for dtype in (torch.bfloat16, torch.float32):
            for layout in (torch.contiguous_format, torch.channels_last_3d):
                with self.subTest(dtype=dtype, layout=layout):
                    module = self.module(bias=True, dtype=torch.float32)
                    x = torch.randn(2, 64, 3, 8, 12, device="cuda", dtype=dtype).to(
                        memory_format=layout
                    )
                    original = x.clone()
                    conv_bias = torch.randn(64, device="cuda", dtype=torch.float32)
                    biased = x.clone().add_(conv_bias.to(dtype).view(1, -1, 1, 1, 1))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        expected = reference(
                            biased, module.gamma, module.bias, module.scale
                        )
                        self.assertBitsEqual(module(x, conv_bias=conv_bias), expected)
                    self.assertTrue(module._post_gate.verified)
                    self.assertFalse(module._post_gate.disabled)
                    self.assertTrue(torch.equal(x, original))

    @torch.inference_mode()
    def test_first_sight_check_runs_once_per_layout(self):
        # a request at a new resolution must not pay the reference chain and
        # the host sync again
        module = self.module(bias=True, dtype=torch.float32)
        shapes = ((1, 64, 1, 8, 12), (1, 64, 2, 10, 20), (2, 64, 3, 16, 4))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for shape in shapes:
                for layout in (torch.contiguous_format, torch.channels_last_3d):
                    x = torch.randn(shape, device="cuda").to(memory_format=layout)
                    self.assertBitsEqual(
                        module(x),
                        reference(x, module.gamma, module.bias, module.scale),
                    )
        self.assertEqual(len(module._post_gate.verified_sigs), 2)
        self.assertFalse(module._post_gate.disabled)

    @torch.inference_mode()
    def test_all_finite_bf16_and_fp32_silu_boundaries(self):
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
        values = bits.view(torch.bfloat16)
        finite = values[torch.isfinite(values)].reshape(1, 64, 1, 1, 1020)
        fp32 = (
            torch.tensor(
                [
                    -110.0,
                    -104.0,
                    -100.0,
                    -90.0,
                    -88.0,
                    -80.0,
                    -20.0,
                    -1.0,
                    -0.0,
                    0.0,
                    1e-40,
                    -1e-40,
                    1.0,
                    20.0,
                    80.0,
                    100.0,
                ],
                device="cuda",
            )
            .repeat(64)
            .reshape(1, 64, 1, 1, 16)
        )
        for domain in (finite, fp32):
            for layout in (torch.contiguous_format, torch.channels_last_3d):
                x = domain.to(memory_format=layout)
                gamma = torch.ones((64, 1, 1, 1), device="cuda", dtype=torch.bfloat16)
                for denominator_dtype in {torch.float32, x.dtype}:
                    denominator = torch.ones(
                        (1, 1, *x.shape[2:]), device="cuda", dtype=denominator_dtype
                    )
                    expected = F.silu((x / denominator) * 1.0 * gamma + 0.0)
                    self.assertBitsEqual(
                        wan_norm_silu_post(x, denominator, gamma, scale=1.0), expected
                    )

    @torch.inference_mode()
    def test_graph_replay_recomputes_norm_and_affine(self):
        for layout in (torch.contiguous_format, torch.channels_last_3d):
            module = self.module(bias=True)
            x = torch.randn(2, 64, 3, 8, 12, device="cuda", dtype=torch.bfloat16).to(
                memory_format=layout
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                module(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = module(x)
                x.mul_(0.5)
                module.gamma.add_(0.25)
                module.bias.sub_(0.125)
                graph.replay()
                self.assertBitsEqual(
                    actual, reference(x, module.gamma, module.bias, module.scale)
                )

    @torch.inference_mode()
    def test_single_axis_divisibility(self):
        # channels_last_3d only needs C % 4 == 0; NCDHW only needs spatial % 4 == 0.
        x_cl = torch.randn((1, 8, 1, 1, 3), device="cuda", dtype=torch.bfloat16).to(
            memory_format=torch.channels_last_3d
        )
        d_cl = x_cl.float().norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        g8 = torch.randn((8, 1, 1, 1), device="cuda", dtype=torch.bfloat16)
        self.assertBitsEqual(
            wan_norm_silu_post(x_cl, d_cl, g8, scale=1.0),
            F.silu((x_cl / d_cl) * 1.0 * g8 + 0.0),
        )

        x_nc = torch.randn((1, 3, 1, 2, 2), device="cuda", dtype=torch.bfloat16)
        d_nc = x_nc.float().norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        g3 = torch.randn((3, 1, 1, 1), device="cuda", dtype=torch.bfloat16)
        self.assertBitsEqual(
            wan_norm_silu_post(x_nc, d_nc, g3, scale=1.0),
            F.silu((x_nc / d_nc) * 1.0 * g3 + 0.0),
        )


if __name__ == "__main__":
    unittest.main()
