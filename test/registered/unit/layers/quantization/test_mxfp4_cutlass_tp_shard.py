import math
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MXFP4_BLOCK = 32
GPT_OSS_INTERMEDIATE = 2880
GPT_OSS_HIDDEN = 2880


def loader_rank_intermediate(intermediate_size, tp_size):
    # Mirrors per_rank_intermediate_size in
    # GptOssForCausalLM._load_mxfp4_experts_weights (models/gpt_oss.py).
    blocks = intermediate_size // MXFP4_BLOCK
    return math.ceil(blocks / tp_size) * MXFP4_BLOCK


class TestMxfp4CutlassTpShard(CustomTestCase):
    """Loading gpt-oss MXFP4 weights with tp=4 or tp=8 on the CUTLASS MoE path
    crashed with a size mismatch: the checkpoint is split into whole 32-element
    blocks per rank, which is wider than the buffer allocated for
    intermediate_size / tp.
    """

    def _create_weights(
        self, fi_kernel, tp_size, tp_rank=0, intermediate=GPT_OSS_INTERMEDIATE
    ):
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = False
        method.use_aiter_moe = False
        method.use_flashinfer = True
        method._fi_kernel = fi_kernel
        self.method = method
        layer = torch.nn.Module()
        layer.num_local_experts = 2
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = tp_rank
        with override_platform(is_sm100=False):
            method.create_weights(
                layer,
                num_experts=2,
                hidden_size=GPT_OSS_HIDDEN,
                intermediate_size_per_partition=intermediate // tp_size,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        return layer

    def test_buffers_match_the_loader_shard(self):
        for fi_kernel in ("cutlass_sm90", "cutlass_sm120"):
            for tp_size in (1, 2, 4, 8):
                with self.subTest(fi_kernel=fi_kernel, tp_size=tp_size):
                    layer = self._create_weights(fi_kernel, tp_size)
                    rows = loader_rank_intermediate(GPT_OSS_INTERMEDIATE, tp_size)
                    self.assertEqual(layer.w2_weight.shape[2], rows // 2)
                    self.assertEqual(
                        layer.w2_weight_scale.shape[2], rows // MXFP4_BLOCK
                    )
                    self.assertEqual(layer.w13_weight.shape[1], 2 * rows)
                    self.assertEqual(layer.w13_weight_bias.shape[1], 2 * rows)

    def test_humming_range_ignores_short_shard_tail(self):
        # The last rank loads fewer channels than its buffer holds; the rest
        # keeps scale 127 and must not reach Humming's per-expert range.
        # (3072, 2880): the config is wider than the checkpoint.
        tp_size, tp_rank = 4, 3
        for config_inter, expect_loaded in (
            (GPT_OSS_INTERMEDIATE, 672),
            (3072, 576),
        ):
            with self.subTest(config_intermediate=config_inter):
                self._check_humming_inputs(
                    config_inter, tp_size, tp_rank, expect_loaded
                )

    def _load_through_gpt_oss_loader(self, layer, config_inter, loaded, tp_rank):
        gen = torch.Generator().manual_seed(0)

        def checkpoint(*shape):
            return torch.randint(100, 111, shape, generator=gen).to(torch.uint8)

        n = GPT_OSS_INTERMEDIATE
        e = layer.num_local_experts
        ckpt_w13 = checkpoint(e, 2 * n, GPT_OSS_HIDDEN // MXFP4_BLOCK)
        ckpt_w2 = checkpoint(e, GPT_OSS_HIDDEN, n // MXFP4_BLOCK)

        def copy_into_leading_slice(param, loaded_weight, **kwargs):
            param.data[tuple(slice(0, d) for d in loaded_weight.shape)] = loaded_weight

        mlp = torch.nn.Module()
        mlp.experts = layer
        model = GptOssForCausalLM.__new__(GptOssForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(
            intermediate_size=config_inter,
            original_intermediate_size=n,
            num_local_experts=e,
        )
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.model.layers[0].mlp = mlp
        layer.moe_ep_rank, layer.moe_ep_size = 0, 1
        for name in ("w13_weight_scale", "w2_weight_scale"):
            param = getattr(layer, name)
            param.data.fill_(127)
            param.weight_loader = copy_into_leading_slice
        model._load_mxfp4_experts_weights(
            iter(
                [
                    ("model.layers.0.mlp.experts.gate_up_proj_scales", ckpt_w13),
                    ("model.layers.0.mlp.experts.down_proj_scales", ckpt_w2),
                ]
            )
        )

        start = tp_rank * loader_rank_intermediate(config_inter, 4)
        w13_src = torch.full_like(layer.w13_weight_scale.data, 127)
        w2_src = torch.full_like(layer.w2_weight_scale.data, 127)
        w13_src[:, : 2 * loaded] = ckpt_w13[:, 2 * start : 2 * (start + loaded)]
        w2_src[:, :, : loaded // MXFP4_BLOCK] = ckpt_w2[
            :, :, start // MXFP4_BLOCK : (start + loaded) // MXFP4_BLOCK
        ]
        return w13_src, w2_src

    def _check_humming_inputs(self, config_inter, tp_size, tp_rank, loaded):
        captured = []

        def fake_humming(weights, scales, **kwargs):
            captured.append(scales.clone())
            return weights, scales, torch.zeros(scales.shape[0], 2)

        fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
        fake_fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming = fake_humming
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.fused_moe = fake_fused_moe

        layer = self._create_weights("cutlass_sm90", tp_size, tp_rank, config_inter)
        layer.moe_runner_config = types.SimpleNamespace(gate_up_interleaved=True)
        w13_src, w2_src = self._load_through_gpt_oss_loader(
            layer, config_inter, loaded, tp_rank
        )
        n_groups = loaded // MXFP4_BLOCK
        self.assertTrue(torch.equal(layer.w13_weight_scale.data, w13_src))
        self.assertTrue(torch.equal(layer.w2_weight_scale.data, w2_src))

        method = self.method
        method._use_sm90_humming = True
        with mock.patch.dict(
            sys.modules,
            {"flashinfer": fake_flashinfer, "flashinfer.fused_moe": fake_fused_moe},
        ):
            method._process_weights_for_sm90_cutlass(layer)

        w13_in, w2_in = captured
        n_pad = method._padded_intermediate
        k_groups = GPT_OSS_HIDDEN // MXFP4_BLOCK
        for name, got, src in (("w13", w13_in, w13_src), ("w2", w2_in, w2_src)):
            expected = src[:, 0, 0].view(-1, 1, 1).expand_as(got).clone()
            if name == "w13":
                expected[:, :loaded, :k_groups] = src[:, 1 : 2 * loaded : 2, :k_groups]
                expected[:, n_pad : n_pad + loaded, :k_groups] = src[
                    :, 0 : 2 * loaded : 2, :k_groups
                ]
            else:
                expected[:, :GPT_OSS_HIDDEN, :n_groups] = src[
                    :, :GPT_OSS_HIDDEN, :n_groups
                ]
            self.assertTrue(torch.equal(got, expected), name)
            self.assertFalse((got == 127).any(), name)

    def test_sm120_layout_and_swiglu_params_cpu(self):
        cases = (
            (
                "gpt-oss",
                {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0},
                True,
                (1.702, 1.0, 7.0),
                False,
            ),
            ("silu", {}, False, (None, None, None), False),
            (
                "custom-swiglu",
                {
                    "gate_up_interleaved": False,
                    "gemm1_alpha": 1.5,
                    "gemm1_clamp_limit": 5.0,
                },
                False,
                (1.5, 1.0, 5.0),
                False,
            ),
            ("clamped-silu", {"swiglu_limit": 6.0}, False, (1.0, 0.0, 6.0), False),
            (
                "post-silu-clamp",
                {"gemm1_clamp_limit": 2.0},
                False,
                (1.0, 0.0, 2.0),
                True,
            ),
        )
        # Pre-import flashinfer_cutlass before patching sys.modules so its
        # @register_fused_func decorators run only once across subtests.
        import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.block_scale_interleave = lambda x: x

        for name, cfg_kwargs, interleaved, swiglu_params, expect_step in cases:
            with self.subTest(case=name):
                layer = self._create_weights("cutlass_sm120", tp_size=4, tp_rank=0)
                method = self.method
                # TP=4 shard on 2880: 736 -> 768 padded intermediate, 2880 -> 2944 hidden.
                n_un = loader_rank_intermediate(GPT_OSS_INTERMEDIATE, 4)
                n_pad = method._padded_intermediate
                k_un = GPT_OSS_HIDDEN
                self.assertEqual((n_un, n_pad), (736, 768))

                gen = torch.Generator().manual_seed(17)
                w13 = torch.randint(
                    0, 256, layer.w13_weight.shape, dtype=torch.uint8, generator=gen
                )
                w13_s = torch.randint(
                    100,
                    140,
                    layer.w13_weight_scale.shape,
                    dtype=torch.uint8,
                    generator=gen,
                )
                w13_b = torch.randn(
                    layer.w13_weight_bias.shape, dtype=torch.bfloat16, generator=gen
                )
                layer.w13_weight.data.copy_(w13)
                layer.w13_weight_scale.data.copy_(w13_s)
                layer.w13_weight_bias.data.copy_(w13_b)

                method.moe_runner_config = MoeRunnerConfig(
                    num_experts=layer.num_local_experts,
                    num_local_experts=layer.num_local_experts,
                    hidden_size=k_un,
                    intermediate_size_per_partition=n_un,
                    top_k=2,
                    activation="silu",
                    is_gated=True,
                    **cfg_kwargs,
                )
                with (
                    mock.patch.dict(sys.modules, {"flashinfer": fake_flashinfer}),
                    mock.patch.object(torch.cuda, "empty_cache"),
                ):
                    method._process_weights_for_sm120_cutlass(layer)

                gate = slice(0, None, 2) if interleaved else slice(n_un)
                up = slice(1, None, 2) if interleaved else slice(n_un, None)
                gate_out = slice(n_pad, n_pad + n_un)
                expected_w13 = torch.zeros_like(layer.w13_weight)
                expected_w13[:, :n_un, : k_un // 2] = w13[:, up]
                expected_w13[:, gate_out, : k_un // 2] = w13[:, gate]
                expected_s = torch.zeros_like(layer.w13_weight_scale)
                expected_s[:, :n_un, : k_un // MXFP4_BLOCK] = w13_s[:, up]
                expected_s[:, gate_out, : k_un // MXFP4_BLOCK] = w13_s[:, gate]
                expected_b = torch.zeros_like(layer.w13_weight_bias)
                expected_b[:, :n_un] = w13_b[:, up]
                expected_b[:, gate_out] = w13_b[:, gate]

                self.assertTrue(torch.equal(layer.w13_weight, expected_w13))
                self.assertTrue(torch.equal(layer.w13_weight_scale, expected_s))
                self.assertTrue(torch.equal(layer.w13_weight_bias, expected_b))
                self.assertIs(method._use_swiglu_step, expect_step)
                self.assertEqual(layer._mxfp4_backend, "flashinfer_cutlass_sm120")
                for actual, expected in zip(
                    (layer.swiglu_alpha, layer.swiglu_beta, layer.swiglu_limit),
                    swiglu_params,
                ):
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        torch.testing.assert_close(
                            actual, torch.full_like(actual, expected)
                        )


if __name__ == "__main__":
    unittest.main()
