"""Regression tests for ModelSlim grouped W4A8 MoE loading."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")

# Initialize the quantization package before the NPU backend to avoid its
# base_config / linear_method_npu circular import on a cold interpreter.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUW4A8Int8MoEMethod,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.modelslim.modelslim import (
    ModelSlimConfig,
    ModelSlimFusedMoEMethod,
)
from sglang.test.test_utils import CustomTestCase


class TestW4A8Int8MoELoading(CustomTestCase):
    @staticmethod
    def _make_schemes(group_size: int):
        prefix = "model.layers.3.mlp.experts"
        description = {"group_size": group_size}
        for name in ("gate_proj", "up_proj", "down_proj"):
            description[f"{prefix}.0.{name}.weight"] = "W4A8_DYNAMIC"
        return ModelSlimConfig(description).get_moe_scheme(torch.nn.Module(), prefix)

    @staticmethod
    def _make_moe_layer(
        schemes,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        tp_size: int,
        rank: int,
        presharded: bool,
    ):
        # Exercise real parameter creation and loader dispatch without starting
        # distributed workers or allocating NPU tensors.
        layer = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        layer.quant_config = schemes[0].quant_config
        layer.quant_method = ModelSlimFusedMoEMethod(layer.quant_config)
        layer.scheme = None
        layer._has_fused_shared = False
        layer.use_flashinfer_trtllm_moe = False
        layer.use_triton_kernels = False
        layer.use_padded_loading = False
        layer.use_presharded_weights = presharded
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = rank
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        for scheme in schemes:
            scheme.create_weights(
                layer,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size // tp_size,
                weight_loader=layer._weight_loader_impl,
            )
        return layer

    def test_checkpoint_group_size_reaches_both_projections(self):
        for scheme in self._make_schemes(group_size=256):
            self.assertEqual(scheme.group_size, 256)
            self.assertFalse(scheme.is_per_channel_weight)

    def test_rejects_nondivisible_input_partitions(self):
        for intermediate_size, tp_size in ((64, 8), (96, 4)):
            with self.subTest(intermediate_size=intermediate_size, tp_size=tp_size):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"w2 input partition size {intermediate_size // tp_size} .*group_size 16",
                ):
                    self._make_moe_layer(
                        self._make_schemes(group_size=16),
                        num_experts=2,
                        hidden_size=32,
                        intermediate_size=intermediate_size,
                        tp_size=tp_size,
                        rank=0,
                        presharded=False,
                    )

    def test_grouped_scales_load_tp_shards(self):
        hidden_size, intermediate_size, group_size = 32, 64, 16
        for tp_size in (1, 4):
            for rank in range(tp_size):
                for presharded in (False, True):
                    layer = self._make_moe_layer(
                        self._make_schemes(group_size=group_size),
                        num_experts=2,
                        hidden_size=hidden_size,
                        intermediate_size=intermediate_size,
                        tp_size=tp_size,
                        rank=rank,
                        presharded=presharded,
                    )
                    for expert in range(2):
                        for shard in ("w1", "w3", "w2"):
                            prefix = "w2" if shard == "w2" else "w13"
                            n, k = (
                                (hidden_size, intermediate_size)
                                if shard == "w2"
                                else (intermediate_size, hidden_size)
                            )
                            widths = {
                                "weight_scale": 1,
                                "weight_offset": 1,
                                "scale_bias": 16 if shard == "w2" else 1,
                                "weight_scale_second": k // group_size,
                                "weight_offset_second": k // group_size,
                            }
                            for suffix, width in widths.items():
                                with self.subTest(
                                    tp_size=tp_size,
                                    rank=rank,
                                    presharded=presharded,
                                    expert=expert,
                                    shard=shard,
                                    suffix=suffix,
                                ):
                                    name = f"{prefix}_{suffix}"
                                    param = getattr(layer, name)
                                    full = torch.arange(
                                        n * width, dtype=torch.float32
                                    ).reshape(n, width)
                                    full += expert * 10000 + (
                                        1000 if shard == "w3" else 0
                                    )
                                    if shard != "w2":
                                        expected = full.chunk(tp_size, dim=0)[rank]
                                    elif suffix in (
                                        "weight_scale",
                                        "weight_offset",
                                        "scale_bias",
                                    ):
                                        # w2 scale_bias keeps every segment;
                                        # _update_bias selects this rank's share.
                                        expected = full
                                    else:
                                        expected = full.chunk(tp_size, dim=1)[rank]
                                    param.weight_loader(
                                        param,
                                        expected if presharded else full,
                                        name,
                                        shard,
                                        expert,
                                    )
                                    actual = param[expert]
                                    if shard != "w2":
                                        actual = actual.chunk(2, dim=0)[shard == "w3"]
                                    torch.testing.assert_close(actual, expected)

    def test_scales_use_unpacked_output_dimension(self):
        kernel = NPUW4A8Int8MoEMethod(is_per_channel_weight=False)
        weight = torch.empty((2, 8, 64), dtype=torch.int8)
        scale = torch.arange(1, 33).reshape(2, 16, 1) / 16
        group_scale = torch.arange(1, 129).reshape(2, 16, 4) / 8
        expected = torch.empty((2, 4, 16), dtype=torch.int64)
        for expert in range(2):
            for group in range(4):
                for channel in range(16):
                    product = (
                        scale[expert, channel, 0] * group_scale[expert, channel, group]
                    )
                    bits = product.half().float().view(torch.int32).item()
                    expected[expert, group, channel] = bits & 0xFFFFFFFF

        with patch.object(
            torch.Tensor,
            "npu",
            lambda tensor, *args, **kwargs: tensor,
            create=True,
        ):
            actual = kernel._process_scale(weight, scale, group_scale, False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
