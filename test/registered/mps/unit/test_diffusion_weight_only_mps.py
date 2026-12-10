# SPDX-License-Identifier: Apache-2.0
"""Apple MPS unit and streaming lifecycle tests for weight-only int8_wo / int4_wo."""

import unittest

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_int import (
    SUPPORTED_WEIGHT_ONLY_GROUP_SIZES,
    Int4WeightOnlyConfig,
    Int8WeightOnlyConfig,
    dequantize_weight_int4_groupwise,
    dequantize_weight_int8_groupwise,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.test.ci.ci_register import register_mps_ci
from sglang.test.test_utils import CustomTestCase

register_mps_ci(est_time=15, suite="extra-unit-test-mps")


class _MPSDummyBlock(nn.Module):
    def __init__(self, hidden: int, quant_config, prefix: str) -> None:
        super().__init__()
        self.proj = ReplicatedLinear(
            hidden,
            hidden,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.proj(x)
        return out


class _MPSDummyDiT(nn.Module):
    _fsdp_forward_methods = ["forward"]
    param_names_mapping = {}

    def __init__(self, config=None, hf_config=None, quant_config=None) -> None:
        del config, hf_config
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _MPSDummyBlock(512, quant_config=quant_config, prefix=f"blocks.{i}")
                for i in range(4)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

    def post_load_weights(self) -> None:
        return


@unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple MPS")
class TestDiffusionWeightOnlyMPS(CustomTestCase):
    @staticmethod
    def _ensure_dist() -> None:
        if model_parallel_is_initialized():
            return
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(
            tp_size=1,
            sp_size=1,
            distributed_init_method=None,
        )

    def test_quantize_dequantize_and_fp32_bias_linear_on_mps(self) -> None:
        gen = torch.Generator().manual_seed(101)
        for dtype in (torch.bfloat16, torch.float16):
            for group_size in SUPPORTED_WEIGHT_ONLY_GROUP_SIZES:
                for cfg_cls, expected_dtype in (
                    (Int8WeightOnlyConfig, torch.int8),
                    (Int4WeightOnlyConfig, torch.uint8),
                ):
                    with self.subTest(
                        dtype=dtype, group_size=group_size, cfg=cfg_cls.__name__
                    ):
                        cfg = cfg_cls(group_size=group_size)
                        layer = ReplicatedLinear(
                            512,
                            64,
                            bias=True,
                            params_dtype=dtype,
                            quant_config=cfg,
                            prefix="blocks.0.fc",
                        )
                        w_cpu = torch.randn(64, 512, generator=gen, dtype=dtype) * 0.25
                        b_fp32_cpu = torch.randn(64, generator=gen, dtype=torch.float32)
                        with torch.no_grad():
                            layer.weight.data.copy_(w_cpu)
                            layer.bias = nn.Parameter(b_fp32_cpu, requires_grad=False)
                        layer.to("mps")
                        layer.quant_method.process_weights_after_loading(layer)
                        self.assertEqual(layer.weight.device.type, "mps")
                        self.assertEqual(layer.weight.dtype, expected_dtype)
                        self.assertEqual(layer.weight_scale.device.type, "mps")

                        x_cpu = torch.randn(4, 512, generator=gen, dtype=dtype)
                        x_mps = x_cpu.to("mps")
                        actual_mps, _ = layer(x_mps)
                        self.assertEqual(actual_mps.device.type, "mps")
                        self.assertEqual(actual_mps.dtype, dtype)

                        dequant_ref = (
                            dequantize_weight_int8_groupwise(
                                layer.weight.cpu(),
                                layer.weight_scale.cpu(),
                                group_size,
                                dtype,
                            )
                            if expected_dtype == torch.int8
                            else dequantize_weight_int4_groupwise(
                                layer.weight.cpu(),
                                layer.weight_scale.cpu(),
                                group_size,
                                dtype,
                            )
                        )
                        ref_out = F.linear(
                            x_cpu.float(), dequant_ref.float(), b_fp32_cpu
                        ).to(dtype)
                        torch.testing.assert_close(
                            actual_mps.cpu(), ref_out, rtol=2e-2, atol=2e-2
                        )

                        # Residency round-trip: CPU -> MPS with explicit dtype cast
                        layer.to("cpu")
                        layer.to("mps", dtype=dtype)
                        out_after_cast, _ = layer(x_mps)
                        self.assertTrue(torch.isfinite(out_after_cast).all())

    def test_streaming_load_reduces_footprint_on_mps(self) -> None:
        self._ensure_dist()
        mps_device = torch.device("mps")
        torch.manual_seed(33)
        ref_state = {}
        bf16_weight_bytes = 0
        for i in range(4):
            w = torch.randn(512, 512, dtype=torch.bfloat16) * 0.2
            b = torch.randn(512, dtype=torch.bfloat16) * 0.05
            ref_state[f"blocks.{i}.proj.weight"] = w
            ref_state[f"blocks.{i}.proj.bias"] = b
            bf16_weight_bytes += w.numel() * w.element_size()

        footprints: dict[str, int] = {}
        x_mps = torch.randn(2, 512, dtype=torch.bfloat16, device=mps_device)
        for cfg_cls, expected_dtype in (
            (Int8WeightOnlyConfig, torch.int8),
            (Int4WeightOnlyConfig, torch.uint8),
        ):
            cfg = cfg_cls(group_size=128)
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_MPSDummyDiT,
                init_params={"quant_config": cfg},
                weight_dir_list=[],
                device=mps_device,
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                component_starts_on_cpu=False,
                weight_load_plan=WeightLoadPlan.for_component(
                    checkpoint_load_device=mps_device,
                    needs_device_weight_postprocess=False,
                    component_starts_on_cpu=False,
                    stream_online_quant_device=mps_device,
                ),
                weights_iterator=iter([(k, v.clone()) for k, v in ref_state.items()]),
            )
            quant_weight_bytes = sum(
                p.numel() * p.element_size()
                for name, p in model.named_parameters()
                if name.endswith(".weight") or name.endswith(".weight_scale")
            )
            footprints[cfg.get_name()] = quant_weight_bytes
            for block in model.blocks:
                self.assertEqual(block.proj.weight.device.type, "mps")
                self.assertEqual(block.proj.weight.dtype, expected_dtype)
            out = model(x_mps)
            self.assertEqual(out.device.type, "mps")
            self.assertTrue(torch.isfinite(out).all())

        self.assertLess(footprints["int8_wo"], bf16_weight_bytes * 0.6)
        self.assertLess(footprints["int4_wo"], bf16_weight_bytes * 0.35)


if __name__ == "__main__":
    unittest.main()
