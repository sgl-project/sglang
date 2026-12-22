import gc
import os
import unittest
import weakref
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.quantization import (
    weight_only_fp8 as weight_only_fp8_mod,
)
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    FP8_WEIGHT_DTYPE,
    WeightOnlyFP8Linear,
    dequantize_rowwise_fp8_weight,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadManager,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload_components import (
    RESIDENCY_LIFETIME_PERMANENT,
)
from sglang.test.test_utils import CustomTestCase


def _make_linear(device: torch.device, seed: int = 0) -> WeightOnlyFP8Linear:
    torch.manual_seed(seed)
    linear = WeightOnlyFP8Linear(64, 32, bias=True, compute_dtype=torch.bfloat16)
    linear.weight.data = (torch.randn(32, 64, device=device) * 0.1).to(FP8_WEIGHT_DTYPE)
    linear.weight_scale.data = torch.rand(32, device=device, dtype=torch.float32) + 0.5
    linear.bias.data = torch.randn(32, device=device, dtype=torch.bfloat16)
    return linear.to(device)


def _reference(linear: WeightOnlyFP8Linear, x: torch.Tensor) -> torch.Tensor:
    dequant = dequantize_rowwise_fp8_weight(
        linear.weight, linear.weight_scale, torch.bfloat16
    )
    return torch.nn.functional.linear(x, dequant, linear.bias)


class TestWeightOnlyFP8DequantCache(CustomTestCase):
    def test_cpu_forward_stays_fp8(self):
        linear = _make_linear(torch.device("cpu"))
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        reference = _reference(linear, x)
        self.assertTrue(torch.equal(reference, linear(x)))
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_first_forward_promotes_bit_identically(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)

        out = linear(x)
        self.assertEqual(linear.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(reference, out))
        self.assertTrue(torch.equal(reference, linear(x)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_promotion_dtype_follows_input_when_unset(self):
        linear = _make_linear(torch.device("cuda"))
        linear.compute_dtype = None
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        linear(x)
        self.assertEqual(linear.weight.dtype, torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_inference_mode_promotion_supports_torch_compile(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)

        with torch.inference_mode():
            eager_out = linear(x)
        self.assertFalse(linear.weight.is_inference())

        compiled = torch.compile(linear, fullgraph=True)
        with torch.inference_mode():
            compiled_out = compiled(x)
        self.assertTrue(torch.equal(reference, eager_out))
        self.assertTrue(torch.equal(reference, compiled_out))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_env_kill_switch(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)
        with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "0"}):
            out = linear(x)
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)
        self.assertTrue(torch.equal(reference, out))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_low_memory_keeps_fp8(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            linear(x)
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)

    def test_layerwise_offloaded_skips_promotion_and_logs_once(self):
        first = _make_linear(torch.device("cpu"))
        second = _make_linear(torch.device("cpu"))
        first.weight._sglang_layerwise_offloaded = True
        second.weight._sglang_layerwise_offloaded = True
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        ref_first = _reference(first, x)
        ref_second = _reference(second, x)

        with (
            patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}),
            patch.object(weight_only_fp8_mod, "_dequant_offload_logged", False),
            patch.object(weight_only_fp8_mod.logger, "info") as info_mock,
        ):
            self.assertTrue(torch.equal(ref_first, first(x)))
            self.assertTrue(torch.equal(ref_first, first(x)))
            self.assertTrue(torch.equal(ref_second, second(x)))
            self.assertEqual(first.weight.dtype, FP8_WEIGHT_DTYPE)
            self.assertEqual(second.weight.dtype, FP8_WEIGHT_DTYPE)
            self.assertTrue(first._fp8_dequant_decided)
            self.assertTrue(second._fp8_dequant_decided)
            self.assertEqual(info_mock.call_count, 1)
            self.assertIn("layerwise-offloaded", info_mock.call_args.args[0])

        # Disabled cache or W8A8 path should not emit the fallback log.
        for env_val, enable_w8a8 in [("0", False), ("1", True)]:
            linear = _make_linear(torch.device("cpu"))
            linear.enable_fused_w8a8 = enable_w8a8
            linear.weight._sglang_layerwise_offloaded = True
            with (
                patch.dict(
                    os.environ,
                    {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": env_val},
                ),
                patch.object(weight_only_fp8_mod, "_dequant_offload_logged", False),
                patch.object(weight_only_fp8_mod.logger, "info") as info_mock,
            ):
                weight_only_fp8_mod._maybe_promote_fp8_weight(
                    linear, x_dtype=torch.bfloat16
                )
                self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)
                self.assertTrue(linear._fp8_dequant_decided)
                info_mock.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_permanent_resident_promotes_while_streamed_layers_stay_fp8(self):
        class _StackedFP8Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [_make_linear(torch.device("cpu"), seed=i) for i in range(3)]
                )

        model = _StackedFP8Model()
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            refs = [
                torch.nn.functional.linear(
                    x,
                    dequantize_rowwise_fp8_weight(
                        block.weight.to("cuda"),
                        block.weight_scale.to("cuda"),
                        torch.bfloat16,
                    ),
                    block.bias.to("cuda"),
                )
                for block in model.blocks
            ]

        manager = LayerwiseOffloadManager(
            model=model,
            layers_attr_str="blocks",
            num_layers=3,
            enabled=True,
            prefetch_size=1,
            resident_layers=1,
            residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
            pin_cpu_memory=False,
        )
        try:
            self.assertFalse(
                getattr(model.blocks[0].weight, "_sglang_layerwise_offloaded", False)
            )
            for i in (1, 2):
                self.assertTrue(
                    getattr(
                        model.blocks[i].weight, "_sglang_layerwise_offloaded", False
                    )
                )

            old_perm_weight = weakref.ref(model.blocks[0].weight)
            with (
                torch.no_grad(),
                patch.dict(
                    os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}
                ),
                patch.object(weight_only_fp8_mod, "_dequant_offload_logged", False),
                patch.object(weight_only_fp8_mod.logger, "info") as info_mock,
            ):
                for _step in range(2):
                    for i in range(3):
                        out = model.blocks[i](x)
                        self.assertTrue(torch.equal(refs[i], out))
                    self.assertEqual(model.blocks[0].weight.dtype, torch.bfloat16)
                    for i in (1, 2):
                        self.assertEqual(model.blocks[i].weight.dtype, FP8_WEIGHT_DTYPE)
                    manager.release_all()
                    self.assertEqual(tuple(model.blocks[0].weight.shape), (32, 64))
                    self.assertEqual(model.blocks[0].weight.dtype, torch.bfloat16)
                    for i in (1, 2):
                        self.assertEqual(tuple(model.blocks[i].weight.shape), (1,))

                offload_logs = [
                    call.args[0]
                    for call in info_mock.call_args_list
                    if "layerwise-offloaded" in call.args[0]
                ]
                self.assertEqual(len(offload_logs), 1)

            gc.collect()
            self.assertIsNone(old_perm_weight())
        finally:
            manager.remove_forward_hooks()


if __name__ == "__main__":
    unittest.main()
