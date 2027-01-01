"""CPU regressions for Marlin FP8 scale repack and MoE block selection."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="weekly", runner_config="cpu")


def _zero_tiles(weight: torch.Tensor) -> torch.Tensor:
    """Stands in for the CUDA-only weight repack: [E, n, k] -> [E, k / 16, 4n]."""
    return torch.zeros(
        (weight.shape[0], weight.shape[2] // 16, weight.shape[1] * 4), dtype=torch.int32
    )


_REPACK = (
    "sglang.srt.layers.quantization.marlin_utils_fp8._repack_moe_fp8_weight_for_marlin"
)


class TestMarlinFp8MoeBlockScales(CustomTestCase):
    @staticmethod
    def _layer(w13_rows, hidden, inter, w13_scale, w2_scale, experts=2):
        return SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((experts, w13_rows, hidden), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((experts, hidden, inter), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            w13_weight_scale_inv=torch.nn.Parameter(w13_scale, requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(w2_scale, requires_grad=False),
        )

    @staticmethod
    def _logical(marlin_scales, size_n):
        """Undo Marlin's column permutation and the folded 2 ** 120."""
        from sglang.srt.layers.quantization.marlin_utils import get_scale_perms

        perm = torch.tensor(get_scale_perms()[0])
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(len(perm))
        flat = marlin_scales.float().reshape(-1, len(perm))[:, inverse]
        return flat.reshape(marlin_scales.shape[0], -1, size_n) / 2.0**120

    def test_block_scales_cover_their_columns_and_rows(self):
        experts, hidden, inter = 2, 512, 256
        w13_scale = (torch.arange(experts * 4 * 4).reshape(experts, 4, 4) + 1) / 64
        # Below BF16's range until 2 ** 120 is folded in.
        w13_scale[1, 2, 3] = 2.0**-140
        w2_scale = (torch.arange(experts * 4 * 2).reshape(experts, 4, 2) + 1) / 32
        layer = self._layer(2 * inter, hidden, inter, w13_scale, w2_scale)
        with mock.patch(_REPACK, side_effect=_zero_tiles):
            prepare_moe_fp8_layer_for_marlin(layer, [128, 128], torch.bfloat16)
        self.assertFalse(hasattr(layer, "w13_weight_scale_inv"))
        for name, scale, size_n, size_k in (
            ("w13", w13_scale, 2 * inter, hidden),
            ("w2", w2_scale, hidden, inter),
        ):
            stored = getattr(layer, f"{name}_weight_scale")
            self.assertEqual(stored.shape, (experts, size_k // 128, size_n))
            self.assertIs(stored.dtype, torch.bfloat16)
            rows = torch.arange(size_n) // 128
            torch.testing.assert_close(
                self._logical(stored, size_n),
                scale.transpose(1, 2)[:, :, rows],
                rtol=0,
                atol=0,
            )


class TestLoraMarlinMxfp8Scales(CustomTestCase):
    def test_e8m0_bytes_become_bf16_scales_of_32_column_groups(self):
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        experts, hidden, inter = 2, 256, 128
        # Every exponent byte BF16 holds with the bias folded in: 2 ** -127 to 2 ** 7.
        w13_scale = torch.arange(experts * 2 * inter * (hidden // 32)) % 135
        w13_scale = w13_scale.to(torch.uint8).reshape(experts, 2 * inter, hidden // 32)
        w2_scale = torch.arange(experts * hidden * (inter // 32)) % 131
        w2_scale = w2_scale.to(torch.uint8).reshape(experts, hidden, inter // 32)
        layer = TestMarlinFp8MoeBlockScales._layer(
            2 * inter, hidden, inter, w13_scale, w2_scale
        )
        method = Fp8MoEMethod.__new__(Fp8MoEMethod)
        method.use_mxfp8 = True
        method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
        with mock.patch(_REPACK, side_effect=_zero_tiles):
            method._process_weights_for_marlin(layer)
        self.assertFalse(hasattr(layer, "w13_weight_scale_inv"))
        for name, scale, size_n, size_k in (
            ("w13", w13_scale, 2 * inter, hidden),
            ("w2", w2_scale, hidden, inter),
        ):
            stored = getattr(layer, f"{name}_weight_scale")
            self.assertEqual(stored.shape, (experts, size_k // 32, size_n))
            self.assertIs(stored.dtype, torch.bfloat16)
            torch.testing.assert_close(
                TestMarlinFp8MoeBlockScales._logical(stored, size_n).double(),
                2.0 ** (scale.transpose(1, 2).double() - 127),
                rtol=0,
                atol=0,
            )


class TestMarlinBlockSize(CustomTestCase):
    """fused_marlin_moe's block rule and the FP8 provider's two measured exceptions."""

    @staticmethod
    def _blocks(tokens, capability, sms=152, group=128, shape=(2048, 512), experts=256):
        from sglang.srt.lora.moe.base_gemm_provider import marlin

        device = torch.device("cuda", 1)
        quant_info = SimpleNamespace(
            group_size=group,
            hidden_size=shape[0],
            intermediate_size=shape[1],
            num_experts=experts,
            num_local_experts=experts,
            gate_up_slices=2,
            w13_qweight=SimpleNamespace(device=device),
            w2_qweight=SimpleNamespace(shape=(experts, shape[1] // 16, shape[0] * 4)),
        )
        scalar_type = SimpleNamespace(
            scalar_types=SimpleNamespace(float8_e4m3fn=mock.sentinel.fp8)
        )
        with (
            mock.patch.dict(sys.modules, {"sgl_kernel.scalar_type": scalar_type}),
            mock.patch.object(torch, "zeros", return_value=torch.zeros((1, 1))),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as device_capability,
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=sms),
            ),
        ):
            provider = marlin.MarlinFp8PairProvider(quant_info)
        device_capability.assert_called_once_with(device)
        return [provider._block_size_m(t, 8, experts) for t in tokens]

    def test_fp8_block_16_from_6_5_pairs_per_expert_on_sm90(self):
        self.assertEqual(
            self._blocks((207, 208, 230, 231, 461), (9, 0)), [8, 16, 16, 16, 32]
        )
        for capability, other in (
            ((10, 0), {}),
            ((9, 0), dict(group=32)),
            ((9, 0), dict(shape=(4096, 512))),
            ((9, 0), dict(shape=(2048, 1024))),
        ):
            self.assertEqual(self._blocks((208,), capability, **other), [8], other)

    def test_fp8_blocks_of_48_from_128_to_512_pairs_on_sm103_with_152_sms(self):
        tokens = (4095, 4096, 16384, 16385)
        self.assertEqual(self._blocks(tokens, (10, 3), group=32), [64, 48, 48, 64])
        for capability, sms, other in (
            ((10, 0), 152, {}),
            ((10, 3), 148, {}),
            ((10, 3), 152, dict(group=128)),
            ((10, 3), 152, dict(shape=(3072, 512))),
            ((10, 3), 152, dict(shape=(2048, 1024))),
            ((10, 3), 152, dict(experts=128)),
        ):
            blocks = self._blocks((4096,), capability, sms, **{"group": 32, **other})
            self.assertEqual(blocks, [64], other)


if __name__ == "__main__":
    unittest.main()
