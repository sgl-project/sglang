"""CPU-only unit tests for online W4A16 Marlin quantization config and packing."""

import unittest

import torch

from sglang.srt.layers.quantization.w4a16_marlin_online import (
    GROUP_SIZE,
    W4A16MarlinOnlineConfig,
    _is_marlin_eligible,
    _quantize_int4_group,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _unpack_int4(qweight: torch.Tensor, n: int, k: int) -> torch.Tensor:
    packed = qweight.t().contiguous()
    nibbles = torch.stack(
        [(packed >> (4 * i)) & 0xF for i in range(8)], dim=-1
    ).reshape(n, k)
    return nibbles.to(torch.float32) - 8.0


class TestW4A16MarlinOnlinePacking(CustomTestCase):
    def test_pack_round_trip_and_error_bound(self):
        torch.manual_seed(0)
        n, k = 128, 256
        weight = torch.randn(n, k, dtype=torch.bfloat16) * 0.02
        qweight, scales = _quantize_int4_group(weight)

        self.assertEqual(tuple(qweight.shape), (k // 8, n))
        self.assertEqual(qweight.dtype, torch.int32)
        self.assertEqual(tuple(scales.shape), (k // GROUP_SIZE, n))
        self.assertEqual(scales.dtype, weight.dtype)

        dequant = (
            _unpack_int4(qweight, n, k).reshape(n, k // GROUP_SIZE, GROUP_SIZE)
            * scales.t().float().unsqueeze(-1)
        ).reshape(n, k)
        step = scales.t().float().unsqueeze(-1).expand(-1, -1, GROUP_SIZE).reshape(n, k)
        # Symmetric int4 rounding error is at most half a quantization step.
        max_err = (dequant - weight.float()).abs().max(dim=-1).values
        self.assertTrue(torch.all(max_err <= step.max(dim=-1).values * 0.5 + 1e-4))

    def test_zero_weight_packs_zero_point(self):
        for dtype in (torch.bfloat16, torch.float16):
            weight = torch.zeros(64, 128, dtype=dtype)
            qweight, scales = _quantize_int4_group(weight)
            self.assertTrue(torch.all(scales > 0))
            self.assertTrue(torch.all(_unpack_int4(qweight, 64, 128) == 0))


class TestW4A16MarlinOnlineConfig(CustomTestCase):
    def test_config_metadata(self):
        config = W4A16MarlinOnlineConfig.from_config({})
        self.assertEqual(config.get_name(), "w4a16_marlin_online")
        self.assertEqual(config.get_min_capability(), 80)
        self.assertEqual(
            config.get_supported_act_dtypes(), [torch.bfloat16, torch.float16]
        )
        self.assertEqual(config.get_config_filenames(), [])
        self.assertTrue(config.supports_tied_lm_head)

    def test_eligibility_boundaries(self):
        self.assertTrue(_is_marlin_eligible(18432, 2560))
        self.assertTrue(_is_marlin_eligible(2560, 9216))
        # Below the 6 MB packed-size threshold.
        self.assertFalse(_is_marlin_eligible(2560, 4096))
        # Tiny layers stay in the checkpoint dtype.
        self.assertFalse(_is_marlin_eligible(64, 2560))
        # Marlin tile alignment.
        self.assertFalse(_is_marlin_eligible(2560, 2432))
        self.assertFalse(_is_marlin_eligible(2496, 2560))


if __name__ == "__main__":
    unittest.main()
