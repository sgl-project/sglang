"""DFLASH speculative decoding on the CPU device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.speculative.dflash_utils import can_dflash_slice_qkv_weight
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlashPackedQKV(CustomTestCase):
    def test_amx_packed_qkv_weight_is_not_sliced(self):
        qkv_proj = SimpleNamespace(
            quant_method=UnquantizedLinearMethod(),
            weight=torch.empty(48, 32, dtype=torch.bfloat16),
        )
        self.assertEqual(can_dflash_slice_qkv_weight(qkv_proj), (True, ""))

        qkv_proj.use_intel_amx_backend = True
        can_slice, reason = can_dflash_slice_qkv_weight(qkv_proj)
        self.assertFalse(can_slice)
        self.assertIn("AMX-packed", reason)


if __name__ == "__main__":
    unittest.main()
