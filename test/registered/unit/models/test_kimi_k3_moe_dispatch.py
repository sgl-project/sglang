"""CPU checks for Kimi K3 routed prefill dispatch on gfx950."""

import os
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.models.kimi_k3_amd import moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestKimiK3MoEDispatch(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("SGLANG_ROCM_K3_A4W4_MIN_TOKENS", None)
        self.enterContext(patch.multiple(moe, _is_gfx95=True, _use_aiter=True))
        self.enterContext(
            patch.object(mxfp4, "_aiter_situ_uses_a8w4", return_value=True)
        )
        self.enterContext(
            patch.object(moe.TopKOutputChecker, "format_is_standard", return_value=True)
        )
        self.layer = Mock(routed_scaling_factor=1.0)
        self.layer.topk.topk_config.top_k = 16
        experts = self.layer.experts
        experts.num_local_experts = experts.num_experts = 896
        experts.moe_runner_config.activation = "situ"
        experts.moe_runner_config.gemm1_clamp_limit = 7
        experts.w13_weight.shape = (896, 768)
        experts.quant_method = Mock(
            spec=mxfp4.Mxfp4MoEMethod, hidden_pad=0, intermediate_pad=0
        )

    def check_cutoff(self, expected):
        hip = moe.KimiK3MoEHip(self.layer)
        hip._run_a8w4 = Mock()
        for rows in (64, 288, 2047, 2048, 3758, 4095, 4096, 24576):
            with self.subTest(rows=rows):
                x = torch.empty(rows, 1, dtype=torch.bfloat16)
                used = hip.forward_routed_a8w4(x, None, x, None)
                self.assertEqual(used, rows >= expected)
                self.assertEqual(hip._run_a8w4.called, used)
                hip._run_a8w4.reset_mock()

    def test_default_and_floor(self):
        self.check_cutoff(2048)
        with envs.SGLANG_ROCM_K3_A4W4_MIN_TOKENS.override(1):
            self.check_cutoff(2048)

    def test_extended_aiter_path(self):
        with envs.SGLANG_ROCM_K3_A4W4_MIN_TOKENS.override(4096):
            self.check_cutoff(4096)

    def test_ineligible_experts(self):
        self.layer.experts.num_local_experts = 112
        with envs.SGLANG_ROCM_K3_A4W4_MIN_TOKENS.override(4096):
            self.assertIsNone(moe.KimiK3MoEHip(self.layer)._a8w4_moe_min_tokens)


if __name__ == "__main__":
    unittest.main()
