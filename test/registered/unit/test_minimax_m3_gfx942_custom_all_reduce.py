"""On gfx942 the MiniMax-M3.1 Quark export keeps custom all-reduce within its KV heads."""

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

M31_QUARK = {
    "quant_method": "quark",
    "layer_quant_config": {
        "*self_attn*": {
            "weight": {
                "dtype": "fp8_e4m3",
                "block_size": [1, 32],
                "scale_type": "e8m0",
            }
        }
    },
}
M3_QUARK = {"quant_method": "quark"}


def _keeps_custom_all_reduce(
    tp_size, quant_config, attn_dp_size=1, quantization="quark"
):
    cfg = SimpleNamespace(tp_size=tp_size, attn_cp_size=1, attn_dp_size=attn_dp_size)
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=quant_config)
    with override_platform(is_hip=True, is_gfx95=False, is_gfx942=True):
        return minimax_m3_hip.rocm_overrides(cfg, hf_config, quantization, {})


class TestMiniMaxM3Gfx942CustomAllReduce(CustomTestCase):
    def test_m31_quark_keeps_custom_all_reduce_within_kv_heads(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                self.assertTrue(_keeps_custom_all_reduce(tp_size, M31_QUARK))

    def test_attention_tp_past_kv_heads_keeps_nccl(self):
        self.assertFalse(_keeps_custom_all_reduce(8, M31_QUARK))
        self.assertTrue(_keeps_custom_all_reduce(8, M31_QUARK, attn_dp_size=2))

    def test_other_quark_exports_keep_nccl(self):
        self.assertFalse(_keeps_custom_all_reduce(2, M3_QUARK))
        self.assertFalse(
            _keeps_custom_all_reduce(2, M31_QUARK, quantization="quark_mxfp4")
        )


if __name__ == "__main__":
    unittest.main()
