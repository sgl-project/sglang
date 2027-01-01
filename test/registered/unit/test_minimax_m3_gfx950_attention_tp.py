"""On gfx950, KV-head replication is enabled only for the M3.1 Quark export, at 2x."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import os
import unittest
from types import SimpleNamespace
from unittest import mock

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


def _keeps_custom_all_reduce(tp_size, attn_dp_size=1, quantization="quark"):
    cfg = SimpleNamespace(
        tp_size=tp_size,
        attn_cp_size=1,
        attn_dp_size=attn_dp_size,
        kv_cache_dtype="auto",
        speculative_algorithm=None,
        speculative_draft_kv_cache_dtype=None,
        dtype="auto",
    )
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=M31_QUARK)
    # the M3.1 Quark defaults set env vars; keep them out of the other tests
    with (
        mock.patch.dict(os.environ),
        override_platform(is_hip=True, is_gfx95=True, is_gfx942=False),
    ):
        return minimax_m3_hip.rocm_overrides(cfg, hf_config, quantization, {})


class TestMiniMaxM3Gfx950AttentionTp(CustomTestCase):
    def test_m31_quark_replicates_kv_heads_at_tp8(self):
        self.assertTrue(_keeps_custom_all_reduce(8))
        self.assertTrue(_keeps_custom_all_reduce(8, attn_dp_size=2))

    def test_m31_quark_refuses_other_widths_past_kv_heads(self):
        # --attn-dp-size is suggested only where it brings the attention TP to 4
        for tp_size, hint in (
            (6, "--tp-size 4 or fewer."),
            (12, "--attn-dp-size 3."),
            (16, "--attn-dp-size 4."),
        ):
            with self.subTest(tp_size=tp_size):
                with self.assertRaisesRegex(
                    ValueError, "replication is enabled only at attention TP 8"
                ) as raised:
                    _keeps_custom_all_reduce(tp_size)
                self.assertTrue(str(raised.exception).endswith(hint), raised.exception)

    def test_quark_mxfp4_refuses_replication(self):
        with self.assertRaisesRegex(
            ValueError, "replication is not enabled for this checkpoint"
        ):
            _keeps_custom_all_reduce(8, quantization="quark_mxfp4")


if __name__ == "__main__":
    unittest.main()
