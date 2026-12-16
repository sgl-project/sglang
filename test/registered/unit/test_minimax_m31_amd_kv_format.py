"""Cache selection for the two M3.1-Flash weight formats on ROCm."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip as hip
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def quark_config():
    return SimpleNamespace(
        num_key_value_heads=4,
        quantization_config={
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
        },
    )


class TestMiniMaxM31AMDKVFormat(unittest.TestCase):
    def test_layout(self):
        with override_platform(is_hip=True, is_gfx95=True):
            for fmt, native, quark in (
                ("auto", True, False),
                ("fp8", False, False),
                ("nvfp4", True, True),
            ):
                with (
                    self.subTest(fmt=fmt),
                    envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.override(fmt),
                ):
                    self.assertEqual(
                        hip.uses_nvfp4_kv(
                            "minimax_m3_nvfp4", speculative_algorithm="DSPARK"
                        ),
                        native,
                    )
                    self.assertEqual(
                        hip.uses_nvfp4_kv(
                            "quark",
                            speculative_algorithm="DSPARK",
                            hf_config=quark_config(),
                        ),
                        quark,
                    )
                    self.assertFalse(
                        hip.uses_nvfp4_kv(
                            "quark",
                            speculative_algorithm="DSPARK",
                            hf_config=SimpleNamespace(
                                quantization_config={"quant_method": "quark"}
                            ),
                        )
                    )

    def test_only_gfx950_dspark(self):
        kwargs = dict(quantization="quark", hf_config=quark_config())
        with envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.override("nvfp4"):
            with override_platform(is_hip=True, is_gfx95=False):
                self.assertFalse(
                    hip.uses_nvfp4_kv(**kwargs, speculative_algorithm="DSPARK")
                )
            with override_platform(is_hip=True, is_gfx95=True):
                with self.assertRaisesRegex(ValueError, "DSPARK"):
                    hip.uses_nvfp4_kv(**kwargs, speculative_algorithm=None)

    def test_quark_page_size(self):
        cfg = SimpleNamespace(
            tp_size=2,
            attn_cp_size=1,
            attn_dp_size=1,
            page_size=None,
            kv_cache_dtype="auto",
            speculative_draft_kv_cache_dtype="auto",
            speculative_algorithm="DSPARK",
        )
        with (
            override_platform(is_hip=True, is_gfx95=True),
            envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.override(True),
            envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.override("nvfp4"),
        ):
            overrides = {}
            hip.rocm_overrides(cfg, quark_config(), "quark", overrides)
            self.assertEqual(overrides["page_size"], 128)
            cfg.page_size = 1
            with self.assertRaisesRegex(ValueError, "page-size 128"):
                hip.rocm_overrides(cfg, quark_config(), "quark", {})
            cfg.page_size = 128
            cfg.kv_cache_dtype = "bf16"
            with self.assertRaisesRegex(ValueError, "fp8_e4m3"):
                hip.rocm_overrides(cfg, quark_config(), "quark", {})


if __name__ == "__main__":
    unittest.main()
