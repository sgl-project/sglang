"""On gfx942 the MiniMax-M3.1 Quark export keeps custom all-reduce within its KV heads."""

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.fields.exec_ import ExecComm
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


LEVEL = "ROCM_QUICK_REDUCE_QUANTIZATION"
SWITCH = "SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4"


def _resolve(tp_size, quant_config, attn_dp_size=1, quantization="quark"):
    """(whether custom all-reduce stays on, the quick all-reduce level the launch declares)."""
    cfg = SimpleNamespace(tp_size=tp_size, attn_cp_size=1, attn_dp_size=attn_dp_size)
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=quant_config)
    overrides = {}
    with override_platform(is_hip=True, is_gfx95=False, is_gfx942=True):
        keeps = minimax_m3_hip.rocm_overrides(cfg, hf_config, quantization, overrides)
    return keeps, overrides.get("rocm_quick_reduce_quantization")


class TestMiniMaxM3Gfx942CustomAllReduce(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(LEVEL, None)
        os.environ.pop(SWITCH, None)

    def test_m31_quark_defaults_to_int4_within_kv_heads(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                self.assertEqual(_resolve(tp_size, M31_QUARK), (True, "INT4"))

    def test_attention_tp_past_kv_heads_keeps_nccl(self):
        self.assertEqual(_resolve(8, M31_QUARK), (False, None))
        self.assertEqual(_resolve(8, M31_QUARK, attn_dp_size=2), (True, None))

    def test_other_quark_exports_keep_nccl(self):
        self.assertEqual(_resolve(2, M3_QUARK), (False, None))
        self.assertEqual(
            _resolve(2, M31_QUARK, quantization="quark_mxfp4"), (False, None)
        )

    def test_a_level_already_set_stays(self):
        for level in ("NONE", "INT8"):
            with self.subTest(level=level):
                os.environ[LEVEL] = level
                self.assertEqual(_resolve(2, M31_QUARK), (True, None))
                self.assertEqual(os.environ[LEVEL], level)

    def test_the_default_does_not_reach_the_next_launch(self):
        # One process, several engines: the environment is not reset in between.
        self.assertEqual(_resolve(2, M31_QUARK), (True, "INT4"))
        self.assertNotIn(LEVEL, os.environ)
        self.assertEqual(_resolve(8, M31_QUARK, attn_dp_size=2), (True, None))
        os.environ[SWITCH] = "0"
        self.assertEqual(_resolve(4, M31_QUARK), (True, None))
        self.assertNotIn(LEVEL, os.environ)

    def test_a_worker_applies_the_default_unless_a_level_is_set(self):
        from sglang.srt.distributed import bootstrap

        comm = ExecComm(rocm_quick_reduce_quantization="INT4")
        for user_level, want in ((None, "INT4"), ("NONE", "NONE")):
            with (
                self.subTest(user_level=user_level),
                patch.dict(os.environ, {LEVEL: user_level} if user_level else {}),
                patch.object(
                    bootstrap, "get_exec", return_value=SimpleNamespace(comm=comm)
                ),
                patch.object(bootstrap, "set_custom_all_reduce"),
                patch.object(bootstrap, "set_mscclpp"),
                patch.object(bootstrap, "set_torch_symm_mem_all_reduce"),
                patch.object(bootstrap, "set_flashinfer_allreduce_only"),
            ):
                bootstrap._set_all_reduce_flags()
                self.assertEqual(os.environ[LEVEL], want)


if __name__ == "__main__":
    unittest.main()
