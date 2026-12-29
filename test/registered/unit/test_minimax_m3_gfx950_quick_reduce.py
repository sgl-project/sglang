"""On gfx950 the quick all-reduce defaults to INT4 at TP4 for both MiniMax-M3.1 checkpoints and
at TP2 for the Quark export only. The JIT build and the custom-AR size cap are TP4-only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

LEVEL = "ROCM_QUICK_REDUCE_QUANTIZATION"
JIT = "SGLANG_ROCM_QUICK_ALL_REDUCE_JIT"
CAP = "AITER_CUSTOM_AR_MAX_SIZE"
OPT_OUT = "SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4"
_KEYS = (LEVEL, JIT, CAP, OPT_OUT, "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16")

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


def _run(checkpoint, tp_size, preset=None):
    """Resolve one checkpoint's gfx950 defaults from a clean env; return the env it leaves."""
    cfg = SimpleNamespace(
        tp_size=tp_size,
        attn_cp_size=1,
        attn_dp_size=1,
        dtype="auto",
        kv_cache_dtype="auto",
        moe_runner_backend="auto",
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        speculative_algorithm=None,
        speculative_draft_kv_cache_dtype=None,
    )
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=M31_QUARK)
    with (
        mock.patch.dict(os.environ),
        override_platform(is_hip=True, is_gfx95=True, is_gfx942=False),
    ):
        for key in _KEYS:
            os.environ.pop(key, None)
        os.environ.update(preset or {})
        if checkpoint == "quark":
            minimax_m3_hip.rocm_overrides(cfg, hf_config, "quark", {})
        else:
            minimax_m3_hip.nvfp4_overrides(cfg, {})
        return {key: os.environ.get(key) for key in _KEYS}


class TestMiniMaxM3Gfx950QuickReduce(CustomTestCase):
    def test_quark_tp2_takes_only_the_int4_level(self):
        env = _run("quark", 2)
        self.assertEqual(env[LEVEL], "INT4")
        self.assertIsNone(env[JIT])
        self.assertIsNone(env[CAP])

    def test_nvfp4_tp2_is_untouched(self):
        env = _run("nvfp4", 2)
        for key in (LEVEL, JIT, CAP):
            self.assertIsNone(env[key], key)

    def test_tp4_takes_int4_the_jit_build_and_the_cap(self):
        for checkpoint in ("quark", "nvfp4"):
            with self.subTest(checkpoint=checkpoint):
                env = _run(checkpoint, 4)
                self.assertEqual(env[LEVEL], "INT4")
                self.assertEqual(env[JIT], "True")
                self.assertEqual(env[CAP], "2516582")

    def test_quark_tp1_and_tp8_are_untouched(self):
        for tp_size in (1, 8):
            with self.subTest(tp_size=tp_size):
                self.assertIsNone(_run("quark", tp_size)[LEVEL])

    def test_opt_out_leaves_the_level_unset_at_tp2(self):
        self.assertIsNone(_run("quark", 2, {OPT_OUT: "0"})[LEVEL])

    def test_a_level_already_set_stays_at_tp2(self):
        for level in ("NONE", "INT8"):
            with self.subTest(level=level):
                env = _run("quark", 2, {LEVEL: level})
                self.assertEqual(env[LEVEL], level)
                self.assertIsNone(env[JIT])


if __name__ == "__main__":
    unittest.main()
