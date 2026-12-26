"""On gfx950 the MiniMax-M3.1 quick all-reduce defaults to INT4 at TP2 and TP4. The JIT
build and the custom-AR size cap stay TP4-only (measured there) until TP2 is measured."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.test.test_utils import CustomTestCase

_KEYS = (
    "ROCM_QUICK_REDUCE_QUANTIZATION",
    "AITER_CUSTOM_AR_MAX_SIZE",
    "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
    "SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4",
    "SGLANG_ROCM_QUICK_ALL_REDUCE_JIT",
)


def _run(tp_size, dtype="auto", preset=None):
    """Run the gfx950 all-reduce override from a clean env and return the keys it touched."""
    preset = preset or {}
    with mock.patch.dict(os.environ, preset, clear=False):
        for k in _KEYS:
            if k not in preset:
                os.environ.pop(k, None)
        minimax_m3_hip._m31_gfx950_all_reduce(
            SimpleNamespace(tp_size=tp_size, dtype=dtype)
        )
        return {k: os.environ.get(k) for k in _KEYS}


class TestMiniMaxM31Gfx950QuickReduce(CustomTestCase):
    def test_tp2_and_tp4_default_int4(self):
        for tp in (2, 4):
            with self.subTest(tp=tp):
                self.assertEqual(_run(tp)["ROCM_QUICK_REDUCE_QUANTIZATION"], "INT4")

    def test_jit_cap_is_tp4_only(self):
        # TP2 takes only the INT4 level; the TP4-measured size cap must not leak to TP2.
        self.assertIsNone(_run(2)["AITER_CUSTOM_AR_MAX_SIZE"])
        self.assertEqual(_run(4)["AITER_CUSTOM_AR_MAX_SIZE"], "2516582")

    def test_tp1_and_tp8_untouched(self):
        for tp in (1, 8):
            with self.subTest(tp=tp):
                self.assertIsNone(_run(tp)["ROCM_QUICK_REDUCE_QUANTIZATION"])

    def test_opt_out_env_leaves_it_off(self):
        out = _run(2, preset={"SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4": "0"})
        self.assertIsNone(out["ROCM_QUICK_REDUCE_QUANTIZATION"])

    def test_user_set_level_preserved(self):
        out = _run(2, preset={"ROCM_QUICK_REDUCE_QUANTIZATION": "INT8"})
        self.assertEqual(out["ROCM_QUICK_REDUCE_QUANTIZATION"], "INT8")


if __name__ == "__main__":
    unittest.main()
