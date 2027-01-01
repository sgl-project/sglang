"""Module init of layer_boundary/residual/add_norm.py on gfx1250 (CPU): importing it with the gfx1250 predicate true
must work with SGLANG_GFX1250_GPT_OSS_DENSE_FP8 off and on, and the switch alone selects the HIP per-token
norm-quant read (_hip_per_token_norm_quant). AITER is not imported (use_aiter() is False here)."""

import importlib
import os
import sys
import unittest
from unittest import mock

import sglang.srt.utils as srt_utils
import sglang.srt.utils.aiter as srt_aiter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MOD = "sglang.srt.layers.layer_boundary.residual.add_norm"


def _import_add_norm(gfx1250: bool, flag: str):
    sys.modules.pop(_MOD, None)
    with (
        mock.patch.dict(os.environ, {"SGLANG_GFX1250_GPT_OSS_DENSE_FP8": flag}),
        mock.patch.object(srt_utils, "is_gfx1250_supported", return_value=gfx1250),
        mock.patch.object(srt_aiter, "use_aiter", return_value=False),
    ):
        return importlib.import_module(_MOD)


class TestAddNormInitGfx1250(CustomTestCase):
    def tearDown(self):
        sys.modules.pop(_MOD, None)

    def test_gfx1250_switch_off_keeps_triton_read(self):
        mod = _import_add_norm(gfx1250=True, flag="0")
        self.assertFalse(mod._hip_per_token_norm_quant)

    def test_gfx1250_switch_on_takes_hip_read(self):
        mod = _import_add_norm(gfx1250=True, flag="1")
        self.assertTrue(mod._hip_per_token_norm_quant)

    def test_other_arch_unchanged(self):
        for flag in ("0", "1"):
            mod = _import_add_norm(gfx1250=False, flag=flag)
            self.assertTrue(mod._hip_per_token_norm_quant)


if __name__ == "__main__":
    unittest.main()
