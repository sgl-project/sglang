"""On HIP, DSA models get SGLANG_OPT_USE_TOPK_V2 from the platform unless it is set."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.model_hook import _configure_hip_dsa_topk_v2
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_FLAG = envs.SGLANG_OPT_USE_TOPK_V2


def _config(arch, **fields):
    return SimpleNamespace(architectures=[arch], index_topk=2048, **fields)


_KIMI_K31 = _config("KimiK31ForConditionalGeneration")
_DEEPSEEK_V32 = _config("DeepseekV32ForCausalLM")
_GLM_KPOOL = _config("GlmMoeDsaForCausalLM", index_kpool=4)
_GLM_NO_KPOOL = _config("GlmMoeDsaForCausalLM")


class TestHipDsaTopkV2Default(CustomTestCase):
    def setUp(self):
        self.enterContext(_FLAG.override(False))
        _FLAG.clear()

    def _resolve(self, hf_config, *, is_gfx95=True):
        with override_platform(is_hip=True, is_cuda=False, is_gfx95=is_gfx95):
            _configure_hip_dsa_topk_v2(hf_config)
        return _FLAG.get()

    def test_kimi_k31_takes_v2_on_gfx95_only(self):
        self.assertTrue(self._resolve(_KIMI_K31, is_gfx95=True))
        self.assertTrue(_FLAG.is_set())
        _FLAG.clear()
        self.assertFalse(self._resolve(_KIMI_K31, is_gfx95=False))
        self.assertTrue(_FLAG.is_set())

    def test_explicit_selection_is_honored(self):
        for name, config in (
            ("kimi_k31", _KIMI_K31),
            ("deepseek_v32", _DEEPSEEK_V32),
            ("glm_kpool", _GLM_KPOOL),
        ):
            for value in (False, True):
                with self.subTest(model=name, value=value), _FLAG.override(value):
                    self.assertEqual(self._resolve(config), value)

    def test_other_dsa_models_keep_the_hip_top_k_default(self):
        for name, config in (
            ("deepseek_v32", _DEEPSEEK_V32),
            ("glm_no_kpool", _GLM_NO_KPOOL),
        ):
            with self.subTest(model=name):
                _FLAG.clear()
                self.assertFalse(self._resolve(config))

    def test_kpool_indexers_take_v2_on_gfx95_only(self):
        self.assertTrue(self._resolve(_GLM_KPOOL, is_gfx95=True))
        _FLAG.clear()
        self.assertFalse(self._resolve(_GLM_KPOOL, is_gfx95=False))

    def test_non_dsa_model_is_left_alone(self):
        self.assertTrue(
            self._resolve(SimpleNamespace(architectures=["LlamaForCausalLM"]))
        )
        self.assertFalse(_FLAG.is_set())


if __name__ == "__main__":
    unittest.main()
