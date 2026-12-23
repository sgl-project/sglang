import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.models import minicpmo
from sglang.srt.models.minicpmv import get_version_by_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestMiniCPMOBackbone(CustomTestCase):
    def _init_llm(self, version):
        config = SimpleNamespace(model_type="minicpmo", version=version)
        model = SimpleNamespace(version=get_version_by_config(config))
        with (
            mock.patch.object(minicpmo, "Qwen2ForCausalLM") as qwen2,
            mock.patch.object(minicpmo, "Qwen3ForCausalLM") as qwen3,
        ):
            llm = minicpmo.MiniCPMO.init_llm(model, config, None, "llm")
        return llm, qwen2, qwen3, config

    def test_minicpm_o_4_5_builds_qwen3(self):
        for version in ("4.5", 4.5):
            with self.subTest(version=version):
                llm, qwen2, qwen3, config = self._init_llm(version)
                qwen3.assert_called_once_with(
                    config=config, quant_config=None, prefix="llm"
                )
                qwen2.assert_not_called()
                self.assertIs(llm, qwen3.return_value)

    def test_minicpm_o_2_6_builds_qwen2(self):
        llm, qwen2, qwen3, config = self._init_llm(2.6)
        qwen2.assert_called_once_with(config=config, quant_config=None, prefix="llm")
        qwen3.assert_not_called()
        self.assertIs(llm, qwen2.return_value)


if __name__ == "__main__":
    unittest.main()
