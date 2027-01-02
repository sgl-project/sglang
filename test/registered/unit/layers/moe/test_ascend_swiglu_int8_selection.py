import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

# Initialize quantization before importing the Ascend runner's NPU helpers.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import ascend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestAscendSwigluInt8Selection(CustomTestCase):
    def test_w8a8_deepep_with_fusion_enabled(self):
        """GLM clips after SiLU, while DeepSeek V4.1 clips before SiLU."""
        kernel = ascend.NPUW8A8Int8MoEMethod()
        config = MoeRunnerConfig(
            layer=SimpleNamespace(w13_kernel=kernel, w2_kernel=kernel),
            swiglu_limit=1.5,
        )
        with (
            envs.SGLANG_NPU_MOE_SWIGLU_INT8_FUSED.override(True),
            patch.object(ascend, "is_npu_arch22", return_value=True),
            patch.object(ascend, "is_npu_arch35", return_value=False),
            patch.object(
                ascend, "get_moe_a2a_backend", return_value=MoeA2ABackend.DEEPEP
            ),
            patch.object(ascend, "process_model_config") as model_config,
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu.operators.activation": SimpleNamespace(
                        swiglu_quant=None
                    )
                },
            ),
        ):
            model_config.return_value.hf_config.model_type = "glm5_next"
            glm = ascend.AscendRunnerCore(config).activation
            self.assertIsInstance(glm, ascend.NPUSwigluDeepEPKernel)
            self.assertTrue(glm.fused_limit)
            self.assertEqual(glm.swiglu_limit, config.swiglu_limit)

            model_config.return_value.hf_config.model_type = "deepseek_v41"
            deepseek = ascend.AscendRunnerCore(config).activation
            self.assertIsInstance(deepseek, ascend.NPUGroupedSwigluInt8Quant)
            self.assertEqual(deepseek.limit, config.swiglu_limit)


if __name__ == "__main__":
    unittest.main()
