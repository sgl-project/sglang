from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.model_overrides.deepseek_v4 import _deepseek_v4_overrides
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

_HF = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
_HYBRID_NVFP4_META = {"group_size": 16, "exclude_modules": ["*.attn.*", "mtp.*"]}


def _args(**kw):
    defaults = dict(
        device="cuda",
        swa_full_tokens_ratio=0.5,
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        _model_config=SimpleNamespace(
            is_fp4_experts=True, nvfp4_moe_meta=_HYBRID_NVFP4_META
        ),
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


class TestDeepseekV4HybridNvfp4MoeRunnerBackend(CustomTestCase):
    """Hybrid FP8+NVFP4 DeepSeek-V4 checkpoints (nvidia/DeepSeek-V4-*-NVFP4)
    must not reach the routed TRT-LLM runner on SM110/SM120: its trtllm-gen
    batched GEMM ships SM100-family cubins only (NVBug 7137046)."""

    def _moe_backend(self, **platform):
        with (
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            override_platform(**platform),
        ):
            return _deepseek_v4_overrides(_args(), _HF).get("moe_runner_backend")

    def test_sm100_keeps_routed_trtllm(self):
        self.assertEqual(
            self._moe_backend(is_sm100=True, is_sm110=False, is_sm120=False),
            "flashinfer_trtllm_routed",
        )

    def test_sm110_and_sm120_use_flashinfer_cutlass(self):
        for platform in ("is_sm110", "is_sm120"):
            with self.subTest(platform=platform):
                self.assertEqual(
                    self._moe_backend(
                        is_sm100=False,
                        is_sm110=platform == "is_sm110",
                        is_sm120=platform == "is_sm120",
                    ),
                    "flashinfer_cutlass",
                )

    def test_explicit_backend_is_respected(self):
        with override_platform(is_sm100=False, is_sm110=False, is_sm120=True):
            overrides = _deepseek_v4_overrides(
                _args(moe_runner_backend="flashinfer_trtllm_routed"), _HF
            )
        self.assertNotIn("moe_runner_backend", overrides)


if __name__ == "__main__":
    unittest.main()
