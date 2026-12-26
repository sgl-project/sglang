"""`--enable-mamba-cache-stochastic-rounding` is accepted only for models whose
recurrent state is stored by kernels that honour it: Mamba/Mamba2 SSM layers
(float16) and GDN layers (float16 or bfloat16). KDA and attention-only models,
where the flag used to be silently ignored, are rejected.

    python -m pytest test/registered/unit/server_args/test_mamba_cache_stochastic_rounding_arch.py -v
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.mamba_hook import handle_mamba_backend
from sglang.srt.configs.gigachat4 import GigaChat4Config
from sglang.srt.configs.gigachat35 import GigaChat35Config
from sglang.srt.configs.jet_nemotron import JetNemotronConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.lfm2 import Lfm2Config
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _sr_args(hf_config, ssm_dtype="float16"):
    server_args = ServerArgs(
        model_path="dummy",
        mamba_ssm_dtype=ssm_dtype,
        mamba_backend="triton",
        enable_mamba_cache_stochastic_rounding=True,
    )
    # A fixture-supplied model config is returned as is by model_config_of.
    server_args._model_config = SimpleNamespace(
        hf_config=hf_config, is_draft_model=False
    )
    return server_args


class _PlainHFConfig:
    architectures = ["LlamaForCausalLM"]

    def get_text_config(self):
        return self


class TestMambaCacheStochasticRoundingArch(CustomTestCase):
    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_kda_model(self):
        hf = KimiLinearConfig(architectures=["KimiLinearForCausalLM"])
        with self.assertRaisesRegex(ValueError, "KimiLinearForCausalLM has neither"):
            handle_mamba_backend(_sr_args(hf))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_attention_only_model(self):
        with self.assertRaisesRegex(ValueError, "LlamaForCausalLM has neither"):
            handle_mamba_backend(_sr_args(_PlainHFConfig()))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_accepts_gdn_model_fp16(self):
        hf = Qwen3NextConfig(architectures=["Qwen3NextForCausalLM"])
        handle_mamba_backend(_sr_args(hf, "float16"))

    @override_platform(is_cuda=True, is_sm100=False)
    def test_accepts_gdn_model_bf16(self):
        hf = Qwen3NextConfig(architectures=["Qwen3NextForCausalLM"])
        handle_mamba_backend(_sr_args(hf, "bfloat16"))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_accepts_mamba2_model_fp16(self):
        hf = NemotronHConfig(architectures=["NemotronHForCausalLM"])
        handle_mamba_backend(_sr_args(hf))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_mamba2_model_bf16(self):
        hf = NemotronHConfig(architectures=["NemotronHForCausalLM"])
        with self.assertRaisesRegex(ValueError, "bfloat16 is only supported for GDN"):
            handle_mamba_backend(_sr_args(hf, "bfloat16"))

    @override_platform(is_cuda=True, is_sm100=False)
    def test_accepts_gdn_model_fp16_triton_off_sm100(self):
        # --mamba-backend triton selects Mamba2 kernels; GDN does not use them.
        hf = Qwen3NextConfig(architectures=["Qwen3NextForCausalLM"])
        handle_mamba_backend(_sr_args(hf, "float16"))

    @override_platform(is_cuda=True, is_sm100=False)
    def test_rejects_mamba2_model_fp16_triton_off_sm100(self):
        hf = NemotronHConfig(architectures=["NemotronHForCausalLM"])
        with self.assertRaisesRegex(ValueError, "requires SM100"):
            handle_mamba_backend(_sr_args(hf, "float16"))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_flag_off_skips_arch_check(self):
        server_args = ServerArgs(model_path="dummy", mamba_ssm_dtype="float16")
        server_args._model_config = SimpleNamespace(
            hf_config=KimiLinearConfig(architectures=["KimiLinearForCausalLM"]),
            is_draft_model=False,
        )
        handle_mamba_backend(server_args)

    @override_platform(is_cuda=True, is_sm100=False)
    def test_accepts_registry_gdn_models(self):
        # Registered with GDNAttnBackend, not listed by hybrid_gdn_config.
        for hf in (
            GigaChat35Config(architectures=["GigaChat35ForCausalLM"]),
            GigaChat4Config(architectures=["GigaChat4ForCausalLM"]),
        ):
            with self.subTest(arch=hf.architectures[0]):
                handle_mamba_backend(_sr_args(hf, "bfloat16"))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_short_conv_model(self):
        hf = Lfm2Config(architectures=["Lfm2ForCausalLM"])
        with self.assertRaisesRegex(ValueError, "Lfm2ForCausalLM has neither"):
            handle_mamba_backend(_sr_args(hf))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_jet_nemotron_model(self):
        hf = JetNemotronConfig(architectures=["JetNemotronForCausalLM"])
        with self.assertRaisesRegex(ValueError, "JetNemotronForCausalLM has neither"):
            handle_mamba_backend(_sr_args(hf, "float16"))

    @override_platform(is_cuda=True, is_sm100=True)
    def test_rejects_gdn_models_under_replaced_backend(self):
        # A platform backend that replaces GDNAttnBackend does not run the SR
        # store (selection.backend_builds_gdn_dispatcher).
        replacement = type("PlatformGDNAttnBackend", (), {})
        with mock.patch(
            "sglang.srt.layers.attention.attention_registry."
            "oot_linear_attention_backend_factory",
            return_value=replacement,
        ):
            for hf in (
                Qwen3NextConfig(architectures=["Qwen3NextForCausalLM"]),
                GigaChat35Config(architectures=["GigaChat35ForCausalLM"]),
            ):
                arch = hf.architectures[0]
                with self.subTest(arch=arch):
                    with self.assertRaisesRegex(ValueError, f"{arch} has neither"):
                        handle_mamba_backend(_sr_args(hf, "float16"))


if __name__ == "__main__":
    unittest.main()
