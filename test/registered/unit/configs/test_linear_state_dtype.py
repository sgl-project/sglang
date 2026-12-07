"""The launch-time linear-attention state dtype equals the state pool's.

``linear_state_dtype`` answers without building cache params, so it cannot
read them; this keeps it equal to ``mamba2_cache_params``'s dtype for every
linear-attention config family (GDN, KDA, lightning), whichever source sets
the dtype.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.hybrid_arch import linear_state_dtype, mambaish_config
from sglang.srt.configs.jet_nemotron import JetNemotronConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.minicpm import MiniCPMHybridConfig
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _kimi_linear():
    return KimiLinearConfig(
        num_hidden_layers=4,
        linear_attn_config={
            "kda_layers": [1, 2, 3],
            "full_attn_layers": [4],
            "num_heads": 4,
            "head_dim": 64,
            "short_conv_kernel_size": 4,
        },
    )


def _jet_nemotron():
    return JetNemotronConfig(
        layer_types=["jet", "attn"],
        efficient_attention_config={
            "jet": {
                "mode": "chunk",
                "expand_v": 2.0,
                "num_heads": 4,
                "head_dim": 64,
                "norm_eps": 1e-5,
                "conv_size": 4,
                "dconv_generator_reduction": 8,
                "dconv_implementation": "triton",
            }
        },
    )


def _model_config(hf_config):
    return SimpleNamespace(
        hf_config=hf_config, linear_attn_registry_result=None, is_draft_model=False
    )


class TestLinearStateDtype(CustomTestCase):
    def test_matches_the_pool_for_every_family_and_source(self):
        families = {
            "gdn": lambda: Qwen3NextConfig(
                num_hidden_layers=4, full_attention_interval=4
            ),
            "qwen3.5 gdn": lambda: Qwen3_5TextConfig(
                num_hidden_layers=4, full_attention_interval=4
            ),
            "qwen3.5 moe gdn": lambda: Qwen3_5MoeTextConfig(
                num_hidden_layers=4, full_attention_interval=4
            ),
            "jet nemotron gdn": _jet_nemotron,
            "minicpm lightning": lambda: MiniCPMHybridConfig(
                num_hidden_layers=2,
                mixer_types=["lightning-attn", "attention"],
                lightning_nh=8,
                lightning_nkv=8,
            ),
            "kda": _kimi_linear,
            "bailing kda": lambda: BailingHybridConfig(
                short_conv_kernel_size=4, num_hidden_layers=4, layer_group_size=4
            ),
            "lightning": lambda: BailingHybridConfig(
                num_hidden_layers=4, layer_group_size=4
            ),
        }
        for name, make in families.items():
            for checkpoint in (None, "bfloat16", "float32"):
                for env in (None, "bfloat16", "float32"):
                    with self.subTest(family=name, checkpoint=checkpoint, env=env):
                        hf_config = make()
                        if checkpoint is not None:
                            hf_config.mamba_ssm_dtype = checkpoint
                        model_config = _model_config(hf_config)
                        with (
                            get_context().override_server_args(),
                            envs.SGLANG_MAMBA_SSM_DTYPE.override(env),
                        ):
                            pool = mambaish_config(
                                model_config
                            ).mamba2_cache_params.dtype.temporal
                            self.assertEqual(linear_state_dtype(model_config), pool)

    def test_only_gdn_honors_the_checkpoint(self):
        with envs.SGLANG_MAMBA_SSM_DTYPE.override(None):
            gdn = Qwen3NextConfig()
            gdn.mamba_ssm_dtype = "bfloat16"
            kda = _kimi_linear()
            kda.mamba_ssm_dtype = "bfloat16"
            self.assertEqual(linear_state_dtype(_model_config(gdn)), torch.bfloat16)
            self.assertEqual(linear_state_dtype(_model_config(kda)), torch.float32)


if __name__ == "__main__":
    unittest.main()
