"""Draft linear-attention kernels use the target state dtype and reject mismatched pools."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.model_execution import (
    ModelRole,
    resolve_model_execution_configs,
)
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.attention.attention_registry import (
    _check_runner_linear_attn_facts,
)
from sglang.srt.layers.attention.linear.selection import LinearAttnPlatformFacts
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CPU = LinearAttnPlatformFacts(
    is_cuda=False,
    is_npu=False,
    device_capability=None,
    cuda_version=None,
    flashinfer_gdn_prefill_available=lambda: False,
)


def _model_config(*, is_draft: bool, ssm_dtype):
    extra = {} if ssm_dtype is None else {"mamba_ssm_dtype": ssm_dtype}
    hf_config = Qwen3NextConfig(
        architectures=[
            "Qwen3NextForCausalLMMTP" if is_draft else "Qwen3NextForCausalLM"
        ],
        full_attention_interval=4,
        **extra,
    )
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.is_draft_model = is_draft
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config
    model_config.quantization = None
    return model_config


def _runner(role, model_config, pool_dtype, execution_config):
    temporal = SimpleNamespace(dtype=pool_dtype)
    part = SimpleNamespace(mamba_cache=SimpleNamespace(temporal=temporal))
    return SimpleNamespace(
        model_role=role,
        model_config=model_config,
        execution_config=execution_config,
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _part: part)
        ),
    )


class TestDraftBindsTargetState(CustomTestCase):
    def setUp(self):
        self._context = get_context().override_server_args()
        self._context.install()
        self.addCleanup(self._context.restore)
        self.target = _model_config(is_draft=False, ssm_dtype="bfloat16")
        # The MTP checkpoint omits the field: its unused metadata says float32.
        self.draft = _model_config(is_draft=True, ssm_dtype=None)
        with (
            patch.object(LinearAttnPlatformFacts, "probe", return_value=_CPU),
            # These configs describe linear attention only.
            patch(
                "sglang.srt.configs.model_execution.resolve_role_shared_experts",
                return_value=SharedExpertsConfig(),
            ),
        ):
            self.table = resolve_model_execution_configs(
                {ModelRole.TARGET: self.target, ModelRole.DRAFT: self.draft}
            )

    def _check(self, runner):
        with (
            get_model().override(execution_configs=self.table),
            patch("sglang.srt.utils.is_cuda", return_value=True),
        ):
            _check_runner_linear_attn_facts(runner)

    def test_draft_facts_take_the_target_state_dtype(self):
        target = self.table[ModelRole.TARGET].linear_attn_facts
        draft = self.table[ModelRole.DRAFT].linear_attn_facts
        self.assertEqual(target.state_dtype, torch.bfloat16)
        self.assertEqual(draft.state_dtype, torch.bfloat16)

    def test_draft_sharing_the_target_state_passes(self):
        self._check(
            _runner(
                ModelRole.DRAFT,
                self.draft,
                torch.bfloat16,
                self.table[ModelRole.DRAFT],
            )
        )
        self._check(
            _runner(
                ModelRole.TARGET,
                self.target,
                torch.bfloat16,
                self.table[ModelRole.TARGET],
            )
        )

    def test_a_pool_other_than_the_resolved_state_is_rejected(self):
        for role, model_config in (
            (ModelRole.TARGET, self.target),
            (ModelRole.DRAFT, self.draft),
        ):
            with self.subTest(role=role):
                with self.assertRaisesRegex(RuntimeError, "SSM state pool holds"):
                    self._check(
                        _runner(role, model_config, torch.float32, self.table[role])
                    )


if __name__ == "__main__":
    unittest.main()
