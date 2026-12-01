"""Launch-time FlashInfer GDN checks read the SSM state dtype the pool will hold.

On SM100+, FlashInfer GDN decode and verify need a bf16 SSM state. The state
pool's dtype follows ``--mamba-ssm-dtype``, else ``SGLANG_MAMBA_SSM_DTYPE``,
else the checkpoint config's ``mamba_ssm_dtype``, else float32; the launch
checks follow the same precedence instead of the flag alone.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import attention_hook
from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLinearAttnStateDtypeAdmission(CustomTestCase):
    def _handle(self, *, checkpoint_dtype=None, env_dtype=None, **fields):
        server_args = ServerArgs(model_path="dummy", **fields)
        hf_config = SimpleNamespace()
        if checkpoint_dtype is not None:
            hf_config.mamba_ssm_dtype = checkpoint_dtype
        with ExitStack() as stack:
            stack.enter_context(override_platform(is_cuda=True, is_sm100=True))
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", return_value=(10, 0))
            )
            stack.enter_context(patch.object(torch.version, "cuda", "13.0"))
            stack.enter_context(
                patch.object(
                    attention_hook,
                    "model_config_of",
                    return_value=SimpleNamespace(hf_config=hf_config),
                )
            )
            stack.enter_context(envs.SGLANG_MAMBA_SSM_DTYPE.override(env_dtype))
            handle_linear_attn_backend(server_args)
        return server_args

    def test_flashinfer_accepted_for_a_bf16_checkpoint_state(self):
        for phase in ("decode", "verify"):
            with self.subTest(phase=phase):
                self._handle(
                    checkpoint_dtype="bfloat16",
                    **{f"linear_attn_{phase}_backend": "flashinfer"},
                )

    def test_flashinfer_accepted_for_a_bf16_environment_state(self):
        self._handle(env_dtype="bfloat16", linear_attn_decode_backend="flashinfer")

    def test_flashinfer_rejected_for_a_float32_state(self):
        for name, kwargs in (
            ("checkpoint unset", {}),
            ("checkpoint float32", {"checkpoint_dtype": "float32"}),
            (
                "flag overrides checkpoint",
                {"checkpoint_dtype": "bfloat16", "mamba_ssm_dtype": "float32"},
            ),
        ):
            for phase in ("decode", "verify"):
                with self.subTest(name=name, phase=phase):
                    with self.assertRaisesRegex(
                        ValueError, "requires --mamba-ssm-dtype bfloat16"
                    ):
                        self._handle(
                            **kwargs, **{f"linear_attn_{phase}_backend": "flashinfer"}
                        )

    def test_sm100_decode_default_follows_the_state_dtype(self):
        for name, kwargs, expected in (
            ("flag", {"mamba_ssm_dtype": "bfloat16"}, "flashinfer"),
            ("checkpoint", {"checkpoint_dtype": "bfloat16"}, "flashinfer"),
            ("environment", {"env_dtype": "bfloat16"}, "flashinfer"),
            ("float32 state", {}, None),
            (
                "flag overrides checkpoint",
                {"checkpoint_dtype": "bfloat16", "mamba_ssm_dtype": "float32"},
                None,
            ),
        ):
            with self.subTest(name=name):
                server_args = self._handle(**kwargs)
                self.assertEqual(
                    resolution_result(server_args, "linear_attn_decode_backend"),
                    expected,
                )

    def test_flag_alone_still_admits(self):
        server_args = self._handle(
            mamba_ssm_dtype="bfloat16", linear_attn_decode_backend="flashinfer"
        )
        self.assertEqual(
            resolution_result(server_args, "linear_attn_decode_backend"), "flashinfer"
        )


if __name__ == "__main__":
    unittest.main()
