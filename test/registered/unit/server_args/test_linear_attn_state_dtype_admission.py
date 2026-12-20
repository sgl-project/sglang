"""SM100 FlashInfer admission follows effective SSM dtype without enabling
unsupported ReplaySSM defaults.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import attention_hook
from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
from sglang.srt.arg_groups.kimi_k3_hook import apply_kimi_k3_linear_attn_defaults
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLinearAttnStateDtypeAdmission(CustomTestCase):
    def _handle(
        self,
        *,
        checkpoint_dtype=None,
        env_dtype=None,
        hf_config=None,
        kimi=False,
        capability=(10, 0),
        **fields,
    ):
        server_args = ServerArgs(model_path="dummy", **fields)
        hf_config = Qwen3NextConfig() if hf_config is None else hf_config
        if checkpoint_dtype is not None:
            hf_config.mamba_ssm_dtype = checkpoint_dtype
        with ExitStack() as stack:
            stack.enter_context(
                override_platform(is_cuda=True, is_sm100=(capability[0] == 10))
            )
            stack.enter_context(
                patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                )
            )
            stack.enter_context(patch.object(torch.version, "cuda", "13.0"))
            stack.enter_context(
                patch.object(
                    attention_hook,
                    "model_config_of",
                    return_value=SimpleNamespace(
                        hf_config=hf_config,
                        linear_attn_registry_result=None,
                        is_draft_model=False,
                    ),
                )
            )
            stack.enter_context(envs.SGLANG_MAMBA_SSM_DTYPE.override(env_dtype))
            if kimi:
                apply_kimi_k3_linear_attn_defaults(server_args)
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

    def test_sm100_decode_default_follows_the_flag(self):
        """A bf16 state from the checkpoint or the variable alone keeps the
        decode default (Triton); only --mamba-ssm-dtype bfloat16 selects
        FlashInfer."""
        for name, kwargs, expected in (
            ("flag", {"mamba_ssm_dtype": "bfloat16"}, "flashinfer"),
            ("checkpoint", {"checkpoint_dtype": "bfloat16"}, None),
            ("environment", {"env_dtype": "bfloat16"}, None),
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

    def test_kimi_never_gets_flashinfer_decode_by_default(self):
        """Kimi declares Triton decode for a flagged bf16 state; a bf16 state
        from the variable gets no default, so decode stays on the Triton base
        backend and ReplaySSM accepts it either way."""
        for name, kwargs, expected in (
            ("flag", {"mamba_ssm_dtype": "bfloat16"}, "triton"),
            ("environment", {"env_dtype": "bfloat16"}, None),
        ):
            for replayssm in (False, True):
                with self.subTest(name=name, replayssm=replayssm):
                    server_args = self._handle(
                        hf_config=KimiLinearConfig(),
                        kimi=True,
                        enable_linear_replayssm=replayssm,
                        **kwargs,
                    )
                    self.assertEqual(
                        resolution_result(server_args, "linear_attn_decode_backend"),
                        expected,
                    )
                    self.assertIsNone(
                        resolution_result(server_args, "linear_attn_verify_backend")
                    )

    def test_kda_gets_no_flashinfer_decode_default_under_unified_memory(self):
        """FlashInfer KDA cannot address a large unified-memory state view, so
        KDA keeps Triton decode by default; GDN keeps the FlashInfer default."""
        for name, hf_config, expected in (
            ("kimi kda", KimiLinearConfig(), None),
            (
                "bailing kda",
                BailingHybridConfig(short_conv_kernel_size=4, layer_group_size=4),
                None,
            ),
            ("gdn", Qwen3NextConfig(), "flashinfer"),
        ):
            with self.subTest(model=name):
                server_args = self._handle(
                    hf_config=hf_config,
                    mamba_ssm_dtype="bfloat16",
                    enable_unified_memory=True,
                )
                self.assertEqual(
                    resolution_result(server_args, "linear_attn_decode_backend"),
                    expected,
                )

    def test_no_decode_default_under_replayssm(self):
        """ReplaySSM decodes on Triton or Helion; a bf16 state keeps it accepted."""
        for name, hf_config in (
            ("gdn", Qwen3NextConfig()),
            (
                "kda",
                BailingHybridConfig(short_conv_kernel_size=4, layer_group_size=4),
            ),
        ):
            for source in ({"mamba_ssm_dtype": "bfloat16"}, {"env_dtype": "bfloat16"}):
                with self.subTest(model=name, source=source):
                    server_args = self._handle(
                        hf_config=hf_config, enable_linear_replayssm=True, **source
                    )
                    self.assertIsNone(
                        resolution_result(server_args, "linear_attn_decode_backend")
                    )

    def test_replayssm_spec_state_dtype_is_settled_before_backend_choice(self):
        """ReplaySSM-spec makes the state float32 when the flag is omitted; a
        bf16 checkpoint or variable must neither admit an explicit FlashInfer
        decode or verify nor pick a FlashInfer default against that pool."""
        for source in ({"checkpoint_dtype": "bfloat16"}, {"env_dtype": "bfloat16"}):
            for phase in ("decode", "verify"):
                with self.subTest(source=source, phase=phase):
                    with self.assertRaisesRegex(
                        ValueError, "requires --mamba-ssm-dtype bfloat16.*float32"
                    ):
                        self._handle(
                            enable_linear_replayssm_spec=True,
                            **source,
                            **{f"linear_attn_{phase}_backend": "flashinfer"},
                        )
            with self.subTest(source=source, phase="default"):
                server_args = self._handle(enable_linear_replayssm_spec=True, **source)
                self.assertIsNone(
                    resolution_result(server_args, "linear_attn_decode_backend")
                )
                self.assertEqual(
                    resolution_result(server_args, "mamba_ssm_dtype"), "float32"
                )

    def test_flag_alone_still_admits(self):
        server_args = self._handle(
            mamba_ssm_dtype="bfloat16", linear_attn_decode_backend="flashinfer"
        )
        self.assertEqual(
            resolution_result(server_args, "linear_attn_decode_backend"), "flashinfer"
        )

    def test_cutedsl_deterministic_fp32_tracking_rejected_on_sm100(self):
        for strategy in ("extra_buffer", "extra_buffer_lazy"):
            for name, dtype_kwargs in (
                ("default float32", {}),
                ("explicit float32", {"mamba_ssm_dtype": "float32"}),
                (
                    "flag overrides bf16 checkpoint",
                    {"checkpoint_dtype": "bfloat16", "mamba_ssm_dtype": "float32"},
                ),
            ):
                for backend_kwargs in (
                    {"linear_attn_prefill_backend": "cutedsl"},
                    {"linear_attn_backend": "cutedsl"},
                ):
                    with self.subTest(
                        strategy=strategy, name=name, backend=backend_kwargs
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            "enable-deterministic-inference.*float32",
                        ):
                            self._handle(
                                enable_deterministic_inference=True,
                                mamba_radix_cache_strategy=strategy,
                                **dtype_kwargs,
                                **backend_kwargs,
                            )

    def test_cutedsl_deterministic_allowed_when_tracking_or_fp32_absent(self):
        cases = (
            (
                "bf16 ssm state",
                {
                    "enable_deterministic_inference": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                    "mamba_ssm_dtype": "bfloat16",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
            (
                "no_buffer strategy",
                {
                    "enable_deterministic_inference": True,
                    "mamba_radix_cache_strategy": "no_buffer",
                    "mamba_ssm_dtype": "float32",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
            (
                "radix cache disabled",
                {
                    "enable_deterministic_inference": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                    "disable_radix_cache": True,
                    "mamba_ssm_dtype": "float32",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
            (
                "non-deterministic",
                {
                    "enable_deterministic_inference": False,
                    "mamba_radix_cache_strategy": "extra_buffer",
                    "mamba_ssm_dtype": "float32",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
            (
                "sm90 falls back to triton prefill",
                {
                    "capability": (9, 0),
                    "enable_deterministic_inference": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                    "mamba_ssm_dtype": "float32",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
            (
                "kda model unaffected",
                {
                    "hf_config": KimiLinearConfig(),
                    "enable_deterministic_inference": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                    "mamba_ssm_dtype": "float32",
                    "linear_attn_prefill_backend": "cutedsl",
                },
            ),
        )
        for name, kwargs in cases:
            with self.subTest(name=name):
                self._handle(**kwargs)


if __name__ == "__main__":
    unittest.main()
