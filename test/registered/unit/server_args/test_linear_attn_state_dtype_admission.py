"""Linear-attention SSM state dtype admission on SM100 FlashInfer."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import attention_hook
from sglang.srt.arg_groups.attention_hook import (
    handle_linear_attn_backend,
)
from sglang.srt.arg_groups.kimi_k3_hook import apply_kimi_k3_linear_attn_defaults
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.nemotron_h import NemotronHConfig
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
        **fields,
    ):
        server_args = ServerArgs(model_path="dummy", **fields)
        hf_config = Qwen3NextConfig() if hf_config is None else hf_config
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
                            speculative_algorithm="NEXTN",
                            **source,
                            **{f"linear_attn_{phase}_backend": "flashinfer"},
                        )
            with self.subTest(source=source, phase="default"):
                server_args = self._handle(
                    enable_linear_replayssm_spec=True,
                    speculative_algorithm="NEXTN",
                    **source,
                )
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

    def test_mamba2_model_not_rejected_for_cutedsl_deterministic_fp32_tracking(self):
        # Nemotron-H runs Mamba2AttnBackend rather than GDNAttnBackend, so
        # launcher-side linear_attn admission must not reject it
        self._handle(
            hf_config=NemotronHConfig(),
            enable_deterministic_inference=True,
            mamba_radix_cache_strategy="extra_buffer",
            mamba_ssm_dtype="float32",
            linear_attn_prefill_backend="cutedsl",
        )

    def test_replayssm_spec_without_speculative_algorithm_is_rejected(self):
        """ReplaySSM-spec budgets its ring from speculative defaults, so a GDN
        or KDA model must fail fast without --speculative-algorithm."""
        for hf_config in (Qwen3NextConfig(), KimiLinearConfig()):
            with (
                self.subTest(model=type(hf_config).__name__),
                self.assertRaisesRegex(ValueError, "requires --speculative-algorithm"),
            ):
                self._handle(
                    hf_config=hf_config,
                    enable_linear_replayssm_spec=True,
                    mamba_ssm_dtype="bfloat16",
                )

    def test_kda_replayssm_spec_handles_flashinfer_verify(self):
        """Inherited FlashInfer verify falls back to Triton on KDA ReplaySSM
        spec while keeping FlashInfer decode; explicit FlashInfer verify fails
        fast. GDN ReplaySSM spec is unaffected."""
        bailing_cfg = BailingHybridConfig(short_conv_kernel_size=4, layer_group_size=4)
        for name, hf_config, extra in (
            (
                "kimi explicit decode",
                KimiLinearConfig(),
                {"linear_attn_decode_backend": "flashinfer"},
            ),
            ("bailing auto decode", bailing_cfg, {}),
        ):
            with self.subTest(case="inherited", model=name):
                server_args = self._handle(
                    hf_config=hf_config,
                    enable_linear_replayssm_spec=True,
                    speculative_algorithm="NEXTN",
                    mamba_ssm_dtype="bfloat16",
                    **extra,
                )
                self.assertEqual(
                    resolution_result(server_args, "linear_attn_decode_backend"),
                    "flashinfer",
                )
                self.assertEqual(
                    resolution_result(server_args, "linear_attn_verify_backend"),
                    "triton",
                )
            with (
                self.subTest(case="explicit", model=name),
                self.assertRaisesRegex(
                    ValueError, "--linear-attn-verify-backend flashinfer"
                ),
            ):
                self._handle(
                    hf_config=hf_config,
                    enable_linear_replayssm_spec=True,
                    speculative_algorithm="NEXTN",
                    mamba_ssm_dtype="bfloat16",
                    linear_attn_verify_backend="flashinfer",
                )

        gdn = self._handle(
            hf_config=Qwen3NextConfig(),
            enable_linear_replayssm_spec=True,
            speculative_algorithm="NEXTN",
            mamba_ssm_dtype="bfloat16",
            linear_attn_decode_backend="flashinfer",
        )
        self.assertIsNone(resolution_result(gdn, "linear_attn_verify_backend"))


if __name__ == "__main__":
    unittest.main()
