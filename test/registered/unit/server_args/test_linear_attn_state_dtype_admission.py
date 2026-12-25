"""Linear-attention SSM state dtype admission on SM100 FlashInfer and Ascend NPU."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import attention_hook
from sglang.srt.arg_groups.attention_hook import (
    handle_linear_attn_backend,
    ssm_state_dtype,
)
from sglang.srt.arg_groups.kimi_k3_hook import apply_kimi_k3_linear_attn_defaults
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.serving_hook import handle_environment_variables
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.srt.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.runtime_context import get_context, override_platform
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
                    mamba_ssm_dtype="bfloat16",
                    linear_attn_verify_backend="flashinfer",
                )

        gdn = self._handle(
            hf_config=Qwen3NextConfig(),
            enable_linear_replayssm_spec=True,
            mamba_ssm_dtype="bfloat16",
            linear_attn_decode_backend="flashinfer",
        )
        self.assertIsNone(resolution_result(gdn, "linear_attn_verify_backend"))


class TestNpuGdnSpeculativeStateDtypeAdmission(CustomTestCase):
    def _handle(
        self,
        *,
        checkpoint_dtype=None,
        env_dtype=None,
        hf_config=None,
        is_npu=True,
        apply_env_hook=False,
        **fields,
    ):
        server_args = ServerArgs(model_path="dummy", **fields)
        hf_config = (
            Qwen3_5TextConfig(num_hidden_layers=4, full_attention_interval=4)
            if hf_config is None
            else hf_config
        )
        if checkpoint_dtype is not None:
            target_cfg = (
                hf_config.get_text_config()
                if hasattr(hf_config, "get_text_config")
                else hf_config
            )
            target_cfg.mamba_ssm_dtype = checkpoint_dtype
        model_config = SimpleNamespace(
            hf_config=hf_config,
            linear_attn_registry_result=None,
            is_draft_model=False,
            is_multimodal=False,
        )
        server_args._model_config = model_config
        with ExitStack() as stack:
            stack.enter_context(
                override_platform(
                    is_npu=is_npu, is_cuda=not is_npu, is_sm100=False, is_hip=False
                )
            )
            stack.enter_context(envs.SGLANG_MAMBA_SSM_DTYPE.override(env_dtype))
            if apply_env_hook:
                stack.enter_context(envs.SGLANG_ENABLE_TORCH_COMPILE.override(False))
                stack.enter_context(
                    envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False)
                )
                stack.enter_context(
                    envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.override(True)
                )
            handle_linear_attn_backend(server_args)
            effective_dtype = ssm_state_dtype(server_args)
            pool_dtype = None
            if apply_env_hook:
                handle_environment_variables(server_args)
                gdn_cfg = hybrid_gdn_config(model_config)
                if gdn_cfg is not None:
                    with get_context().override_server_args():
                        pool_dtype = gdn_cfg.mamba2_cache_params.dtype.temporal
        return server_args, effective_dtype, pool_dtype

    def test_defaults_to_bfloat16_for_npu_gdn_speculative_models(self):
        text_kwargs = {"num_hidden_layers": 4, "full_attention_interval": 4}
        configs = (
            ("qwen3_next", lambda: Qwen3NextConfig(**text_kwargs)),
            ("qwen3_5_text", lambda: Qwen3_5TextConfig(**text_kwargs)),
            ("qwen3_5_moe_text", lambda: Qwen3_5MoeTextConfig(**text_kwargs)),
            ("qwen3_5_vl", lambda: Qwen3_5Config(text_config=text_kwargs)),
            ("qwen3_5_moe_vl", lambda: Qwen3_5MoeConfig(text_config=text_kwargs)),
        )
        for name, make_cfg in configs:
            for algo in ("NEXTN", "EAGLE"):
                with self.subTest(model=name, algo=algo):
                    server_args, effective_dtype, pool_dtype = self._handle(
                        hf_config=make_cfg(),
                        speculative_algorithm=algo,
                        apply_env_hook=True,
                    )
                    self.assertEqual(
                        resolution_result(server_args, "mamba_ssm_dtype"), "bfloat16"
                    )
                    self.assertEqual(effective_dtype, "bfloat16")
                    self.assertEqual(pool_dtype, torch.bfloat16)

    def test_mamba_pool_allocates_bf16_persistent_and_intermediate_states(self):
        hf_config = Qwen3_5TextConfig(
            num_hidden_layers=4,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
        )
        server_args = ServerArgs(model_path="dummy", speculative_algorithm="NEXTN")
        server_args._model_config = SimpleNamespace(
            hf_config=hf_config,
            linear_attn_registry_result=None,
            is_draft_model=False,
            is_multimodal=False,
        )
        with (
            override_platform(is_npu=True, is_cuda=False, is_sm100=False, is_hip=False),
            envs.SGLANG_MAMBA_SSM_DTYPE.override(None),
            envs.SGLANG_ENABLE_TORCH_COMPILE.override(False),
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
            envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.override(True),
            get_context().override_server_args(),
        ):
            handle_linear_attn_backend(server_args)
            handle_environment_variables(server_args)
            cache_params = hf_config.mamba2_cache_params
            pool = MambaPool(
                size=2,
                spec_state_size=2,
                cache_params=cache_params,
                mamba_layer_ids=cache_params.layers,
                device="cpu",
                speculative_num_draft_tokens=4,
            )

        self.assertEqual(cache_params.dtype.temporal, torch.bfloat16)
        self.assertEqual(pool.mamba_cache.temporal.dtype, torch.bfloat16)
        self.assertEqual(pool.mamba_cache.intermediate_ssm.dtype, torch.bfloat16)

    def test_checkpoint_dtype_handling(self):
        text_kwargs = {"num_hidden_layers": 4, "full_attention_interval": 4}
        for name, make_cfg in (
            ("text", lambda: Qwen3NextConfig(**text_kwargs)),
            ("vl", lambda: Qwen3_5Config(text_config=text_kwargs)),
        ):
            with self.subTest(kind="override_float32", model=name):
                with self.assertLogs(attention_hook.logger, level="WARNING") as logs:
                    server_args, effective_dtype, pool_dtype = self._handle(
                        hf_config=make_cfg(),
                        checkpoint_dtype="float32",
                        speculative_algorithm="NEXTN",
                        apply_env_hook=True,
                    )
                self.assertEqual(
                    resolution_result(server_args, "mamba_ssm_dtype"), "bfloat16"
                )
                self.assertEqual(effective_dtype, "bfloat16")
                self.assertEqual(pool_dtype, torch.bfloat16)
                self.assertTrue(
                    any("bfloat16" in msg for msg in logs.output), logs.output
                )

            with self.subTest(kind="keep_bfloat16", model=name):
                server_args, effective_dtype, pool_dtype = self._handle(
                    hf_config=make_cfg(),
                    checkpoint_dtype="bfloat16",
                    speculative_algorithm="NEXTN",
                    apply_env_hook=True,
                )
                self.assertIsNone(resolution_result(server_args, "mamba_ssm_dtype"))
                self.assertEqual(effective_dtype, "bfloat16")
                self.assertEqual(pool_dtype, torch.bfloat16)

    def test_rejects_explicit_non_bf16_flag_or_env(self):
        for dtype in ("float32", "float16"):
            with self.subTest(source="flag", dtype=dtype):
                with self.assertRaisesRegex(
                    ValueError, "requires --mamba-ssm-dtype bfloat16"
                ):
                    self._handle(
                        speculative_algorithm="NEXTN",
                        mamba_ssm_dtype=dtype,
                    )
            with self.subTest(source="env", dtype=dtype):
                with self.assertRaisesRegex(ValueError, "SGLANG_MAMBA_SSM_DTYPE="):
                    self._handle(
                        speculative_algorithm="NEXTN",
                        env_dtype=dtype,
                    )

        with self.subTest(source="replayssm_spec"):
            with self.assertRaisesRegex(
                ValueError, "requires --mamba-ssm-dtype bfloat16"
            ):
                self._handle(
                    speculative_algorithm="NEXTN",
                    enable_linear_replayssm_spec=True,
                )

    def test_accepts_explicit_bf16_flag_and_env(self):
        with self.subTest(case="flag_overrides_incompatible_env"):
            server_args, effective_dtype, pool_dtype = self._handle(
                speculative_algorithm="NEXTN",
                mamba_ssm_dtype="bfloat16",
                env_dtype="float32",
                apply_env_hook=True,
            )
            self.assertEqual(
                resolution_result(server_args, "mamba_ssm_dtype"), "bfloat16"
            )
            self.assertEqual(effective_dtype, "bfloat16")
            self.assertEqual(pool_dtype, torch.bfloat16)

        with self.subTest(case="env_bfloat16"):
            server_args, effective_dtype, pool_dtype = self._handle(
                speculative_algorithm="NEXTN",
                env_dtype="bfloat16",
                apply_env_hook=True,
            )
            self.assertIsNone(resolution_result(server_args, "mamba_ssm_dtype"))
            self.assertEqual(effective_dtype, "bfloat16")
            self.assertEqual(pool_dtype, torch.bfloat16)

        with self.subTest(case="empty_env_treated_as_unset"):
            server_args, effective_dtype, pool_dtype = self._handle(
                speculative_algorithm="NEXTN",
                env_dtype="",
                apply_env_hook=True,
            )
            self.assertEqual(
                resolution_result(server_args, "mamba_ssm_dtype"), "bfloat16"
            )
            self.assertEqual(effective_dtype, "bfloat16")
            self.assertEqual(pool_dtype, torch.bfloat16)

    def test_leaves_non_speculative_non_gdn_and_non_npu_untouched(self):
        for algo in (None, "NONE"):
            for dtype in (None, "float32"):
                with self.subTest(case="non_speculative", algo=algo, dtype=dtype):
                    server_args, effective_dtype, _ = self._handle(
                        speculative_algorithm=algo,
                        mamba_ssm_dtype=dtype,
                    )
                    self.assertEqual(
                        resolution_result(server_args, "mamba_ssm_dtype"), dtype
                    )
                    self.assertEqual(effective_dtype, "float32")

        non_gdn_configs = (
            ("kimi_kda", KimiLinearConfig()),
            (
                "bailing_kda",
                BailingHybridConfig(short_conv_kernel_size=4, layer_group_size=4),
            ),
            ("nemotron_h", NemotronHConfig()),
        )
        for name, hf_config in non_gdn_configs:
            for dtype in (None, "float32"):
                with self.subTest(case="non_gdn_npu", model=name, dtype=dtype):
                    server_args, _, _ = self._handle(
                        hf_config=hf_config,
                        speculative_algorithm="NEXTN",
                        mamba_ssm_dtype=dtype,
                    )
                    self.assertEqual(
                        resolution_result(server_args, "mamba_ssm_dtype"), dtype
                    )

        for dtype in (None, "float32"):
            with self.subTest(case="non_npu_cuda", dtype=dtype):
                server_args, effective_dtype, _ = self._handle(
                    is_npu=False,
                    speculative_algorithm="NEXTN",
                    mamba_ssm_dtype=dtype,
                )
                self.assertEqual(
                    resolution_result(server_args, "mamba_ssm_dtype"), dtype
                )
                self.assertEqual(effective_dtype, "float32")


if __name__ == "__main__":
    unittest.main()
