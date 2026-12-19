"""CPU unit tests for context-aware SRTPlatform attention-backend hooks.

Verifies that an out-of-tree platform can select and validate its own
registered attention backends across frontier model families (GPT-OSS, Llama4,
EXAONE4, Gemma4, DeepSeek-V3.2 DSA, DeepSeek-V4, Olmo2, Inkling, LFM3, generic
MHA/MLA, and deterministic mode) without monkey-patching SGLang, and that
in-tree/CUDA selection and allowlist behavior remain unchanged.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.platforms as platforms_module
from sglang.srt.arg_groups import model_hook, model_override_base, overrides

# Pre-import before any test patches ``sglang.srt.platforms.current_platform``
# so ``mamba_hook``'s top-level binding does not capture a test double across
# multi-file pytest runs.
importlib.import_module("sglang.srt.arg_groups.mamba_hook")
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import _deepseek_family_overrides
from sglang.srt.arg_groups.model_overrides.deepseek_v4 import _deepseek_v4_overrides
from sglang.srt.arg_groups.model_overrides.gemma4 import (
    _gemma4_overrides,
    gemma4_attention_backends,
)
from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides
from sglang.srt.arg_groups.model_overrides.lfm3 import _lfm3_overrides
from sglang.srt.arg_groups.model_overrides.olmo2 import _olmo2_overrides
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import (
    AttentionBackendRequest,
    PlatformCapabilities,
    SRTPlatform,
)
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase


class ReferenceOOTPlatform(SRTPlatform):
    """Multi-backend OOT platform double (MTIA-like: Triton-capable, custom backends)."""

    _enum = PlatformEnum.OOT
    device_name = "ref_oot"
    device_type = "ref_oot"
    capabilities = PlatformCapabilities(supports_triton=True, graph_capture=True)

    def __init__(self) -> None:
        self.resolve_calls: list[AttentionBackendRequest] = []
        self.support_calls: list[tuple[str, AttentionBackendRequest]] = []

    def get_default_attention_backend(self) -> str:
        return "ref_mha"

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        self.resolve_calls.append(request)
        if request.is_deterministic:
            return "ref_det"
        if request.is_dsv4:
            return "ref_dsv4"
        if request.is_dsa:
            return "ref_dsa"
        if request.is_mla:
            return "ref_mla"
        if request.has_attention_sinks:
            return "ref_sink"
        if request.has_sliding_window and not request.is_diffusion:
            return "ref_swa"
        return "ref_mha"

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> bool | None:
        self.support_calls.append((backend, request))
        if request.is_deterministic:
            return backend == "ref_det"
        if backend in (
            "ref_mha",
            "ref_sink",
            "ref_swa",
            "ref_dsa",
            "ref_dsv4",
            "ref_fast",
        ):
            return True
        return None


class StrictNonTritonOOTPlatform(SRTPlatform):
    """Single-backend non-Triton OOT platform double (Neuron-like)."""

    _enum = PlatformEnum.OOT
    device_name = "strict_oot"
    device_type = "strict_oot"
    capabilities = PlatformCapabilities(supports_triton=False, graph_capture=True)

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        return "strict_attn"

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> bool | None:
        return backend == "strict_attn"


class LegacyOOTPlatform(SRTPlatform):
    """Existing OOT plugin overriding only get_default_attention_backend()."""

    _enum = PlatformEnum.OOT
    device_name = "legacy_oot"
    device_type = "legacy_oot"

    def get_default_attention_backend(self) -> str:
        return "legacy_attn"


class UnimplementedOOTPlatform(SRTPlatform):
    """OOT plugin overriding neither resolve_attention_backend nor get_default_attention_backend."""

    _enum = PlatformEnum.OOT
    device_name = "unimpl_oot"
    device_type = "unimpl_oot"


class DeferringTritonOOTPlatform(SRTPlatform):
    """Triton-capable OOT platform that defers plain MHA (returns None) to Triton."""

    _enum = PlatformEnum.OOT
    device_name = "defer_triton_oot"
    device_type = "defer_triton_oot"
    capabilities = PlatformCapabilities(supports_triton=True)

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        return "defer_dsa" if request.is_dsa else None


class DeferringNonTritonOOTPlatform(SRTPlatform):
    """Non-Triton OOT platform that returns None from resolve_attention_backend."""

    _enum = PlatformEnum.OOT
    device_name = "defer_no_triton_oot"
    device_type = "defer_no_triton_oot"
    capabilities = PlatformCapabilities(supports_triton=False)

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        return None


class SplitPhaseOOTPlatform(SRTPlatform):
    """OOT platform with distinct prefill and decode attention backends."""

    _enum = PlatformEnum.OOT
    device_name = "split_oot"
    device_type = "split_oot"

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        if request.phase == "prefill":
            return "split_prefill"
        if request.phase == "decode":
            return "split_decode"
        return None

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> bool | None:
        if request.phase == "prefill":
            return backend == "split_prefill"
        if request.phase == "decode":
            return backend == "split_decode"
        return None


class PrefillOnlyOOTPlatform(SRTPlatform):
    """OOT platform that supplies only a prefill backend and defers decode."""

    _enum = PlatformEnum.OOT
    device_name = "prefill_only_oot"
    device_type = "prefill_only_oot"

    def __init__(self, *, supports_triton: bool = False):
        self.capabilities = PlatformCapabilities(supports_triton=supports_triton)

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        if request.phase == "prefill":
            return "plugin_prefill"
        return None

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> bool | None:
        if request.phase == "prefill" and backend == "plugin_prefill":
            return True
        if request.phase == "decode" and backend == "user_decode":
            return True
        return None


class DecodeOnlyOOTPlatform(SRTPlatform):
    """OOT platform that supplies only a decode backend and defers prefill."""

    _enum = PlatformEnum.OOT
    device_name = "decode_only_oot"
    device_type = "decode_only_oot"

    def __init__(self, *, supports_triton: bool = False):
        self.capabilities = PlatformCapabilities(supports_triton=supports_triton)

    def resolve_attention_backend(self, request: AttentionBackendRequest) -> str | None:
        if request.phase == "decode":
            return "plugin_decode"
        return None

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> bool | None:
        if request.phase == "decode" and backend == "plugin_decode":
            return True
        if request.phase == "prefill" and backend == "user_prefill":
            return True
        return None


def _make_server_args(
    arch: str,
    *,
    hf_extra: dict | None = None,
    mc_extra: dict | None = None,
    **overrides_kw,
) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    """Build a minimal ServerArgs-like record with a pre-attached ModelConfig."""
    hf_fields = {
        "architectures": [arch],
        "model_type": arch.lower(),
        "sliding_window_pattern": None,
        "quantization_config": None,
    }
    if hf_extra:
        hf_fields.update(hf_extra)
    hf_config = SimpleNamespace(**hf_fields)

    mc_fields = {
        "hf_config": hf_config,
        "hf_text_config": hf_config,
        "decision_config": None,
        "attention_arch": AttentionArch.MHA,
        "head_dim": 128,
        "v_head_dim": 128,
        "swa_head_dim": 128,
        "swa_v_head_dim": 128,
        "has_asymmetric_kv": False,
        "has_attention_sinks": arch == "GptOssForCausalLM",
        "is_hybrid_swa": False,
        "sliding_window_size": None,
        "quantization": None,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "nvfp4_moe_meta": None,
        "is_fp4_experts": False,
    }
    if mc_extra:
        mc_fields.update(mc_extra)
    model_config = SimpleNamespace(**mc_fields)

    args_fields = {
        "model_path": "fake/model",
        "device": "cuda",
        "attention_backend": None,
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "speculative_algorithm": None,
        "speculative_eagle_topk": None,
        "speculative_draft_attention_backend": None,
        "kv_cache_dtype": "auto",
        "dtype": "auto",
        "quantization": None,
        "moe_runner_backend": "auto",
        "moe_a2a_backend": "none",
        "fp8_gemm_runner_backend": "auto",
        "dsv4_attn_backend": "auto",
        "engram_config": None,
        "enable_encoder_swa_bounded_replay": False,
        "max_running_requests": None,
        "page_size": None,
        "tp_size": 1,
        "pp_size": 1,
        "dp_size": 1,
        "ep_size": 1,
        "dcp_size": 1,
        "attn_dp_size": 1,
        "attn_cp_size": 1,
        "moe_dp_size": 1,
        "nnodes": 1,
        "enable_dp_attention": False,
        "enable_prefill_cp": False,
        "cp_strategy": None,
        "enable_dsa_cache_layer_split": False,
        "enable_cp_decode_attn_tp": False,
        "enable_two_batch_overlap": False,
        "enable_single_batch_overlap": False,
        "enable_deterministic_inference": False,
        "rl_on_policy_target": None,
        "enable_hisparse": False,
        "enable_hierarchical_cache": False,
        "enable_eplb": False,
        "ep_num_redundant_experts": 0,
        "init_expert_location": "trivial",
        "disable_radix_cache": False,
        "disable_hybrid_swa_memory": False,
        "disable_custom_all_reduce": False,
        "mamba_radix_cache_strategy": "auto",
        "uses_mamba_radix_cache": False,
        "disaggregation_mode": "null",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_decode_enable_radix_cache": False,
        "flashinfer_allreduce_fusion_backend": None,
        "enforce_disable_flashinfer_allreduce_fusion": False,
        "swa_full_tokens_ratio": None,
        "mamba_full_memory_ratio": None,
        "tool_call_parser": None,
        "reasoning_parser": None,
        "encoder_only": False,
        "dsa_prefill_backend": None,
        "dsa_decode_backend": None,
        "dsa_topk_backend": None,
        "dcp_comm_backend": "ag_rs",
        "dcp_replicate_q_proj": None,
        "download_dir": None,
        "cuda_graph_config": CudaGraphConfig(),
        "_resolved_overrides": [],
        "_model_config": model_config,
        "_model_config_built_from": None,
    }
    args_fields.update(overrides_kw)
    server_args = SimpleNamespace(**args_fields)
    return server_args, hf_config, model_config


_OOT_PLATFORM_FACTS = dict(
    is_cuda=False,
    is_hip=False,
    is_npu=False,
    is_xpu=False,
    is_musa=False,
    is_mps=False,
    is_mlu=False,
    is_sail=False,
    is_sm90=False,
    is_sm100=False,
    is_sm100_or_sm110=False,
    is_sm110=False,
    is_sm120=False,
    is_blackwell=False,
    is_gfx95=False,
    is_hopper_with_cuda_12_3=False,
    has_amx=False,
    has_flashinfer=False,
    device_sm=0,
)


def _cuda_facts(*, sm: int) -> dict:
    return dict(
        is_cuda=True,
        is_hip=False,
        is_npu=False,
        is_xpu=False,
        is_musa=False,
        is_mps=False,
        is_mlu=False,
        is_sail=False,
        is_sm90=(sm == 90),
        is_sm100=(sm == 100),
        is_sm100_or_sm110=(sm in (100, 110)),
        is_sm110=(sm == 110),
        is_sm120=(sm == 120),
        is_blackwell=(sm >= 100),
        is_gfx95=False,
        is_hopper_with_cuda_12_3=(sm == 90),
        has_amx=False,
        has_flashinfer=True,
        device_sm=sm,
    )


class TestOotAttentionSelection(CustomTestCase):
    """OOT platforms select and admit attention backends across frontier models."""

    def _run_model_hook(
        self,
        platform: SRTPlatform,
        server_args: SimpleNamespace,
        *,
        patch_via_platforms_module: bool = False,
    ):
        platform_patch = (
            patch.object(platforms_module, "current_platform", platform)
            if patch_via_platforms_module
            else patch.object(model_override_base, "current_platform", platform)
        )
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            platform_patch,
            patch.object(model_hook, "is_mps", return_value=False),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_cpu",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_mps",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_sail",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.use_aiter",
                return_value=False,
            ),
        ):
            model_hook.handle_model_specific_adjustments(server_args)
        return model_override_base.resolved_view(server_args)

    def test_reference_oot_picks_and_validates_frontier_allowlisted_models(self):
        """GPT-OSS, Llama4, EXAONE4, and Gemma4 resolve and pass allowlists on OOT."""
        cases = [
            ("GptOssForCausalLM", {}, {}, "ref_sink"),
            ("Llama4ForConditionalGeneration", {}, {}, "ref_mha"),
            (
                "Llama4ForConditionalGeneration",
                {},
                {"is_hybrid_swa": True},
                "ref_swa",
            ),
            ("Llama4ForCausalLM", {}, {}, "ref_mha"),
            (
                "Exaone4ForCausalLM",
                {"sliding_window_pattern": "SFSF"},
                {},
                "ref_swa",
            ),
            (
                "ExaoneMoEForCausalLM",
                {"sliding_window_pattern": "SFSF"},
                {},
                "ref_swa",
            ),
            ("Gemma4ForCausalLM", {}, {}, "ref_swa"),
        ]
        for arch, hf_extra, mc_extra, expected in cases:
            with self.subTest(arch=arch, mc_extra=mc_extra):
                platform = ReferenceOOTPlatform()
                sa, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    mc_extra=mc_extra,
                    device="ref_oot",
                )
                view = self._run_model_hook(platform, sa)
                self.assertEqual(view.attention_backend, expected)
                self.assertTrue(
                    any(req.model_arch == arch for req in platform.resolve_calls)
                )

    def test_dynamic_platforms_module_patch_is_observed(self):
        """Patching sglang.srt.platforms.current_platform directly is honored."""
        platform = ReferenceOOTPlatform()
        sa, _, _ = _make_server_args("GptOssForCausalLM", device="ref_oot")
        view = self._run_model_hook(platform, sa, patch_via_platforms_module=True)
        self.assertEqual(view.attention_backend, "ref_sink")

    def test_oot_admits_secondary_registered_backend_and_rejects_unknown(self):
        """supports_attention_backend admits non-default OOT backends and still rejects bogus ones."""
        for arch, hf_extra in (
            ("GptOssForCausalLM", {}),
            ("Llama4ForCausalLM", {}),
            ("Exaone4ForCausalLM", {"sliding_window_pattern": "SFSF"}),
            ("Gemma4ForCausalLM", {}),
        ):
            with self.subTest(arch=arch, case="admit_secondary"):
                platform = ReferenceOOTPlatform()
                sa, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="ref_oot",
                    attention_backend="ref_fast",
                )
                view = self._run_model_hook(platform, sa)
                self.assertEqual(view.attention_backend, "ref_fast")

            with self.subTest(arch=arch, case="reject_unknown"):
                platform = ReferenceOOTPlatform()
                sa, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="ref_oot",
                    attention_backend="bogus_backend",
                )
                with self.assertRaises(AssertionError):
                    self._run_model_hook(platform, sa)

    def test_strict_oot_rejects_builtin_triton_with_non_contradictory_error(self):
        """Returning False rejects built-in backends and omits them from the allowed list in errors."""
        for arch, hf_extra in (
            ("GptOssForCausalLM", {}),
            ("Llama4ForCausalLM", {}),
            ("Exaone4ForCausalLM", {"sliding_window_pattern": "SFSF"}),
            ("Gemma4ForCausalLM", {}),
        ):
            with self.subTest(arch=arch):
                platform = StrictNonTritonOOTPlatform()
                sa_ok, _, _ = _make_server_args(
                    arch, hf_extra=hf_extra, device="strict_oot"
                )
                view = self._run_model_hook(platform, sa_ok)
                self.assertEqual(view.attention_backend, "strict_attn")

                sa_triton, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="strict_oot",
                    attention_backend="triton",
                )
                with self.assertRaises(AssertionError) as ctx:
                    self._run_model_hook(platform, sa_triton)
                msg = str(ctx.exception)
                self.assertIn("strict_oot", msg)
                self.assertIn("explicitly rejected", msg)
                self.assertIn("['strict_attn']", msg)

    def test_gemma4_attention_backends_helper_contract(self):
        """gemma4_attention_backends handles 0-arg, args, NotImplementedError, and False filtering."""
        with patch.object(
            platforms_module, "current_platform", StrictNonTritonOOTPlatform()
        ):
            self.assertEqual(gemma4_attention_backends(), ("strict_attn",))

        with patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()):
            sa, hf, mc = _make_server_args("Gemma4ForCausalLM", device="ref_oot")
            backends = gemma4_attention_backends(sa, hf, model_config=mc)
            self.assertIn("ref_swa", backends)
            self.assertIn("fa4", backends)

        with patch.object(
            platforms_module, "current_platform", UnimplementedOOTPlatform()
        ):
            backends = gemma4_attention_backends()
            self.assertIn("triton", backends)

    def test_split_phase_oot_resolves_unset_half_split_and_validates_per_phase(self):
        """SplitPhaseOOTPlatform resolves unset/half-split defaults and validates per phase."""
        for arch in ("GptOssForCausalLM", "Gemma4ForCausalLM"):
            with self.subTest(arch=arch, case="unset_resolves_split_phases"):
                platform = SplitPhaseOOTPlatform()
                sa, _, _ = _make_server_args(arch, device="split_oot")
                view = self._run_model_hook(platform, sa)
                self.assertEqual(view.prefill_attention_backend, "split_prefill")
                self.assertEqual(view.decode_attention_backend, "split_decode")

            with self.subTest(arch=arch, case="swapped_phases_rejected"):
                platform = SplitPhaseOOTPlatform()
                sa, _, _ = _make_server_args(
                    arch,
                    device="split_oot",
                    prefill_attention_backend="split_decode",
                    decode_attention_backend="split_prefill",
                )
                with self.assertRaises(AssertionError):
                    self._run_model_hook(platform, sa)

        # Gemma4 half-split: prefill set -> fills missing decode via phase="decode".
        platform = SplitPhaseOOTPlatform()
        sa_half, _, _ = _make_server_args(
            "Gemma4ForCausalLM",
            device="split_oot",
            prefill_attention_backend="split_prefill",
        )
        view_half = self._run_model_hook(platform, sa_half)
        self.assertEqual(view_half.prefill_attention_backend, "split_prefill")
        self.assertEqual(view_half.decode_attention_backend, "split_decode")

        # Generic _attention_backend_default resolves split phases when unset and
        # leaves already-resolved split phases alone.
        sa_gen, _, _ = _make_server_args("LlamaForCausalLM", device="split_oot")
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", SplitPhaseOOTPlatform()),
        ):
            declared = overrides._attention_backend_default(
                model_override_base.resolved_view(sa_gen)
            )
            self.assertEqual(
                declared,
                {
                    "prefill_attention_backend": "split_prefill",
                    "decode_attention_backend": "split_decode",
                },
            )
            sa_gen._resolved_overrides.append(("_attention_backend_default", declared))
            self.assertEqual(
                overrides._attention_backend_default(
                    model_override_base.resolved_view(sa_gen)
                ),
                {},
            )

    def test_partial_phase_oot_keeps_plugin_phase_with_explicit_user_other_phase(self):
        """Single-phase plugin choices survive alongside an explicit user backend on the other phase."""
        # 1. Direct resolve_platform_attention_overrides contract:
        #    - keeps a single resolved phase when neither phase is set
        #    - keeps plugin's phase when user sets the other phase explicitly
        #    - never overwrites the user's explicit phase on split or unified OOT plugins
        direct_cases = [
            (
                "prefill_only_unset",
                PrefillOnlyOOTPlatform(),
                {},
                {"prefill_attention_backend": "plugin_prefill"},
            ),
            (
                "decode_only_unset",
                DecodeOnlyOOTPlatform(),
                {},
                {"decode_attention_backend": "plugin_decode"},
            ),
            (
                "prefill_only_with_user_decode",
                PrefillOnlyOOTPlatform(),
                {"decode_attention_backend": "user_decode"},
                {"prefill_attention_backend": "plugin_prefill"},
            ),
            (
                "decode_only_with_user_prefill",
                DecodeOnlyOOTPlatform(),
                {"prefill_attention_backend": "user_prefill"},
                {"decode_attention_backend": "plugin_decode"},
            ),
            (
                "split_with_user_decode",
                SplitPhaseOOTPlatform(),
                {"decode_attention_backend": "user_decode"},
                {"prefill_attention_backend": "split_prefill"},
            ),
            (
                "split_with_user_prefill",
                SplitPhaseOOTPlatform(),
                {"prefill_attention_backend": "user_prefill"},
                {"decode_attention_backend": "split_decode"},
            ),
            (
                "unified_with_user_decode",
                ReferenceOOTPlatform(),
                {"decode_attention_backend": "ref_fast"},
                {"prefill_attention_backend": "ref_mha"},
            ),
            (
                "unified_with_user_prefill",
                ReferenceOOTPlatform(),
                {"prefill_attention_backend": "ref_fast"},
                {"decode_attention_backend": "ref_mha"},
            ),
            (
                "user_sets_both_phases",
                PrefillOnlyOOTPlatform(),
                {
                    "prefill_attention_backend": "user_prefill",
                    "decode_attention_backend": "user_decode",
                },
                {},
            ),
            (
                "user_sets_unified",
                PrefillOnlyOOTPlatform(),
                {"attention_backend": "user_unified"},
                {},
            ),
        ]
        for label, platform, sa_kw, expected in direct_cases:
            with (
                self.subTest(direct=label),
                override_platform(**_OOT_PLATFORM_FACTS),
                patch.object(platforms_module, "current_platform", platform),
            ):
                sa, hf, mc = _make_server_args(
                    "LlamaForCausalLM", device=platform.device_type, **sa_kw
                )
                self.assertEqual(
                    model_override_base.resolve_platform_attention_overrides(
                        sa, hf, model_config=mc
                    ),
                    expected,
                )

        # 2. Generic _attention_backend_default:
        #    - plugin prefill + user decode (non-Triton OOT succeeds without fallback)
        #    - reverse: user prefill + plugin decode (non-Triton OOT succeeds)
        #    - plugin prefill + unset on Triton-capable OOT keeps prefill and falls back decode to triton
        #    - plugin prefill + unset on non-Triton OOT fails fast for missing decode
        #    - plugin prefill == explicit user decode collapses to attention_backend
        with (
            self.subTest(generic="plugin_prefill_user_decode"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                PrefillOnlyOOTPlatform(supports_triton=False),
            ),
        ):
            sa, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="prefill_only_oot",
                decode_attention_backend="user_decode",
            )
            declared = overrides._attention_backend_default(
                model_override_base.resolved_view(sa)
            )
            self.assertEqual(declared, {"prefill_attention_backend": "plugin_prefill"})
            sa._resolved_overrides.append(("_attention_backend_default", declared))
            self.assertEqual(
                model_override_base.attention_backends_of(
                    model_override_base.resolved_view(sa)
                ),
                ("plugin_prefill", "user_decode"),
            )

        with (
            self.subTest(generic="user_prefill_plugin_decode"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                DecodeOnlyOOTPlatform(supports_triton=False),
            ),
        ):
            sa, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="decode_only_oot",
                prefill_attention_backend="user_prefill",
            )
            declared = overrides._attention_backend_default(
                model_override_base.resolved_view(sa)
            )
            self.assertEqual(declared, {"decode_attention_backend": "plugin_decode"})
            sa._resolved_overrides.append(("_attention_backend_default", declared))
            self.assertEqual(
                model_override_base.attention_backends_of(
                    model_override_base.resolved_view(sa)
                ),
                ("user_prefill", "plugin_decode"),
            )

        with (
            self.subTest(generic="plugin_prefill_unset_triton_fallback"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                PrefillOnlyOOTPlatform(supports_triton=True),
            ),
        ):
            sa, _, _ = _make_server_args("LlamaForCausalLM", device="prefill_only_oot")
            self.assertEqual(
                overrides._attention_backend_default(
                    model_override_base.resolved_view(sa)
                ),
                {
                    "prefill_attention_backend": "plugin_prefill",
                    "decode_attention_backend": "triton",
                },
            )

        with (
            self.subTest(generic="plugin_prefill_unset_non_triton_fails_fast"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                PrefillOnlyOOTPlatform(supports_triton=False),
            ),
            self.assertRaisesRegex(NotImplementedError, "resolve_attention_backend"),
        ):
            sa, _, _ = _make_server_args("LlamaForCausalLM", device="prefill_only_oot")
            overrides._attention_backend_default(model_override_base.resolved_view(sa))

        with (
            self.subTest(generic="matching_plugin_and_user_collapses_unified"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                PrefillOnlyOOTPlatform(supports_triton=False),
            ),
        ):
            sa, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="prefill_only_oot",
                decode_attention_backend="plugin_prefill",
            )
            self.assertEqual(
                overrides._attention_backend_default(
                    model_override_base.resolved_view(sa)
                ),
                {
                    "prefill_attention_backend": "plugin_prefill",
                    "attention_backend": "plugin_prefill",
                },
            )

        # 3. Deterministic mode keeps plugin's phase alongside user's explicit other phase.
        for label, platform, sa_kw, expected_dict, expected_pair in (
            (
                "det_plugin_prefill_user_decode",
                PrefillOnlyOOTPlatform(supports_triton=False),
                {"decode_attention_backend": "user_decode"},
                {"prefill_attention_backend": "plugin_prefill"},
                ("plugin_prefill", "user_decode"),
            ),
            (
                "det_user_prefill_plugin_decode",
                DecodeOnlyOOTPlatform(supports_triton=False),
                {"prefill_attention_backend": "user_prefill"},
                {"decode_attention_backend": "plugin_decode"},
                ("user_prefill", "plugin_decode"),
            ),
            (
                "det_plugin_prefill_unset_triton_fallback",
                PrefillOnlyOOTPlatform(supports_triton=True),
                {},
                {
                    "prefill_attention_backend": "plugin_prefill",
                    "decode_attention_backend": "triton",
                },
                ("plugin_prefill", "triton"),
            ),
        ):
            with (
                self.subTest(deterministic=label),
                override_platform(**_OOT_PLATFORM_FACTS),
                patch.object(platforms_module, "current_platform", platform),
            ):
                sa, _, _ = _make_server_args(
                    "LlamaForCausalLM",
                    device=platform.device_type,
                    enable_deterministic_inference=True,
                    **sa_kw,
                )
                declared = overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa)
                )
                self.assertEqual(declared, expected_dict)
                sa._resolved_overrides.append(
                    ("_deterministic_attention_backend", declared)
                )
                self.assertEqual(
                    model_override_base.attention_backends_of(
                        model_override_base.resolved_view(sa)
                    ),
                    expected_pair,
                )

        # 4. Frontier allowlisted models (GPT-OSS, Gemma4, Llama4, EXAONE4) keep the
        #    plugin's resolved phase while honoring the user's explicit other phase,
        #    and keep the plugin's phase with triton fallback when nothing is set.
        for arch, hf_extra in (
            ("GptOssForCausalLM", {}),
            ("Gemma4ForCausalLM", {}),
            ("Llama4ForCausalLM", {}),
            ("Exaone4ForCausalLM", {"sliding_window_pattern": "SFSF"}),
        ):
            with self.subTest(arch=arch, case="plugin_prefill_user_decode"):
                sa, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="prefill_only_oot",
                    decode_attention_backend="user_decode",
                )
                view = self._run_model_hook(PrefillOnlyOOTPlatform(), sa)
                self.assertEqual(
                    model_override_base.attention_backends_of(view),
                    ("plugin_prefill", "user_decode"),
                )

            with self.subTest(arch=arch, case="user_prefill_plugin_decode"):
                sa, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="decode_only_oot",
                    prefill_attention_backend="user_prefill",
                )
                view = self._run_model_hook(DecodeOnlyOOTPlatform(), sa)
                self.assertEqual(
                    model_override_base.attention_backends_of(view),
                    ("user_prefill", "plugin_decode"),
                )

            with self.subTest(arch=arch, case="plugin_prefill_unset_triton_fallback"):
                sa, _, _ = _make_server_args(
                    arch, hf_extra=hf_extra, device="prefill_only_oot"
                )
                view = self._run_model_hook(
                    PrefillOnlyOOTPlatform(supports_triton=True), sa
                )
                self.assertEqual(
                    model_override_base.attention_backends_of(view),
                    ("plugin_prefill", "triton"),
                )

            with self.subTest(
                arch=arch, case="plugin_prefill_unset_non_triton_fails_fast"
            ):
                sa, _, _ = _make_server_args(
                    arch, hf_extra=hf_extra, device="prefill_only_oot"
                )
                with self.assertRaisesRegex(
                    NotImplementedError, "resolve_attention_backend"
                ):
                    self._run_model_hook(
                        PrefillOnlyOOTPlatform(supports_triton=False), sa
                    )

        # 5. Remaining model overrides (DSA, DeepSeek-V4, Olmo2, Inkling, LFM3):
        #    plugin prefill + user decode, and user prefill + plugin decode.
        override_cases = [
            (
                "deepseek_dsa",
                _deepseek_family_overrides,
                "DeepseekV32ForCausalLM",
                {"index_topk": 2048},
                {"attention_arch": AttentionArch.MLA},
            ),
            (
                "deepseek_v4",
                _deepseek_v4_overrides,
                "DeepseekV4ForCausalLM",
                {"model_type": "deepseek_v4"},
                {},
            ),
            ("olmo2", _olmo2_overrides, "Olmo2ForCausalLM", {}, {}),
            (
                "inkling",
                _inkling_overrides,
                "InklingForCausalLM",
                {"model_type": "inkling"},
                {},
            ),
            ("lfm3", _lfm3_overrides, "Lfm3ForCausalLM", {}, {}),
        ]
        for label, fn, arch, hf_extra, mc_extra in override_cases:
            with (
                self.subTest(
                    model_override=label, direction="plugin_prefill_user_decode"
                ),
                override_platform(**_OOT_PLATFORM_FACTS),
                patch.object(
                    platforms_module, "current_platform", PrefillOnlyOOTPlatform()
                ),
            ):
                sa, hf, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    mc_extra=mc_extra,
                    device="prefill_only_oot",
                    decode_attention_backend="user_decode",
                )
                out = fn(sa, hf)
                self.assertEqual(out.get("prefill_attention_backend"), "plugin_prefill")
                self.assertNotIn("decode_attention_backend", out)
                self.assertNotIn("attention_backend", out)

            with (
                self.subTest(
                    model_override=label, direction="user_prefill_plugin_decode"
                ),
                override_platform(**_OOT_PLATFORM_FACTS),
                patch.object(
                    platforms_module, "current_platform", DecodeOnlyOOTPlatform()
                ),
            ):
                sa, hf, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    mc_extra=mc_extra,
                    device="decode_only_oot",
                    prefill_attention_backend="user_prefill",
                )
                out = fn(sa, hf)
                self.assertEqual(out.get("decode_attention_backend"), "plugin_decode")
                self.assertNotIn("prefill_attention_backend", out)
                self.assertNotIn("attention_backend", out)

        # 6. Regression checks for partial-phase edge cases:
        #    a) DiffusionGemma half-split still consults custom OOT plugins (while
        #       LegacyOOTPlatform retains the #41293 triton fallback).
        with (
            self.subTest(edge="diffusion_gemma_half_split_strict_oot"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", StrictNonTritonOOTPlatform()
            ),
        ):
            sa_diff, hf_diff, _ = _make_server_args(
                "DiffusionGemmaForBlockDiffusion",
                device="strict_oot",
                decode_attention_backend="strict_attn",
            )
            self.assertEqual(
                _gemma4_overrides(sa_diff, hf_diff),
                {
                    "prefill_attention_backend": "strict_attn",
                    "attention_backend": "strict_attn",
                },
            )
        with (
            self.subTest(edge="diffusion_gemma_half_split_legacy_oot"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", LegacyOOTPlatform()),
        ):
            sa_diff_leg, hf_diff_leg, _ = _make_server_args(
                "DiffusionGemmaForBlockDiffusion",
                device="legacy_oot",
                decode_attention_backend="triton",
            )
            self.assertEqual(
                _gemma4_overrides(sa_diff_leg, hf_diff_leg),
                {
                    "prefill_attention_backend": "triton",
                    "attention_backend": "triton",
                },
            )

        #    b) Deterministic mode collapses matching prefill==decode into
        #       attention_backend (both on entry and when filled to match user).
        with (
            self.subTest(edge="deterministic_collapses_matching_phases"),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module,
                "current_platform",
                PrefillOnlyOOTPlatform(supports_triton=True),
            ),
        ):
            sa_both_same, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="prefill_only_oot",
                enable_deterministic_inference=True,
                prefill_attention_backend="triton",
                decode_attention_backend="triton",
            )
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_both_same)
                ),
                {"attention_backend": "triton"},
            )
            sa_fill_match, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="prefill_only_oot",
                enable_deterministic_inference=True,
                prefill_attention_backend="triton",
            )
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_fill_match)
                ),
                {
                    "decode_attention_backend": "triton",
                    "attention_backend": "triton",
                },
            )

        #    c) DSA and DeepSeek-V4 partial-phase unset fill with dsa/dsv4 (never
        #       leaking None into generic triton).
        for label, fn, arch, hf_extra, mc_extra, expected_decode in (
            (
                "dsa_partial_unset",
                _deepseek_family_overrides,
                "DeepseekV32ForCausalLM",
                {"index_topk": 2048},
                {"attention_arch": AttentionArch.MLA},
                "dsa",
            ),
            (
                "dsv4_partial_unset",
                _deepseek_v4_overrides,
                "DeepseekV4ForCausalLM",
                {"model_type": "deepseek_v4"},
                {},
                "dsv4",
            ),
        ):
            with (
                self.subTest(edge=label),
                override_platform(**_OOT_PLATFORM_FACTS),
                patch.object(
                    platforms_module,
                    "current_platform",
                    PrefillOnlyOOTPlatform(supports_triton=True),
                ),
            ):
                sa_ds, hf_ds, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    mc_extra=mc_extra,
                    device="prefill_only_oot",
                )
                out_ds = fn(sa_ds, hf_ds)
                self.assertEqual(out_ds["prefill_attention_backend"], "plugin_prefill")
                self.assertEqual(out_ds["decode_attention_backend"], expected_decode)

        #    d) LFM3 OOT fallback honors supports_flashinfer -> supports_triton -> fail fast
        #       without mutating SGLANG_FLASHINFER_USE_PAGED when flashinfer is absent.
        with (
            self.subTest(edge="lfm3_oot_capability_fallbacks"),
            override_platform(**_OOT_PLATFORM_FACTS),
            envs.SGLANG_FLASHINFER_USE_PAGED.override(None),
        ):
            envs.SGLANG_FLASHINFER_USE_PAGED.clear()
            sa_lfm, hf_lfm, _ = _make_server_args(
                "Lfm3ForCausalLM", device="defer_no_triton_oot"
            )
            with (
                patch.object(
                    platforms_module,
                    "current_platform",
                    DeferringNonTritonOOTPlatform(),
                ),
                self.assertRaisesRegex(
                    NotImplementedError, "resolve_attention_backend"
                ),
            ):
                _lfm3_overrides(sa_lfm, hf_lfm)
            self.assertFalse(envs.SGLANG_FLASHINFER_USE_PAGED.is_set())

            sa_lfm_t, hf_lfm_t, _ = _make_server_args(
                "Lfm3ForCausalLM", device="defer_triton_oot"
            )
            with patch.object(
                platforms_module, "current_platform", DeferringTritonOOTPlatform()
            ):
                self.assertEqual(
                    _lfm3_overrides(sa_lfm_t, hf_lfm_t),
                    {"attention_backend": "triton"},
                )
            self.assertFalse(envs.SGLANG_FLASHINFER_USE_PAGED.is_set())

        #    e) Olmo2 model_hook validates per-phase on OOT (rejects flashinfer on
        #       either phase, accepts split OOT backends).
        with self.subTest(edge="olmo2_oot_split_and_flashinfer_rejection"):
            sa_o2_ok, _, _ = _make_server_args(
                "Olmo2ForCausalLM",
                device="prefill_only_oot",
                decode_attention_backend="user_decode",
            )
            view_o2 = self._run_model_hook(PrefillOnlyOOTPlatform(), sa_o2_ok)
            self.assertEqual(
                model_override_base.attention_backends_of(view_o2),
                ("plugin_prefill", "user_decode"),
            )
            sa_o2_bad, _, _ = _make_server_args(
                "Olmo2ForCausalLM",
                device="prefill_only_oot",
                decode_attention_backend="flashinfer",
            )
            with self.assertRaises(AssertionError):
                self._run_model_hook(PrefillOnlyOOTPlatform(), sa_o2_bad)

        #    f) effective_attention_backends falls back to phase="both" on per-phase
        #       requests, matching SRTPlatform.supports_attention_backend.
        class BothOnlyOOTPlatform(SRTPlatform):
            _enum = PlatformEnum.OOT
            device_name = "both_only_oot"
            device_type = "both_only_oot"

            def resolve_attention_backend(
                self, request: AttentionBackendRequest
            ) -> str | None:
                return "both_only_attn" if request.phase == "both" else None

            def supports_attention_backend(
                self, backend: str, request: AttentionBackendRequest
            ) -> bool | None:
                return backend == "both_only_attn"

        with (
            self.subTest(edge="effective_attention_backends_falls_back_to_both"),
            patch.object(platforms_module, "current_platform", BothOnlyOOTPlatform()),
        ):
            prefill_req = AttentionBackendRequest(
                model_arch="Llama4ForCausalLM", phase="prefill"
            )
            self.assertEqual(
                model_override_base.effective_attention_backends(
                    ("triton", "fa3"), prefill_req
                ),
                ("both_only_attn",),
            )

        #    g) DSA-only models (e.g. MistralLarge4 with nope_layer_flags) honor
        #       OOT per-phase/unified backends and reject unsupported ones without
        #       clobbering OOT with built-in "dsa", while keeping CUDA unchanged.
        mistral4_hf = {"index_topk": 2048, "nope_layer_flags": [True]}
        with (
            self.subTest(edge="mistral4_dsa_only_oot_unified_and_partial"),
            override_platform(**_OOT_PLATFORM_FACTS),
        ):
            with patch.object(
                platforms_module, "current_platform", ReferenceOOTPlatform()
            ):
                sa_m4, hf_m4, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="ref_oot",
                )
                self.assertEqual(
                    _deepseek_family_overrides(sa_m4, hf_m4)["attention_backend"],
                    "ref_dsa",
                )
                sa_m4_bad, hf_m4_bad, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="ref_oot",
                    attention_backend="flashinfer",
                )
                with self.assertRaises(ValueError):
                    _deepseek_family_overrides(sa_m4_bad, hf_m4_bad)

            with patch.object(
                platforms_module, "current_platform", PrefillOnlyOOTPlatform()
            ):
                sa_m4_p, hf_m4_p, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="prefill_only_oot",
                    decode_attention_backend="user_decode",
                )
                out_m4_p = _deepseek_family_overrides(sa_m4_p, hf_m4_p)
                self.assertEqual(
                    out_m4_p.get("prefill_attention_backend"), "plugin_prefill"
                )
                self.assertNotIn("attention_backend", out_m4_p)
                self.assertNotIn("decode_attention_backend", out_m4_p)

            with patch.object(
                platforms_module, "current_platform", StrictNonTritonOOTPlatform()
            ):
                sa_m4_strict, hf_m4_strict, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="strict_oot",
                    attention_backend="dsa",
                )
                with self.assertRaises(ValueError) as ctx:
                    _deepseek_family_overrides(sa_m4_strict, hf_m4_strict)
                msg = str(ctx.exception)
                self.assertIn("strict_oot", msg)
                self.assertIn("explicitly rejected", msg)
                self.assertIn("['strict_attn']", msg)

            with patch.object(
                platforms_module, "current_platform", SplitPhaseOOTPlatform()
            ):
                sa_m4_split, hf_m4_split, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="split_oot",
                )
                self.assertEqual(
                    _deepseek_family_overrides(sa_m4_split, hf_m4_split),
                    {
                        "prefill_attention_backend": "split_prefill",
                        "decode_attention_backend": "split_decode",
                    },
                )
                sa_m4_swapped, hf_m4_swapped, _ = _make_server_args(
                    "MistralLarge4ForCausalLM",
                    hf_extra=mistral4_hf,
                    mc_extra={"attention_arch": AttentionArch.MLA},
                    device="split_oot",
                    prefill_attention_backend="split_decode",
                    decode_attention_backend="split_prefill",
                )
                with self.assertRaises(ValueError):
                    _deepseek_family_overrides(sa_m4_swapped, hf_m4_swapped)

            with patch.object(
                platforms_module, "current_platform", ReferenceOOTPlatform()
            ):
                pixtral_text_cfg = SimpleNamespace(
                    architectures=["MistralLarge4ForCausalLM"],
                    model_type="mistral_large_4",
                    **mistral4_hf,
                )
                sa_pix, hf_pix, _ = _make_server_args(
                    "PixtralForConditionalGeneration",
                    hf_extra={"text_config": pixtral_text_cfg},
                    mc_extra={
                        "hf_text_config": pixtral_text_cfg,
                        "attention_arch": AttentionArch.MLA,
                    },
                    device="ref_oot",
                )
                self.assertEqual(
                    _deepseek_family_overrides(sa_pix, hf_pix)["attention_backend"],
                    "ref_dsa",
                )

    def test_oot_unimplemented_vs_deferral_semantics(self):
        """Unimplemented OOT fails fast when unset; explicit deferral honors supports_triton."""
        # Unimplemented OOT raises NotImplementedError consistently on unset backends,
        # while still accepting explicit --attention-backend triton (#41293 parity).
        for arch, hf_extra in (
            ("GptOssForCausalLM", {}),
            ("Gemma4ForCausalLM", {}),
            ("Llama4ForCausalLM", {}),
            ("Exaone4ForCausalLM", {"sliding_window_pattern": "SFSF"}),
        ):
            with self.subTest(arch=arch, case="unset_raises"):
                sa, _, _ = _make_server_args(
                    arch, hf_extra=hf_extra, device="unimpl_oot"
                )
                with self.assertRaises(NotImplementedError):
                    self._run_model_hook(UnimplementedOOTPlatform(), sa)

            with self.subTest(arch=arch, case="explicit_triton_ok"):
                sa_ok, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="unimpl_oot",
                    attention_backend="triton",
                )
                view = self._run_model_hook(UnimplementedOOTPlatform(), sa_ok)
                self.assertEqual(view.attention_backend, "triton")

        # Deferring OOT returning None on generic Llama: Triton-capable gets "triton";
        # non-Triton fails fast via require_out_of_tree_impl.
        sa_llama, _, mc_llama = _make_server_args("LlamaForCausalLM", device="oot")
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", DeferringTritonOOTPlatform()
            ),
        ):
            self.assertEqual(
                model_override_base.get_default_attn_backend(sa_llama, False, mc_llama),
                "triton",
            )
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", DeferringNonTritonOOTPlatform()
            ),
            self.assertRaisesRegex(NotImplementedError, "resolve_attention_backend"),
        ):
            model_override_base.get_default_attn_backend(sa_llama, False, mc_llama)

    def test_legacy_oot_plugin_stays_backwards_compatible(self):
        """A plugin implementing only get_default_attention_backend() works across models."""
        platform = LegacyOOTPlatform()
        for arch, hf_extra in (
            ("GptOssForCausalLM", {}),
            ("Llama4ForCausalLM", {}),
            ("Exaone4ForCausalLM", {"sliding_window_pattern": "SFSF"}),
            ("Gemma4ForCausalLM", {}),
        ):
            with self.subTest(arch=arch):
                sa, _, _ = _make_server_args(
                    arch, hf_extra=hf_extra, device="legacy_oot"
                )
                view = self._run_model_hook(platform, sa)
                self.assertEqual(view.attention_backend, "legacy_attn")

        # DiffusionGemma keeps the built-in triton default on legacy OOT plugins (#41293).
        sa_diff, hf_diff, _ = _make_server_args(
            "DiffusionGemmaForBlockDiffusion", device="legacy_oot"
        )
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", platform),
        ):
            self.assertEqual(
                _gemma4_overrides(sa_diff, hf_diff), {"attention_backend": "triton"}
            )

    def test_dsa_model_skips_cuda_capability_probe_and_gpu_overrides_on_oot(self):
        """DSA models on OOT must not call torch.cuda.get_device_capability or force GPU page_size/KV dtype."""
        platform = ReferenceOOTPlatform()
        sa, _, _ = _make_server_args(
            "DeepseekV32ForCausalLM",
            hf_extra={"index_topk": 2048},
            mc_extra={"attention_arch": AttentionArch.MLA},
            device="ref_oot",
            dcp_size=2,
        )
        with (
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(None),
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", platform),
            patch(
                "torch.cuda.get_device_capability",
                side_effect=AssertionError("CUDA capability probed on OOT platform"),
            ),
        ):
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.clear()
            model_hook.handle_model_specific_adjustments(sa)
            view = model_override_base.resolved_view(sa)
            self.assertEqual(overrides._dsa_kv_cache_dtype_default(view), {})
            self.assertEqual(overrides._dsa_split_backend_resolution(view), {})

        self.assertEqual(view.attention_backend, "ref_dsa")
        self.assertIsNone(view.page_size)
        self.assertEqual(view.kv_cache_dtype, "auto")
        self.assertIsNone(view.dsa_prefill_backend)
        self.assertIsNone(view.dsa_decode_backend)
        self.assertTrue(
            any(req.is_dsa and req.is_mla for req in platform.resolve_calls)
        )

    def test_dsv4_end_to_end_and_other_frontier_overrides_honor_oot(self):
        """DeepSeek-V4 (via model_hook), Olmo2, Inkling, LFM3, deterministic, and MHA/MLA honor OOT."""
        platform = ReferenceOOTPlatform()
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", platform),
            patch.object(model_override_base, "is_mps", return_value=False),
        ):
            # DeepSeek-V4 end-to-end via handle_model_specific_adjustments:
            # preserves explicit page_size and custom kv_cache_dtype on OOT.
            sa_v4, _, _ = _make_server_args(
                "DeepseekV4ForCausalLM",
                hf_extra={"model_type": "deepseek_v4"},
                device="ref_oot",
                page_size=64,
                kv_cache_dtype="my_oot_kv",
            )
            model_hook.handle_model_specific_adjustments(sa_v4)
            view_v4 = model_override_base.resolved_view(sa_v4)
            self.assertEqual(view_v4.attention_backend, "ref_dsv4")
            self.assertEqual(view_v4.page_size, 64)
            self.assertEqual(view_v4.kv_cache_dtype, "my_oot_kv")

            # Explicit OOT backend on DeepSeek-V4 is not clobbered with "dsv4".
            sa_v4_explicit, hf_v4_explicit, _ = _make_server_args(
                "DeepseekV4ForCausalLM",
                hf_extra={"model_type": "deepseek_v4"},
                device="ref_oot",
                attention_backend="ref_fast",
            )
            self.assertNotIn(
                "attention_backend",
                _deepseek_v4_overrides(sa_v4_explicit, hf_v4_explicit),
            )

            # Olmo2, Inkling, and LFM3 pick the OOT backend instead of CUDA/Triton defaults.
            sa_olmo, hf_olmo, _ = _make_server_args(
                "Olmo2ForCausalLM", device="ref_oot"
            )
            self.assertEqual(
                _olmo2_overrides(sa_olmo, hf_olmo), {"attention_backend": "ref_mha"}
            )
            sa_ink, hf_ink, _ = _make_server_args(
                "InklingForConditionalGeneration", device="ref_oot"
            )
            self.assertEqual(
                _inkling_overrides(sa_ink, hf_ink)["attention_backend"], "ref_swa"
            )
            sa_lfm3, hf_lfm3, _ = _make_server_args("Lfm3ForCausalLM", device="ref_oot")
            self.assertEqual(
                _lfm3_overrides(sa_lfm3, hf_lfm3), {"attention_backend": "ref_swa"}
            )

            # Deterministic inference routes unset backend + validation through OOT hooks.
            sa_det, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="ref_oot",
                enable_deterministic_inference=True,
            )
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_det)
                ),
                {"attention_backend": "ref_det"},
            )
            sa_det_ok, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="ref_oot",
                enable_deterministic_inference=True,
                attention_backend="ref_det",
            )
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_det_ok)
                ),
                {},
            )
            sa_det_bad, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="ref_oot",
                enable_deterministic_inference=True,
                attention_backend="fa3",
            )
            with self.assertRaises(ValueError):
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_det_bad)
                )

            # Generic MHA vs MLA via get_default_attn_backend + kv_cache_dtype propagation.
            sa_mha, _, mc_mha = _make_server_args(
                "LlamaForCausalLM",
                mc_extra={"attention_arch": AttentionArch.MHA, "head_dim": 128},
                device="ref_oot",
                kv_cache_dtype="fp8_e4m3",
            )
            self.assertEqual(
                model_override_base.get_default_attn_backend(sa_mha, False, mc_mha),
                "ref_mha",
            )
            mha_req = platform.resolve_calls[-1]
            self.assertEqual(mha_req.kv_cache_dtype, "fp8_e4m3")

            sa_mla, _, mc_mla = _make_server_args(
                "DeepseekV3ForCausalLM",
                mc_extra={
                    "attention_arch": AttentionArch.MLA,
                    "head_dim": 192,
                    "v_head_dim": 128,
                    "swa_head_dim": 256,
                    "swa_v_head_dim": 256,
                },
                device="ref_oot",
            )
            self.assertEqual(
                model_override_base.get_default_attn_backend(sa_mla, True, mc_mla),
                "ref_mla",
            )
            mla_req = platform.resolve_calls[-1]
            self.assertTrue(mla_req.is_mla)
            self.assertEqual((mla_req.head_dim, mla_req.v_head_dim), (192, 128))
            self.assertEqual((mla_req.swa_head_dim, mla_req.swa_v_head_dim), (256, 256))

    def test_build_attention_backend_request_edge_cases(self):
        """Guarded edge cases: sliding_window=0, use_sliding_window=False, text_config=None, hybrid linear."""
        # sliding_window=0 / empty pattern / use_sliding_window=False must not set has_sliding_window.
        for hf_extra in (
            {"sliding_window": 0},
            {"sliding_window": -1},
            {"sliding_window": 4096, "use_sliding_window": False},
            {"sliding_window_pattern": ""},
            {"text_config": None, "head_dim": 64},
        ):
            with self.subTest(hf_extra=hf_extra):
                sa, hf, _ = _make_server_args("LagunaForCausalLM", hf_extra=hf_extra)
                sa._model_config = None
                req = model_override_base.build_attention_backend_request(sa, hf)
                self.assertFalse(req.has_sliding_window)
                if "head_dim" in hf_extra:
                    self.assertEqual(req.head_dim, 64)

        # Built-in hybrid linear-attention models report is_hybrid_linear=True;
        # GraniteMoeHybrid depends on having "mamba" in layer_types.
        for arch in ("Qwen3_5MoeForConditionalGeneration", "NemotronHForCausalLM"):
            with self.subTest(arch=arch):
                sa, hf, _ = _make_server_args(arch)
                req = model_override_base.build_attention_backend_request(sa, hf)
                self.assertTrue(req.is_hybrid_linear)

        for layer_types, expected in (
            (["mamba", "attention"], True),
            (["attention", "attention"], False),
        ):
            with self.subTest(granite_layer_types=layer_types):
                sa, hf, _ = _make_server_args(
                    "GraniteMoeHybridForCausalLM",
                    hf_extra={"layer_types": layer_types},
                )
                req = model_override_base.build_attention_backend_request(sa, hf)
                self.assertEqual(req.is_hybrid_linear, expected)

        # Real Transformers v5 Gemma4TextConfig raises RuntimeError
        # (AmbiguousGlobalPerLayerAttributeError) on global head_dim access;
        # build_attention_backend_request must handle it cleanly without model_config.
        from transformers import Gemma4TextConfig

        g4_text = Gemma4TextConfig(
            architectures=["Gemma4ForCausalLM"],
            num_hidden_layers=2,
            head_dim=64,
            global_head_dim=128,
            sliding_window=128,
            layer_types=["sliding_attention", "full_attention"],
        )
        sa_g4 = SimpleNamespace(kv_cache_dtype="auto", speculative_algorithm=None)
        req_g4 = model_override_base.build_attention_backend_request(sa_g4, g4_text)
        self.assertEqual(req_g4.model_arch, "Gemma4ForCausalLM")
        self.assertTrue(req_g4.has_sliding_window)
        self.assertIsNone(req_g4.head_dim)

    def test_deterministic_oot_deferral_split_and_non_contradictory_rejection(self):
        """Deterministic OOT never falls through to CUDA fa3 and formats rejections cleanly."""
        sa_det, _, _ = _make_server_args(
            "LlamaForCausalLM",
            device="oot",
            enable_deterministic_inference=True,
        )
        # SplitPhaseOOTPlatform resolves split prefill/decode backends cleanly.
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(platforms_module, "current_platform", SplitPhaseOOTPlatform()),
        ):
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_det)
                ),
                {
                    "prefill_attention_backend": "split_prefill",
                    "decode_attention_backend": "split_decode",
                },
            )

        # DeferringTritonOOTPlatform gets "triton" (never CUDA "fa3").
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", DeferringTritonOOTPlatform()
            ),
        ):
            self.assertEqual(
                overrides._deterministic_attention_backend(
                    model_override_base.resolved_view(sa_det)
                ),
                {"attention_backend": "triton"},
            )

        # DeferringNonTritonOOTPlatform fails fast via require_out_of_tree_impl.
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", DeferringNonTritonOOTPlatform()
            ),
            self.assertRaisesRegex(NotImplementedError, "resolve_attention_backend"),
        ):
            overrides._deterministic_attention_backend(
                model_override_base.resolved_view(sa_det)
            )

        # StrictNonTritonOOTPlatform rejecting "triton" gives a non-contradictory error.
        sa_triton, _, _ = _make_server_args(
            "LlamaForCausalLM",
            device="strict_oot",
            enable_deterministic_inference=True,
            attention_backend="triton",
        )
        with (
            override_platform(**_OOT_PLATFORM_FACTS),
            patch.object(
                platforms_module, "current_platform", StrictNonTritonOOTPlatform()
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            overrides._deterministic_attention_backend(
                model_override_base.resolved_view(sa_triton)
            )
        msg = str(ctx.exception)
        self.assertIn("strict_oot", msg)
        self.assertIn("explicitly rejected", msg)
        self.assertIn("['strict_attn']", msg)


class TestInTreeAndCudaAttentionSelectionUnchanged(CustomTestCase):
    """In-tree platforms and CUDA reproduce pre-hook behavior byte-for-byte."""

    def _run_cuda_model_hook(self, sm: int, server_args: SimpleNamespace):
        cuda_platform = CudaSRTPlatform()
        with (
            override_platform(**_cuda_facts(sm=sm)),
            patch.object(platforms_module, "current_platform", cuda_platform),
            patch.object(model_hook, "is_mps", return_value=False),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_cpu",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_mps",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.is_sail",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.model_overrides.gpt_oss.use_aiter",
                return_value=False,
            ),
        ):
            model_hook.handle_model_specific_adjustments(server_args)
        return model_override_base.resolved_view(server_args)

    def test_all_in_tree_platforms_defer_to_builtin_selection_and_allowlists(self):
        """In-tree platforms (including NPU/MPS/MLU which define get_default_attention_backend) return None."""
        req = AttentionBackendRequest(
            model_arch="GptOssForCausalLM",
            has_sliding_window=True,
            has_attention_sinks=True,
        )
        for cls in (
            SRTPlatform,
            CudaSRTPlatform,
            RocmSRTPlatform,
            XpuSRTPlatform,
            NPUSRTPlatform,
            CpuSRTPlatform,
            MpsSRTPlatform,
            MluSRTPlatform,
            MusaSRTPlatform,
            SailSRTPlatform,
        ):
            with self.subTest(platform=cls.__name__):
                platform = cls()
                self.assertIsNone(platform.resolve_attention_backend(req))
                self.assertIsNone(platform.supports_attention_backend("fa3", req))
                self.assertIsNone(
                    platform.supports_attention_backend("flashinfer", req)
                )

    def test_cuda_defaults_and_rejections_for_allowlisted_models(self):
        cases = [
            # (arch, hf_extra, sm, expected_default, rejected_backend)
            ("GptOssForCausalLM", {}, 100, "trtllm_mha", "flashinfer"),
            ("GptOssForCausalLM", {}, 90, "fa3", "flashinfer"),
            ("GptOssForCausalLM", {}, 80, "triton", "flashinfer"),
            ("Llama4ForConditionalGeneration", {}, 100, "trtllm_mha", "flashinfer"),
            ("Llama4ForConditionalGeneration", {}, 90, "fa3", "flashinfer"),
            ("Llama4ForConditionalGeneration", {}, 80, "triton", "flashinfer"),
            (
                "Exaone4ForCausalLM",
                {"sliding_window_pattern": "SFSF"},
                100,
                "trtllm_mha",
                "flashinfer",
            ),
            (
                "Exaone4ForCausalLM",
                {"sliding_window_pattern": "SFSF"},
                90,
                "fa3",
                "flashinfer",
            ),
            ("Gemma4ForCausalLM", {}, 100, "trtllm_mha", "flashinfer"),
            ("Gemma4ForCausalLM", {}, 90, "triton", "flashinfer"),
        ]
        for arch, hf_extra, sm, expected, rejected in cases:
            with self.subTest(arch=arch, sm=sm):
                sa, _, _ = _make_server_args(arch, hf_extra=hf_extra, device="cuda")
                view = self._run_cuda_model_hook(sm, sa)
                self.assertEqual(view.attention_backend, expected)

                sa_bad, _, _ = _make_server_args(
                    arch,
                    hf_extra=hf_extra,
                    device="cuda",
                    attention_backend=rejected,
                )
                with self.assertRaises(AssertionError):
                    self._run_cuda_model_hook(sm, sa_bad)

    def test_cuda_dsa_dsv4_and_generic_mha_mla_defaults_unchanged(self):
        cuda_platform = CudaSRTPlatform()
        # DSA on Hopper (SM90): selects dsa, page_size=64, bfloat16 KV.
        sa_dsa, hf_dsa, _ = _make_server_args(
            "DeepseekV32ForCausalLM",
            hf_extra={"index_topk": 2048},
            mc_extra={"attention_arch": AttentionArch.MLA},
            device="cuda",
        )
        with (
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(None),
            override_platform(**_cuda_facts(sm=90)),
            patch.object(platforms_module, "current_platform", cuda_platform),
            patch.object(overrides, "use_aiter", return_value=False),
            patch.object(overrides, "is_gfx95_supported", return_value=False),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.clear()
            self.assertEqual(
                _deepseek_family_overrides(sa_dsa, hf_dsa)["attention_backend"], "dsa"
            )
            self.assertEqual(
                _deepseek_family_overrides(sa_dsa, hf_dsa)["page_size"], 64
            )
            model_hook.handle_model_specific_adjustments(sa_dsa)
        view = model_override_base.resolved_view(sa_dsa)
        self.assertEqual(view.attention_backend, "dsa")
        self.assertEqual(view.page_size, 64)
        self.assertEqual(view.kv_cache_dtype, "bfloat16")

        # DeepSeek-V4 on CUDA still selects dsv4 and fp8_e4m3 KV cache dtype.
        sa_v4, _, _ = _make_server_args(
            "DeepseekV4ForCausalLM",
            hf_extra={"model_type": "deepseek_v4"},
            device="cuda",
        )
        with (
            override_platform(**_cuda_facts(sm=90)),
            patch.object(platforms_module, "current_platform", cuda_platform),
        ):
            model_hook.handle_model_specific_adjustments(sa_v4)
        view_v4 = model_override_base.resolved_view(sa_v4)
        self.assertEqual(view_v4.attention_backend, "dsv4")
        self.assertEqual(view_v4.kv_cache_dtype, "fp8_e4m3")

        # Generic MHA/MLA on SM90 and SM100.
        for sm, use_mla, expected in (
            (100, False, "trtllm_mha"),
            (90, False, "fa3"),
            (100, True, "flashinfer"),
            (90, True, "fa3"),
        ):
            with (
                self.subTest(sm=sm, use_mla=use_mla),
                override_platform(**_cuda_facts(sm=sm)),
                patch.object(platforms_module, "current_platform", cuda_platform),
                patch.object(model_override_base, "is_mps", return_value=False),
            ):
                sa, _, mc = _make_server_args(
                    "LlamaForCausalLM",
                    mc_extra={
                        "attention_arch": AttentionArch.MLA
                        if use_mla
                        else AttentionArch.MHA
                    },
                    device="cuda",
                )
                self.assertEqual(
                    model_override_base.get_default_attn_backend(sa, use_mla, mc),
                    expected,
                )

        # Partial-phase user flags on CUDA keep pre-hook behavior unchanged.
        with (
            self.subTest(cuda_partial="resolve_overrides_empty_and_gemma4_half_split"),
            override_platform(**_cuda_facts(sm=100)),
            patch.object(platforms_module, "current_platform", cuda_platform),
        ):
            sa_g4, hf_g4, _ = _make_server_args(
                "Gemma4ForCausalLM",
                device="cuda",
                decode_attention_backend="triton",
            )
            self.assertEqual(
                model_override_base.resolve_platform_attention_overrides(
                    sa_g4, hf_g4, has_sliding_window=True
                ),
                {},
            )
            self.assertEqual(
                _gemma4_overrides(sa_g4, hf_g4),
                {"attention_backend": "trtllm_mha"},
            )
            sa_llama, _, _ = _make_server_args(
                "LlamaForCausalLM",
                device="cuda",
                decode_attention_backend="triton",
            )
            with patch.object(model_override_base, "is_mps", return_value=False):
                self.assertEqual(
                    overrides._attention_backend_default(
                        model_override_base.resolved_view(sa_llama)
                    ),
                    {"attention_backend": "trtllm_mha"},
                )


if __name__ == "__main__":
    unittest.main()
