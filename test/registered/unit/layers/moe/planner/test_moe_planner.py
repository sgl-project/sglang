# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CPU-only unit tests for the declarative MoE execution, layout, and capacity planner."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    _with_moe_and_layout,
    resolve_model_execution_configs,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
from sglang.srt.layers.moe.planner.budget import (
    DEFAULT_DEEPEP_V2_CAPACITY,
    DEFAULT_MORI_CAPACITY,
    DEFAULT_NIXL_CAPACITY,
    DEFAULT_PPLX_CAPACITY,
    DEFAULT_SYMM_EP_CAPACITY,
    compute_moe_capacity_budget,
    symm_ep_push_slot_bytes,
)
from sglang.srt.layers.moe.planner.facts import (
    MoeForwardPhase,
    MoeLaunch,
    MoeModelFacts,
    MoePlatformFacts,
    ScaleSidecarKind,
    WeightLayoutClass,
)
from sglang.srt.layers.moe.planner.layout import (
    DESTRUCTIVE_WEIGHT_LAYOUTS,
    MOE_CAPABILITY_TABLE,
    can_share_weights_zero_copy,
    resolve_runner_weight_layout,
    validate_regime_layout_compatibility,
)
from sglang.srt.layers.moe.planner.selection import (
    MoeExecutionPlan,
    MoeFinalizeMode,
    MoeRegimeEntry,
    MoeRegimePlan,
    select_moe_execution_plan,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeBackends, MoeRunnerBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _dsv3_fp8_model(*, is_draft: bool = False) -> MoeModelFacts:
    return MoeModelFacts(
        architecture="DeepseekV3ForCausalLM",
        num_experts=256,
        top_k=8,
        hidden_size=7168,
        moe_intermediate_size=2048,
        num_moe_layers=58,
        quantization="fp8",
        fp8_block_shape=(128, 128),
        has_shared_experts=True,
        is_gated=True,
        activation="silu",
        is_draft=is_draft,
    )


def _qwen3_235b_fp8_model() -> MoeModelFacts:
    return MoeModelFacts(
        architecture="Qwen3MoeForCausalLM",
        num_experts=128,
        top_k=8,
        hidden_size=4096,
        moe_intermediate_size=1536,
        num_moe_layers=94,
        quantization="fp8",
        fp8_block_shape=(128, 128),
        has_shared_experts=False,
        is_gated=True,
        activation="silu",
    )


def _sm90_platform(
    *,
    num_sms: int = 78,
    has_deep_gemm: bool = True,
    has_deep_ep: bool = True,
    has_flashinfer: bool = True,
    has_symm_mem: bool = True,
    has_nvls_multicast: bool = True,
    deepgemm_uses_ue8m0: bool = False,
) -> MoePlatformFacts:
    return MoePlatformFacts(
        device_type="cuda",
        sm_version=90,
        num_sms=num_sms,
        has_deep_ep=has_deep_ep,
        has_deep_gemm=has_deep_gemm,
        has_flashinfer=has_flashinfer,
        has_symm_mem=has_symm_mem,
        has_nvls_multicast=has_nvls_multicast,
        deepgemm_uses_ue8m0=deepgemm_uses_ue8m0,
    )


def _entry(
    runner_variant: str,
    layout: WeightLayoutClass,
    phase: MoeForwardPhase = MoeForwardPhase.DECODE,
) -> MoeRegimeEntry:
    return MoeRegimeEntry(
        phase=phase,
        min_tokens=1,
        max_tokens=None,
        runner_variant=runner_variant,
        finalize_mode=MoeFinalizeMode.STANDARD.value,
        weight_layout=layout,
        reason="test",
    )


class TestWeightLayoutCompatibility(CustomTestCase):
    def test_canonical_fp8_b128_zero_copy_group(self):
        sm90 = _sm90_platform(deepgemm_uses_ue8m0=False)
        runners = ("triton", "triton_splitk_fp8", "deep_gemm", "cutlass")
        entries = []
        for runner in runners:
            layout, sidecar = resolve_runner_weight_layout(
                runner, "fp8", sm90, fp8_block_shape=(128, 128)
            )
            self.assertIs(layout, WeightLayoutClass.CANONICAL_FP8_B128_FP32)
            self.assertIs(sidecar, ScaleSidecarKind.NONE)
            entries.append(_entry(runner, layout))

        for layout_a in (e.weight_layout for e in entries):
            for layout_b in (e.weight_layout for e in entries):
                self.assertTrue(can_share_weights_zero_copy(layout_a, layout_b))

        compatible, sidecar, reason = validate_regime_layout_compatibility(entries)
        self.assertTrue(compatible, reason)
        self.assertIs(sidecar, ScaleSidecarKind.NONE)

    def test_scale_sidecar_edges_and_opt_out(self):
        # CANONICAL_FP8_B128_FP32 + DEEPGEMM_FP8_UE8M0 requires UE8M0 scale sidecar.
        self.assertFalse(
            can_share_weights_zero_copy(
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
            )
        )
        pair = (
            _entry("triton", WeightLayoutClass.CANONICAL_FP8_B128_FP32),
            _entry(
                "deep_gemm",
                WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
                MoeForwardPhase.PREFILL,
            ),
        )
        compatible, sidecar, _ = validate_regime_layout_compatibility(pair)
        self.assertTrue(compatible)
        self.assertIs(sidecar, ScaleSidecarKind.UE8M0_SCALES)

        compatible_no_sidecar, sidecar_none, _ = validate_regime_layout_compatibility(
            pair, allow_scale_sidecar=False
        )
        self.assertFalse(compatible_no_sidecar)
        self.assertIs(sidecar_none, ScaleSidecarKind.NONE)

        # Shared canonical weights + runner needing swizzled scales (<1% VRAM).
        fp8_cutlass_pair = (
            _entry("triton", WeightLayoutClass.CANONICAL_FP8_B128_FP32),
            _entry(
                "flashinfer_cutlass",
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                MoeForwardPhase.PREFILL,
            ),
        )
        compatible, sidecar, _ = validate_regime_layout_compatibility(fp8_cutlass_pair)
        self.assertTrue(compatible)
        self.assertIs(sidecar, ScaleSidecarKind.FP8_SWIZZLED_SCALES)

        # Shared canonical NVFP4 + FlashInfer CuTeDSL swizzled scale sidecar.
        nvfp4_pair = (
            _entry("cutlass", WeightLayoutClass.CANONICAL_NVFP4),
            _entry(
                "flashinfer_cutedsl",
                WeightLayoutClass.CANONICAL_NVFP4,
                MoeForwardPhase.PREFILL,
            ),
        )
        compatible, sidecar, _ = validate_regime_layout_compatibility(nvfp4_pair)
        self.assertTrue(compatible)
        self.assertIs(sidecar, ScaleSidecarKind.FP8_SWIZZLED_SCALES)

        # Shared canonical MXFP4 + FlashInfer MXFP4 UE8M0 scale sidecar.
        mxfp4_pair = (
            _entry("triton", WeightLayoutClass.CANONICAL_MXFP4),
            _entry(
                "flashinfer_mxfp4",
                WeightLayoutClass.CANONICAL_MXFP4,
                MoeForwardPhase.PREFILL,
            ),
        )
        compatible, sidecar, _ = validate_regime_layout_compatibility(mxfp4_pair)
        self.assertTrue(compatible)
        self.assertIs(sidecar, ScaleSidecarKind.UE8M0_SCALES)

    def test_every_destructive_repack_pair_is_rejected(self):
        destructive_cases = (
            ("marlin", WeightLayoutClass.MARLIN_TILE),
            ("flashinfer_trtllm", WeightLayoutClass.FLASHINFER_TRTLLM_SHUFFLED),
            ("mega_moe_sm90", WeightLayoutClass.MEGA_MOE_SM90_INTERLEAVED),
            ("aiter", WeightLayoutClass.AITER_SHUFFLED),
        )
        canonical_layouts = (
            WeightLayoutClass.CANONICAL_BF16,
            WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            WeightLayoutClass.CANONICAL_FP8_PER_TENSOR,
            WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
            WeightLayoutClass.CANONICAL_MXFP4,
            WeightLayoutClass.CANONICAL_NVFP4,
        )

        self.assertEqual(
            DESTRUCTIVE_WEIGHT_LAYOUTS, {layout for _, layout in destructive_cases}
        )

        for runner, bad_layout in destructive_cases:
            for canonical in canonical_layouts:
                with self.subTest(runner=runner, canonical=canonical.value):
                    self.assertFalse(can_share_weights_zero_copy(bad_layout, canonical))
                    compatible, sidecar, reason = validate_regime_layout_compatibility(
                        (
                            _entry(runner, bad_layout),
                            _entry("triton", canonical, MoeForwardPhase.PREFILL),
                        )
                    )
                    self.assertFalse(compatible)
                    self.assertIs(sidecar, ScaleSidecarKind.NONE)
                    self.assertIn("destructive", reason)

        # Two distinct destructive repacks are also rejected.
        compatible, _, _ = validate_regime_layout_compatibility(
            (
                _entry("marlin", WeightLayoutClass.MARLIN_TILE),
                _entry(
                    "flashinfer_trtllm",
                    WeightLayoutClass.FLASHINFER_TRTLLM_SHUFFLED,
                    MoeForwardPhase.PREFILL,
                ),
            )
        )
        self.assertFalse(compatible)

    def test_unrelated_canonical_layouts_rejected(self):
        for layout_a, layout_b in (
            (
                WeightLayoutClass.CANONICAL_BF16,
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            ),
            (WeightLayoutClass.CANONICAL_MXFP4, WeightLayoutClass.CANONICAL_NVFP4),
            (
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                WeightLayoutClass.CANONICAL_FP8_PER_TENSOR,
            ),
            (
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                WeightLayoutClass.CANONICAL_MXFP4,
            ),
        ):
            with self.subTest(a=layout_a.value, b=layout_b.value):
                compatible, _, _ = validate_regime_layout_compatibility(
                    (layout_a, layout_b)
                )
                self.assertFalse(compatible)

    def test_capability_table_declares_core_runners(self):
        expected = {
            "triton",
            "triton_splitk_fp8",
            "deep_gemm",
            "cutlass",
            "flashinfer_trtllm",
            "flashinfer_cutlass",
            "flashinfer_cutedsl",
            "flashinfer_mxfp4",
            "marlin",
            "aiter",
            "mega_moe_sm90",
            "torch",
        }
        self.assertTrue(expected.issubset(MOE_CAPABILITY_TABLE.keys()))


class TestCrossArchitectureExecutionSolver(CustomTestCase):
    def test_sm90_fp8_tp4_multi_regime_and_push_plane(self):
        model = _dsv3_fp8_model()
        launch = MoeLaunch(
            runner_backend="auto",
            a2a_backend="none",
            tp_size=4,
            ep_size=1,
            moe_tp_size=4,
            attn_dp_enabled=False,
            enable_tbo=False,
            enable_sbo=False,
            enable_splitk_fp8=True,
        )
        plan = select_moe_execution_plan(launch, model, _sm90_platform(num_sms=78))
        self.assertTrue(plan.is_valid, plan.diagnostics)
        self.assertIs(
            plan.regime_plan.canonical_layout, WeightLayoutClass.CANONICAL_FP8_B128_FP32
        )
        self.assertIs(plan.regime_plan.scale_sidecar, ScaleSidecarKind.NONE)

        # Low-M decode & verify select Split-K FP8 + push-plane TopKSum.
        for tokens in (0, 1, 4, 8):
            dec = plan.regime_plan.resolve(MoeForwardPhase.DECODE, tokens)
            ver = plan.regime_plan.resolve(MoeForwardPhase.VERIFY, tokens)
            self.assertEqual(dec.runner_variant, "triton_splitk_fp8")
            self.assertEqual(
                dec.finalize_mode, MoeFinalizeMode.PUSH_PLANE_TOPK_SUM.value
            )
            self.assertEqual(ver.runner_variant, "triton_splitk_fp8")
            self.assertEqual(
                ver.finalize_mode, MoeFinalizeMode.PUSH_PLANE_TOPK_SUM.value
            )

        # High-M decode & verify switch cleanly to standard Triton.
        for tokens in (9, 16, 128):
            dec = plan.regime_plan.resolve(MoeForwardPhase.DECODE, tokens)
            self.assertEqual(dec.runner_variant, "triton")
            self.assertEqual(
                dec.finalize_mode, MoeFinalizeMode.PUSH_PLANE_TOPK_SUM.value
            )

        # Prefill shares CANONICAL_FP8_B128_FP32 zero-copy with SM90 DeepGEMM.
        prefill = plan.regime_plan.resolve(MoeForwardPhase.PREFILL, 4096)
        self.assertEqual(prefill.runner_variant, "deep_gemm")
        self.assertIs(prefill.weight_layout, WeightLayoutClass.CANONICAL_FP8_B128_FP32)
        self.assertEqual(prefill.finalize_mode, MoeFinalizeMode.STANDARD.value)

        # Frozen structs reject mutation.
        with self.assertRaises(AttributeError):
            plan.is_valid = False  # type: ignore[misc]

    def test_per_tensor_fp8_never_selects_block128_splitk_or_deep_gemm(self):
        per_tensor_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"],
                n_routed_experts=256,
                num_experts_per_tok=8,
                hidden_size=7168,
                moe_intermediate_size=2048,
                num_hidden_layers=61,
                first_k_dense_replace=3,
                quantization_config={"quant_method": "fp8"},
            ),
            quantization="fp8",
        )
        per_tensor_model = MoeModelFacts.from_model_config(per_tensor_cfg)
        self.assertIsNotNone(per_tensor_model)
        self.assertIsNone(per_tensor_model.fp8_block_shape)

        sm90 = _sm90_platform(num_sms=78)
        layout_pt, sidecar_pt = resolve_runner_weight_layout(
            "triton", "fp8", sm90, fp8_block_shape=None
        )
        self.assertIs(layout_pt, WeightLayoutClass.CANONICAL_FP8_PER_TENSOR)
        self.assertIs(sidecar_pt, ScaleSidecarKind.NONE)

        layout_other, _ = resolve_runner_weight_layout(
            "triton", "fp8", sm90, fp8_block_shape=(64, 64)
        )
        self.assertIs(layout_other, WeightLayoutClass.OTHER)

        launch = MoeLaunch(
            runner_backend="auto",
            a2a_backend="none",
            tp_size=4,
            ep_size=1,
            moe_tp_size=4,
            enable_splitk_fp8=True,
        )
        plan_sm90 = select_moe_execution_plan(launch, per_tensor_model, sm90)
        self.assertTrue(plan_sm90.is_valid, plan_sm90.diagnostics)
        self.assertIs(
            plan_sm90.regime_plan.canonical_layout,
            WeightLayoutClass.CANONICAL_FP8_PER_TENSOR,
        )
        self.assertEqual(
            plan_sm90.regime_plan.resolve(MoeForwardPhase.DECODE, 1).runner_variant,
            "triton",
        )
        self.assertEqual(
            plan_sm90.regime_plan.resolve(MoeForwardPhase.VERIFY, 4).runner_variant,
            "triton",
        )
        self.assertEqual(
            plan_sm90.regime_plan.resolve(MoeForwardPhase.PREFILL, 2048).runner_variant,
            "triton",
        )

        # SM100 auto-selection must also keep Triton (not block-128 DeepGEMM).
        sm100 = MoePlatformFacts(
            device_type="cuda",
            sm_version=100,
            num_sms=148,
            has_deep_gemm=True,
            deepgemm_uses_ue8m0=True,
        )
        plan_sm100 = select_moe_execution_plan(launch, per_tensor_model, sm100)
        self.assertTrue(plan_sm100.is_valid, plan_sm100.diagnostics)
        self.assertEqual(
            plan_sm100.regime_plan.resolve(MoeForwardPhase.DECODE, 1).runner_variant,
            "triton",
        )
        self.assertIs(
            plan_sm100.regime_plan.canonical_layout,
            WeightLayoutClass.CANONICAL_FP8_PER_TENSOR,
        )

        # Explicit triton_splitk_fp8 on per-tensor FP8 must be rejected.
        bad_splitk = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="triton_splitk_fp8",
                tp_size=4,
                ep_size=1,
                moe_tp_size=4,
            ),
            per_tensor_model,
            sm90,
        )
        self.assertFalse(bad_splitk.is_valid)
        self.assertTrue(any("block-128" in d for d in bad_splitk.diagnostics))

    def test_push_plane_finalize_guards_symm_mem_ep_and_paged_experts(self):
        model = _dsv3_fp8_model()
        base_launch = MoeLaunch(
            runner_backend="auto",
            a2a_backend="none",
            tp_size=4,
            ep_size=1,
            moe_tp_size=4,
        )
        # Missing symmetric memory disables push-plane finalize.
        no_symm_plan = select_moe_execution_plan(
            base_launch, model, _sm90_platform(has_symm_mem=False)
        )
        self.assertEqual(
            no_symm_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).finalize_mode,
            MoeFinalizeMode.STANDARD.value,
        )

        # ep_size > 1 disables push-plane TP finalize.
        ep_plan = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="auto",
                a2a_backend="none",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
            ),
            model,
            _sm90_platform(has_symm_mem=True),
        )
        self.assertEqual(
            ep_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).finalize_mode,
            MoeFinalizeMode.STANDARD.value,
        )

        # paged_experts_enabled disables push-plane finalize even on TP4 EP1.
        paged_tp4 = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="auto",
                a2a_backend="none",
                tp_size=4,
                ep_size=1,
                moe_tp_size=4,
                paged_experts_enabled=True,
            ),
            model,
            _sm90_platform(has_symm_mem=True),
        )
        self.assertTrue(paged_tp4.is_valid, paged_tp4.diagnostics)
        self.assertEqual(
            paged_tp4.regime_plan.resolve(MoeForwardPhase.DECODE, 1).finalize_mode,
            MoeFinalizeMode.STANDARD.value,
        )

    def test_sm90_wide_n_ep4_skips_splitk_and_uses_triton(self):
        # DSV3 EP4 has local intermediate 2048 (K=7168 < 4 * 2048), so Split-K is off.
        model = _dsv3_fp8_model()
        launch = MoeLaunch(
            runner_backend="triton",
            a2a_backend="none",
            tp_size=4,
            ep_size=4,
            moe_tp_size=1,
            chunked_prefill_size=512,
        )
        plan = select_moe_execution_plan(launch, model, _sm90_platform())
        self.assertTrue(plan.is_valid, plan.diagnostics)
        self.assertEqual(
            plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).runner_variant,
            "triton",
        )
        self.assertEqual(
            plan.regime_plan.resolve(MoeForwardPhase.PREFILL, 512).runner_variant,
            "triton",
        )

    def test_deterministic_and_paged_experts_disable_splitk_and_push_plane(self):
        model = _qwen3_235b_fp8_model()
        platform = _sm90_platform(num_sms=132)

        det_plan = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="auto",
                tp_size=4,
                moe_tp_size=4,
                deterministic_inference=True,
            ),
            model,
            platform,
        )
        self.assertTrue(det_plan.is_valid, det_plan.diagnostics)
        dec = det_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1)
        self.assertEqual(dec.runner_variant, "triton")
        self.assertEqual(dec.finalize_mode, MoeFinalizeMode.STANDARD.value)

        paged_plan = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="auto",
                tp_size=1,
                ep_size=1,
                moe_tp_size=1,
                paged_experts_enabled=True,
            ),
            model,
            platform,
        )
        self.assertTrue(paged_plan.is_valid, paged_plan.diagnostics)
        self.assertEqual(
            paged_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).runner_variant,
            "triton",
        )
        self.assertEqual(
            paged_plan.regime_plan.resolve(
                MoeForwardPhase.PREFILL, 2048
            ).runner_variant,
            "triton",
        )

        # Explicit non-deterministic runner under deterministic mode is rejected.
        bad_det = select_moe_execution_plan(
            MoeLaunch(
                runner_backend="triton_splitk_fp8",
                tp_size=4,
                moe_tp_size=4,
                deterministic_inference=True,
            ),
            model,
            platform,
        )
        self.assertFalse(bad_det.is_valid)

    def test_cross_architecture_matrix(self):
        fp8_model = _qwen3_235b_fp8_model()
        bf16_model = MoeModelFacts(
            architecture="Qwen3MoeForCausalLM",
            num_experts=64,
            top_k=8,
            hidden_size=4096,
            moe_intermediate_size=1536,
            quantization=None,
        )
        cases = (
            (
                "sm80_a100",
                MoePlatformFacts(device_type="cuda", sm_version=80, num_sms=108),
                fp8_model,
                "triton",
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            ),
            (
                "sm89_l4",
                MoePlatformFacts(device_type="cuda", sm_version=89, num_sms=58),
                fp8_model,
                "triton",
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            ),
            (
                "sm90_h100",
                _sm90_platform(num_sms=132),
                fp8_model,
                "triton_splitk_fp8",
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            ),
            (
                "sm100_b200",
                MoePlatformFacts(
                    device_type="cuda",
                    sm_version=100,
                    num_sms=148,
                    has_deep_gemm=True,
                    has_flashinfer=True,
                    deepgemm_uses_ue8m0=True,
                ),
                fp8_model,
                "deep_gemm",
                WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
            ),
            (
                "sm120",
                MoePlatformFacts(
                    device_type="cuda",
                    sm_version=120,
                    num_sms=170,
                    has_deep_gemm=True,
                    deepgemm_uses_ue8m0=True,
                ),
                fp8_model,
                "deep_gemm",
                WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
            ),
            (
                "hip_aiter",
                MoePlatformFacts(device_type="hip", has_aiter=True),
                fp8_model,
                "aiter",
                WeightLayoutClass.AITER_SHUFFLED,
            ),
            (
                "hip_triton",
                MoePlatformFacts(device_type="hip", has_aiter=False),
                fp8_model,
                "triton",
                WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            ),
            (
                "npu_ascend",
                MoePlatformFacts(device_type="npu"),
                bf16_model,
                "ascend",
                WeightLayoutClass.CANONICAL_BF16,
            ),
            (
                "xpu_intel",
                MoePlatformFacts(device_type="xpu"),
                bf16_model,
                "intel_xpu",
                WeightLayoutClass.CANONICAL_BF16,
            ),
            (
                "cpu",
                MoePlatformFacts(device_type="cpu"),
                bf16_model,
                "torch",
                WeightLayoutClass.CANONICAL_BF16,
            ),
            (
                "mlx",
                MoePlatformFacts(device_type="mlx"),
                bf16_model,
                "torch",
                WeightLayoutClass.CANONICAL_BF16,
            ),
        )
        launch = MoeLaunch(runner_backend="auto", tp_size=4, moe_tp_size=4)
        for name, platform, model, expected_decode, expected_layout in cases:
            with self.subTest(platform=name):
                plan = select_moe_execution_plan(launch, model, platform)
                self.assertTrue(plan.is_valid, f"{name}: {plan.diagnostics}")
                self.assertEqual(
                    plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).runner_variant,
                    expected_decode,
                )
                self.assertIs(plan.regime_plan.canonical_layout, expected_layout)

    def test_target_vs_draft_resolution_and_invalid_combinations(self):
        sm90 = _sm90_platform()
        target_plan = select_moe_execution_plan(
            MoeLaunch(tp_size=4, moe_tp_size=4),
            _dsv3_fp8_model(is_draft=False),
            sm90,
        )
        draft_plan = select_moe_execution_plan(
            MoeLaunch(tp_size=4, moe_tp_size=4),
            _dsv3_fp8_model(is_draft=True),
            sm90,
        )
        self.assertEqual(
            target_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).finalize_mode,
            MoeFinalizeMode.PUSH_PLANE_TOPK_SUM.value,
        )
        self.assertEqual(
            draft_plan.regime_plan.resolve(MoeForwardPhase.DECODE, 1).finalize_mode,
            MoeFinalizeMode.STANDARD.value,
        )

        # Invalid combinations caught cleanly with actionable diagnostics.
        invalid_cases = (
            (
                "trtllm_on_sm90",
                MoeLaunch(runner_backend="flashinfer_trtllm"),
                _dsv3_fp8_model(),
                sm90,
            ),
            (
                "mega_moe_sm90_on_sm100",
                MoeLaunch(runner_backend="mega_moe_sm90"),
                _dsv3_fp8_model(),
                MoePlatformFacts(
                    device_type="cuda", sm_version=100, has_deep_gemm=True
                ),
            ),
            (
                "aiter_on_cuda",
                MoeLaunch(runner_backend="aiter"),
                _dsv3_fp8_model(),
                sm90,
            ),
            (
                "sbo_on_sm90",
                MoeLaunch(enable_sbo=True),
                _dsv3_fp8_model(),
                sm90,
            ),
            (
                "cutlass_fp8_ep_gt_1",
                MoeLaunch(
                    runner_backend="cutlass", tp_size=4, ep_size=4, moe_tp_size=1
                ),
                _dsv3_fp8_model(),
                sm90,
            ),
            (
                "deepep_v2_on_draft",
                MoeLaunch(
                    runner_backend="deep_gemm",
                    a2a_backend="deepep_v2",
                    tp_size=4,
                    ep_size=4,
                    configured_max_dispatch_tokens_per_rank=4096,
                ),
                _dsv3_fp8_model(is_draft=True),
                sm90,
            ),
            (
                "paged_experts_with_ep",
                MoeLaunch(
                    runner_backend="triton",
                    tp_size=4,
                    ep_size=4,
                    paged_experts_enabled=True,
                ),
                _dsv3_fp8_model(),
                sm90,
            ),
        )
        for name, launch, model, platform in invalid_cases:
            with self.subTest(case=name):
                plan = select_moe_execution_plan(launch, model, platform)
                self.assertFalse(plan.is_valid, f"expected invalid for {name}")
                self.assertTrue(len(plan.diagnostics) > 0)

    def test_model_facts_extractors_and_executor_context_interop(self):
        dense_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"], hidden_size=4096
            ),
            hf_text_config=SimpleNamespace(hidden_size=4096, intermediate_size=11008),
            quantization=None,
        )
        self.assertIsNone(MoeModelFacts.from_model_config(dense_cfg))

        moe_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"],
                n_routed_experts=256,
                num_experts_per_tok=8,
                hidden_size=7168,
                moe_intermediate_size=2048,
                num_hidden_layers=61,
                first_k_dense_replace=3,
                n_shared_experts=1,
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            ),
            quantization="fp8",
        )
        facts = MoeModelFacts.from_model_config(moe_cfg)
        self.assertIsNotNone(facts)
        self.assertEqual(facts.architecture, "DeepseekV3ForCausalLM")
        self.assertEqual(facts.num_experts, 256)
        self.assertEqual(facts.num_moe_layers, 58)
        self.assertEqual(facts.fp8_block_shape, (128, 128))
        self.assertTrue(facts.has_shared_experts)
        self.assertEqual(facts.num_redundant_experts, 0)

        facts_explicit_red = MoeModelFacts.from_model_config(
            moe_cfg, num_redundant_experts=16
        )
        self.assertIsNotNone(facts_explicit_red)
        self.assertEqual(facts_explicit_red.num_redundant_experts, 16)

        fake_ctx_red = SimpleNamespace(
            is_config_namespace_published=lambda ns: ns == "exec"
        )
        fake_exec_red = SimpleNamespace(
            moe=SimpleNamespace(ep_num_redundant_experts=32)
        )
        with (
            mock.patch(
                "sglang.srt.runtime_context.get_context", return_value=fake_ctx_red
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_exec", return_value=fake_exec_red
            ),
        ):
            facts_pub_red = MoeModelFacts.from_model_config(moe_cfg)
        self.assertIsNotNone(facts_pub_red)
        self.assertEqual(facts_pub_red.num_redundant_experts, 32)

        exec_ctx = MoeExpertExecutorContext(
            model_family="gemma4",
            layer_id=3,
            num_experts=128,
            num_redundant_experts=4,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            activation="gelu",
            reduce_results=True,
            quant_config=None,
            prefix="model.layers.3.moe.experts",
            tp_size=4,
            moe_tp_size=1,
            moe_ep_size=4,
        )
        from_ctx = MoeModelFacts.from_expert_executor_context(exec_ctx)
        self.assertEqual(from_ctx.architecture, "gemma4")
        self.assertEqual(from_ctx.num_experts, 128)
        self.assertEqual(from_ctx.num_redundant_experts, 4)
        self.assertEqual(from_ctx.activation, "gelu")


class TestUnifiedCapacityBudget(CustomTestCase):
    def test_standard_dp_ep8_allgather_explosion_vs_symm_ep_and_deepep_v2(self):
        # Issue #59528 scenario: DP8+EP8 prefill graph AllGather OOM under StandardDispatcher.
        model = _dsv3_fp8_model()
        sm90 = _sm90_platform()

        std_dp8_budget = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="none",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=8,
                chunked_prefill_size=4096,
                prefill_cuda_graph_max_bs=4096,
                cuda_graph_max_bs=128,
            ),
            model,
            sm90,
        )
        self.assertEqual(std_dp8_budget.errors, ())
        self.assertEqual(std_dp8_budget.runner_input_rows, 8 * 4096)
        self.assertTrue(
            any("O(attn_dp)" in w for w in std_dp8_budget.warnings),
            std_dp8_budget.warnings,
        )
        self.assertGreater(std_dp8_budget.estimated_total_moe_workspace_bytes, 1 << 30)

        # Non-DP StandardDispatcher does NOT AllGather across EP (no phantom 8x).
        std_nondp_budget = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="none",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=False,
                chunked_prefill_size=4096,
                cuda_graph_max_bs=128,
            ),
            model,
            sm90,
        )
        self.assertEqual(std_nondp_budget.runner_input_rows, 4096)
        self.assertEqual(std_nondp_budget.active_dispatch_buffer_bytes, 0)

        # SymmEP with EP=8, M=512/rank (4096 uncompressed rows passed to Triton):
        # must account for the full [EP*M, K, H] intermediate_cache3 (448 MiB) +
        # intermediate_cache2 + FP8 temp quant + TMA padding + output buffer,
        # NOT the old 104 MiB compressed-token underestimate.
        symm_budget = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                runner_backend="triton",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                chunked_prefill_size=4096,
                prefill_cuda_graph_max_bs=4096,
                cuda_graph_max_bs=128,
            ),
            model,
            sm90,
        )
        self.assertEqual(symm_budget.errors, ())
        self.assertEqual(symm_budget.warnings, ())
        self.assertEqual(symm_budget.max_dispatch_tokens_per_rank, 512)
        self.assertEqual(symm_budget.runner_input_rows, 8 * 512)
        self.assertEqual(symm_budget.comm_chunks_per_dispatch, 2)
        # Single Triton intermediate_cache3 = 4096 * 8 * 7168 * 2 = 448 MiB.
        cache3_only = 4096 * 8 * 7168 * 2
        self.assertGreater(
            symm_budget.estimated_activation_workspace_bytes, cache3_only
        )
        self.assertGreater(
            symm_budget.estimated_peak_workspace_upper_bound_bytes,
            symm_budget.estimated_total_moe_workspace_bytes,
        )

        # Resident SymmEP communication slab is allocated at init for cap=256 and
        # stays CONSTANT across M=1, 32, 128, 256, 512, 2048!
        expected_slab_ep4 = (
            2
            * 4
            * symm_ep_push_slot_bytes(
                DEFAULT_SYMM_EP_CAPACITY,
                model.hidden_size,
                model.top_k,
                model.dtype_bytes,
            )
        )
        for m_rank in (1, 32, 128, 256, 512, 2048):
            b = compute_moe_capacity_budget(
                MoeLaunch(
                    a2a_backend="symm_ep",
                    runner_backend="triton",
                    tp_size=4,
                    ep_size=4,
                    moe_tp_size=1,
                    attn_dp_enabled=True,
                    attn_dp_size=4,
                    chunked_prefill_size=m_rank,
                    enable_cuda_graph=False,
                ),
                model,
                sm90,
            )
            self.assertEqual(b.resident_comm_slab_bytes, expected_slab_ep4)
            self.assertEqual(b.runner_input_rows, 4 * m_rank)

        # SymmEP dispatch buffer aligns with PR #59594:
        # 2 * ep * symm_ep_push_slot_bytes(cap=256) + [ep * M, H] recv buffer.
        expected_slab_ep8 = (
            2
            * 8
            * symm_ep_push_slot_bytes(
                DEFAULT_SYMM_EP_CAPACITY,
                model.hidden_size,
                model.top_k,
                model.dtype_bytes,
            )
        )
        expected_recv_ep8 = (8 * 512) * (
            model.hidden_size * (1 + model.dtype_bytes)
            + (model.hidden_size // 128) * 4
            + model.top_k * 8
            + 1
        )
        self.assertEqual(
            symm_budget.estimated_dispatch_buffer_bytes,
            expected_slab_ep8 + expected_recv_ep8,
        )

        # SymmEP dispatch buffer scales O(ep_size) for fixed per-rank token load.
        symm_ep4 = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=4,
                chunked_prefill_size=512,
                cuda_graph_max_bs=64,
            ),
            model,
            sm90,
        )
        symm_ep8 = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=8,
                chunked_prefill_size=512,
                cuda_graph_max_bs=64,
            ),
            model,
            sm90,
        )
        self.assertEqual(
            symm_ep8.estimated_dispatch_buffer_bytes,
            2 * symm_ep4.estimated_dispatch_buffer_bytes,
        )

        # When chunked (M > 256), the resident slab stays bounded at cap=256 while
        # only the active [ep * M, H] recv buffer grows linearly with M.
        symm_ep8_m256 = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=8,
                chunked_prefill_size=256,
                cuda_graph_max_bs=64,
            ),
            model,
            sm90,
        )
        symm_ep8_m1024 = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=8,
                chunked_prefill_size=1024,
                cuda_graph_max_bs=64,
            ),
            model,
            sm90,
        )
        delta_256_to_512 = (
            symm_ep8.estimated_dispatch_buffer_bytes
            - symm_ep8_m256.estimated_dispatch_buffer_bytes
        )
        delta_512_to_1024 = (
            symm_ep8_m1024.estimated_dispatch_buffer_bytes
            - symm_ep8.estimated_dispatch_buffer_bytes
        )
        self.assertEqual(delta_512_to_1024, 2 * delta_256_to_512)

        # Transparent decode chunking: decode_tokens=512 > configured=256 must NOT
        # error (matches SymmEPDispatcher chunking); emits a chunking warning instead.
        symm_decode_chunked = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
                cuda_graph_max_bs=512,
                configured_max_dispatch_tokens_per_rank=256,
                disaggregation_mode="decode",
            ),
            model,
            sm90,
        )
        self.assertEqual(symm_decode_chunked.errors, ())
        self.assertEqual(symm_decode_chunked.comm_chunks_per_dispatch, 2)
        self.assertTrue(
            any(
                "512" in w and "256" in w and "2 static epochs" in w
                for w in symm_decode_chunked.warnings
            ),
            symm_decode_chunked.warnings,
        )

        # Invalid capacity <= 0 still produces a hard error.
        symm_bad_cap = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
                configured_max_dispatch_tokens_per_rank=0,
                disaggregation_mode="decode",
            ),
            model,
            sm90,
        )
        self.assertTrue(any("must be > 0" in e for e in symm_bad_cap.errors))

        # DeepGEMM compact vs Triton activation estimates differ and track CUDA graph capture.
        dg_eager = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                runner_backend="deep_gemm",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=4,
                chunked_prefill_size=256,
                enable_cuda_graph=False,
            ),
            model,
            sm90,
        )
        dg_graph = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="symm_ep",
                runner_backend="deep_gemm",
                tp_size=4,
                ep_size=4,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=4,
                chunked_prefill_size=256,
                enable_cuda_graph=True,
                cuda_graph_max_bs=256,
            ),
            model,
            sm90,
        )
        self.assertGreater(
            dg_graph.estimated_activation_workspace_bytes,
            dg_eager.estimated_activation_workspace_bytes,
        )

        # DeepEP v2 (which truly compresses received tokens) saves O(EP) activation
        # workspace vs StandardDispatcher DP8 AllGather.
        deepep_v2_budget = compute_moe_capacity_budget(
            MoeLaunch(
                runner_backend="deep_gemm",
                a2a_backend="deepep_v2",
                tp_size=8,
                ep_size=8,
                moe_tp_size=1,
                attn_dp_enabled=True,
                attn_dp_size=8,
                chunked_prefill_size=4096,
                configured_max_dispatch_tokens_per_rank=4096,
            ),
            model,
            sm90,
        )
        self.assertEqual(deepep_v2_budget.errors, ())
        self.assertEqual(deepep_v2_budget.max_prefill_tokens_per_rank, 4096)
        self.assertLess(
            deepep_v2_budget.estimated_activation_workspace_bytes * 4,
            std_dp8_budget.estimated_activation_workspace_bytes,
        )
        self.assertLess(
            deepep_v2_budget.estimated_total_moe_workspace_bytes * 3,
            std_dp8_budget.estimated_total_moe_workspace_bytes,
        )

    def test_deepep_v2_low_default_and_nixl_flashinfer_mori_pplx_budgets(self):
        model = _dsv3_fp8_model()
        sm90 = _sm90_platform()

        # Issue #59522: DeepEP v2 default 128 exceeded by prefill chunk.
        deepep_v2_low = compute_moe_capacity_budget(
            MoeLaunch(
                runner_backend="deep_gemm",
                a2a_backend="deepep_v2",
                tp_size=8,
                ep_size=8,
                chunked_prefill_size=4096,
            ),
            model,
            sm90,
        )
        self.assertTrue(
            any(str(DEFAULT_DEEPEP_V2_CAPACITY) in e for e in deepep_v2_low.errors)
        )
        self.assertTrue(len(deepep_v2_low.warnings) > 0)

        # Issue #56481: NIXL low-latency decode/warmup batch > 128 caught upfront.
        nixl_overflow = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="nixl",
                tp_size=8,
                ep_size=8,
                cuda_graph_max_bs=256,
                disaggregation_mode="decode",
            ),
            model,
            sm90,
        )
        self.assertTrue(
            any(
                "SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK" in e
                and str(DEFAULT_NIXL_CAPACITY) in e
                for e in nixl_overflow.errors
            )
        )

        # FlashInfer A2A requires chunked prefill and honors capacity ceiling.
        fi_no_chunk = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="flashinfer_nvlink_one_sided",
                tp_size=8,
                ep_size=8,
                chunked_prefill_size=-1,
            ),
            model,
            sm90,
        )
        self.assertTrue(any("chunked prefill" in e for e in fi_no_chunk.errors))

        fi_overflow = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="flashinfer_nvlink_one_sided",
                tp_size=8,
                ep_size=8,
                chunked_prefill_size=2048,
                cuda_graph_max_bs=512,
                configured_max_dispatch_tokens_per_rank=1024,
            ),
            model,
            sm90,
        )
        self.assertTrue(any("required=2048" in e for e in fi_overflow.errors))

        # MoRI default 4096 exceeded.
        mori_overflow = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="mori",
                tp_size=8,
                ep_size=8,
                chunked_prefill_size=DEFAULT_MORI_CAPACITY + 512,
            ),
            model,
            sm90,
        )
        self.assertTrue(
            any(
                "SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK" in e
                for e in mori_overflow.errors
            )
        )

        # PPLX default 128 exceeded and attn_dp_size < 2 rejected.
        pplx_bad = compute_moe_capacity_budget(
            MoeLaunch(
                a2a_backend="pplx",
                tp_size=8,
                ep_size=8,
                attn_dp_enabled=False,
                attn_dp_size=1,
                chunked_prefill_size=DEFAULT_PPLX_CAPACITY + 64,
            ),
            model,
            sm90,
        )
        self.assertEqual(len(pplx_bad.errors), 2)


class TestModelExecutionShadowIntegration(CustomTestCase):
    def test_dense_model_gets_none_and_moe_model_gets_frozen_shadow_plan(self):
        target_backends = MoeBackends(
            runner_backend=MoeRunnerBackend.AUTO,
            a2a_backend=MoeA2ABackend.NONE,
            is_draft=False,
        )
        draft_backends = MoeBackends(
            runner_backend=MoeRunnerBackend.TRITON,
            runner_backend_explicit=True,
            a2a_backend=MoeA2ABackend.NONE,
            is_draft=True,
        )
        expected_shared = SharedExpertsConfig(num_fused_shared_experts=1)
        sm90 = _sm90_platform()

        dense_model_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"], hidden_size=4096
            ),
            hf_text_config=SimpleNamespace(hidden_size=4096, intermediate_size=11008),
            quantization=None,
        )
        moe_model_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"],
                n_routed_experts=256,
                num_experts_per_tok=8,
                hidden_size=7168,
                moe_intermediate_size=2048,
                num_hidden_layers=61,
                first_k_dense_replace=3,
                n_shared_experts=1,
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            ),
            quantization="fp8",
        )

        with (
            mock.patch(
                "sglang.srt.configs.model_execution.build_moe_backends",
                side_effect=lambda role: (
                    target_backends if role is ModelRole.TARGET else draft_backends
                ),
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.resolve_role_shared_experts",
                return_value=expected_shared,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.MoeLaunch.from_published",
                side_effect=lambda *, moe_backends=None: MoeLaunch(
                    runner_backend=moe_backends.runner_backend.value
                    if moe_backends
                    else "auto",
                    a2a_backend=moe_backends.a2a_backend.value
                    if moe_backends
                    else "none",
                    tp_size=4,
                    ep_size=1,
                    moe_tp_size=4,
                ),
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.MoePlatformFacts.probe",
                return_value=sm90,
            ),
        ):
            dense_entry = _with_moe_and_layout(
                ModelRole.TARGET, dense_model_cfg, ModelExecutionConfig()
            )
            self.assertIsNone(dense_entry.moe_plan)
            self.assertEqual(dense_entry.moe_backends, target_backends)
            self.assertEqual(dense_entry.shared_experts, expected_shared)

            target_entry = _with_moe_and_layout(
                ModelRole.TARGET, moe_model_cfg, ModelExecutionConfig()
            )
            draft_entry = _with_moe_and_layout(
                ModelRole.DRAFT, moe_model_cfg, ModelExecutionConfig()
            )

        self.assertIsInstance(target_entry.moe_plan, MoeExecutionPlan)
        self.assertIsInstance(draft_entry.moe_plan, MoeExecutionPlan)
        self.assertEqual(target_entry.moe_backends, target_backends)
        self.assertEqual(target_entry.shared_experts, expected_shared)
        self.assertEqual(draft_entry.moe_backends, draft_backends)
        self.assertEqual(draft_entry.shared_experts, expected_shared)
        self.assertFalse(target_entry.moe_plan.model_facts.is_draft)
        self.assertTrue(draft_entry.moe_plan.model_facts.is_draft)
        self.assertEqual(
            target_entry.moe_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 1
            ).runner_variant,
            "triton_splitk_fp8",
        )
        self.assertEqual(
            draft_entry.moe_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 1
            ).finalize_mode,
            MoeFinalizeMode.STANDARD.value,
        )

    def test_shadow_mode_auto_resolved_triton_preserves_auto_and_sm90_multi_regime(
        self,
    ):
        # Real shadow mode: build_moe_backends resolves CLI "auto" to TRITON
        # with runner_backend_explicit=False. The planner must still run
        # _resolve_auto_base_runner() and SM90 multi-regime prefill upgrade.
        auto_resolved = MoeBackends(
            runner_backend=MoeRunnerBackend.TRITON,
            runner_backend_explicit=False,
            a2a_backend=MoeA2ABackend.NONE,
            is_draft=False,
        )
        explicit_triton = MoeBackends(
            runner_backend=MoeRunnerBackend.TRITON,
            runner_backend_explicit=True,
            a2a_backend=MoeA2ABackend.NONE,
            is_draft=False,
        )
        model = _dsv3_fp8_model()
        launch = MoeLaunch(
            runner_backend="triton",
            a2a_backend="none",
            tp_size=4,
            ep_size=1,
            moe_tp_size=4,
        )
        sm90 = _sm90_platform(num_sms=78)

        # Direct select_moe_execution_plan: SM90 upgrades prefill to deep_gemm.
        sm90_auto_plan = select_moe_execution_plan(
            launch, model, sm90, resolved_backends=auto_resolved
        )
        self.assertTrue(sm90_auto_plan.is_valid, sm90_auto_plan.diagnostics)
        self.assertEqual(
            sm90_auto_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 1
            ).runner_variant,
            "triton_splitk_fp8",
        )
        self.assertEqual(
            sm90_auto_plan.regime_plan.resolve(
                MoeForwardPhase.PREFILL, 4096
            ).runner_variant,
            "deep_gemm",
        )

        # Direct select_moe_execution_plan: SM100 fires _resolve_auto_base_runner()
        # and selects deep_gemm despite resolved_backends.runner_backend == TRITON.
        sm100 = MoePlatformFacts(
            device_type="cuda",
            sm_version=100,
            num_sms=148,
            has_deep_gemm=True,
            deepgemm_uses_ue8m0=True,
        )
        sm100_auto_plan = select_moe_execution_plan(
            launch, model, sm100, resolved_backends=auto_resolved
        )
        self.assertTrue(sm100_auto_plan.is_valid, sm100_auto_plan.diagnostics)
        self.assertEqual(
            sm100_auto_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 1
            ).runner_variant,
            "deep_gemm",
        )

        # Contrast with runner_backend_explicit=True: keeps explicit triton on both.
        sm90_explicit_plan = select_moe_execution_plan(
            launch, model, sm90, resolved_backends=explicit_triton
        )
        self.assertEqual(
            sm90_explicit_plan.regime_plan.resolve(
                MoeForwardPhase.PREFILL, 4096
            ).runner_variant,
            "triton",
        )
        sm100_explicit_plan = select_moe_execution_plan(
            launch, model, sm100, resolved_backends=explicit_triton
        )
        self.assertEqual(
            sm100_explicit_plan.regime_plan.resolve(
                MoeForwardPhase.PREFILL, 4096
            ).runner_variant,
            "triton",
        )
        self.assertEqual(
            sm100_explicit_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 16
            ).runner_variant,
            "triton",
        )
        self.assertIs(
            sm100_explicit_plan.regime_plan.canonical_layout,
            WeightLayoutClass.CANONICAL_FP8_B128_FP32,
        )

        # End-to-end through _with_moe_and_layout (exact real startup path).
        moe_model_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"],
                n_routed_experts=256,
                num_experts_per_tok=8,
                hidden_size=7168,
                moe_intermediate_size=2048,
                num_hidden_layers=61,
                first_k_dense_replace=3,
                n_shared_experts=1,
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            ),
            quantization="fp8",
        )
        with (
            mock.patch(
                "sglang.srt.configs.model_execution.build_moe_backends",
                return_value=auto_resolved,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.resolve_role_shared_experts",
                return_value=SharedExpertsConfig(),
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.MoeLaunch.from_published",
                return_value=launch,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.MoePlatformFacts.probe",
                return_value=sm90,
            ),
        ):
            entry = _with_moe_and_layout(
                ModelRole.TARGET, moe_model_cfg, ModelExecutionConfig()
            )
        self.assertIsNotNone(entry.moe_plan)
        self.assertEqual(
            entry.moe_plan.regime_plan.resolve(
                MoeForwardPhase.DECODE, 1
            ).runner_variant,
            "triton_splitk_fp8",
        )
        self.assertEqual(
            entry.moe_plan.regime_plan.resolve(
                MoeForwardPhase.PREFILL, 4096
            ).runner_variant,
            "deep_gemm",
        )

    def test_nvls_multicast_hardware_probe_and_env_override(self):
        import os

        from sglang.srt.hardware_backend.mlx import runtime as mlx_runtime
        from sglang.srt.layers.moe.planner.facts import _probe_nvls_multicast

        class _FakeSymmMemTrue:
            @staticmethod
            def has_multicast_support(device_type, idx):
                return True

        class _FakeSymmMemFalse:
            @staticmethod
            def has_multicast_support(device_type, idx):
                return False

        class _FakeSymmMemRaises:
            @staticmethod
            def has_multicast_support(device_type, idx):
                raise RuntimeError("driver probe failed")

        # Direct probe: supported, PCIe/unsupported, env-disabled, and exception.
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("torch._C._distributed_c10d._SymmetricMemory", _FakeSymmMemTrue),
        ):
            os.environ.pop("TORCH_SYMM_MEM_DISABLE_MULTICAST", None)
            self.assertTrue(_probe_nvls_multicast())

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "torch._C._distributed_c10d._SymmetricMemory", _FakeSymmMemFalse
            ),
        ):
            os.environ.pop("TORCH_SYMM_MEM_DISABLE_MULTICAST", None)
            self.assertFalse(_probe_nvls_multicast())

        with (
            mock.patch.dict(
                os.environ, {"TORCH_SYMM_MEM_DISABLE_MULTICAST": "1"}, clear=False
            ),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("torch._C._distributed_c10d._SymmetricMemory", _FakeSymmMemTrue),
        ):
            self.assertFalse(_probe_nvls_multicast())

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "torch._C._distributed_c10d._SymmetricMemory", _FakeSymmMemRaises
            ),
        ):
            os.environ.pop("TORCH_SYMM_MEM_DISABLE_MULTICAST", None)
            self.assertFalse(_probe_nvls_multicast())

        # MoePlatformFacts.probe() reflects PCIe SM90 (has_symm_mem=True, multicast=False).
        with (
            mock.patch.object(mlx_runtime, "use_mlx", return_value=False),
            mock.patch("sglang.srt.utils.device.is_cuda", return_value=True),
            mock.patch("sglang.srt.utils.device.get_device_sm", return_value=90),
            mock.patch(
                "sglang.srt.utils.device.get_device_core_count", return_value=78
            ),
            mock.patch(
                "sglang.srt.utils.device.is_flashinfer_available", return_value=True
            ),
            mock.patch(
                "sglang.srt.layers.moe.planner.facts.find_spec", return_value=None
            ),
            mock.patch(
                "sglang.srt.layers.moe.planner.facts._probe_nvls_multicast",
                return_value=False,
            ),
        ):
            pcie_probed = MoePlatformFacts.probe()
        self.assertTrue(pcie_probed.has_symm_mem)
        self.assertFalse(pcie_probed.has_nvls_multicast)

    def test_mlx_early_return_skips_moe_plan_and_probes(self):
        from sglang.srt.hardware_backend.mlx import runtime as mlx_runtime

        target_backends = MoeBackends(
            runner_backend=MoeRunnerBackend.AUTO,
            a2a_backend=MoeA2ABackend.NONE,
        )
        with (
            mock.patch.object(mlx_runtime, "use_mlx", return_value=True),
            mock.patch(
                "sglang.srt.configs.model_execution.build_moe_backends",
                return_value=target_backends,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution._launch_quantization",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.MoePlatformFacts.probe",
                side_effect=AssertionError("MLX must not probe PyTorch MoE platform"),
            ),
        ):
            entries = resolve_model_execution_configs({ModelRole.TARGET: object()})
        entry = entries[ModelRole.TARGET]
        self.assertIsNone(entry.moe_plan)
        self.assertEqual(entry.moe_backends, target_backends)

    def test_platform_probe_and_launch_from_published_and_regime_lookup_error(self):
        from sglang.srt.hardware_backend.mlx import runtime as mlx_runtime

        with (
            mock.patch.object(mlx_runtime, "use_mlx", return_value=False),
            mock.patch("sglang.srt.utils.device.is_cuda", return_value=True),
            mock.patch("sglang.srt.utils.device.get_device_sm", return_value=90),
            mock.patch(
                "sglang.srt.utils.device.get_device_core_count", return_value=78
            ),
            mock.patch(
                "sglang.srt.utils.device.is_flashinfer_available", return_value=True
            ),
            mock.patch(
                "sglang.srt.layers.moe.planner.facts.find_spec", return_value=None
            ),
        ):
            probed = MoePlatformFacts.probe()
        self.assertEqual(probed.device_type, "cuda")
        self.assertEqual(probed.sm_version, 90)
        self.assertEqual(probed.num_sms, 78)
        self.assertTrue(probed.has_flashinfer)

        fake_ctx = SimpleNamespace(
            is_config_namespace_published=lambda ns: (
                ns in ("exec", "parallel", "schedule", "disagg", "spec")
            )
        )
        fake_exec = SimpleNamespace(
            moe=SimpleNamespace(
                moe_runner_backend="auto",
                moe_a2a_backend="deepep_v2",
                enable_paged_experts=False,
            ),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            overlap=SimpleNamespace(
                enable_two_batch_overlap=False, enable_single_batch_overlap=False
            ),
            graph=SimpleNamespace(
                cuda_graph_config=None,
                disable_cuda_graph=False,
                cuda_graph_max_bs_decode=64,
                cuda_graph_max_bs_prefill=2048,
            ),
        )
        fake_parallel = SimpleNamespace(
            tp_size=8,
            moe_ep_size=8,
            moe_tp_size=1,
            dp_size=1,
            attn_dp_size=8,
            attn_dp_enabled=True,
        )
        fake_schedule = SimpleNamespace(
            max_running_requests=256,
            chunked_prefill_size=4096,
            max_prefill_tokens=16384,
        )
        fake_disagg = SimpleNamespace(disaggregation_mode="null")
        fake_spec = SimpleNamespace(
            speculative_algorithm="EAGLE", speculative_num_draft_tokens=4
        )
        with (
            mock.patch("sglang.srt.runtime_context.get_context", return_value=fake_ctx),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=fake_parallel
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_schedule", return_value=fake_schedule
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_disagg", return_value=fake_disagg
            ),
            mock.patch("sglang.srt.runtime_context.get_spec", return_value=fake_spec),
        ):
            launch = MoeLaunch.from_published()
            draft_override = MoeLaunch.from_published(
                moe_backends=MoeBackends(
                    runner_backend=MoeRunnerBackend.TRITON,
                    a2a_backend=MoeA2ABackend.NONE,
                    is_draft=True,
                )
            )
        self.assertEqual(launch.a2a_backend, "deepep_v2")
        self.assertEqual(launch.ep_size, 8)
        self.assertEqual(launch.speculative_num_draft_tokens, 4)
        self.assertEqual(launch.cuda_graph_max_bs, 64)
        self.assertEqual(draft_override.runner_backend, "triton")
        self.assertEqual(draft_override.a2a_backend, "none")

        partial_plan = MoeRegimePlan(
            canonical_layout=WeightLayoutClass.CANONICAL_BF16,
            scale_sidecar=ScaleSidecarKind.NONE,
            entries=(_entry("triton", WeightLayoutClass.CANONICAL_BF16),),
        )
        with self.assertRaises(LookupError):
            partial_plan.resolve(MoeForwardPhase.PREFILL, 16)

    def test_symm_ep_constraint_validation_matches_runtime(self):
        sm90 = _sm90_platform(has_symm_mem=True)
        valid_model = _dsv3_fp8_model()
        valid_launch = MoeLaunch(
            runner_backend="triton",
            a2a_backend="symm_ep",
            tp_size=4,
            ep_size=4,
            moe_tp_size=1,
            attn_dp_enabled=True,
            attn_dp_size=4,
            cuda_graph_max_bs=512,
            configured_max_dispatch_tokens_per_rank=256,
        )
        ok_plan = select_moe_execution_plan(valid_launch, valid_model, sm90)
        self.assertTrue(ok_plan.is_valid, ok_plan.diagnostics)
        # Transparent decode chunking emits warning, not hard error.
        self.assertTrue(any("2 static epochs" in d for d in ok_plan.diagnostics))

        bad_cases = (
            (
                "unsupported_runner",
                MoeLaunch(
                    runner_backend="cutlass",
                    a2a_backend="symm_ep",
                    tp_size=4,
                    ep_size=4,
                    moe_tp_size=1,
                ),
                valid_model,
                sm90,
                "supports only runner",
            ),
            (
                "ep_size_1",
                MoeLaunch(
                    runner_backend="triton",
                    a2a_backend="symm_ep",
                    tp_size=1,
                    ep_size=1,
                    moe_tp_size=1,
                ),
                valid_model,
                sm90,
                "2 <= ep_size <= 32",
            ),
            (
                "moe_tp_gt_1",
                MoeLaunch(
                    runner_backend="triton",
                    a2a_backend="symm_ep",
                    tp_size=4,
                    ep_size=2,
                    moe_tp_size=2,
                ),
                valid_model,
                sm90,
                "moe_tp_size == 1",
            ),
            (
                "hidden_not_mod_128",
                valid_launch,
                MoeModelFacts(
                    architecture="Qwen3MoeForCausalLM",
                    num_experts=64,
                    top_k=8,
                    hidden_size=4160,
                    moe_intermediate_size=1536,
                    quantization=None,
                ),
                sm90,
                "divisible by 128",
            ),
            (
                "fp16_rejected",
                valid_launch,
                MoeModelFacts(
                    architecture="Qwen3MoeForCausalLM",
                    num_experts=64,
                    top_k=8,
                    hidden_size=4096,
                    moe_intermediate_size=1536,
                    quantization=None,
                    dtype="float16",
                ),
                sm90,
                "BF16 activations",
            ),
            (
                "tbo_rejected",
                MoeLaunch(
                    runner_backend="triton",
                    a2a_backend="symm_ep",
                    tp_size=4,
                    ep_size=4,
                    moe_tp_size=1,
                    enable_tbo=True,
                ),
                valid_model,
                sm90,
                "TBO/SBO",
            ),
            (
                "redundant_experts_rejected",
                valid_launch,
                MoeModelFacts(
                    architecture="DeepseekV3ForCausalLM",
                    num_experts=64,
                    top_k=8,
                    hidden_size=4096,
                    moe_intermediate_size=1536,
                    num_redundant_experts=4,
                ),
                sm90,
                "redundant experts",
            ),
            (
                "no_symm_mem",
                valid_launch,
                valid_model,
                _sm90_platform(has_symm_mem=False),
                "symmetric memory",
            ),
            (
                "num_experts_not_divisible_by_ep",
                valid_launch,
                MoeModelFacts(
                    architecture="Qwen3MoeForCausalLM",
                    num_experts=62,
                    top_k=8,
                    hidden_size=4096,
                    moe_intermediate_size=1536,
                    quantization=None,
                ),
                sm90,
                "num_experts divisible by ep_size",
            ),
        )
        for name, launch, model, platform, expected_substr in bad_cases:
            with self.subTest(case=name):
                plan = select_moe_execution_plan(launch, model, platform)
                self.assertFalse(plan.is_valid, f"expected invalid for {name}")
                self.assertTrue(
                    any(expected_substr in d for d in plan.diagnostics),
                    f"{name}: {plan.diagnostics}",
                )

        # SM120 DeepGEMM falls back to BF16 SymmEP dispatch (no FP8 pre-quant
        # payload), so its active dispatch buffer is smaller than SM90 DeepGEMM's
        # FP8 recv_q + recv_s + BF16 placeholder payload.
        dg_launch = MoeLaunch(
            runner_backend="deep_gemm",
            a2a_backend="symm_ep",
            tp_size=4,
            ep_size=4,
            moe_tp_size=1,
            max_running_requests=32,
            chunked_prefill_size=32,
            cuda_graph_max_bs=32,
        )
        fp8_model = _dsv3_fp8_model()
        b_sm90 = compute_moe_capacity_budget(
            dg_launch,
            fp8_model,
            MoePlatformFacts(
                device_type="cuda",
                sm_version=90,
                has_deep_gemm=True,
                has_symm_mem=True,
                deepgemm_uses_ue8m0=False,
            ),
            runner_backend="deep_gemm",
        )
        b_sm120 = compute_moe_capacity_budget(
            dg_launch,
            fp8_model,
            MoePlatformFacts(
                device_type="cuda",
                sm_version=120,
                has_deep_gemm=True,
                has_symm_mem=True,
                deepgemm_uses_ue8m0=False,
            ),
            runner_backend="deep_gemm",
        )
        self.assertGreater(
            b_sm90.active_dispatch_buffer_bytes, b_sm120.active_dispatch_buffer_bytes
        )


if __name__ == "__main__":
    unittest.main()
