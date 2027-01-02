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
"""Pure fact-driven solver producing an immutable ``MoeExecutionPlan``.

Mirrors ``sglang.srt.layers.attention.linear.selection``: reads only launch,
model, and platform facts with zero GPU allocations or global state mutation.
"""

from __future__ import annotations

import enum
from typing import Optional

import msgspec

from sglang.srt.layers.moe.planner.budget import (
    MoeCapacityBudget,
    compute_moe_capacity_budget,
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
    get_capability_spec,
    resolve_runner_weight_layout,
    validate_regime_layout_compatibility,
)
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeBackends,
    MoeRunnerBackend,
    resolve_moe_runner_backend,
)

_SPLITK_FP8_MAX_TOKENS = 8


class MoeFinalizeMode(str, enum.Enum):
    """Post-GEMM2 reduction and layer-boundary finalize strategy."""

    STANDARD = "standard"
    PUSH_PLANE_TOPK_SUM = "push_plane_topk_sum"
    FLASHINFER_DEFERRED = "flashinfer_deferred"


class MoeRegimeEntry(msgspec.Struct, frozen=True, kw_only=True):
    """One static phase + token-range dispatch rule inside a ``MoeRegimePlan``."""

    phase: MoeForwardPhase
    min_tokens: int
    max_tokens: Optional[int]
    runner_variant: str
    finalize_mode: str
    weight_layout: WeightLayoutClass
    reason: str


class MoeRegimePlan(msgspec.Struct, frozen=True, kw_only=True):
    """Layout-validated multi-regime dispatch table for CUDA Graph buckets."""

    canonical_layout: WeightLayoutClass
    scale_sidecar: ScaleSidecarKind
    entries: tuple[MoeRegimeEntry, ...]

    def resolve(self, phase: MoeForwardPhase, num_tokens: int) -> MoeRegimeEntry:
        """O(len) pure zero-sync lookup of the regime entry for ``(phase, num_tokens)``."""
        effective = max(1, num_tokens)
        for entry in self.entries:
            if (
                entry.phase == phase
                and effective >= entry.min_tokens
                and (entry.max_tokens is None or effective <= entry.max_tokens)
            ):
                return entry
        raise LookupError(
            f"No MoE regime entry covers phase={phase.value!r}, num_tokens={num_tokens}"
        )


class MoeExecutionPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Complete, immutable execution, layout, and capacity plan for one model role."""

    backends: MoeBackends
    model_facts: MoeModelFacts
    regime_plan: MoeRegimePlan
    capacity_budget: MoeCapacityBudget
    diagnostics: tuple[str, ...]
    is_valid: bool


def _is_fp8_block128(model_facts: MoeModelFacts) -> bool:
    return model_facts.quantization in (
        "fp8",
        "w8a8_fp8",
    ) and model_facts.fp8_block_shape == (128, 128)


def _is_splitk_fp8_eligible(
    launch: MoeLaunch,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
    base_runner: str,
    base_layout: WeightLayoutClass,
) -> bool:
    if (
        not launch.enable_splitk_fp8
        or launch.deterministic_inference
        or launch.paged_experts_enabled
        or platform_facts.device_type != "cuda"
        or (platform_facts.sm_version or 0) < 90
        or base_runner not in ("triton", "triton_splitk_fp8")
        or base_layout is not WeightLayoutClass.CANONICAL_FP8_B128_FP32
        or not _is_fp8_block128(model_facts)
        or not model_facts.is_gated
        or model_facts.activation.lower() not in ("silu", "swiglu")
    ):
        return False
    n_half = max(1, model_facts.moe_intermediate_size // max(1, launch.moe_tp_size))
    k_dim = model_facts.hidden_size
    if k_dim < 4 * n_half or k_dim % 128 != 0:
        return False
    if platform_facts.num_sms > 0:
        est_ctas_m1 = model_facts.top_k * max(1, (2 * n_half + 63) // 64)
        if est_ctas_m1 > 8 * platform_facts.num_sms:
            return False
    return True


def _select_finalize_mode(
    phase: MoeForwardPhase,
    runner_variant: str,
    launch: MoeLaunch,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
) -> str:
    low_m_phase = phase in (MoeForwardPhase.DECODE, MoeForwardPhase.VERIFY)
    tp_clean = (
        low_m_phase
        and launch.tp_size > 1
        and launch.a2a_backend == "none"
        and not launch.attn_dp_enabled
        and not launch.deterministic_inference
    )
    if (
        tp_clean
        and runner_variant in ("triton", "triton_splitk_fp8")
        and platform_facts.device_type == "cuda"
        and (platform_facts.sm_version or 0) >= 90
        and platform_facts.has_symm_mem
        and launch.ep_size == 1
        and not launch.paged_experts_enabled
        and not launch.enable_tbo
        and not launch.enable_sbo
        and not model_facts.is_draft
    ):
        return MoeFinalizeMode.PUSH_PLANE_TOPK_SUM.value
    if tp_clean and runner_variant in ("flashinfer_trtllm", "flashinfer_trtllm_routed"):
        return MoeFinalizeMode.FLASHINFER_DEFERRED.value
    return MoeFinalizeMode.STANDARD.value


def _resolve_auto_base_runner(
    launch: MoeLaunch, model_facts: MoeModelFacts, platform_facts: MoePlatformFacts
) -> tuple[str, str]:
    device, sm, a2a = (
        platform_facts.device_type,
        platform_facts.sm_version or 0,
        launch.a2a_backend,
    )
    quant = (
        None
        if model_facts.quantization in (None, "unquant")
        else model_facts.quantization
    )
    if device in ("cpu", "mlx"):
        return "torch", f"{device} host/native fallback"
    if device == "npu":
        return "ascend", "Ascend NPU MoE runner"
    if device == "xpu":
        return "intel_xpu", "Intel XPU MoE runner"
    if device == "hip":
        return (
            ("aiter", "ROCm AITER runner")
            if platform_facts.has_aiter
            else ("triton", "ROCm Triton fallback")
        )

    if a2a in ("deepep_v2", "pplx"):
        return "deep_gemm", f"{a2a} requires deep_gemm grouped-GEMM layout"
    if a2a == "megamoe" and sm == 90 and _is_fp8_block128(model_facts):
        return "mega_moe_sm90", "SM90 FP8 Mega-MoE persistent kernel"
    if a2a == "flashinfer_megamoe":
        return "flashinfer_trtllm", "FlashInfer MegaMoE fused path"
    if launch.paged_experts_enabled:
        return (
            ("marlin", "paged experts with WNA16 Marlin weights")
            if quant in ("gptq_marlin", "awq_marlin", "moe_wna16")
            else ("triton", "paged experts canonical Triton layout")
        )
    if quant in ("gptq_marlin", "awq_marlin", "moe_wna16"):
        return "marlin", f"{quant} requires Marlin tile repack"
    if quant in ("mxfp4", "quark_mxfp4"):
        if platform_facts.has_flashinfer and sm >= 90:
            return "flashinfer_mxfp4", f"SM{sm} FlashInfer MXFP4 runner"
        return "triton", f"SM{sm} Triton MXFP4 fallback"
    if quant in ("modelopt_fp4", "nvfp4_online", "minimax_m3_nvfp4"):
        if platform_facts.has_flashinfer and 100 <= sm <= 107:
            return "flashinfer_cutedsl", f"SM{sm} FlashInfer CuTeDSL NVFP4 runner"
        if platform_facts.has_flashinfer and sm >= 90:
            return "flashinfer_cutlass", f"SM{sm} FlashInfer CUTLASS NVFP4 runner"
        return "marlin", f"SM{sm} Marlin NVFP4 W4A16 fallback"
    if _is_fp8_block128(model_facts):
        if sm == 90:
            return "triton", "SM90 canonical FP8 block-128 layout"
        if sm >= 100 and platform_facts.has_deep_gemm:
            return "deep_gemm", f"SM{sm} DeepGEMM FP8 UE8M0 runner"
        return "triton", f"SM{sm} Triton block-128 FP8 runner"
    return "triton", f"SM{sm} default Triton MoE runner"


def _build_default_backends(
    launch: MoeLaunch, model_facts: MoeModelFacts
) -> MoeBackends:
    try:
        runner = resolve_moe_runner_backend(launch.runner_backend)
    except ValueError:
        runner = MoeRunnerBackend.AUTO
    try:
        a2a = MoeA2ABackend(launch.a2a_backend)
    except ValueError:
        a2a = MoeA2ABackend.CUSTOMIZED
    return MoeBackends(
        runner_backend=runner,
        runner_backend_explicit=(launch.runner_backend != "auto"),
        a2a_backend=a2a,
        is_draft=model_facts.is_draft,
    )


def _validate_backend_constraints(
    *,
    base_runner: str,
    launch: MoeLaunch,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
    explicit_runner: bool,
) -> list[str]:
    errors: list[str] = []
    spec = get_capability_spec(base_runner)
    if spec is not None:
        if platform_facts.device_type not in spec.device_types:
            errors.append(
                f"MoE runner {base_runner!r} is unsupported on device_type="
                f"{platform_facts.device_type!r} (supported: {spec.device_types})."
            )
        if (
            platform_facts.device_type == "cuda"
            and platform_facts.sm_version is not None
        ):
            sm = platform_facts.sm_version
            if spec.min_sm is not None and sm < spec.min_sm:
                errors.append(
                    f"MoE runner {base_runner!r} requires SM >= {spec.min_sm}, got SM{sm}."
                )
            if spec.max_sm is not None and sm > spec.max_sm:
                errors.append(
                    f"MoE runner {base_runner!r} supports SM <= {spec.max_sm}, got SM{sm}."
                )
        if model_facts.quantization not in spec.supported_quantizations:
            errors.append(
                f"MoE runner {base_runner!r} does not support quantization={model_facts.quantization!r}."
            )
        if (
            launch.deterministic_inference
            and not spec.supports_deterministic
            and explicit_runner
        ):
            errors.append(
                f"MoE runner {base_runner!r} does not support deterministic inference."
            )

    if platform_facts.device_type == "cuda":
        if (
            base_runner in ("deep_gemm", "mega_moe_sm90")
            and not platform_facts.has_deep_gemm
        ):
            errors.append(
                f"MoE runner {base_runner!r} requires deep_gemm, which is not installed."
            )
        if base_runner.startswith("flashinfer_") and not platform_facts.has_flashinfer:
            errors.append(
                f"MoE runner {base_runner!r} requires FlashInfer, which is not installed."
            )
        if (
            launch.a2a_backend in ("deepep", "deepep_v2")
            and not platform_facts.has_deep_ep
        ):
            errors.append(f"moe_a2a_backend={launch.a2a_backend!r} requires deep_ep.")
    if (
        platform_facts.device_type == "hip"
        and base_runner == "aiter"
        and not platform_facts.has_aiter
    ):
        errors.append("MoE runner 'aiter' requires AITER on ROCm.")

    if base_runner == "triton_splitk_fp8" and not _is_fp8_block128(model_facts):
        errors.append(
            "MoE runner 'triton_splitk_fp8' requires FP8 block-128 weights "
            f"(fp8_block_shape=(128, 128)), got {model_facts.fp8_block_shape!r}."
        )
    if (
        base_runner == "cutlass"
        and model_facts.quantization in ("fp8", "mxfp8")
        and launch.ep_size > 1
    ):
        errors.append(
            f"FP8/MXFP8 CUTLASS MoE requires ep_size == 1, got ep_size={launch.ep_size}."
        )
    if launch.a2a_backend == "deepep_v2":
        if model_facts.is_draft:
            errors.append(
                "moe_a2a_backend='deepep_v2' is not validated for MoE speculative drafts."
            )
        if base_runner != "deep_gemm":
            errors.append(
                f"moe_a2a_backend='deepep_v2' requires runner 'deep_gemm', got {base_runner!r}."
            )
        if launch.enable_tbo or launch.enable_sbo:
            errors.append(
                "moe_a2a_backend='deepep_v2' is incompatible with TBO/SBO overlap."
            )
    if launch.a2a_backend == "symm_ep":
        if platform_facts.device_type != "cuda":
            errors.append("moe_a2a_backend='symm_ep' requires a CUDA platform.")
        elif platform_facts.sm_version is not None and platform_facts.sm_version < 90:
            errors.append(
                "moe_a2a_backend='symm_ep' requires SM >= 90, "
                f"got SM{platform_facts.sm_version}."
            )
        elif not platform_facts.has_symm_mem:
            errors.append(
                "moe_a2a_backend='symm_ep' requires PyTorch symmetric memory support."
            )
        if base_runner not in ("triton", "triton_splitk_fp8", "deep_gemm"):
            errors.append(
                "moe_a2a_backend='symm_ep' supports only runner in "
                f"('triton', 'triton_splitk_fp8', 'deep_gemm'), got {base_runner!r}."
            )
        if not (2 <= launch.ep_size <= 32):
            errors.append(
                "moe_a2a_backend='symm_ep' requires 2 <= ep_size <= 32, "
                f"got ep_size={launch.ep_size}."
            )
        elif model_facts.num_experts % launch.ep_size != 0:
            errors.append(
                "moe_a2a_backend='symm_ep' requires num_experts divisible by ep_size, "
                f"got num_experts={model_facts.num_experts}, ep_size={launch.ep_size}."
            )
        if launch.moe_tp_size != 1:
            errors.append(
                "moe_a2a_backend='symm_ep' requires moe_tp_size == 1, "
                f"got moe_tp_size={launch.moe_tp_size}."
            )
        if launch.enable_tbo or launch.enable_sbo:
            errors.append(
                "moe_a2a_backend='symm_ep' is incompatible with TBO/SBO overlap."
            )
        if model_facts.num_redundant_experts > 0:
            errors.append(
                "moe_a2a_backend='symm_ep' does not support redundant experts / EPLB "
                f"(num_redundant_experts={model_facts.num_redundant_experts})."
            )
        if model_facts.hidden_size <= 0 or model_facts.hidden_size % 128 != 0:
            errors.append(
                "moe_a2a_backend='symm_ep' requires hidden_size divisible by 128, "
                f"got hidden_size={model_facts.hidden_size}."
            )
        if not (1 <= model_facts.top_k <= 32):
            errors.append(
                "moe_a2a_backend='symm_ep' requires 1 <= top_k <= 32, "
                f"got top_k={model_facts.top_k}."
            )
        if model_facts.dtype is not None:
            if model_facts.dtype not in ("bfloat16", "bf16"):
                errors.append(
                    "moe_a2a_backend='symm_ep' requires BF16 activations (no FP16 fallback), "
                    f"got dtype={model_facts.dtype!r}."
                )
        elif model_facts.dtype_bytes != 2:
            errors.append(
                "moe_a2a_backend='symm_ep' requires BF16 activations (2 bytes), "
                f"got dtype_bytes={model_facts.dtype_bytes}."
            )
    if (
        launch.enable_sbo
        and platform_facts.device_type == "cuda"
        and platform_facts.sm_version == 90
    ):
        errors.append("Single-batch overlap (SBO) is unsupported on SM90 GPUs.")
    if launch.paged_experts_enabled:
        if launch.ep_size > 1:
            errors.append("Paged experts requires ep_size == 1.")
        if base_runner not in ("triton", "marlin"):
            errors.append(
                f"Paged experts supports only 'triton' or 'marlin', got {base_runner!r}."
            )
    return errors


def select_moe_execution_plan(
    launch: MoeLaunch,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
    *,
    resolved_backends: Optional[MoeBackends] = None,
) -> MoeExecutionPlan:
    """Solve an immutable ``MoeExecutionPlan`` purely from launch, model, and platform facts."""
    backends = (
        resolved_backends
        if resolved_backends is not None
        else _build_default_backends(launch, model_facts)
    )
    eff_launch = (
        msgspec.structs.replace(
            launch,
            runner_backend=resolved_backends.runner_backend.value,
            a2a_backend=resolved_backends.a2a_backend.value,
        )
        if resolved_backends is not None
        else launch
    )

    explicit_runner = (
        bool(resolved_backends.runner_backend_explicit)
        and eff_launch.runner_backend != "auto"
        if resolved_backends is not None
        else eff_launch.runner_backend != "auto"
    )
    base_runner, base_reason = (
        (
            eff_launch.runner_backend,
            f"explicit --moe-runner-backend={eff_launch.runner_backend}",
        )
        if explicit_runner
        else _resolve_auto_base_runner(eff_launch, model_facts, platform_facts)
    )
    errors = _validate_backend_constraints(
        base_runner=base_runner,
        launch=eff_launch,
        model_facts=model_facts,
        platform_facts=platform_facts,
        explicit_runner=explicit_runner,
    )
    base_layout, _ = resolve_runner_weight_layout(
        base_runner,
        model_facts.quantization,
        platform_facts,
        fp8_block_shape=model_facts.fp8_block_shape,
    )
    splitk = _is_splitk_fp8_eligible(
        eff_launch, model_facts, platform_facts, base_runner, base_layout
    )

    prefill_runner, prefill_layout, prefill_reason = (
        base_runner,
        base_layout,
        base_reason,
    )
    if (
        not explicit_runner
        and base_runner == "triton"
        and base_layout is WeightLayoutClass.CANONICAL_FP8_B128_FP32
        and platform_facts.device_type == "cuda"
        and platform_facts.sm_version == 90
        and platform_facts.has_deep_gemm
        and not platform_facts.deepgemm_uses_ue8m0
        and not eff_launch.paged_experts_enabled
    ):
        prefill_runner = "deep_gemm"
        prefill_reason = (
            "SM90 non-UE8M0 DeepGEMM prefill sharing CANONICAL_FP8_B128_FP32 zero-copy"
        )

    entries: list[MoeRegimeEntry] = []
    if splitk:
        high_m_runner = "triton" if base_runner == "triton_splitk_fp8" else base_runner
        for phase in (MoeForwardPhase.DECODE, MoeForwardPhase.VERIFY):
            entries.append(
                MoeRegimeEntry(
                    phase=phase,
                    min_tokens=1,
                    max_tokens=_SPLITK_FP8_MAX_TOKENS,
                    runner_variant="triton_splitk_fp8",
                    finalize_mode=_select_finalize_mode(
                        phase,
                        "triton_splitk_fp8",
                        eff_launch,
                        model_facts,
                        platform_facts,
                    ),
                    weight_layout=WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                    reason=f"SM90 WGMMA Split-K FP8 low-M {phase.value} (1..{_SPLITK_FP8_MAX_TOKENS})",
                )
            )
            entries.append(
                MoeRegimeEntry(
                    phase=phase,
                    min_tokens=_SPLITK_FP8_MAX_TOKENS + 1,
                    max_tokens=None,
                    runner_variant=high_m_runner,
                    finalize_mode=_select_finalize_mode(
                        phase, high_m_runner, eff_launch, model_facts, platform_facts
                    ),
                    weight_layout=base_layout,
                    reason=f"high-M {phase.value} (>{_SPLITK_FP8_MAX_TOKENS}) sharing {base_layout.value}",
                )
            )
    else:
        for phase in (MoeForwardPhase.DECODE, MoeForwardPhase.VERIFY):
            entries.append(
                MoeRegimeEntry(
                    phase=phase,
                    min_tokens=1,
                    max_tokens=None,
                    runner_variant=base_runner,
                    finalize_mode=_select_finalize_mode(
                        phase, base_runner, eff_launch, model_facts, platform_facts
                    ),
                    weight_layout=base_layout,
                    reason=base_reason,
                )
            )
    entries.append(
        MoeRegimeEntry(
            phase=MoeForwardPhase.PREFILL,
            min_tokens=1,
            max_tokens=None,
            runner_variant=prefill_runner,
            finalize_mode=_select_finalize_mode(
                MoeForwardPhase.PREFILL,
                prefill_runner,
                eff_launch,
                model_facts,
                platform_facts,
            ),
            weight_layout=prefill_layout,
            reason=prefill_reason,
        )
    )

    compatible, required_sidecar, layout_reason = validate_regime_layout_compatibility(
        entries
    )
    if not compatible:
        errors.append(f"Weight layout invariant violated: {layout_reason}")

    budget_runner = (
        prefill_runner if eff_launch.disaggregation_mode != "decode" else base_runner
    )
    capacity_budget = compute_moe_capacity_budget(
        eff_launch, model_facts, platform_facts, runner_backend=budget_runner
    )
    errors.extend(capacity_budget.errors)
    return MoeExecutionPlan(
        backends=backends,
        model_facts=model_facts,
        regime_plan=MoeRegimePlan(
            canonical_layout=base_layout,
            scale_sidecar=required_sidecar,
            entries=tuple(entries),
        ),
        capacity_budget=capacity_budget,
        diagnostics=tuple(errors) + capacity_budget.warnings,
        is_valid=(len(errors) == 0),
    )
