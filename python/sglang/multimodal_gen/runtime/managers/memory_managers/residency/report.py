# SPDX-License-Identifier: Apache-2.0
"""Format residency plans for logs and structured diagnostics."""

from __future__ import annotations

from typing import Iterable

from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    AutoResidencyPlan,
    DefaultWorkload,
    ResidencyTarget,
    WarmupMemoryRecord,
)


def format_plan_summary(
    *,
    plan: AutoResidencyPlan,
    workload: DefaultWorkload,
    records: Iterable[WarmupMemoryRecord] = (),
) -> str:
    """One-line decision summary for the startup log."""
    if plan.skip_reason is not None:
        action = "recovery stopped" if plan.recovering_from_oom else "skipped"
        return f"Auto residency: {action} ({plan.skip_reason})"
    changes = (
        ", ".join(_format_candidate_summary(candidate) for candidate in plan.changes)
        or "none"
    )
    measured = ", ".join(
        f"{record.width}x{record.height}x{record.num_frames}f="
        f"{record.peak_allocated_bytes / GIB_BYTES:.1f}GiB"
        for record in records
        if record.succeeded
    )
    measured_part = f"measured_allocated=[{measured}], " if measured else ""
    prefix = "Auto residency recovery" if plan.recovering_from_oom else "Auto residency"
    return (
        f"{prefix}: target={workload.describe()} "
        f"steps={workload.num_inference_steps}, "
        f"{measured_part}"
        f"estimated_peak={plan.estimated_peak_bytes / GIB_BYTES:.1f} GiB, "
        f"reserve={plan.reserve_bytes / GIB_BYTES:.1f} GiB, "
        f"budget={plan.budget_bytes / GIB_BYTES:.1f} GiB, "
        f"changes=[{changes}]"
    )


def format_applied_changes(*, plan: AutoResidencyPlan) -> str:
    """Describe runtime transitions without claiming startup equivalence."""
    changes = "; ".join(
        _format_residency_change(candidate) for candidate in plan.changes
    )
    return (
        f"Auto residency: adjusted {changes}. Startup flags may use a different "
        f"load path; disable with SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY=1."
    )


def _format_residency_change(candidate: ResidencyTarget) -> str:
    target_mode = candidate.target_mode()
    if (
        target_mode == LAYERWISE_OFFLOAD
        and candidate.target_layerwise_resident_layers is not None
    ):
        pin_counts = tuple(
            len(indices) for indices in candidate.target_layerwise_pinned_layers or ()
        )
        return (
            f"{candidate.component_name}: layerwise resident layers="
            f"{candidate.target_layerwise_resident_layers}, pinned layers="
            f"{pin_counts}, policies="
            f"{candidate.target_layerwise_residency_policies or 'unchanged'}"
        )
    return f"{candidate.component_name}: {candidate.residency_mode} -> {target_mode}"


def _format_candidate_summary(candidate: ResidencyTarget) -> str:
    target_mode = candidate.target_mode()
    details = ""
    if target_mode == LAYERWISE_OFFLOAD:
        details = (
            f", layers={candidate.target_layerwise_resident_layers}, "
            f"pins={tuple(len(indices) for indices in candidate.target_layerwise_pinned_layers or ())}, "
            f"policies={candidate.target_layerwise_residency_policies or 'unchanged'}"
        )
    return f"{candidate.component_name}({target_mode}{details})"


def plan_summary_payload(
    *,
    plan: AutoResidencyPlan,
    status: str,
    short_validation: bool = False,
) -> dict:
    """Minimal decision payload for the warmup orchestrator.

    The orchestrator branches on ``status`` and whether validation only needs
    a full-shape memory check; human-readable detail stays in the plan log.
    """
    return {
        "status": status,
        "changed": [candidate.component_name for candidate in plan.changes],
        "recovering_from_oom": plan.recovering_from_oom,
        "short_validation": short_validation,
    }
