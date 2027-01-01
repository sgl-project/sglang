"""Execute one Kernel Agent workload against a temporary source revision."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeVar

from .client import ForwardSession
from .reporter import Reporter

_Result = TypeVar("_Result")


def run_trial(
    session: ForwardSession,
    files: Mapping[str, str],
    workload: Callable[[], _Result],
    *,
    target: str,
    reporter: Reporter,
    observed: Callable[[_Result], bool] | None = None,
) -> _Result:
    """Run a trusted TP1 candidate and restore it even if evaluation fails.

    The caller owns the workload and optional execution probe. Only a measured
    hit can establish coverage. Verify output quality separately from the probe.
    """
    candidate = dict(files)
    preview = session.check(candidate)
    reporter.report_plan(preview)
    if not preview.success:
        raise RuntimeError(preview.message)

    plan = preview.plan
    if plan is None or not plan.live_eligible:
        raise ValueError("Preview did not authorize a trial")
    if target not in plan.kernel_targets and not any(
        item.function == target for item in plan.functions
    ):
        raise ValueError("Expected a changed <file>::<qualname> target")

    update = session.apply(
        candidate, capability_epoch=preview.capabilities["capability_epoch"]
    )
    if not update.success:
        raise RuntimeError(update.message)
    try:
        result = workload()
        hits = None if observed is None else ((0,) if observed(result) else ())
        reporter.report_coverage(
            revision=update.capabilities["candidate_digest"],
            target=target,
            expected_ranks=(0,),
            observed_ranks=hits,
        )
        return result
    finally:
        session.undo(update.tx_id)
