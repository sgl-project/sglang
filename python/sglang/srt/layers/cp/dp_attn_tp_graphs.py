"""CUDA graph pre-capture and selection for the DP-axis attention-TP switch.

Decode graphs are expensive to recapture (~47s for all buckets), so the alt
TP-sliced view only pre-captures small batch buckets. Selection must never fall
back from the sliced view to a normal graph: normal graphs bake the full-head
layout and replaying them in the sliced view would silently compute wrong
results.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

__all__ = [
    "DP_ATTN_TP_PRE_CAPTURE_MAX_BS",
    "pre_capture_buckets",
    "pick_decode_graph_runner",
    "active_decode_graph_runner",
]

# Long-tail batches are small (a few live requests); keep a 2x margin.
DP_ATTN_TP_PRE_CAPTURE_MAX_BS = 8


def pre_capture_buckets(
    all_buckets: Sequence[int], max_bs: int = DP_ATTN_TP_PRE_CAPTURE_MAX_BS
) -> List[int]:
    """Return the positive decode buckets at or below ``max_bs``."""
    return sorted({int(b) for b in all_buckets if 0 < int(b) <= int(max_bs)})


def pick_decode_graph_runner(
    normal_runner: Any,
    alt_runner: Optional[Any],
    switch_on: bool,
    forward_batch: Any,
) -> Optional[Any]:
    """Pick the decode graph runner for the current switch state.

    Returns ``None`` when no semantically valid graph can serve the batch; the
    caller must fall back to eager instead of replaying the full-head graph in
    the sliced view.
    """
    if not switch_on:
        return normal_runner
    # DECODE and TARGET_VERIFY share the sliced replicated-batch view.
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is not None and not (mode.is_decode() or mode.is_target_verify()):
        return normal_runner
    if alt_runner is not None:
        try:
            if bool(alt_runner.can_run_graph(forward_batch)):
                return alt_runner
        except Exception:
            pass
    return None


def active_decode_graph_runner(
    model_runner: Any, forward_batch: Optional[Any] = None
) -> Optional[Any]:
    """Return the graph runner matching the current DP-axis switch state.

    DSpark pre-plans its target-verify batch before model_runner picks a graph
    at replay time, so the pre-plan must target the runner that will replay it.
    """
    from sglang.srt.environ import envs
    from sglang.srt.layers.cp.cp_decode_attn_tp import dp_decode_attn_tp_requested

    switch_on = bool(
        not getattr(model_runner, "is_draft_worker", False)
        and (
            dp_decode_attn_tp_requested()
            or envs.SGLANG_DP_DECODE_ATTN_TP_FORCE.get()
        )
    )
    normal_runner = getattr(model_runner, "decode_cuda_graph_runner", None)
    alt_runner = getattr(model_runner, "decode_cuda_graph_runner_dp_attn_tp", None)
    if forward_batch is None:
        return alt_runner if switch_on else normal_runner
    return pick_decode_graph_runner(
        normal_runner, alt_runner, switch_on, forward_batch
    )
