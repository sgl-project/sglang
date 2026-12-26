"""Public probe and verification API for graph adapters.

Implementations live in capture.py and the three swap modules. Keep this
entry point stable for callers that use more than one swap strategy.
"""

from __future__ import annotations

from sglang.srt.live_update.cuda_graph.capture import (
    CapturedNode,
    ReplayCheck,
    capture_op_params,
    probe,
    probe_collective,
)
from sglang.srt.live_update.cuda_graph.kernel_swap import (
    StatefulSample,
    activation_pdl_canary,
    activation_site,
    canary,
    swap_from_probes,
    verify_collective_swap,
    verify_stateful_swap,
    verify_swap,
)
from sglang.srt.live_update.cuda_graph.op_swap import (
    stage_launch,
    verify_collective_op_swap,
    verify_op_swap,
    verify_stage_swap,
)
from sglang.srt.live_update.cuda_graph.region_swap import (
    capture_region_templates,
    region_launch,
    verify_region_swap,
    verify_schedule_swap,
)
from sglang.srt.live_update.cuda_graph.route_warp import (
    build_route_warp_swaps,
    is_local_route_warp,
)
from sglang.srt.live_update.cuda_graph.triton_moe import build_triton_moe_swaps

__all__ = [
    "CapturedNode",
    "ReplayCheck",
    "StatefulSample",
    "activation_pdl_canary",
    "activation_site",
    "build_route_warp_swaps",
    "build_triton_moe_swaps",
    "canary",
    "capture_op_params",
    "capture_region_templates",
    "is_local_route_warp",
    "probe",
    "probe_collective",
    "region_launch",
    "stage_launch",
    "swap_from_probes",
    "verify_collective_op_swap",
    "verify_collective_swap",
    "verify_op_swap",
    "verify_region_swap",
    "verify_schedule_swap",
    "verify_stage_swap",
    "verify_stateful_swap",
    "verify_swap",
]
