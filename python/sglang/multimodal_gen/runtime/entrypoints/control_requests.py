# SPDX-License-Identifier: Apache-2.0
"""Control-request protocol between the HTTP process and scheduler workers.

These types are cross-process IPC contracts, not utilities: the HTTP side
constructs them and each scheduler dispatches them through
``Scheduler.request_handlers``. Replica-wide operations in ``_CONTROL_REQ_TYPES``
fan out to every replica; session releases route to the session's owner.
Keep this module import-light -- both
processes import it, and the HTTP process must not drag in torch-heavy
worker modules through it.
"""

from typing import List, Optional, Union

import msgspec


class SetLoraReq(msgspec.Struct):
    lora_nickname: Union[str, List[str]]
    lora_path: Optional[Union[str, List[Optional[str]]]] = None
    target: Union[str, List[str]] = "all"
    strength: Union[float, List[float]] = 1.0
    merge_mode: Optional[str] = None
    lora_alpha: Optional[Union[int, List[Optional[int]]]] = None


class MergeLoraWeightsReq(msgspec.Struct):
    target: str = "all"
    strength: float = 1.0


class UnmergeLoraWeightsReq(msgspec.Struct):
    target: str = "all"


class ListLorasReq(msgspec.Struct):
    pass


class ShutdownReq(msgspec.Struct):
    pass


class ReleaseRealtimeSessionReq(msgspec.Struct):
    session_id: str


class GetDisaggStatsReq(msgspec.Struct):
    """Request to get disagg pipeline metrics from the scheduler."""

    pass


class AutoResidencyReq(msgspec.Struct, frozen=True):
    """Check cache, apply, validate, or roll back warmup-calibrated residency placement.

    Sent by the server warmup orchestrator during startup warmup
    and before the server reports ready.
    """

    action: str = "apply"  # "check_cache" | "apply" | "validate" | "rollback"


class StartProfileReq(msgspec.Struct):
    output_dir: str | None = None
    profile_id: str | None = None
    activities: list[str] | None = None
    with_stack: bool | None = None
    record_shapes: bool | None = None


class StopProfileReq(msgspec.Struct):
    export_trace: bool = True
