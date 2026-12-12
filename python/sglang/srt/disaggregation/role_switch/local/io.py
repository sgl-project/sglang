"""Role-switch IPC schemas with explicit, versioned, non-core wire tags."""

import warnings
from typing import Any, Literal

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    ROLE_SWITCH_WIRE_VERSION,
)
from sglang.srt.managers.io_struct import AbortReq, BaseReq


class LocalRoleSwitchReq(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.request.v1"
):
    wire_version: str = ROLE_SWITCH_WIRE_VERSION
    new_role: Literal["prefill", "decode", ""] = ""
    decode_cuda_graph_bs: list[int] | None = None
    decode_cuda_graph_memory_gb: float | None = None
    prepare_only: bool = False
    expected_old_role: str | None = None


class LocalRoleSwitchOutput(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.result.v1"
):
    success: bool = False
    message: str = ""
    old_role: str = ""
    new_role: str = ""
    safe_to_restore: bool = False


class LocalRoleControlReq(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.control.v1"
):
    control_id: str
    lease_id: str
    operation: Literal["prepare", "abort"]
    expires_at: float
    wire_version: str = ROLE_SWITCH_WIRE_VERSION


class LocalRoleControlOutput(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.control_result.v1"
):
    control_id: str
    success: bool
    message: str = ""
    safe_to_restore: bool = False


class LocalRoleSnapshotOutput(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.snapshot.v1"
):
    state: dict[str, Any]


class LocalRoleAbortOutput(
    BaseReq, tag="sglang.srt.disaggregation.role_switch.local.aborts.v1"
):
    aborts: list[AbortReq]


IPC_TYPES = (
    LocalRoleSwitchReq,
    LocalRoleSwitchOutput,
    LocalRoleControlReq,
    LocalRoleControlOutput,
    LocalRoleSnapshotOutput,
    LocalRoleAbortOutput,
)

# Deprecated Python spellings only; wire tags never change with class aliases.
_LEGACY_NAMES = {
    "PdRoleSwitchReqInput": LocalRoleSwitchReq,
    "PdRoleSwitchReqOutput": LocalRoleSwitchOutput,
    "PdRoleSwitchControlReq": LocalRoleControlReq,
    "PdRoleSwitchControlOutput": LocalRoleControlOutput,
    "PdRoleSwitchSnapshotOutput": LocalRoleSnapshotOutput,
    "PdRoleSwitchLocalAbortOutput": LocalRoleAbortOutput,
}


def __getattr__(name):
    if name not in _LEGACY_NAMES:
        raise AttributeError(name)
    cls = _LEGACY_NAMES[name]
    warnings.warn(
        f"{name} is deprecated; use {cls.__name__}", DeprecationWarning, stacklevel=2
    )
    return cls
