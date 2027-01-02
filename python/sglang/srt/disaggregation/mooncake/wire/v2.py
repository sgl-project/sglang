"""Mooncake Transport Ver 2 adds the control exchange for retract pause."""

from __future__ import annotations

from enum import IntEnum

import msgspec

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.negotiation import WireVersion
from sglang.srt.disaggregation.mooncake.wire import v1

PAUSE_VERSION = WireVersion(1, 2)


class PauseStep(IntEnum):
    PARK = 0
    DRAINED = 1
    PARKED = 2
    RESUME = 3
    RESUMED = 4
    CANCEL = 5
    CANCELLED = 6


class PauseMessage(
    msgspec.Struct, array_like=True, forbid_unknown_fields=True, frozen=True
):
    step: PauseStep
    old_room: int
    new_room: int
    host: str
    port: int


BODIES = {
    **v1.BODIES,
    **{
        (kind, PAUSE_VERSION.transport_ver): body
        for (kind, _), body in v1.BODIES.items()
    },
    (MsgType.MOONCAKE_PAUSE, PAUSE_VERSION.transport_ver): PauseMessage,
}
