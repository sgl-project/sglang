"""Mooncake's Transport Ver 2 (tv2): every tv1 message with the body tv1 gives
it, plus BOOTSTRAP_REBIND, with which a decode rank takes a bootstrap room over
from the decode rank that waited for the prefill (late decode-rank binding).
"""

from __future__ import annotations

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import BootstrapRebind
from sglang.srt.disaggregation.mooncake.wire import v1

TRANSPORT_VER = 2

BODIES = {
    **{(msg_type, TRANSPORT_VER): body for (msg_type, _), body in v1.BODIES.items()},
    (MsgType.BOOTSTRAP_REBIND, TRANSPORT_VER): BootstrapRebind,
}
