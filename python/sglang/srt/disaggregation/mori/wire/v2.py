"""MoRI tv2 keeps the tv1 bodies and appends the packing proof to REGISTER.

Blob 0 is the unchanged tv1 export. Blob 1 is the layout or nil when this
pool cannot be packed. Older versioned peers negotiate tv1 and see neither
an extra blob nor a change to their frozen export.
"""

from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.common.messages import Inbound, WireError, WireRegister
from sglang.srt.disaggregation.mori.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.mori.wire import v1

TRANSPORT_VER = 2
BODIES = {(kind, TRANSPORT_VER): body for (kind, _), body in v1.BODIES.items()}


def encode_register(info: KVArgsRegisterInfo) -> Tuple[WireRegister, List[bytes]]:
    body, blobs = v1.encode_register(info)
    blobs.append(msgspec.msgpack.encode(info.pack_layout))
    return body, blobs


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    if inbound.body.export != 0 or len(inbound.blobs) != 2:
        raise WireError("MoRI tv2 REGISTER requires an export and a layout blob")
    info = v1.parse_register(inbound)
    info.pack_layout = msgspec.msgpack.decode(inbound.blob(1), type=Optional[dict])
    return info
