"""Mooncake tv2 adds one KVServe profile blob to the tv1 REGISTER."""

import msgspec

from sglang.srt.disaggregation.common.messages import Inbound, WireError
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.mooncake.wire import v1

TRANSPORT_VER = 2
VERSIONS = {1: (TRANSPORT_VER, TRANSPORT_VER)}
BODIES = {(kind, TRANSPORT_VER): body for (kind, _), body in v1.BODIES.items()}


def encode_register(registration: KVArgsRegisterInfo):
    if not registration.kvserve:
        raise ValueError("KVServe registration requires a bound compression profile")
    body, blobs = v1.encode_register(registration)
    return body, [*blobs, msgspec.msgpack.encode(registration.kvserve)]


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    if len(inbound.blobs) != 2 or inbound.body.export != 0:
        raise WireError("Expected a Mooncake export followed by one KVServe profile")
    registration = v1.parse_register(inbound)
    profile = msgspec.msgpack.decode(inbound.blob(1), type=dict)
    if not profile:
        raise WireError("Missing KVServe profile")
    return msgspec.structs.replace(registration, kvserve=profile)
