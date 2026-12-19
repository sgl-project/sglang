"""SHM v1 uses the common PD header, REGISTER, TRANSFER, status and aborts."""

import msgspec

from sglang.srt.disaggregation.common import v1
from sglang.srt.disaggregation.common.negotiation import WireVersion

VERSION = WireVersion(1, 1)


class Chunk(msgspec.Struct, array_like=True, frozen=True, forbid_unknown_fields=True):
    room: int
    generation: bytes
    writer: int
    start: int
    count: int
    slot: int
    ticket: bytes
    final: bool
    # One blob per aux row on the final chunk from the designated writer.


BODIES = v1.shared_bodies(VERSION.transport_ver)
BODIES[(0x80, VERSION.transport_ver)] = Chunk


class Destination(msgspec.Struct, frozen=True):
    """The fields the common room lifecycle and the SHM sender consume."""

    endpoint: str
    dst_port: int
    required_dst_info_num: int
    decode_prefix_len: int
    pages: int
    generation: bytes
    peer: object
    is_dummy: bool = False
