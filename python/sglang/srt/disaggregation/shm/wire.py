"""SHM transport version 2 keeps the common v1 header and control bodies."""

import msgspec

from sglang.srt.disaggregation.common import v1
from sglang.srt.disaggregation.common.negotiation import WireVersion

# The head-major payload is incompatible with the earlier row-major transfer.
VERSION = WireVersion(1, 2)


class Export(msgspec.Struct, array_like=True, frozen=True, forbid_unknown_fields=True):
    name: str
    total_heads: int
    head_bytes: int
    page_size: int


class Target(msgspec.Struct, frozen=True):
    peer: object
    rank: int
    tp: int
    first: int
    count: int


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
    target: Target
    is_dummy: bool = False
