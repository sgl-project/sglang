"""PD control-plane hv1 header (``Header Ver`` 1) and its message codec.

An hv1 message is frame 0 = 8-byte header || MessagePack body, then one ZMQ
frame per blob the body references. A legacy frame 0 never starts with byte
0xFF. Which body struct a ``(Msg Type, Transport Ver)`` pair carries is each
transport's choice, made in its ``wire`` package.
"""

from __future__ import annotations

import enum
import struct
from typing import Dict, List, Optional, Sequence, Tuple, Type

import msgspec
import numpy as np

from sglang.srt.disaggregation.common.messages import (
    Inbound,
    WireError,
    WireVersion,
)
from sglang.srt.disaggregation.common.negotiation import SupportedVersions

# ======== hv1 header ========

WIRE_MARKER = 0xFF
# Marker, Header Ver, Trans, Msg Type, Transport Ver, Reserved; big-endian.
_HEADER = struct.Struct(">BBBBHH")
HEADER_SIZE = _HEADER.size


class TransportId(enum.IntEnum):
    FAKE = 0
    MOONCAKE = 1
    NIXL = 2
    MORI = 3
    ASCEND = 4


class MsgType(enum.IntEnum):
    # 0x01-0x7F shared; 0x80-0xFE transport-private.
    REGISTER = 0x01
    TRANSFER = 0x02
    KV_STATUS = 0x03
    ABORT = 0x04
    ABORT_ACK = 0x05
    CHUNK_READY = 0x06
    STAGING_REQ = 0x07
    STAGING_RSP = 0x08
    WATERMARK = 0x09
    AUX_DATA = 0x0A
    BOOTSTRAP = 0x0B


def is_hv1(frame0: bytes) -> bool:
    return len(frame0) > 0 and frame0[0] == WIRE_MARKER


def peek_msg_type(frame0: bytes) -> Optional[int]:
    """An hv1 message's type, read without validating or decoding it."""
    return frame0[3] if len(frame0) >= HEADER_SIZE else None


def _encode_numpy_int(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    raise NotImplementedError(f"Cannot encode {type(obj)} in a PD control message")


class WireCodec:
    """Encodes and decodes one transport's hv1 messages."""

    _encoder = msgspec.msgpack.Encoder(enc_hook=_encode_numpy_int)

    def __init__(
        self,
        *,
        transport: TransportId,
        versions: SupportedVersions,
        bodies: Dict[Tuple[MsgType, int], Type[msgspec.Struct]],
    ):
        self.transport = transport
        self.versions = versions
        self._decoders = {
            key: msgspec.msgpack.Decoder(body) for key, body in bodies.items()
        }
        # Every (Header Ver, Transport Ver) a header may carry, built once so decode
        # neither checks ranges nor allocates a WireVersion per message. Header Ver 0
        # is legacy, which never carries a header.
        self._accepted = {
            (header_ver, transport_ver): WireVersion(
                header_ver=header_ver, transport_ver=transport_ver
            )
            for header_ver, (lowest, highest) in versions.items()
            if header_ver > 0
            for transport_ver in range(lowest, highest + 1)
        }
        # The header bytes of each (body struct, version) pair, packed once;
        # a body is only sent in a version whose Transport Ver defines it.
        self._headers = {
            (body, version): _HEADER.pack(
                WIRE_MARKER,
                version.header_ver,
                transport,
                msg_type,
                version.transport_ver,
                0,
            )
            for (msg_type, transport_ver), body in bodies.items()
            for version in self._accepted.values()
            if version.transport_ver == transport_ver
        }

    def accepts(self, version: WireVersion) -> bool:
        return version in self._accepted

    def encode(
        self,
        body: msgspec.Struct,
        *,
        version: WireVersion,
        blobs: Sequence[bytes] = (),
    ) -> List[bytes]:
        header = self._headers.get((type(body), version))
        if header is None:
            raise ValueError(f"{type(body).__name__} is not a message of {version}")
        return [header + self._encoder.encode(body), *blobs]

    def decode(self, frames: Sequence[bytes]) -> Inbound:
        """Raises WireError or msgspec.DecodeError on a message to drop."""
        frame0 = frames[0]
        if len(frame0) < HEADER_SIZE:
            raise WireError(f"header of {len(frame0)} bytes")
        _, header_ver, transport, msg_type, transport_ver, reserved = (
            _HEADER.unpack_from(frame0)
        )
        if reserved != 0:
            raise WireError(f"reserved header field {reserved}")
        if transport != self.transport:
            raise WireError(
                f"transport {transport}, expected {self.transport.name.lower()}"
            )
        version = self._accepted.get((header_ver, transport_ver))
        if version is None:
            raise WireError(
                f"unsupported version {(header_ver, transport_ver)}, "
                f"speaks {self.versions}"
            )
        decoder = self._decoders.get((msg_type, transport_ver))
        if decoder is None:
            raise WireError(f"unknown message type {msg_type:#x} at {version}")
        # The body is small (blobs travel as their own frames), so a bytes
        # slice is cheaper than a memoryview.
        body = decoder.decode(frame0[HEADER_SIZE:])
        return Inbound(version, body, frames[1:])
