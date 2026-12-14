"""PD control-plane hv1 header (``Header Ver`` 1) and its message codec.

An hv1 message is frame 0 = 8-byte header || MessagePack body, then one ZMQ
frame per blob the body references. A legacy frame 0 never starts with byte
0xFF. Which body struct a ``(Msg Type, Transport Ver)`` pair carries is each
transport's choice, made in its ``wire`` package.
"""

from __future__ import annotations

import enum
import struct
from typing import Dict, List, NoReturn, Optional, Sequence, Tuple, Type

import msgspec
import numpy as np

from sglang.srt.disaggregation.common.messages import Inbound, WireError
from sglang.srt.disaggregation.common.negotiation import SupportedVersions, WireVersion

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
    BOOTSTRAP_REBIND = 0x0C


def has_wire_header(frame0: bytes) -> bool:
    """Whether frame 0 starts with the marker byte every Header Ver >= 1
    carries; a legacy frame 0 never does."""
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
        self._headers: Dict[Tuple[Type[msgspec.Struct], WireVersion], bytes] = {}
        # Decode's one lookup: every header this codec accepts, less the
        # marker byte (has_wire_header checks it), to its version and body
        # decoder.
        # A header that passes every check in _reject is exactly one of these.
        self._by_header: Dict[bytes, Tuple[WireVersion, msgspec.msgpack.Decoder]] = {}
        for (msg_type, transport_ver), body in bodies.items():
            decoder = msgspec.msgpack.Decoder(body)
            for version in self._accepted.values():
                if version.transport_ver != transport_ver:
                    continue
                header = _HEADER.pack(
                    WIRE_MARKER,
                    version.header_ver,
                    transport,
                    msg_type,
                    version.transport_ver,
                    0,
                )
                self._headers[(body, version)] = header
                self._by_header[header[1:]] = (version, decoder)

    def speaks(self, body: Type[msgspec.Struct], version: WireVersion) -> bool:
        """Whether ``version`` defines a message with this body."""
        return (body, version) in self._headers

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
        """Raises ValueError on a message to drop: WireError, msgspec.DecodeError,
        or the UnicodeDecodeError msgspec before 0.23 raises for a str field
        that is not UTF-8."""
        frame0 = frames[0]
        entry = self._by_header.get(frame0[1:HEADER_SIZE])
        if entry is None:
            self._reject(frame0)
        version, decoder = entry
        # The body is small (blobs travel as their own frames), so a bytes
        # slice is cheaper than a memoryview.
        body = decoder.decode(frame0[HEADER_SIZE:])
        return Inbound(version, body, frames[1:])

    def _reject(self, frame0: bytes) -> NoReturn:
        """Raises the WireError naming why decode found no entry for frame0's
        header."""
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
        raise WireError(f"unknown message type {msg_type:#x} at {version}")
