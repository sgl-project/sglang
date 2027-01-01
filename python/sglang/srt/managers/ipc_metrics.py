"""Optional delivery timestamps for local, metrics-enabled IPC paths.

The framing matches the scheduler-to-router and router-to-detokenizer proposals
(#51404, #49287): the payload frame uses the existing IPC codec and is followed
by one 33-byte metadata frame (8-byte big-endian monotonic nanoseconds,
version 1, then a 24-byte clock-domain identity).
"""

import hashlib
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple

import zmq
import zmq.asyncio

from sglang.srt.managers.io_struct import async_sock_recv, sock_recv, sock_send

_CLOCK_DOMAIN_BYTES = 24
_METADATA_VERSION = 1
_METADATA_BYTES = 8 + 1 + _CLOCK_DOMAIN_BYTES


def read_clock_domain() -> Optional[bytes]:
    """Identify this process's Linux boot and monotonic time namespace.

    Read once in each sender/receiver process, not in a parent before fork:
    a child can run in a different time namespace. Unknown domains are not
    eligible for delivery observations.
    """
    if sys.platform != "linux":
        return None
    try:
        boot_id = uuid.UUID(
            Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        ).bytes
        namespace = os.readlink("/proc/self/ns/time")
        if not namespace.startswith("time:[") or not namespace.endswith("]"):
            return None
        namespace_inode = int(namespace[6:-1]).to_bytes(8, "big")
        return hashlib.sha256(boot_id + namespace_inode).digest()[:_CLOCK_DOMAIN_BYTES]
    except (OSError, ValueError, OverflowError):
        return None


def sock_send_with_timestamp(
    socket: zmq.Socket, obj: Any, *, clock_domain: bytes
) -> None:
    """Send the existing payload codec plus an atomic metadata frame.

    The timestamp is taken before serialization, so the measured interval
    includes encoding, the ZMQ send, queueing and decoding on the receiver.
    """
    if len(clock_domain) != _CLOCK_DOMAIN_BYTES:
        raise ValueError("Invalid monotonic clock-domain identity length")
    metadata = (
        time.monotonic_ns().to_bytes(8, "big")
        + bytes([_METADATA_VERSION])
        + clock_domain
    )
    sock_send(socket, obj, flags=zmq.SNDMORE)
    socket.send(metadata)


def _verified_timestamp(
    frames: List[bytes], expected_clock_domain: Optional[bytes]
) -> Optional[int]:
    if expected_clock_domain is None or len(frames) != 1:
        return None
    metadata = frames[0]
    if (
        len(metadata) != _METADATA_BYTES
        or metadata[8] != _METADATA_VERSION
        or metadata[9:] != expected_clock_domain
    ):
        return None
    return int.from_bytes(metadata[:8], "big")


def sock_recv_with_timestamp(
    socket: zmq.Socket, *, expected_clock_domain: Optional[bytes]
) -> Tuple[Optional[int], Any]:
    """Decode a payload and return only a clock-verified send timestamp.

    Legacy single-frame messages and unverified metadata stay routable. All
    extra frames are drained so the next receive starts at a payload.
    """
    obj = sock_recv(socket)
    frames = []
    while socket.getsockopt(zmq.RCVMORE):
        frames.append(socket.recv())
    return _verified_timestamp(frames, expected_clock_domain), obj


async def async_sock_recv_with_timestamp(
    socket: zmq.asyncio.Socket, *, expected_clock_domain: Optional[bytes]
) -> Tuple[Optional[int], Any]:
    """Async variant of ``sock_recv_with_timestamp`` for zmq.asyncio sockets."""
    obj = await async_sock_recv(socket)
    frames = []
    while socket.getsockopt(zmq.RCVMORE):
        frames.append(await socket.recv())
    return _verified_timestamp(frames, expected_clock_domain), obj
