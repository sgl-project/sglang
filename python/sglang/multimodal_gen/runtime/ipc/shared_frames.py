# SPDX-License-Identifier: Apache-2.0
"""Hand camera frames to local workers by reference instead of by value.

Frames live in append-only memfd segments. A segment has no name another user
could guess, and opening it through ``/proc/<pid>/fd`` needs ptrace read access
to its owner. A published range is never rewritten, and a mapping keeps its
pages, so the owner may drop a frame while a worker still reads it. The kernel
frees a segment with its last descriptor and mapping, also after SIGKILL.
"""

from __future__ import annotations

import fcntl
import math
import os
import threading
import weakref
from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.distributed as dist
from blake3 import blake3

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

try:
    from os import memfd_create
except ImportError:  # not Linux, or Python was built against glibc before 2.27
    memfd_create = None

logger = init_logger(__name__)

# An episode keeps up to one segment of dropped frames alive, and every segment
# holds one descriptor. A larger frame set gets a segment of its own size.
SEGMENT_BYTES = 32 << 20

# linux/fcntl.h values, absent from fcntl when Python was built on old headers
_F_ADD_SEALS = 1033
_F_SEAL_SHRINK = 0x2
_F_SEAL_GROW = 0x4


class FrameSegment:
    """One memfd with a read-only mapping. Owns ``fd`` and closes it when dropped."""

    def __init__(self, fd: int, capacity: int) -> None:
        weakref.finalize(self, os.close, fd)
        self.fd = fd
        self.capacity = capacity
        self.used = 0
        self.identity = _identity(fd)
        # torch maps without keeping a second descriptor, unlike the mmap module
        pages = torch.from_file(
            f"/proc/self/fd/{fd}", shared=False, size=capacity, dtype=torch.uint8
        ).numpy()
        pages.flags.writeable = False
        self.pages = pages

    def frame(
        self, offset: int, shape: tuple[int, ...], digest: bytes | None
    ) -> SharedFrame:
        flat = self.pages[offset : offset + math.prod(shape)]
        frame = flat.reshape(shape).view(SharedFrame)
        frame.segment, frame.offset, frame.digest = self, offset, digest
        return frame


class SharedFrame(np.ndarray):
    """Read-only uint8 frame that pickles as a reference to its shared pages."""

    segment: FrameSegment | None
    offset: int
    digest: bytes | None

    def __array_finalize__(self, obj: object) -> None:
        # a view or copy covers other bytes, so it pickles by value
        self.segment, self.offset, self.digest = None, 0, None

    def __reduce_ex__(self, protocol: int):
        segment = self.segment
        if segment is None:
            return super().__reduce_ex__(protocol)
        # name this process: a receiver that forwards the frame owns a descriptor
        source = (os.getpid(), segment.fd, segment.identity, segment.capacity)
        return _attach_frame, (source, self.offset, self.shape, self.digest)


class FrameWriter:
    """Appends frames to shared segments, or leaves them private without space."""

    def __init__(self) -> None:
        self._segment: FrameSegment | None = None
        # a cancelled caller leaves its write running in a thread
        self._lock = threading.Lock()

    def write(
        self, frames: Sequence[np.ndarray | None], *, with_digest: bool = False
    ) -> list[np.ndarray | None]:
        try:
            with self._lock:
                return self._append(frames, with_digest)
        except (OSError, RuntimeError) as exc:
            logger.warning_once(f"Sending camera frames inline: {exc}")
            return list(frames)

    def _append(
        self, frames: Sequence[np.ndarray | None], with_digest: bool
    ) -> list[np.ndarray | None]:
        total = sum(frame.nbytes for frame in frames if frame is not None)
        segment = self._segment
        if segment is None or segment.used + total > segment.capacity:
            segment = self._segment = _create_segment(max(SEGMENT_BYTES, total))
        offset = segment.used
        shared: list[np.ndarray | None] = []
        for frame in frames:
            if frame is None:
                shared.append(None)
                continue
            pixels = np.ascontiguousarray(frame)
            if os.pwrite(segment.fd, pixels, offset) != frame.nbytes:
                raise OSError("short write to a shared frame segment")
            digest = frame_digest(frame) if with_digest else None
            shared.append(segment.frame(offset, frame.shape, digest))
            offset += frame.nbytes
        segment.used = offset
        return shared


def frame_digest(frame: np.ndarray) -> bytes:
    """Content digest of a uint8 frame over its shape and pixels."""
    if isinstance(frame, SharedFrame) and frame.digest is not None:
        return frame.digest
    hasher = blake3(repr(frame.shape).encode())
    hasher.update(np.ascontiguousarray(frame))
    return hasher.digest()


def resident_bytes(frames: Iterable[np.ndarray | None]) -> int:
    """Memory the frames keep alive. A shared segment counts once, in full."""
    segments: dict[int, int] = {}
    private = 0
    for frame in frames:
        if isinstance(frame, SharedFrame) and frame.segment is not None:
            segments[id(frame.segment)] = frame.segment.used
        elif frame is not None:
            private += frame.nbytes
    return private + sum(segments.values())


def can_share_frames(worker_pids: Sequence[int]) -> bool:
    """Whether the workers can open descriptors of this process.

    That needs ptrace read access. It is symmetric between processes with the same
    credentials, so this process compares them and tries the reverse access.
    """
    if not worker_pids or memfd_create is None:
        return False
    try:
        own = _credentials(os.getpid())
        return all(_credentials(pid) == own for pid in worker_pids)
    except OSError:
        return False


def frames_attached(
    frames: Iterable[np.ndarray], group: dist.ProcessGroup | None
) -> bool:
    """Whether every rank of the CPU ``group`` holds the pixels of every frame."""
    attached = all(frame.size for frame in frames)
    if group is None:
        return attached
    agreed = torch.tensor([int(attached)])
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    return bool(agreed.item())


def _credentials(pid: int) -> list[str]:
    fields = ("Uid:", "Gid:", "CapPrm:")
    with open(f"/proc/{pid}/status") as status:
        lines = [line for line in status if line.startswith(fields)]
    # reading a namespace link needs the same ptrace access as opening a descriptor
    return [*lines, os.readlink(f"/proc/{pid}/ns/user")]


def _identity(fd: int) -> tuple[int, int]:
    stat = os.fstat(fd)
    return stat.st_dev, stat.st_ino


def _create_segment(capacity: int) -> FrameSegment:
    fd = memfd_create("sglang-frames", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.fchmod(fd, 0o600)
        os.ftruncate(fd, capacity)
        # a fixed size means no reader can fault past the end
        fcntl.fcntl(fd, _F_ADD_SEALS, _F_SEAL_SHRINK | _F_SEAL_GROW)
    except OSError:
        os.close(fd)
        raise
    return FrameSegment(fd, capacity)


_attached: weakref.WeakValueDictionary[tuple, FrameSegment] = (
    weakref.WeakValueDictionary()
)


def _attach_segment(source: tuple) -> FrameSegment:
    segment = _attached.get(source)
    if segment is not None:
        return segment
    pid, remote_fd, identity, capacity = source
    fd = os.open(f"/proc/{pid}/fd/{remote_fd}", os.O_RDONLY | os.O_CLOEXEC)
    # the owner may have closed the segment and reused the descriptor number
    if _identity(fd) != identity:
        os.close(fd)
        raise OSError("the shared frame segment was released")
    segment = _attached[source] = FrameSegment(fd, capacity)
    return segment


def _attach_frame(
    source: tuple, offset: int, shape: tuple[int, ...], digest: bytes | None
) -> SharedFrame:
    try:
        return _attach_segment(source).frame(offset, shape, digest)
    except (OSError, RuntimeError) as exc:
        # An empty frame lets all ranks reject the request together. Raising
        # here would leave the other ranks waiting in the next collective.
        logger.warning("Could not map a shared camera frame: %s", exc)
        return np.empty((0, 0, 3), np.uint8).view(SharedFrame)
