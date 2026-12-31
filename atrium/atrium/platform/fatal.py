# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Error-only process termination; diagnostics never wait on the process's logging pipes.

The reason goes to ``exit70-<host>-<pid>.txt`` in the directory ``set_identity`` named at startup (the rank's log
directory), ``/tmp`` before that. ``set_identity`` opens that file at startup, so a stop only writes to the open file
and exits: no open or lookup (a metadata request on a network file system such as Lustre or NFS) between a failed post
and the exit. This is for liveness only: the append itself may still take the file system's lock (Lustre locks the
file's end for an O_APPEND write), and O_NONBLOCK does nothing for a regular file. The file is removed at a clean exit
while still empty; a process killed outright (SIGKILL) leaves it empty, so an empty file is no stop: only a file with
a ``reason=`` line is. Without an open file (no identity yet, or the open failed) a stop opens it then, O_NONBLOCK |
O_NOFOLLOW, and writes only to a regular file: a FIFO or a link cannot hold or redirect the stop. The native
libraries get the same descriptor at startup (``reason_fd``); a later ``set_identity`` puts its file on that same
descriptor number."""
import atexit
import contextlib
import os
import socket
import stat

_IDENTITY = {"directory": "/tmp", "rank": None, "fd": -1, "path": None}
_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK | os.O_NOFOLLOW


def _path(directory) -> str:
    return os.path.join(directory, f"exit70-{socket.gethostname()}-{os.getpid()}.txt")


def _drop_if_empty(path) -> None:
    try:
        if os.stat(path).st_size == 0:
            os.unlink(path)
    except OSError:
        pass


def set_identity(directory, rank=None) -> None:
    """Startup, before any transfer: where a stop's reason goes, the rank it names, and its file, opened now. Called
    again, the new file takes the descriptor number the first one had (``dup2``), which the native libraries hold; a new
    file that cannot be opened leaves the earlier one in place, with its directory and rank."""
    directory = directory or "/tmp"
    old_fd, old_path = _IDENTITY["fd"], _IDENTITY["path"]
    path, fd = _path(directory), -1
    try:
        fd = os.open(path, _FLAGS | os.O_CLOEXEC, 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            fd = -1
        elif old_fd >= 0:
            os.dup2(fd, old_fd, inheritable=False)
            os.close(fd)
            fd = old_fd
    except OSError:
        if fd >= 0 and fd != old_fd:
            with contextlib.suppress(OSError):
                os.close(fd)
        fd = -1
    if fd < 0:
        return
    _IDENTITY.update(directory=directory, rank=rank, fd=fd, path=path)
    atexit.register(_drop_if_empty, path)
    if old_path is not None and old_path != path:
        _drop_if_empty(old_path)


def reason_directory() -> str:
    return _IDENTITY["directory"]


def reason_fd() -> int:
    """The reason file opened at startup (``set_identity``), or -1."""
    return _IDENTITY["fd"]


def fatal_exit(reason, *, rank=None, group=None, directory=None):
    """Best-effort private regular-file reason, then exit 70 without running owner cleanup."""
    fd = None
    try:
        pid = os.getpid()
        name = _IDENTITY["rank"] if rank is None else rank
        line = f"reason={reason} rank={name} pid={pid} group={group}\n".encode()
        if directory is None and _IDENTITY["fd"] >= 0:
            os.write(_IDENTITY["fd"], line)
        else:
            fd = os.open(_path(_IDENTITY["directory"] if directory is None else directory), _FLAGS, 0o600)
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.write(fd, line)
    except BaseException:
        pass
    finally:
        try:
            if fd is not None:
                os.close(fd)
        except BaseException:
            pass
        finally:
            os._exit(70)
