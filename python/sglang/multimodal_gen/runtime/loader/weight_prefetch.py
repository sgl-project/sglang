# SPDX-License-Identifier: Apache-2.0
"""Read checkpoint files into the OS page cache while the workers start.

Startup reads every resident weight once, and on a network volume one reader is
far below what the storage serves to many. The launcher starts helper processes
as soon as the server arguments name the model; they read the checkpoint in
parallel while the workers are still importing, so the loaders later find the
pages already resident.

This module is also the helper's entry point and must stay importable without
the rest of sglang: helpers run it as a plain script, without site-packages.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from typing import Callable

_CHUNK_BYTES = 32 << 20
# One process reads a network volume far below what it serves to several:
# measured on Modal B200 hosts, 8 x 4 was the fastest split of 32 readers.
_PROCESSES = 8
_THREADS_PER_PROCESS = 4
# Arbitrary; leaves room for the workers' own host memory while they load.
_MAX_PAGE_CACHE_FRACTION = 0.8


def _pipeline_root(
    model_path: str,
    *,
    revision: str | None,
    model_subfolder: str | None,
    model_variant: str | None,
) -> str | None:
    """The local directory whose model_index.json the pipeline will load, if known.

    A repository may keep several pipelines in partitions, and the pipeline
    class picks one. Only a choice the arguments spell out is followed: reading
    another partition would fill memory with weights nobody loads.
    """
    root = model_path
    if not os.path.isdir(root):
        # Only the launcher gets here; the helper script never needs site-packages.
        from huggingface_hub.errors import LocalEntryNotFoundError

        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            snapshot_download,
        )

        try:
            root = snapshot_download(root, revision=revision, local_files_only=True)
        except (LocalEntryNotFoundError, OSError, ValueError):
            return None

    def has_index(directory: str) -> bool:
        return os.path.isfile(os.path.join(directory, "model_index.json"))

    if model_subfolder is not None:
        chosen = os.path.join(root, model_subfolder)
        return chosen if has_index(chosen) else None
    partitions = [
        name for name in sorted(os.listdir(root)) if has_index(os.path.join(root, name))
    ]
    if not partitions:
        return root if has_index(root) else None
    named = [
        name for name in partitions if name.lower() == (model_variant or "").lower()
    ]
    return os.path.join(root, named[0]) if len(named) == 1 else None


def pipeline_weight_files(
    model_path: str,
    *,
    revision: str | None,
    model_subfolder: str | None,
    model_variant: str | None,
    component_overrides: dict[str, str],
) -> list[str]:
    """Local safetensors files of the components the pipeline index declares.

    An approximation the loaders refine. It never downloads, and a component
    whose override is not a local path is left out.
    """
    from sglang.multimodal_gen.runtime.managers.memory_managers.component_loading_order import (
        _list_component_safetensors_files,
    )

    root = _pipeline_root(
        model_path,
        revision=revision,
        model_subfolder=model_subfolder,
        model_variant=model_variant,
    )
    if root is None:
        return []
    with open(os.path.join(root, "model_index.json")) as f:
        model_index = json.load(f)
    files: list[str] = []
    for name, spec in model_index.items():
        if (
            name.startswith("_")
            or not isinstance(spec, list)
            or not spec
            or spec[0] is None
        ):
            continue
        component = component_overrides.get(name) or os.path.join(root, name)
        files.extend(
            _list_component_safetensors_files(component)
            # Some components keep their weights one folder down.
            or sorted(glob.glob(os.path.join(component, "*", "*.safetensors")))
        )
    return files


def _host_memory_headroom_bytes() -> int:
    # Import in the launcher only: helpers run with python -S.
    from sglang.multimodal_gen.runtime.managers.memory_managers.host_memory_budget import (
        host_memory_available_bytes,
    )

    return host_memory_available_bytes()


def _chunks(files: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    """(path, offset, length) pieces of at most _CHUNK_BYTES covering every file."""
    return [
        (path, offset, min(_CHUNK_BYTES, size - offset))
        for path, size in files
        for offset in range(0, size, _CHUNK_BYTES)
    ]


def start_weight_prefetch(
    paths: list[str],
    *,
    startup: ExitStack | None = None,
    on_done: Callable[[int, float], None] | None = None,
) -> int:
    """Start helper processes that read ``paths`` once, and return the bytes planned.

    Returns 0 without starting anything when there is nothing to read or the
    files would not fit in the page cache. ``on_done(bytes_read, seconds)`` runs
    on a background thread after the last helper exits successfully. The launcher
    discards the cleanup callbacks once its schedulers are ready.
    """
    # Hub caches link names to shared blobs; read each blob once.
    files = [
        (path, os.path.getsize(path))
        for path in sorted(set(map(os.path.realpath, paths)))
    ]
    total = sum(size for _, size in files)
    if not total or not hasattr(os, "preadv"):
        return 0
    chunks = _chunks(files)
    processes = min(_PROCESSES, len(chunks))
    readers = min(processes * _THREADS_PER_PROCESS, len(chunks))
    scratch_bytes = readers * max(length for _, _, length in chunks)
    if total + scratch_bytes > _MAX_PAGE_CACHE_FRACTION * _host_memory_headroom_bytes():
        return 0

    helpers = []

    def reap() -> None:
        bytes_read = 0
        for helper in helpers:
            output, _ = helper.communicate()
            bytes_read += int(output.strip() or 0)
        if on_done is not None and all(h.returncode == 0 for h in helpers):
            on_done(bytes_read, time.monotonic() - start)

    reaper = threading.Thread(target=reap, name="weight-prefetch-reap", daemon=True)

    def stop() -> None:
        for helper in helpers:
            helper.kill()
        # a partial spawn has no reaper yet. otherwise it alone drains stdout
        if reaper.ident is None:
            for helper in helpers:
                helper.communicate()
        else:
            reaper.join()

    with tempfile.TemporaryFile() as plan:
        plan.write(json.dumps(files).encode())
        plan.flush()
        try:
            for index in range(processes):
                helpers.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-S",
                            os.path.abspath(__file__),
                            str(index),
                            str(processes),
                            str(_THREADS_PER_PROCESS),
                            str(os.getpid()),
                        ],
                        stdin=plan,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )
                )
            start = time.monotonic()
            reaper.start()
        except BaseException:
            stop()
            raise

    if startup is not None:
        startup.callback(stop)
    return total


def _read_share(
    chunks: list[tuple[str, int, int]], index: int, stride: int, threads: int
) -> int:
    """Read every ``stride``-th chunk from ``index`` and return the bytes read."""
    share = chunks[index::stride]
    if not share:
        return 0
    buffer_size = max(length for _, _, length in share)
    cursor = iter(share)
    lock = threading.Lock()
    fds: dict[str, int] = {}
    bytes_read = 0

    def worker() -> None:
        nonlocal bytes_read
        view = memoryview(bytearray(buffer_size))
        while True:
            with lock:
                job = next(cursor, None)
                if job is None:
                    return
                path, offset, length = job
                fd = fds.get(path)
                if fd is None:
                    fd = fds[path] = os.open(path, os.O_RDONLY)
            done = 0
            while done < length:
                got = os.preadv(fd, [view[done:length]], offset + done)
                if got <= 0:
                    break
                done += got
            with lock:
                bytes_read += done

    workers = [threading.Thread(target=worker) for _ in range(min(threads, len(share)))]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    for fd in fds.values():
        os.close(fd)
    return bytes_read


def _exit_with_parent(launcher_pid: int) -> None:
    """Ask Linux to kill this helper when the launcher that started it dies.

    A copy of ``runtime.utils.process.kill_itself_when_parent_died``, which the
    helper cannot import: it runs without site-packages.
    """
    try:
        import ctypes
        import signal

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != launcher_pid:
            sys.exit(0)
    except OSError:
        pass


def _main(argv: list[str]) -> None:
    index, stride, threads, launcher_pid = map(int, argv)
    _exit_with_parent(launcher_pid)
    # All children inherit the same open file description; pread leaves its offset alone.
    files = json.loads(os.pread(0, os.fstat(0).st_size, 0))
    print(_read_share(_chunks(files), index, stride, threads), flush=True)


if __name__ == "__main__":
    _main(sys.argv[1:])
