"""Record the JIT modules a deployment loads, and rebuild them in parallel next start.

On a cold cache each module compiles the first time a forward reaches it, one
after another: Kimi-K3.1 at TP8 on B300 builds 37 modules that way, ~230 s of
serial nvcc spread over autotune and CUDA graph capture. The cache goes cold
whenever its key moves (a torch, FlashInfer or toolkit upgrade, an edited
header, a fresh image over a persisted cache root), while the set of modules a
deployment needs mostly does not.

So `load_jit` appends each request it serves to a small manifest, and the next
start replays the manifest on a thread pool before the model loads. Replay only
fills the cache: an entry that no longer builds is skipped, a module the run
needs but the manifest lacks still compiles on first use, and the build lock
keeps ranks and replay threads from compiling one variant twice.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import logging
import os
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_manifest: Optional[pathlib.Path] = None
_recorded: set = set()

# Keyword arguments of `load_jit` whose items are pairs.
_PAIR_LISTS = ("cpp_wrappers", "cuda_wrappers")


def _encode(args: tuple, kwargs: Dict[str, Any]) -> str:
    return json.dumps(
        {"args": [str(a) for a in args], "kwargs": kwargs},
        sort_keys=True,
        separators=(",", ":"),
    )


def _decode(line: str) -> tuple[list, Dict[str, Any]]:
    entry = json.loads(line)
    kwargs = entry["kwargs"]
    for name in _PAIR_LISTS:
        if kwargs.get(name) is not None:
            kwargs[name] = [tuple(pair) for pair in kwargs[name]]
    return entry["args"], kwargs


def set_manifest(path: Optional[os.PathLike]) -> None:
    """Record this process's `load_jit` requests into ``path``; the first call wins,
    so a draft model's modules join its target's manifest."""
    global _manifest
    with _lock:
        if _manifest is None and path is not None:
            _manifest = pathlib.Path(path)
            # Only requests the manifest lacks are appended, so it stays bounded.
            _recorded.update(_read(_manifest))


def record(args: tuple, kwargs: Dict[str, Any]) -> None:
    """Append one `load_jit` request to the manifest, once per process."""
    if _manifest is None:
        return
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    try:
        line = _encode(args, kwargs)
    except TypeError:  # an argument that is not plain data: never replayable
        return
    with _lock:
        if line in _recorded:
            return
        _recorded.add(line)
        try:
            _manifest.parent.mkdir(parents=True, exist_ok=True)
            with open(_manifest, "a") as f:
                # One append per line under an exclusive lock: concurrent ranks
                # never interleave, and readers dedupe repeated lines.
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(line + "\n")
        except OSError as e:
            logger.debug("Cannot record JIT request to %s: %s", _manifest, e)


def _read(path: pathlib.Path) -> List[str]:
    try:
        with open(path) as f:
            return list(dict.fromkeys(line.strip() for line in f if line.strip()))
    except OSError:
        return []


def _build(line: str, device: Optional[int]) -> bool:
    import torch

    from sglang.kernels.jit.utils.compile.loader import load_jit

    try:
        args, kwargs = _decode(line)
        # A new thread starts on device 0; keep any CUDA call on this rank's GPU.
        guard = (
            contextlib.nullcontext() if device is None else torch.cuda.device(device)
        )
        with guard:
            load_jit(*args, **kwargs)
        return True
    except Exception as e:  # stale entry: the first real use reports real errors
        logger.debug("JIT prewarm skipped an entry: %s", e)
        return False


def start_replay(
    path: os.PathLike, max_workers: Optional[int] = None
) -> Optional[threading.Thread]:
    """Build every module in ``path`` on a background thread pool; returns the
    thread, or None when there is nothing to replay."""
    path = pathlib.Path(path)
    lines = _read(path)
    if not lines:
        return None
    import torch

    device = torch.cuda.current_device() if torch.cuda.is_available() else None

    def run() -> None:
        from sglang.kernels.jit.utils.compile.parallel import parallel_compile

        start = time.perf_counter()
        built = parallel_compile(
            (functools.partial(_build, line, device) for line in lines),
            max_workers=max_workers,
        )
        logger.info(
            "JIT prewarm: %d of %d recorded modules ready in %.1f s (%s)",
            sum(built),
            len(lines),
            time.perf_counter() - start,
            path,
        )

    thread = threading.Thread(target=run, name="jit-prewarm", daemon=True)
    thread.start()
    return thread
