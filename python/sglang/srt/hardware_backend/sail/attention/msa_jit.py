# SPDX-License-Identifier: Apache-2.0
"""Serialize msa_for_sail builds across tensor-parallel workers."""

import atexit
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


class _LockedJITEntry:
    """msa_for_sail JIT wrapper with per-process memo + cross-process file lock."""

    # Entries share an fd. Nested builds must not release the outer flock.
    _local = threading.RLock()
    _held_fds: set[int] = set()

    def __init__(
        self,
        fn: Callable,
        lock_fd: int,
    ):
        self._fn = fn
        self._lock_fd = lock_fd
        self._memo: Dict[Any, Any] = {}

    def __call__(self, *args, **kwargs):
        try:
            key = (args, frozenset(kwargs.items())) if args or kwargs else ()
            hash(key)
        except TypeError:
            key = None  # unhashable args: skip memo, always lock
        if key is not None:
            hit = self._memo.get(key)
            if hit is not None:
                return hit
        with self._local:
            if key is not None:
                hit = self._memo.get(key)
                if hit is not None:
                    return hit
            import fcntl

            outermost = self._lock_fd not in self._held_fds
            if outermost:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                self._held_fds.add(self._lock_fd)
            try:
                result = self._fn(*args, **kwargs)
            finally:
                if outermost:
                    self._held_fds.remove(self._lock_fd)
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            if key is not None:
                self._memo[key] = result
            return result


_jit_lock_installed = False

_JIT_MODULE_ENTRIES = (
    "get_plan_fn",
    "get_prepare_metadata_fn",
    "get_sparse_topk_module",
    "get_reduction_module",
)


def install_msa_jit_cross_process_lock() -> bool:
    """Serialize msa_for_sail JIT builds across TP worker processes. Idempotent."""
    global _jit_lock_installed
    if _jit_lock_installed:
        return True
    try:
        import msa_for_sail.api as msa_api
        import msa_for_sail.jit as msa_jit
    except Exception as err:
        logger.warning(
            "[MiniMaxSparse][SAIL MSA] cannot install the cross-process JIT lock "
            "(msa_for_sail import failed: %s).",
            err,
        )
        return False

    if not all(callable(getattr(msa_jit, name, None)) for name in _JIT_MODULE_ENTRIES):
        logger.warning("Unsupported msa_for_sail JIT API, skipping the JIT lock")
        return False
    cache_base = Path(msa_jit.CACHE_BASE)
    try:
        cache_base.mkdir(parents=True, exist_ok=True)
        lock_path = cache_base / ".jit_cross_process.lock"
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    except OSError as err:
        logger.warning(
            "[MiniMaxSparse][SAIL MSA] MSA JIT cache dir %s is not writable (%s); "
            "using the vendor cache without additional serialization.",
            cache_base,
            err,
        )
        return False

    # Wrap variant manager and module-level JIT entries; rebind api.py aliases.
    manager = getattr(msa_jit, "_variant_manager", None)
    if manager is not None and hasattr(manager, "get_variant"):
        manager.get_variant = _LockedJITEntry(manager.get_variant, lock_fd)
        for mod in (msa_jit, msa_api):
            if hasattr(mod, "get_fmha_variant"):
                mod.get_fmha_variant = manager.get_variant

    for name in _JIT_MODULE_ENTRIES:
        entry = _LockedJITEntry(getattr(msa_jit, name), lock_fd)
        setattr(msa_jit, name, entry)
        if hasattr(msa_api, name):
            setattr(msa_api, name, entry)

    # Keep lock fd alive for the process lifetime.
    atexit.register(os.close, lock_fd)
    _jit_lock_installed = True
    logger.info(
        "[MiniMaxSparse][SAIL MSA] cross-process JIT lock installed (%s).",
        cache_base / ".jit_cross_process.lock",
    )
    return True
