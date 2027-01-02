# SPDX-License-Identifier: Apache-2.0
"""Helpers for weight cache loads and the weights they share."""

from __future__ import annotations

import logging
import os
import signal
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.overrides import TorchFunctionMode

from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadFormat, LoadGroup
from sglang.srt.runtime_context import get_model, get_parallel, get_resources

from .protocol import get_ready_path, get_socket_path

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_loader.loader import BaseModelLoader

logger = logging.getLogger(__name__)


def assert_weight_cache_inactive(op: str) -> None:
    """Refuse ``op`` while the weight cache is active: the model weights are the
    daemon's, shared with every engine attached to it, so changing them in place
    would change them for all of them."""
    if get_resources().peer_snapshot_version is not None:
        raise RuntimeError(f"{op} is not supported with immutable peer snapshots")
    mode = get_model().weight_cache_mode
    if mode != "off":
        raise RuntimeError(
            f"[weight_cache] {op} is not supported while the weight cache is "
            f"active (--weight-cache-mode {mode}): model weights are shared with "
            "the daemon and every co-attached engine, so changing them in place "
            "would corrupt them all. Restart with --weight-cache-mode off to use "
            "this operation."
        )


def shares_weights(loader: Optional[BaseModelLoader]) -> bool:
    """Whether the weights that ``loader`` loaded or published are shared.

    Shared weights are read-only: nothing may write them in place (weight updates,
    EPLB rebalancing, releasing or restoring weight memory).
    """
    return bool(getattr(loader, "has_shared_weights", False))


def load_format_identity(fmt: Any) -> tuple[str, str]:
    """Canonical identity of a load format, including custom loader classes."""
    if isinstance(fmt, str):
        return ("format", LoadFormat(fmt.lower()).value)
    if isinstance(fmt, type):
        return ("class", f"{fmt.__module__}.{fmt.__qualname__}")
    raise ValueError(f"Unsupported load format {fmt!r}")


def resolve_load_group(load_group: LoadGroup) -> Optional[GroupCoordinator]:
    """The ranks that synchronize on one load, from ``LoadConfig.load_group``.

    WeightSnapshotLoader resolves this inside load_model() and reuses the same group
    for publish_snapshot().
    The default is every rank of a distributed run: each TP and PP rank, across
    nodes (EP and DP groups are subsets of those ranks and add none). A single
    process has no group (None), and an explicit None, as for collective
    loading, means each rank loads alone. A model that loads on one PP stage
    only, such as a draft, passes get_pp_stage_load_group(), taken before the
    draft's contexts change the parallel topology.
    """
    if load_group is _DEFAULT_LOAD_GROUP:
        return (
            get_parallel().world_group if torch.distributed.is_initialized() else None
        )
    return load_group


class MetaDeviceGuard(TorchFunctionMode):
    """Reject explicit accelerator placement that overrides the meta default."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if func is torch.Tensor.to and len(args) > 1:
            target = args[1]
            if isinstance(target, (str, int, torch.device)):
                device = target
            elif isinstance(target, torch.Tensor):
                device = target.device
        if (
            getattr(func, "__name__", None) in ("cuda", "xpu", "npu")
            or isinstance(device, int)
            or (device is not None and torch.device(device).type not in ("cpu", "meta"))
        ):
            raise RuntimeError(
                "Meta-device initialization attempted to allocate accelerator memory"
            )
        return func(*args, **kwargs)


def _read_ready_pid(ready_path: str) -> Optional[int]:
    """Read the daemon PID from a .ready file. Returns None if unreadable."""
    try:
        with open(ready_path) as f:
            for line in f:
                if line.startswith("pid="):
                    return int(line.strip().split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


def daemon_alive(pid: int) -> bool:
    """Whether the daemon process ``pid`` is still running.

    A zombie counts as exited. Where nothing reaps exited processes (e.g. a
    container whose PID 1 does not), a killed daemon stays a zombie, and
    signal 0 still succeeds on a zombie.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            proc_stat = f.read()
    except FileNotFoundError:
        # Exited since the signal check, unless there is no procfs at all.
        return not os.path.exists("/proc/self/stat")
    except OSError:
        return True  # unreadable: the signal check decides
    # The command name is in parentheses and may contain spaces and
    # parentheses itself, so the state is the first field after the last ")".
    fields = proc_stat[proc_stat.rfind(b")") + 1 :].split()
    return not fields or fields[0] not in (b"Z", b"X")


def cleanup_stale_daemon_files(device_uuid: str, *, force: bool = False) -> None:
    """Validate and clean up .ready/.sock files for a daemon's physical GPU.

    If the .ready file exists and the recorded PID is still alive, the daemon
    is still running — raise RuntimeError so the caller doesn't clobber it,
    unless ``force`` is set, in which case the running daemon is killed and its
    files are taken over (stale-takeover path for a wedged/orphaned daemon).
    If the PID is dead (or unreadable), the files are stale leftovers from a
    crashed/killed daemon and are safe to remove.
    """
    ready_path = get_ready_path(device_uuid)
    socket_path = get_socket_path(device_uuid)

    if not os.path.exists(ready_path) and not os.path.exists(socket_path):
        return

    pid = _read_ready_pid(ready_path) if os.path.exists(ready_path) else None

    if pid is not None and daemon_alive(pid):
        if not force:
            raise RuntimeError(
                f"Weight cache daemon for GPU {device_uuid} is already running "
                f"(pid={pid}, ready={ready_path}). Stop the existing daemon before "
                f"launching a new one, or pass force=True (--force) to kill it and "
                f"take over."
            )
        logger.warning(
            f"[weight_cache] force takeover: killing existing daemon pid={pid} "
            f"for GPU {device_uuid} and reclaiming its socket/ready files."
        )
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    for path in (ready_path, socket_path):
        if os.path.exists(path):
            os.unlink(path)
            logger.info(f"Removed stale daemon file: {path}")
