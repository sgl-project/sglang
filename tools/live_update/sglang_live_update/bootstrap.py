"""Re-exec the server from its engine-owned package before importing worker code."""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from sglang_live_update import recorder
from sglang_live_update.source_tree import SourceTree

from sglang.srt.environ import envs

_CUSTOM_AR = "sglang.srt.distributed.device_communicators.custom_all_reduce"
_ROOT = "SGLANG_LIVE_UPDATE_PKG_ROOT"
_RECORDS = "SGLANG_LIVE_UPDATE_RECORD_DIR"


def _select_work_parent():
    """Prefer a job-private local TMPDIR, then executable node-local scratch."""
    default = Path(tempfile.gettempdir()).resolve()
    for parent in dict.fromkeys((default, Path("/tmp"), Path("/dev/shm"))):
        if parent.parts[1:2] not in (("tmp",), ("dev",)) or not os.access(
            parent, os.W_OK | os.X_OK
        ):
            continue
        if (
            not os.statvfs(parent).f_flag & os.ST_NOEXEC
            and shutil.disk_usage(parent).free >= 512 << 20
        ):
            return parent
    return default


def launch_from_copy(argv, *, module="sglang.launch_server"):
    root = Path(find_spec("sglang").origin).resolve().parent
    if envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get():
        if (
            str(root) != envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get()
            or not recorder.get_out_dir()
        ):
            raise RuntimeError("Live update launch did not use its isolated package")
        return
    with tempfile.TemporaryDirectory(
        prefix="sglang-live-", dir=_select_work_parent()
    ) as tmp:
        work = Path(tmp)
        # CoW reflink (with copy2 fallback) isolates the engine tree from in-place
        # edits to the user's checkout while staying fast on XFS/btrfs.
        tree = SourceTree.copy_from(root, work / "sglang")
        (work / "records").mkdir(mode=0o700)
        (work / ".owner").write_text(str(os.getpid()))
        # Do NOT force PYTHONDONTWRITEBYTECODE=1: SourceTree._replace explicitly
        # invalidates .pyc files on edit, so child processes and warm restarts
        # retain normal bytecode caching unless the caller disables it.
        env = {
            **os.environ,
            _ROOT: tree.root,
            _RECORDS: str(work / "records"),
            "SGLANG_LIVE_UPDATE_GEN": "0",
            "SGLANG_LIVE_UPDATE_WEIGHT_GEN": "",
            "SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION": "0",
        }
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(work), env.get("PYTHONPATH")))
        )
        os.execve(
            sys.executable,
            [sys.executable, "-P", "-m", module, *argv],
            env,
        )


def _select_all_reduce(selected, *args, **kwargs):
    from sglang.srt.runtime_context import get_context, get_exec, live_update_enabled_of
    from sglang.srt.utils import is_cuda

    # Only the V2 branch of the original dispatcher imports the JIT module.
    v2 = sys.modules.get(f"{_CUSTOM_AR}_v2")
    if (
        v2 is not None
        and selected is v2.CustomAllReduceV2
        and is_cuda()
        and get_context().is_config_namespace_published("exec")
        and live_update_enabled_of(get_exec().features)
    ):
        from sglang_live_update.all_reduce import LiveUpdateAllReduce

        return LiveUpdateAllReduce
    return selected


def arm_from_copy():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    root = Path(find_spec("sglang").origin).resolve().parent
    work = root.parent
    if (
        str(root) != envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get()
        or not work.name.startswith("sglang-live-")
        or work.stat().st_uid != os.getuid()
        or work.stat().st_mode & 0o077
        or str(work / "records") != envs.SGLANG_LIVE_UPDATE_RECORD_DIR.get()
    ):
        raise RuntimeError("Invalid live update environment")
    if (work / ".owner").read_text() == str(os.getpid()):
        atexit.register(shutil.rmtree, work, ignore_errors=True)
    # load_plugins applies this in each worker before process groups are built.
    HookRegistry.register(
        f"{_CUSTOM_AR}.dispatch_custom_allreduce",
        _select_all_reduce,
        HookType.AFTER,
    )
    recorder.arm(envs.SGLANG_LIVE_UPDATE_RECORD_DIR.get())
