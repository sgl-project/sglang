"""Re-exec the server from its engine-owned package before importing worker code."""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

from sglang.srt.environ import envs
from sglang.srt.live_update import recorder
from sglang.srt.live_update.source_tree import SourceTree

_ROOT = "SGLANG_LIVE_UPDATE_PKG_ROOT"
_RECORDS = "SGLANG_LIVE_UPDATE_RECORD_DIR"
_REMOTE = {
    "nfs",
    "nfs4",
    "lustre",
    "cifs",
    "beegfs",
    "ceph",
    "wekafs",
    "gpfs",
    "fuse.sshfs",
    "glusterfs",
}


def _fs_type_for_path(path, mounts_path="/proc/mounts"):
    best = (0, "")
    try:
        with open(mounts_path, encoding="utf8", errors="replace") as mounts:
            for line in mounts:
                fields = line.split()
                if len(fields) >= 3 and path.is_relative_to(
                    fields[1].replace("\\040", " ")
                ):
                    best = max(best, (len(fields[1]), fields[2]))
    except OSError:
        return None
    return best[1]


def _select_work_parent(*, mounts_path="/proc/mounts"):
    default = Path(tempfile.gettempdir()).resolve()
    for parent in (default, Path("/tmp"), Path("/dev/shm")):
        if _fs_type_for_path(parent, mounts_path) in _REMOTE or not os.access(
            parent, os.W_OK | os.X_OK
        ):
            continue
        if (
            not os.statvfs(parent).f_flag & getattr(os, "ST_NOEXEC", 0)
            and shutil.disk_usage(parent).free >= 512 << 20
        ):
            return parent
    return default


def launch_from_copy(argv):
    root = Path(__file__).resolve().parents[2]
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
        tree = SourceTree.copy_from(root, work / "sglang")
        (work / "records").mkdir(mode=0o700)
        (work / ".owner").write_text(str(os.getpid()))
        env = {
            **os.environ,
            _ROOT: tree.root,
            _RECORDS: str(work / "records"),
            "SGLANG_LIVE_UPDATE_GEN": "0",
            "SGLANG_LIVE_UPDATE_WEIGHT_GEN": "",
            "SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(work), env.get("PYTHONPATH")))
        )
        os.execve(
            sys.executable,
            [sys.executable, "-P", "-m", "sglang.launch_server", *argv],
            env,
        )


def arm_from_copy():
    root = Path(__file__).resolve().parents[2]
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
    from sglang.srt.live_update.bindings import install

    install(root)
    recorder.arm(envs.SGLANG_LIVE_UPDATE_RECORD_DIR.get())
