"""Select an isolated import tree before any engine code runs.

Only the CLI may replace the current interpreter. Multiprocessing spawn inherits
the new sys.path. The recorder must start before the first srt import in each
process, including imports made by the public sglang package itself.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

from sglang.srt.live_update.source_tree import SourceTree

_ROOT = "SGLANG_LIVE_UPDATE_PKG_ROOT"
_RECORDS = "SGLANG_LIVE_UPDATE_RECORD_DIR"


def _validate_isolated_env(root: Path) -> Path:
    work = root.parent
    if (
        str(root) != os.environ.get(_ROOT)
        or not work.name.startswith("sglang-live-")
        or work.parent != Path(tempfile.gettempdir()).resolve()
        or work.stat().st_uid != os.getuid()
        or work.stat().st_mode & 0o077
        or str(work / "records") != os.environ.get(_RECORDS)
    ):
        raise RuntimeError("Unexpected live-update source tree or record directory")
    return work


def launch_from_copy(argv: list[str]) -> None:
    root = Path(__file__).resolve().parents[2]
    if _ROOT in os.environ or _RECORDS in os.environ:
        from sglang.srt.live_update import recorder

        _validate_isolated_env(root)
        if recorder.snapshot() is None:
            raise RuntimeError("Live update recorder was not armed before launch")
        return

    # exec keeps the server PID and signal ownership. -P keeps the working
    # directory (which may be the developer's checkout) off sys.path[0].
    with tempfile.TemporaryDirectory(prefix="sglang-live-") as workdir:
        work = Path(workdir).resolve()
        if work.is_relative_to(root):
            raise ValueError(
                "Live update requires a temporary directory outside sglang"
            )
        tree = SourceTree.copy_from(root, work / "sglang")
        (work / "records").mkdir(mode=0o700)
        env = os.environ.copy()
        env[_ROOT] = tree.root
        env[_RECORDS] = str(work / "records")
        env["SGLANG_LIVE_UPDATE_GEN"] = "0"
        env.pop("SGLANG_LIVE_UPDATE_RANK", None)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(work), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
        )
        (work / ".owner").write_text(str(os.getpid()))
        os.execve(
            sys.executable,
            [sys.executable, "-P", "-m", "sglang.launch_server", *argv],
            env,
        )


def arm_from_copy() -> None:
    from sglang.srt.live_update import recorder

    root = Path(__file__).resolve().parents[2]
    work = _validate_isolated_env(root)
    if (work / ".owner").read_text() == str(os.getpid()):
        # Registered before recorder.arm so its final flush runs before removal.
        atexit.register(shutil.rmtree, work, ignore_errors=True)
    recorder.arm(str(work / "records"))
