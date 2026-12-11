"""Remove only our scratch and, if necessary, our exact worker processes."""

import os
import shutil
import signal
import time
from pathlib import Path

root = Path(os.environ["WAN_ROOT"])
if (
    root.parent != Path(os.environ["RUNNER_TEMP"]).resolve()
    or not root.name.startswith(f"wan720-{os.environ['GITHUB_RUN_ID']}-")
    or root.is_symlink()
    or root.stat().st_uid != os.getuid()
):
    raise ValueError("unrecognized scratch root")

for sig in (signal.SIGTERM, signal.SIGKILL):
    found = 0
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            fd = os.pidfd_open(int(proc.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        try:
            env = (proc / "environ").read_bytes().split(b"\0")
            if (
                os.fsencode(f"WAN_ROOT={root}") in env
                and any(f"WAN_ARM={a}".encode() in env for a in ("A", "B", "D"))
                and any(
                    os.fsencode(f"VIRTUAL_ENV={root}/state/venv-{a}") in env
                    for a in "AB"
                )
            ):
                signal.pidfd_send_signal(fd, sig)
                found += 1
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        finally:
            os.close(fd)
    if not found:
        break
    time.sleep(1)
shutil.rmtree(root)
