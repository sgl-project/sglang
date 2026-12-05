#!/bin/bash
# Delete only this job's private paths. Never sweep another job or prune caches.
set -euo pipefail
python3 - <<'PYTHON'
import os
import shutil
from pathlib import Path

# The /opt image venv is removed with the job container, never by host cleanup.
for name, prefix in (("SGLANG_CI_ROOTLESS_WORK_ROOT", "sglang-rootless."),):
    value = os.environ.get(name)
    if not value:
        continue
    path = Path(value)
    if not path.exists():
        continue
    if (path.is_symlink() or path.parent.resolve() != Path("/tmp").resolve()
            or not path.name.startswith(prefix) or path.stat().st_uid != os.getuid()
            or os.getuid() != 1001):
        raise SystemExit(f"Refusing cleanup of unowned/unexpected {name}: {path}")
    shutil.rmtree(path)
    print("Removed job-owned path:", path)
PYTHON
