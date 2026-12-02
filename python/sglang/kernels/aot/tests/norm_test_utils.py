"""Run norm regressions in fresh interpreters to isolate CUDA failures."""

import os
import subprocess
import sys
from pathlib import Path


def run_isolated_norm(script, *args, timeout):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(Path(script).resolve()), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
