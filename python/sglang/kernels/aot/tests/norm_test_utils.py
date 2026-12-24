"""Run norm regressions in fresh interpreters to isolate CUDA failures."""

import os
import subprocess
import sys
from pathlib import Path


def run_isolated_norm(script, *args, timeout, check_fresh_cuda=False):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(Path(script).resolve()), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check_fresh_cuda:
        health = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; assert torch.cuda.device_count() == 1; "
                "torch.testing.assert_close(torch.arange(4, device='cuda') + 1, "
                "torch.arange(1, 5, device='cuda')); torch.cuda.synchronize(); "
                "print('FRESH_CUDA_PROCESS_PASS')",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        result.stdout += health.stdout
        result.stderr += health.stderr
        if health.returncode:
            result.returncode = result.returncode or health.returncode
    return result
