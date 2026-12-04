"""SGLang `sglang.benchmark.offline_throughput` 原生子进程启动封装。

完全依赖 SGLang 原生 `Engine` 与 `Scheduler.run_event_loop()`（含 `event_loop_overlap` / `event_loop_normal`），
绝不注入任何自定义或 DeepInfer 风格的调度循环。
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys


def format_offline_cmd(argv: list[str], python_exe: str | None = None) -> str:
    exe = python_exe or sys.executable
    return " ".join(shlex.quote(x) for x in [exe, "-u", "-m", "sglang.benchmark.offline_throughput", *argv])


def run_offline_throughput(
    argv: list[str],
    *,
    timeout_s: float = 7200.0,
) -> None:
    """启动独立子进程执行 `python -u -m sglang.benchmark.offline_throughput ...`。"""
    cmd = [sys.executable, "-u", "-m", "sglang.benchmark.offline_throughput", *argv]
    print(f"[Launch] {format_offline_cmd(argv)}", flush=True)
    proc = subprocess.run(cmd, env=dict(os.environ), timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"sglang.benchmark.offline_throughput exited with code {proc.returncode}"
        )
