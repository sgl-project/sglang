"""Test server with switchable PD transfer failure injection."""

import argparse
import os
from functools import partial
from pathlib import Path
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import run_scheduler_process


def _run_scheduler(flag, *args, **kwargs):
    # Scheduler subprocesses cannot see the test runner's environment changes.
    field = envs.SGLANG_TEST_DISAGG_FAILURE_PROB
    probability = field.get()
    with patch.object(field, "get", lambda: probability if flag.exists() else 0.0):
        run_scheduler_process(*args, **kwargs)


if __name__ == "__main__":
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--failure-flag", type=Path, required=True)
    options, server_args = parser.parse_known_args()
    try:
        launch_server(
            prepare_server_args(server_args),
            run_scheduler_process_func=partial(_run_scheduler, options.failure_flag),
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
