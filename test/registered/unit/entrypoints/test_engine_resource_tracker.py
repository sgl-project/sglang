"""Resource cleanup regressions, isolated from the test runner's process tree."""

import subprocess
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def check_shutdown():
    import gc
    import multiprocessing as mp
    import multiprocessing.resource_tracker as resource_tracker
    import warnings
    from unittest.mock import patch

    from sglang.test.test_utils import maybe_stub_sgl_kernel

    maybe_stub_sgl_kernel()
    from sglang.srt.entrypoints.engine import Engine, SchedulerInitResult
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    # Use the real Engine lifecycle without launching model workers.
    server_args = ServerArgs(model_path="dummy")
    publish(server_args, role="tokenizer")
    launch_result = (
        None,
        None,
        None,
        SchedulerInitResult(scheduler_infos=[]),
        None,
        [],
    )
    with patch.object(Engine, "_launch_subprocesses", return_value=launch_result):
        engine = Engine(server_args=server_args)

    # A caller-owned semaphore must remain registered across Engine shutdown.
    lock = mp.get_context("spawn").Lock()
    tracker = resource_tracker._resource_tracker
    tracker_pid = tracker._pid
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        engine.shutdown()
        assert worker.wait(timeout=5) != 0, "Engine worker was not stopped"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tracker.ensure_running()
            assert tracker._pid == tracker_pid, "resource tracker was restarted"
            with lock:
                pass
            del lock
            gc.collect()
            # Explicit shutdown is followed by atexit in normal Engine use.
            engine.shutdown()
            tracker.ensure_running()
            assert tracker._pid == tracker_pid
    finally:
        if worker.poll() is None:
            worker.terminate()
        worker.wait(timeout=5)


def check_scheduler_progress_lock():
    import io
    import multiprocessing as mp
    import multiprocessing.resource_tracker as resource_tracker
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    mp.set_start_method("spawn", force=True)
    from sglang.test.test_utils import maybe_stub_sgl_kernel

    maybe_stub_sgl_kernel()
    from tqdm import tqdm
    from tqdm.std import TqdmDefaultWriteLock

    from sglang.srt.managers import scheduler
    from sglang.srt.server_args import ServerArgs

    # Make the first progress bar construct its lock in this isolated process.
    if hasattr(tqdm, "_lock"):
        del tqdm._lock
    if hasattr(TqdmDefaultWriteLock, "mp_lock"):
        del TqdmDefaultWriteLock.mp_lock
    server_args = ServerArgs(model_path="unused")
    with (
        patch.object(
            scheduler,
            "get_parallel",
            return_value=SimpleNamespace(
                dp_rank=None,
                tp_rank=0,
                moe_ep_rank=0,
                pp_size=1,
                attn_cp_size=1,
                moe_dp_size=1,
                tp_size=1,
                ep_size=1,
            ),
        ),
        patch.object(scheduler, "configure_logger"),
        patch.dict(
            os.environ,
            SGLANG_SET_CPU_AFFINITY="0",
            SGLANG_DISABLE_THP="0",
            SGLANG_NUMA_BIND_V2="1",
            SGLANG_RUST_SERVER="0",
        ),
        patch.object(
            resource_tracker, "register", wraps=resource_tracker.register
        ) as register,
    ):
        scheduler.configure_scheduler_process(server_args, gpu_id=0)
        output = io.StringIO()
        assert list(tqdm(range(2), file=output)) == [0, 1]
        assert "100%" in output.getvalue()
        assert not any(
            call.args[1] == "semaphore" for call in register.call_args_list
        ), "Scheduler progress bars must not allocate multiprocessing semaphores"


class TestEngineResourceTracker(CustomTestCase):
    def run_isolated(self, function):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"from {Path(__file__).stem} import {function}; {function}()",
            ],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("resource_tracker:", result.stderr)
        self.assertNotIn("KeyError:", result.stderr)

    def test_shutdown_preserves_resource_tracker(self):
        self.run_isolated("check_shutdown")

    def test_scheduler_progress_does_not_leak_semaphores(self):
        self.run_isolated("check_scheduler_progress_lock")


if __name__ == "__main__":
    unittest.main()
