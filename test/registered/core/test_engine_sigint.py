"""SIGINT to an Engine process group interrupts generate without killing the parent."""

import os
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    CustomTestCase,
)

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

WORKER = """
import sys
import time

import sglang as sgl


def main():
    keep = 42
    llm = sgl.Engine(model_path=sys.argv[1])
    print("LOADED", flush=True)
    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("IDLE_INTERRUPTED", flush=True)
    print("IDLE_DONE", flush=True)
    prompts = [f"Write a detailed essay about topic number {i}." for i in range(4)]
    try:
        llm.generate(
            prompts,
            {"temperature": 0.8, "max_new_tokens": 1000, "ignore_eos": True},
        )
        print("NOT_INTERRUPTED", flush=True)
    except KeyboardInterrupt:
        print("INTERRUPTED", flush=True)
    print("KEEP", keep, flush=True)
    out = llm.generate(
        "The capital of France is", {"temperature": 0, "max_new_tokens": 8}
    )
    print("SHORT", repr(out["text"]), flush=True)


if __name__ == "__main__":
    main()
"""


def read_until(proc, needle, timeout):
    buf = ""
    deadline = time.time() + timeout
    fd = proc.stdout.fileno()
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.1)
        if ready:
            chunk = os.read(fd, 4096).decode(errors="replace")
            if not chunk:
                break
            buf += chunk
            if needle in buf:
                return buf, True
        elif proc.poll() is not None:
            break
    return buf, needle in buf


class TestEngineSigint(CustomTestCase):
    def test_process_group_sigint_keeps_parent_and_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker_path = os.path.join(tmp, "worker.py")
            with open(worker_path, "w") as f:
                f.write(WORKER)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                [sys.executable, worker_path, DEFAULT_SMALL_MODEL_NAME_FOR_TEST],
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                out, loaded = read_until(proc, "LOADED", 600)
                self.assertTrue(loaded, out)
                time.sleep(0.5)
                os.killpg(proc.pid, signal.SIGINT)
                out += read_until(proc, "IDLE_DONE", 60)[0]
                self.assertIn("IDLE_INTERRUPTED", out)
                self.assertIsNone(proc.poll(), out)
                time.sleep(1.0)
                os.killpg(proc.pid, signal.SIGINT)
                out += read_until(proc, "SHORT", 180)[0]
                self.assertNotIn("NOT_INTERRUPTED", out)
                self.assertIn("INTERRUPTED", out.splitlines())
                self.assertIn("KEEP 42", out)
                self.assertIn("Paris", out)
                self.assertEqual(proc.wait(timeout=60), 0, out)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()


if __name__ == "__main__":
    unittest.main()
