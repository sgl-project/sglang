"""Tests for the checkpoint stop point of a scheduler process (sglang._checkpoint_stop)."""

import os
import tempfile
import unittest.mock

from sglang import _checkpoint_stop
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_RESUME_ENV_KEY = "SGLANG_TEST_CHECKPOINT_STOP_RESUME_VALUE"


class TestCheckpointStop(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.stop_dir = self._tmp.name
        self.addCleanup(os.environ.pop, _RESUME_ENV_KEY, None)
        self.addCleanup(envs.SGLANG_CHECKPOINT_STOP_PENDING.clear)

    def _write_resume(self, text: str = "") -> None:
        with open(os.path.join(self.stop_dir, _checkpoint_stop.RESUME_FILE), "w") as f:
            f.write(text)

    def _preload_file(self, *module_names: str) -> str:
        path = os.path.join(self.stop_dir, "preload.txt")
        with open(path, "w") as f:
            f.write("\n".join(module_names) + "\n")
        return path

    def test_disabled_without_the_directory(self):
        with envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True):
            _checkpoint_stop.stop_before_driver_imports()
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_only_a_marked_process_stops(self):
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            _checkpoint_stop.stop_before_driver_imports()
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_mark_reaches_only_processes_started_inside_the_block(self):
        with _checkpoint_stop.mark_scheduler_subprocess():
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            with _checkpoint_stop.mark_scheduler_subprocess():
                self.assertTrue(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())

    def test_stop_writes_markers_applies_resume_env_and_clears_the_mark(self):
        self._write_resume(f"{_RESUME_ENV_KEY}=after-restore\nnot a pair\n")
        preload = self._preload_file("# comment", "json", "sglang_no_such_module")
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            envs.SGLANG_CHECKPOINT_STOP_PRELOAD.override(preload),
            envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True),
            # On a GPU host the test process has already opened the driver through its imports.
            unittest.mock.patch.object(
                _checkpoint_stop, "_open_gpu_devices", return_value=[]
            ),
        ):
            _checkpoint_stop.stop_before_driver_imports()
            # Processes started after the stop point must not stop again.
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_PENDING.is_set())

        pid = os.getpid()
        files = set(os.listdir(self.stop_dir))
        self.assertIn(f"scheduler.{pid}.stopped", files)
        self.assertIn(f"scheduler.{pid}.resumed", files)
        self.assertEqual(os.environ[_RESUME_ENV_KEY], "after-restore")

    def test_a_preloaded_module_that_opened_a_gpu_device_fails_the_start(self):
        self._write_resume()
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            envs.SGLANG_CHECKPOINT_STOP_PRELOAD.override(self._preload_file("json")),
            envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True),
            unittest.mock.patch.object(
                _checkpoint_stop, "_open_gpu_devices", return_value=["/dev/nvidiactl"]
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "/dev/nvidiactl"):
                _checkpoint_stop.stop_before_driver_imports()
        self.assertNotIn(f"scheduler.{os.getpid()}.stopped", os.listdir(self.stop_dir))


if __name__ == "__main__":
    unittest.main()
