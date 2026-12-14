"""Tests for the checkpoint stop point of a scheduler process (sglang._checkpoint_stop)."""

import os
import sys
import tempfile
import unittest.mock
from contextlib import ExitStack, contextmanager

from sglang import _checkpoint_stop
from sglang.srt.environ import envs
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_RESUME_ENV_KEY = "CHECKPOINT_STOP_TEST_RESUME_VALUE"
_MODULE_PREFIX = "sglang_checkpoint_stop_test_module_"


class TestCheckpointStop(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.stop_dir = self._tmp.name
        self.addCleanup(envs.SGLANG_CHECKPOINT_STOP_PENDING.clear)

    def _write_resume(self, text: str = "") -> None:
        with open(os.path.join(self.stop_dir, _checkpoint_stop.RESUME_FILE), "w") as f:
            f.write(text)

    def _preload_file(self, *module_names: str) -> str:
        path = os.path.join(self.stop_dir, "preload.txt")
        with open(path, "w") as f:
            f.write("\n".join(module_names) + "\n")
        return path

    @contextmanager
    def _marked_scheduler(self, *module_names: str, open_gpu_devices=None):
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir))
            stack.enter_context(
                envs.SGLANG_CHECKPOINT_STOP_PRELOAD.override(
                    self._preload_file(*(module_names or ("json",)))
                )
            )
            stack.enter_context(envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True))
            # On a GPU host the test process opened the driver through its imports.
            stack.enter_context(
                unittest.mock.patch.object(
                    _checkpoint_stop,
                    "_open_gpu_devices",
                    side_effect=open_gpu_devices or (lambda: []),
                )
            )
            yield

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

    def test_an_unmarked_scheduler_start_fails_only_with_the_directory(self):
        _checkpoint_stop.reject_unmarked_scheduler_start(start_path="a test path")
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            with self.assertRaisesRegex(RuntimeError, "a test path"):
                _checkpoint_stop.reject_unmarked_scheduler_start(
                    start_path="a test path"
                )

    def test_stop_writes_markers_applies_resume_env_and_clears_the_mark(self):
        self._write_resume(f"{_RESUME_ENV_KEY}=after-restore\nnot a pair\n")
        with (
            temp_set_env(**{_RESUME_ENV_KEY: None}),
            self._marked_scheduler("# comment", "json", "sglang_no_such_module"),
        ):
            _checkpoint_stop.stop_before_driver_imports()
            # Processes started after the stop point must not stop again.
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_PENDING.is_set())
            self.assertEqual(os.environ[_RESUME_ENV_KEY], "after-restore")

        pid = os.getpid()
        files = set(os.listdir(self.stop_dir))
        self.assertIn(f"scheduler.{pid}.stopped", files)
        self.assertIn(f"scheduler.{pid}.resumed", files)

    def test_an_invalid_resume_value_of_an_sglang_variable_fails(self):
        self._write_resume("SGLANG_LOG_MS=maybe\n")
        with envs.SGLANG_LOG_MS.override(False), self._marked_scheduler():
            with self.assertRaisesRegex(ValueError, "SGLANG_LOG_MS"):
                _checkpoint_stop.stop_before_driver_imports()
            self.assertFalse(envs.SGLANG_LOG_MS.get())

    def test_an_unregistered_sglang_variable_in_the_resume_file_fails(self):
        self._write_resume("SGLANG_CHECKPOINT_STOP_NO_SUCH_VARIABLE=1\n")
        with self._marked_scheduler():
            with self.assertRaisesRegex(ValueError, "not a registered"):
                _checkpoint_stop.stop_before_driver_imports()
        self.assertNotIn("SGLANG_CHECKPOINT_STOP_NO_SUCH_VARIABLE", os.environ)

    def test_the_preloaded_module_that_opened_a_gpu_device_is_named(self):
        module_dir = os.path.join(self.stop_dir, "modules")
        os.mkdir(module_dir)
        names = [f"{_MODULE_PREFIX}{i}" for i in range(3)]
        for name in names:
            open(os.path.join(module_dir, f"{name}.py"), "w").close()
            self.addCleanup(sys.modules.pop, name, None)
        self._write_resume()

        def open_gpu_devices():
            return ["/dev/nvidia0"] if names[1] in sys.modules else []

        with (
            unittest.mock.patch.object(sys, "path", [module_dir, *sys.path]),
            self._marked_scheduler(*names, open_gpu_devices=open_gpu_devices),
        ):
            with self.assertRaisesRegex(RuntimeError, f"'{names[1]}'.*/dev/nvidia0"):
                _checkpoint_stop.stop_before_driver_imports()
        self.assertNotIn(names[2], sys.modules)
        self.assertNotIn(f"scheduler.{os.getpid()}.stopped", os.listdir(self.stop_dir))

    def test_amd_and_nvidia_device_nodes_count_as_gpu_devices(self):
        paths = [
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia3",
            "/dev/kfd",
            "/dev/dri/renderD128",
            "/dev/null",
            "/dev/shm/sem.x",
            "socket:[123]",
        ]
        self.assertEqual(
            _checkpoint_stop._gpu_device_paths(paths),
            sorted(paths[:5]),
        )

    def test_a_parked_scheduler_exits_when_its_launcher_is_gone(self):
        with (
            self._marked_scheduler(),
            unittest.mock.patch.object(
                _checkpoint_stop.os, "getppid", side_effect=[100, 1]
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "launcher exited"):
                _checkpoint_stop.stop_before_driver_imports()
        self.assertNotIn(f"scheduler.{os.getpid()}.resumed", os.listdir(self.stop_dir))


if __name__ == "__main__":
    unittest.main()
