"""Tests for the checkpoint stop point (sglang._checkpoint_stop)."""

import multiprocessing
import os
import sys
import tempfile
import threading
import time
import types
import unittest.mock
from contextlib import ExitStack, contextmanager

import torch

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
            stack.enter_context(
                envs.SGLANG_CHECKPOINT_STOP_PENDING.override("scheduler")
            )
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
        with envs.SGLANG_CHECKPOINT_STOP_PENDING.override("scheduler"):
            _checkpoint_stop.stop_before_driver_imports()
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_only_a_marked_process_stops(self):
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            unittest.mock.patch.object(
                _checkpoint_stop, "_run_on_without_driver"
            ) as run_on,
        ):
            _checkpoint_stop.stop_before_driver_imports()
        run_on.assert_called_once_with()
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_mark_reaches_only_processes_started_inside_the_block(self):
        with _checkpoint_stop.mark_stopping_subprocess("scheduler"):
            self.assertIsNone(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())
            self.assertTrue(envs.SGLANG_NUMA_BIND_V2.get())
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            with _checkpoint_stop.mark_stopping_subprocess("detokenizer"):
                self.assertEqual(
                    envs.SGLANG_CHECKPOINT_STOP_PENDING.get(), "detokenizer"
                )
                # The launcher-side NUMA query would open the GPU driver.
                self.assertFalse(envs.SGLANG_NUMA_BIND_V2.get())
            self.assertIsNone(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())

    def test_an_unmarked_scheduler_start_fails_only_with_the_directory(self):
        _checkpoint_stop.reject_unmarked_scheduler_start(start_path="a test path")
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            with self.assertRaisesRegex(RuntimeError, "a test path"):
                _checkpoint_stop.reject_unmarked_scheduler_start(
                    start_path="a test path"
                )

    def _decline_unsupported_model(self, *architectures: str) -> None:
        config = types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=list(architectures))
        )
        with unittest.mock.patch(
            "sglang.srt.arg_groups.model_override_base.model_config_of",
            return_value=config,
        ):
            _checkpoint_stop.decline_unsupported_model(object())

    def test_a_model_other_than_muse_spark_starts_without_the_stop_point(self):
        restored = unittest.mock.Mock()
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            unittest.mock.patch.object(
                _checkpoint_stop, "_restore_cuda_queries", restored
            ),
            unittest.mock.patch.object(_checkpoint_stop, "_tracing_imports", True),
            self.assertLogs(_checkpoint_stop.logger, "WARNING") as logs,
        ):
            self._decline_unsupported_model("Qwen3_5MoeForConditionalGeneration")
            # Children inherit no stop directory; the real CUDA answers are back.
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_DIR.is_set())
            self.assertFalse(_checkpoint_stop._tracing_imports)
        restored.assert_called_once_with()
        self.assertIn("Qwen3_5MoeForConditionalGeneration", logs.output[0])
        self.assertIn("supports Muse Spark only; starting without it", logs.output[0])
        # The checkpointer learns at once that no image follows.
        self.assertEqual(
            os.listdir(self.stop_dir), [f"launcher.{os.getpid()}.disabled"]
        )
        with open(os.path.join(self.stop_dir, os.listdir(self.stop_dir)[0])) as f:
            self.assertIn("Muse Spark only", f.read())

    def test_muse_spark_keeps_the_stop_point(self):
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir):
            self._decline_unsupported_model("MuseSparkForConditionalGeneration")
            self.assertEqual(envs.SGLANG_CHECKPOINT_STOP_DIR.get(), self.stop_dir)
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_the_model_is_not_looked_up_without_the_directory(self):
        with unittest.mock.patch(
            "sglang.srt.arg_groups.model_override_base.model_config_of",
            side_effect=AssertionError("looked up"),
        ):
            _checkpoint_stop.decline_unsupported_model(object())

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

    def test_a_launcher_holding_a_gpu_device_fails_its_stop(self):
        """A cuInit in the launcher or a child of it ties the dumped image to GPUs."""
        child = multiprocessing.get_context("fork").Process(
            target=time.sleep, args=(30,)
        )
        child.start()
        self.addCleanup(child.join)
        self.addCleanup(child.kill)
        held_by = {"self": ["/dev/nvidiactl"], child.pid: ["/dev/nvidia0"]}
        for holder in held_by:
            with (
                envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
                unittest.mock.patch.object(
                    _checkpoint_stop,
                    "_open_gpu_devices",
                    side_effect=lambda pid="self": (
                        held_by[pid] if pid == holder else []
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, held_by[holder][0]):
                    _checkpoint_stop.finish_launcher_stop()
            self.assertEqual(os.listdir(self.stop_dir), [])

    def test_the_launcher_marker_lists_the_processes_that_stop(self):
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            unittest.mock.patch.object(
                _checkpoint_stop, "_open_gpu_devices", side_effect=lambda pid="self": []
            ),
            unittest.mock.patch.object(_checkpoint_stop, "_stopping_pids", []),
        ):
            with _checkpoint_stop.mark_stopping_subprocess("detokenizer"):
                child = multiprocessing.get_context("fork").Process(
                    target=time.sleep, args=(30,)
                )
                child.start()
            self.addCleanup(child.join)
            self.addCleanup(child.kill)
            _checkpoint_stop.finish_launcher_stop()
            # Processes the launcher starts after its marker are not in the image.
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_DIR.is_set())

        with open(os.path.join(self.stop_dir, f"launcher.{os.getpid()}.stopped")) as f:
            self.assertTrue(f.read().rstrip().endswith(f"stopping={child.pid}"))

    def test_a_stopping_child_with_large_arguments_does_not_block_start(self):
        """A child stopped before reading its large process object blocked start()."""
        spawn = multiprocessing.get_context("spawn")
        # A start() that blocks until the resume then fails the case instead of hanging.
        late_resume = threading.Timer(60, self._write_resume)
        self.addCleanup(late_resume.cancel)
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            envs.SGLANG_CHECKPOINT_STOP_PRELOAD.override(self._preload_file("json")),
            unittest.mock.patch.object(_checkpoint_stop, "multiprocessing", spawn),
            unittest.mock.patch.object(_checkpoint_stop, "_stopping_pids", []),
        ):
            late_resume.start()
            started = time.monotonic()
            proc = _checkpoint_stop.start_stopping_subprocess(
                role="detokenizer", target=len, args=(b"x" * (1 << 20),)
            )
            start_seconds = time.monotonic() - started
            self.addCleanup(proc.kill)
            self._write_resume()
            proc.join(timeout=120)
        self.assertLess(start_seconds, 30)
        self.assertEqual(proc.exitcode, 0)
        self.assertIn(f"detokenizer.{proc.pid}.resumed", os.listdir(self.stop_dir))

    def test_cuda_queries_are_answered_without_initializing_cuda(self):
        snapshot = {
            "available": True,
            "devices": [{"name": "GPU A", "major": 9, "minor": 0}] * 2,
        }
        query_names = _checkpoint_stop._ANSWERED_CUDA_QUERIES
        originals = {name: getattr(torch.cuda, name) for name in query_names}
        with (
            unittest.mock.patch.object(
                _checkpoint_stop, "_cuda_snapshot", return_value=snapshot
            ),
            unittest.mock.patch.object(
                torch.cuda, "is_initialized", return_value=False
            ),
        ):
            restore = _checkpoint_stop._answer_cuda_queries_from_child()
            try:
                self.assertTrue(torch.cuda.is_available())
                self.assertEqual(torch.cuda.device_count(), 2)
                self.assertEqual(torch.cuda.get_device_name(), "GPU A")
                self.assertEqual(torch.cuda.get_device_capability("cuda:1"), (9, 0))
                with self.assertRaises(AssertionError):
                    torch.cuda.get_device_properties(2)
            finally:
                restore()
        self.assertEqual(
            {name: getattr(torch.cuda, name) for name in query_names}, originals
        )


if __name__ == "__main__":
    unittest.main()
