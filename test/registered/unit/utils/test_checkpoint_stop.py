"""Tests for the checkpoint stop point (sglang._checkpoint_stop)."""

import multiprocessing
import os
import pathlib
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
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler_components import startup_preload
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_RESUME_ENV_KEY = "CHECKPOINT_STOP_TEST_RESUME_VALUE"
# No devices: a stopping child of the tests then sets no CuTe DSL arch.
_SNAPSHOT = {"available": False, "devices": []}


class TestCheckpointStop(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.stop_dir = self._tmp.name
        self.addCleanup(envs.SGLANG_CHECKPOINT_STOP_PENDING.clear)

    def _write_resume(self, text: str = "") -> None:
        with open(os.path.join(self.stop_dir, _checkpoint_stop.RESUME_FILE), "w") as f:
            f.write(text)

    @contextmanager
    def _stopping(self, role="scheduler", open_gpu_devices=None):
        """This process as a scheduler (detokenizer) that has yet to stop."""
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir))
            stack.enter_context(
                unittest.mock.patch.object(_checkpoint_stop, "_role", role)
            )
            # On a GPU host the test process opened the driver through its imports.
            stack.enter_context(
                unittest.mock.patch.object(
                    _checkpoint_stop,
                    "_open_gpu_devices",
                    side_effect=open_gpu_devices or (lambda pid="self": []),
                )
            )
            yield

    @contextmanager
    def _snapshot(self):
        with unittest.mock.patch.object(
            _checkpoint_stop, "_cuda_snapshot", return_value=_SNAPSHOT
        ):
            yield

    def test_disabled_without_the_directory(self):
        with (
            envs.SGLANG_CHECKPOINT_STOP_PENDING.override("scheduler"),
            unittest.mock.patch.object(_checkpoint_stop, "_role", None),
        ):
            _checkpoint_stop.start_without_driver()
            self.assertFalse(_checkpoint_stop.stops_at_checkpoint())
            _checkpoint_stop.stop_at_checkpoint()
        self.assertFalse(_checkpoint_stop.cuda_queries_answered())
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_only_a_marked_process_stops_and_answers_queries_until_then(self):
        restore = unittest.mock.Mock()
        for role in (None, "scheduler"):
            with (
                self.subTest(role=role),
                ExitStack() as stack,
                envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
                unittest.mock.patch.object(_checkpoint_stop, "_role", "unset"),
                unittest.mock.patch.object(
                    _checkpoint_stop,
                    "_answer_cuda_queries_from_snapshot",
                    return_value=restore,
                ),
                unittest.mock.patch.object(
                    _checkpoint_stop, "_cute_dsl_arch", return_value=None
                ),
                unittest.mock.patch.object(_checkpoint_stop, "_tracing_imports"),
                unittest.mock.patch.object(_checkpoint_stop, "_restore_cuda_queries"),
                unittest.mock.patch.object(sys, "addaudithook"),
            ):
                if role is not None:
                    stack.enter_context(
                        envs.SGLANG_CHECKPOINT_STOP_PENDING.override(role)
                    )
                _checkpoint_stop.start_without_driver()
                self.assertEqual(
                    _checkpoint_stop.stops_at_checkpoint(), role is not None
                )
                self.assertTrue(_checkpoint_stop.cuda_queries_answered())
                # Processes this one starts must not stop.
                self.assertIsNone(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())
        self.assertEqual(os.listdir(self.stop_dir), [])

    def test_mark_reaches_only_processes_started_inside_the_block(self):
        with _checkpoint_stop.mark_stopping_subprocess("scheduler"):
            self.assertIsNone(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())
            self.assertTrue(envs.SGLANG_NUMA_BIND_V2.get())
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir), self._snapshot():
            with _checkpoint_stop.mark_stopping_subprocess("detokenizer"):
                self.assertEqual(
                    envs.SGLANG_CHECKPOINT_STOP_PENDING.get(), "detokenizer"
                )
                # The launcher-side NUMA query would open the GPU driver.
                self.assertFalse(envs.SGLANG_NUMA_BIND_V2.get())
            self.assertIsNone(envs.SGLANG_CHECKPOINT_STOP_PENDING.get())

    def test_a_stopping_process_answers_from_the_launcher_snapshot(self):
        """A process that stops runs no driver query of its own, not even in a child."""
        with envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir), self._snapshot():
            with _checkpoint_stop.mark_stopping_subprocess("scheduler"):
                pass
        _checkpoint_stop._cuda_snapshot.cache_clear()
        self.addCleanup(_checkpoint_stop._cuda_snapshot.cache_clear)
        with (
            self._stopping(),
            unittest.mock.patch.object(
                _checkpoint_stop.subprocess,
                "run",
                side_effect=AssertionError("query child"),
            ),
        ):
            self.assertEqual(_checkpoint_stop._cuda_snapshot(), _SNAPSHOT)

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

    def test_stop_writes_markers_applies_resume_env_and_stops_once(self):
        self._write_resume(f"{_RESUME_ENV_KEY}=after-restore\nnot a pair\n")
        with temp_set_env(**{_RESUME_ENV_KEY: None}), self._stopping():
            _checkpoint_stop.stop_at_checkpoint()
            self.assertEqual(os.environ[_RESUME_ENV_KEY], "after-restore")
            # What the process starts after the stop point is not in the image.
            self.assertFalse(envs.SGLANG_CHECKPOINT_STOP_DIR.is_set())
            self.assertFalse(_checkpoint_stop.stops_at_checkpoint())

        pid = os.getpid()
        files = set(os.listdir(self.stop_dir))
        self.assertIn(f"scheduler.{pid}.stopped", files)
        self.assertIn(f"scheduler.{pid}.resumed", files)

    def test_an_invalid_resume_value_of_an_sglang_variable_fails(self):
        self._write_resume("SGLANG_LOG_MS=maybe\n")
        with envs.SGLANG_LOG_MS.override(False), self._stopping():
            with self.assertRaisesRegex(ValueError, "SGLANG_LOG_MS"):
                _checkpoint_stop.stop_at_checkpoint()
            self.assertFalse(envs.SGLANG_LOG_MS.get())

    def test_an_unregistered_sglang_variable_in_the_resume_file_fails(self):
        self._write_resume("SGLANG_CHECKPOINT_STOP_NO_SUCH_VARIABLE=1\n")
        with self._stopping():
            with self.assertRaisesRegex(ValueError, "not a registered"):
                _checkpoint_stop.stop_at_checkpoint()
        self.assertNotIn("SGLANG_CHECKPOINT_STOP_NO_SUCH_VARIABLE", os.environ)

    def test_a_stopping_process_holding_a_gpu_device_fails_naming_the_import(self):
        self._write_resume()
        devices = []
        with (
            self._stopping(open_gpu_devices=lambda pid="self": list(devices)),
            unittest.mock.patch.object(_checkpoint_stop, "_tracing_imports", True),
            unittest.mock.patch.object(_checkpoint_stop, "_last_import", None),
            unittest.mock.patch.object(_checkpoint_stop, "_first_gpu_open", None),
        ):
            _checkpoint_stop._trace_gpu_device_open("import", ("module_a",))
            devices.append("/dev/nvidia0")
            _checkpoint_stop._trace_gpu_device_open("import", ("module_b",))
            with self.assertRaisesRegex(
                RuntimeError,
                "the scheduler holds the GPU device /dev/nvidia0 .*"
                "before importing 'module_b', after importing 'module_a'",
            ):
                _checkpoint_stop.stop_at_checkpoint()
        self.assertEqual(os.listdir(self.stop_dir), [_checkpoint_stop.RESUME_FILE])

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

    def test_a_stopped_process_exits_when_its_launcher_is_gone(self):
        with (
            self._stopping(),
            unittest.mock.patch.object(
                _checkpoint_stop.os, "getppid", side_effect=[100, 1]
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "launcher exited"):
                _checkpoint_stop.stop_at_checkpoint()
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

    def test_a_starting_process_that_stops_later_does_not_fail_the_launcher(self):
        """A scheduler still starting may hold a device it closes before its own stop."""
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            self._snapshot(),
            unittest.mock.patch.object(_checkpoint_stop, "_stopping_pids", []),
        ):
            with _checkpoint_stop.mark_stopping_subprocess("scheduler"):
                child = multiprocessing.get_context("fork").Process(
                    target=time.sleep, args=(30,)
                )
                child.start()
            self.addCleanup(child.join)
            self.addCleanup(child.kill)
            with unittest.mock.patch.object(
                _checkpoint_stop,
                "_open_gpu_devices",
                side_effect=lambda pid="self": (
                    ["/dev/nvidia0"] if pid == child.pid else []
                ),
            ):
                _checkpoint_stop.finish_launcher_stop()
        self.assertEqual(
            os.listdir(self.stop_dir).count(f"launcher.{os.getpid()}.stopped"), 1
        )

    def test_the_launcher_marker_lists_the_processes_that_stop(self):
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            self._snapshot(),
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

    def test_a_stopping_child_gets_its_arguments_before_it_stops(self):
        """It stops with its arguments; a large process object did not block start()."""
        spawn = multiprocessing.get_context("spawn")
        # A start() that blocks until the resume then fails the case instead of hanging.
        late_resume = threading.Timer(60, self._write_resume)
        self.addCleanup(late_resume.cancel)
        with (
            envs.SGLANG_CHECKPOINT_STOP_DIR.override(self.stop_dir),
            self._snapshot(),
            unittest.mock.patch.object(_checkpoint_stop, "multiprocessing", spawn),
            unittest.mock.patch.object(_checkpoint_stop, "_stopping_pids", []),
        ):
            late_resume.start()
            started = time.monotonic()
            proc = _checkpoint_stop.start_stopping_subprocess(
                role="detokenizer",
                target=pathlib.Path.write_bytes,
                args=(pathlib.Path(self.stop_dir, "argument"), b"x" * (1 << 20)),
            )
            start_seconds = time.monotonic() - started
            self.addCleanup(proc.kill)
            marker = os.path.join(self.stop_dir, f"detokenizer.{proc.pid}.stopped")
            while not os.path.exists(marker) and proc.is_alive():
                time.sleep(0.05)
            self._write_resume()
            proc.join(timeout=120)
        self.assertLess(start_seconds, 30)
        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(
            os.path.getsize(os.path.join(self.stop_dir, "argument")), 1 << 20
        )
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
            restore = _checkpoint_stop._answer_cuda_queries_from_snapshot()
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


class TestSchedulerStopPosition(CustomTestCase):
    """A scheduler stops after its CPU-only start-up, before it binds to its GPU."""

    def test_the_scheduler_stops_after_its_preload_and_before_gpu_binding(self):
        calls = []
        scheduler = unittest.mock.MagicMock(
            gracefully_exit=False, async_d2h_worker=None
        )

        def record(name, result=None):
            return unittest.mock.Mock(
                side_effect=lambda *a, **k: (calls.append((name, a, k)), result)[1]
            )

        with unittest.mock.patch.multiple(
            scheduler_module,
            load_plugins=unittest.mock.Mock(),
            publish=unittest.mock.Mock(),
            spawn_world_rank=unittest.mock.Mock(),
            configure_scheduler_process=record("configure"),
            preload_and_stop_for_checkpoint=record("preload_and_stop", "preloaded"),
            bind_scheduler_process=record("bind"),
            get_observability=unittest.mock.Mock(
                return_value=types.SimpleNamespace(enable_trace=False)
            ),
            Scheduler=record("Scheduler", scheduler),
        ):
            scheduler_module.run_scheduler_process(
                server_args=unittest.mock.MagicMock(),
                port_args=unittest.mock.MagicMock(),
                gpu_id=3,
                tp_rank=0,
                pp_rank=0,
                dp_rank=None,
                pipe_writer=unittest.mock.MagicMock(),
            )
        self.assertEqual(
            [name for name, _, _ in calls],
            ["configure", "preload_and_stop", "bind", "Scheduler"],
        )
        self.assertEqual(calls[2][1][1], 3)
        self.assertEqual(calls[3][2], {"preloaded": "preloaded"})

    def test_only_a_scheduler_that_stops_preloads_and_stops_after_it(self):
        calls = []
        serving = types.SimpleNamespace(
            skip_tokenizer_init=False, reasoning_parser=None
        )
        model_config = types.SimpleNamespace(name="config")
        loaded = startup_preload.SchedulerTokenizer(
            tokenizer=["a", "b"], processor=None, mm_processor=None
        )
        for stops in (False, True):
            calls.clear()
            with (
                self.subTest(stops=stops),
                unittest.mock.patch.multiple(
                    startup_preload,
                    stops_at_checkpoint=unittest.mock.Mock(return_value=stops),
                    get_serving=unittest.mock.Mock(return_value=serving),
                    load_scheduler_tokenizer=unittest.mock.Mock(
                        side_effect=lambda **k: (calls.append("tokenizer"), loaded)[1]
                    ),
                    create_scheduler_grammar_backend=unittest.mock.Mock(
                        side_effect=lambda **k: (calls.append("grammar"), "backend")[1]
                    ),
                    stop_at_checkpoint=unittest.mock.Mock(
                        side_effect=lambda: calls.append("stop")
                    ),
                ),
                unittest.mock.patch.object(
                    startup_preload.ModelConfig,
                    "from_server_args",
                    side_effect=lambda server_args: (
                        calls.append("model_config"),
                        model_config,
                    )[1],
                ),
            ):
                preload = startup_preload.preload_and_stop_for_checkpoint("args")
            if not stops:
                self.assertIsNone(preload)
                self.assertEqual(calls, [])
                continue
            self.assertEqual(calls, ["model_config", "tokenizer", "grammar", "stop"])
            self.assertIs(preload.model_config, model_config)
            self.assertIs(preload.tokenizer, loaded)
            self.assertEqual(preload.grammar_backend, "backend")
            self.assertEqual(preload.grammar_tokenizer_len, 2)

    def test_the_preload_sets_every_reasoning_id_the_scheduler_reads(self):
        """The preloaded model config replaces the scheduler's own reasoning setup,
        so it carries the same ids: end, optional start and the implicit ends."""
        from sglang.srt.parser.reasoning_parser import BaseReasoningFormatDetector

        detector = unittest.mock.Mock(spec=BaseReasoningFormatDetector)
        detector.get_think_end_token_ids.return_value = [9]
        detector.get_think_end_lookahead_id.return_value = None
        detector.get_self_opened_think_start_token_ids.return_value = None
        detector.get_optional_think_start_token_id.return_value = 5
        detector.get_think_implicit_end_tokens.return_value = (
            ("<tools>", False),
            ("<tools>", False),
            ("<response>", True),
        )
        detector.request_selectable_think_end_tokens = ()
        ids = {"<tools>": [11], "<response>": [12]}
        tokenizer = types.SimpleNamespace(
            encode=lambda text, add_special_tokens: ids[text]
        )
        model_config = types.SimpleNamespace()
        with unittest.mock.patch.multiple(
            startup_preload,
            ReasoningParser=unittest.mock.Mock(
                return_value=types.SimpleNamespace(detector=detector)
            ),
            get_serving=unittest.mock.Mock(
                return_value=types.SimpleNamespace(reasoning_parser="any")
            ),
        ):
            startup_preload.apply_reasoning_token_ids(
                model_config=model_config, tokenizer=tokenizer
            )
        self.assertEqual(model_config.think_end_ids, [9])
        self.assertEqual(model_config.think_start_ids, [5])
        self.assertEqual(
            model_config.think_implicit_end_ids, [([11], False), ([12], True)]
        )

    def test_the_scheduler_takes_the_preloaded_state(self):
        model_config = types.SimpleNamespace(is_generation=True)
        preload = startup_preload.SchedulerPreload(
            model_config=model_config,
            tokenizer=startup_preload.SchedulerTokenizer(
                tokenizer=["a", "b"], processor="processor", mm_processor="mm"
            ),
            grammar_backend="backend",
            grammar_tokenizer_len=2,
        )
        not_called = unittest.mock.Mock(side_effect=AssertionError("loaded again"))
        with (
            unittest.mock.patch.multiple(
                startup_preload,
                load_scheduler_tokenizer=not_called,
                apply_reasoning_token_ids=not_called,
                get_serving=unittest.mock.Mock(
                    return_value=types.SimpleNamespace(reasoning_parser="any")
                ),
            ),
            unittest.mock.patch.object(
                startup_preload.ModelConfig, "from_server_args", not_called
            ),
        ):
            self.assertIs(
                startup_preload.scheduler_model_config(preload, server_args=None),
                model_config,
            )
            self.assertIs(
                startup_preload.scheduler_tokenizer(
                    preload,
                    server_args=None,
                    model_config=model_config,
                    skip_tokenizer_init=False,
                ),
                preload.tokenizer,
            )
        self.assertEqual(
            startup_preload.prebuilt_grammar_backend(preload, tokenizer=["a", "b"]),
            "backend",
        )
        # A worker added a token (DFLASH mask token): the backend is built anew.
        self.assertIsNone(
            startup_preload.prebuilt_grammar_backend(preload, tokenizer=["a", "b", "c"])
        )
        self.assertIsNone(
            startup_preload.prebuilt_grammar_backend(None, tokenizer=["a", "b"])
        )

    def test_a_detokenizer_stops_with_its_arguments_before_running(self):
        calls = []
        reader, writer = multiprocessing.Pipe(duplex=True)
        writer.send((("argument",), {}))
        with unittest.mock.patch.object(
            _checkpoint_stop,
            "stop_at_checkpoint",
            side_effect=lambda: calls.append(("stop", reader.closed)),
        ):
            _checkpoint_stop.run_with_args_from_pipe(
                lambda value: calls.append(("target", value)), reader
            )
        self.assertEqual(calls, [("stop", True), ("target", "argument")])


if __name__ == "__main__":
    unittest.main()
