"""With --redact-exception-messages enabled, once a process handles requests its
exception logs keep exception types and stack frames and drop messages. Off by
default. Pure CPU."""

import asyncio
import builtins
import concurrent.futures
import gc
import logging
import multiprocessing
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_override,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.entrypoints import http_server as http_server_module  # noqa: E402
from sglang.srt.entrypoints.engine import Engine  # noqa: E402
from sglang.srt.managers import detokenizer_manager as detokenizer_module  # noqa: E402
from sglang.srt.managers import scheduler as scheduler_module  # noqa: E402
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor  # noqa: E402
from sglang.srt.observability import log_redaction  # noqa: E402
from sglang.srt.observability.log_redaction import (  # noqa: E402
    exception_messages_kept,
    redact_exception_logs,
    traceback_for_log,
)
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

CANARY = "canary7f3a9c"
LOGGER = "sglang.test.exception_log_redaction"


def _fail():
    try:
        raise KeyError(CANARY)
    except KeyError as cause:
        raise ValueError(f"Invalid image: https://{CANARY}.invalid/a.png") from cause


def _logged(test: CustomTestCase, name: str = LOGGER) -> str:
    with test.assertLogs(name, logging.ERROR) as logs:
        try:
            _fail()
        except ValueError as e:
            logging.getLogger(name).exception("request failed: %s", e)
    return "\n".join(logs.output)


class _Unsized:
    def __len__(self):
        raise ValueError(CANARY)


class _BadStr(Exception):
    def __str__(self):
        raise RuntimeError(CANARY)


async def _fail_in_embedding_program():
    raise ValueError(CANARY)


async def _fail_in_sglang():
    log_redaction._placeholder(_Unsized())


async def _task_group(child):
    async with asyncio.TaskGroup() as group:
        group.create_task(child())


def _unretrieved_task_log(test: CustomTestCase, loop, coroutine) -> str:
    with test.assertLogs(level=logging.ERROR) as logs:
        task = loop.create_task(coroutine)
        loop.run_until_complete(asyncio.sleep(0))
        # asyncio reports a failed task nobody awaited when it is collected.
        del task
        gc.collect()
    return "\n".join(logs.output)


class TestExceptionLogRedaction(CustomTestCase):
    def setUp(self):
        self.addCleanup(logging.setLogRecordFactory, logging.getLogRecordFactory())
        self.addCleanup(
            setattr, log_redaction, "_redacted_loggers", log_redaction._redacted_loggers
        )
        self.addCleanup(
            setattr,
            log_redaction,
            "_process_redact_exceptions",
            log_redaction._process_redact_exceptions,
        )
        log_redaction._redacted_loggers = None
        log_redaction._process_redact_exceptions = None

    def _publish(self, **fields):
        enter_override(self, get_context().override_server_args(**fields))

    def test_off_by_default_leaves_factory_and_messages_untouched(self):
        self._publish()
        factory_before = logging.getLogRecordFactory()
        redact_exception_logs()
        self.assertIs(logging.getLogRecordFactory(), factory_before)
        self.assertIn(CANARY, _logged(self))
        self.assertIn(CANARY, traceback_for_log(ValueError(CANARY)))
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)
        with (
            mock.patch("sglang.srt.entrypoints.engine.atexit.register"),
            mock.patch.object(Engine, "_ensure_event_loop", return_value=loop),
            mock.patch.object(
                Engine,
                "_launch_subprocesses",
                return_value=(None, None, None, None, None, []),
            ),
        ):
            Engine(model_path="dummy")
        self.assertIs(logging.getLogRecordFactory(), factory_before)
        self.assertIsNone(loop.get_exception_handler())

    def test_messages_are_dropped_when_enabled(self):
        self._publish(redact_exception_messages=True)
        self.assertIn(CANARY, _logged(self))
        redact_exception_logs()
        output = _logged(self)
        self.assertNotIn(CANARY, output)
        self.assertIn("request failed: ValueError(<redacted len=", output)
        self.assertIn("in _fail", output)
        self.assertIn("ValueError: <redacted>", output)
        self.assertIn("KeyError: <redacted>", output)

    def test_broken_str_exception_does_not_escape_factory(self):
        self._publish(redact_exception_messages=True)
        redact_exception_logs()
        with self.assertLogs(LOGGER, logging.ERROR) as logs:
            logging.getLogger(LOGGER).error("bad: %s", _BadStr(CANARY))
        output = "\n".join(logs.output)
        self.assertNotIn(CANARY, output)
        self.assertIn("_BadStr(<redacted>)", output)

    def test_mapping_arguments_and_exception_groups(self):
        self._publish(redact_exception_messages=True)
        redact_exception_logs()
        try:
            _fail()
        except ValueError as e:
            group = builtins.ExceptionGroup(CANARY, [e])
        with self.assertLogs(LOGGER, logging.ERROR) as logs:
            logging.getLogger(LOGGER).error(
                "%(error)s", {"error": group}, exc_info=group
            )
        output = "\n".join(logs.output)
        self.assertNotIn(CANARY, output)
        self.assertIn("in _fail", output)
        self.assertIn("KeyError: <redacted>", output)
        self.assertNotIn(CANARY, traceback_for_log(group))

    def test_marked_thread_and_warmup_keep_messages(self):
        self._publish(redact_exception_messages=True)
        redact_exception_logs()
        with exception_messages_kept():
            with exception_messages_kept():
                self.assertIn(CANARY, _logged(self))
            self.assertIn(CANARY, _logged(self))
        self.assertNotIn(CANARY, _logged(self))

        # Verify the real decorator on _wait_and_warmup in a worker thread.
        def _failing_warmup(_server_args):
            try:
                _fail()
            except ValueError:
                logging.getLogger(LOGGER).exception("warmup failed")
            return False

        with self.assertLogs(LOGGER, logging.ERROR) as logs:
            thread = threading.Thread(
                target=http_server_module._wait_and_warmup,
                kwargs={
                    "server_args": mock.MagicMock(),
                    "execute_warmup_func": _failing_warmup,
                },
            )
            thread.start()
            thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertIn(CANARY, "\n".join(logs.output))

    def test_scheduler_and_detokenizer_install_points_redact_crash_logs(self):
        self._publish(redact_exception_messages=True)
        orig_factory = logging.getLogRecordFactory()
        scheduler = mock.MagicMock()
        scheduler.gracefully_exit = False
        scheduler.async_d2h_worker = None
        scheduler.run_event_loop.side_effect = RuntimeError(CANARY)
        with (
            mock.patch.multiple(
                scheduler_module,
                load_plugins=mock.MagicMock(),
                activate_foundry=mock.MagicMock(),
                resolve_spawn_dp_rank=mock.MagicMock(return_value=None),
                publish=mock.MagicMock(),
                spawn_world_rank=mock.MagicMock(return_value=0),
                configure_scheduler_process=mock.MagicMock(),
                get_foundry_adapter=mock.MagicMock(),
                Scheduler=mock.MagicMock(return_value=scheduler),
            ),
            mock.patch.object(scheduler_module.psutil, "Process"),
            self.assertLogs(
                "sglang.srt.managers.scheduler", logging.ERROR
            ) as sched_logs,
            self.assertRaises(SystemExit),
        ):
            scheduler_module.run_scheduler_process(
                server_args=mock.MagicMock(),
                port_args=mock.MagicMock(),
                gpu_id=0,
                tp_rank=0,
                pp_rank=0,
                dp_rank=None,
                pipe_writer=mock.MagicMock(),
            )
        sched_out = "\n".join(sched_logs.output)
        self.assertNotIn(CANARY, sched_out)
        self.assertIn("RuntimeError: <redacted>", sched_out)

        # Reset the factory and check the detokenizer install point too.
        logging.setLogRecordFactory(orig_factory)
        log_redaction._redacted_loggers = None
        manager = mock.MagicMock()
        manager.event_loop.side_effect = RuntimeError(CANARY)
        with (
            mock.patch.multiple(
                detokenizer_module,
                kill_itself_when_parent_died=mock.MagicMock(),
                load_plugins=mock.MagicMock(),
                configure_logger=mock.MagicMock(),
                publish=mock.MagicMock(),
            ),
            mock.patch.object(detokenizer_module.setproctitle, "setproctitle"),
            mock.patch.object(detokenizer_module.psutil, "Process"),
            self.assertLogs(
                "sglang.srt.managers.detokenizer_manager", logging.ERROR
            ) as detok_logs,
        ):
            detokenizer_module.run_detokenizer_process(
                server_args=mock.MagicMock(),
                port_args=mock.MagicMock(),
                detokenizer_manager_class=mock.MagicMock(return_value=manager),
            )
        detok_out = "\n".join(detok_logs.output)
        self.assertNotIn(CANARY, detok_out)
        self.assertIn("RuntimeError: <redacted>", detok_out)

    def test_pool_worker_frames_are_kept_without_messages(self):
        self._publish(redact_exception_messages=True)
        redact_exception_logs()
        # `compile` reports the rejected source as an indented traceback line.
        calls = ((int, CANARY), (compile, f"{CANARY} (", "<request>", "eval"))
        with concurrent.futures.ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for fn, *args in calls:
                with self.assertLogs(LOGGER, logging.ERROR) as logs:
                    try:
                        pool.submit(fn, *args).result(timeout=120)
                    except Exception:
                        logging.getLogger(LOGGER).exception("worker failed")
                output = "\n".join(logs.output)
                self.assertNotIn(CANARY, output)
                self.assertIn("in _process_worker", output)

    @mock.patch.dict("os.environ", {"SGLANG_CPU_WORKERS": "1"})
    def test_spawned_pool_worker_follows_the_server_flag(self):
        processor = object.__new__(LlavaImageProcessor)
        processor._feature_transport = SimpleNamespace(mm_feature_transport="cuda_vmm")
        for flag in (False, True):
            self._publish(redact_exception_messages=flag)
            pool = processor._create_cpu_executor()
            try:
                record = pool.submit(
                    logging.getLogger(LOGGER).makeRecord,
                    LOGGER,
                    logging.ERROR,
                    __file__,
                    1,
                    "%s",
                    (ValueError(CANARY),),
                    None,
                ).result(timeout=120)
            finally:
                pool.shutdown()
            self.assertEqual(CANARY in record.getMessage(), not flag)

    def test_engine_drops_messages_from_sglang_loggers_only(self):
        self._publish(redact_exception_messages=True)
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)
        with (
            mock.patch("sglang.srt.entrypoints.engine.atexit.register"),
            mock.patch.object(Engine, "_ensure_event_loop", return_value=loop),
            mock.patch.object(
                Engine,
                "_launch_subprocesses",
                return_value=(None, None, None, None, None, []),
            ),
        ):
            Engine(model_path="dummy")
        self.assertNotIn(CANARY, _logged(self))
        self.assertIn(CANARY, _logged(self, "embedding_program"))
        self.assertIn(CANARY, _logged(self, "sglang_app"))
        output = _unretrieved_task_log(self, loop, _fail_in_sglang())
        self.assertNotIn(CANARY, output)
        self.assertIn("in _placeholder", output)
        output = _unretrieved_task_log(self, loop, _fail_in_embedding_program())
        self.assertIn("Task exception was never retrieved", output)
        self.assertIn(CANARY, output)
        sglang_app_ns = {"__name__": "sglang_app.worker", "CANARY": CANARY}
        exec("async def fail():\n    raise ValueError(CANARY)\n", sglang_app_ns)
        output = _unretrieved_task_log(self, loop, sglang_app_ns["fail"]())
        self.assertIn("Task exception was never retrieved", output)
        self.assertIn(CANARY, output)
        output = _unretrieved_task_log(self, loop, _task_group(_fail_in_sglang))
        self.assertNotIn(CANARY, output)
        self.assertIn("in _placeholder", output)
        output = _unretrieved_task_log(
            self, loop, _task_group(_fail_in_embedding_program)
        )
        self.assertIn(CANARY, output)
        redact_exception_logs()
        self.assertNotIn(CANARY, _logged(self, "embedding_program"))
        output = _unretrieved_task_log(self, loop, _fail_in_embedding_program())
        self.assertNotIn(CANARY, output)
        with self.assertLogs(level=logging.ERROR) as logs:
            loop.call_exception_handler(
                {
                    "message": "Task was destroyed but it is pending!",
                    "task": SimpleNamespace(secret=CANARY),
                }
            )
        output = "\n".join(logs.output)
        self.assertIn("Task was destroyed but it is pending!", output)
        self.assertNotIn(CANARY, output)


if __name__ == "__main__":
    unittest.main()
