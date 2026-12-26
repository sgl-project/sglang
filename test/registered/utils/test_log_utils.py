import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.utils import log_utils
from sglang.srt.utils.log_utils import create_log_targets, log_json
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")

_LOG_PREFIX_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] ")

# A worker whose only sglang import is log_utils, like a spawned detokenizer.
_CONFIGURE_LOGGER_WORKER = """
import logging
from types import SimpleNamespace

from sglang.srt.utils.log_utils import configure_logger

configure_logger(SimpleNamespace(log_level="info"))
print(logging.getLevelName(logging.getLogger("custom").level))
"""


class TestLogUtils(unittest.TestCase):
    def test_stdout(self):
        for targets in [["stdout"], None]:
            with self.subTest(targets=targets):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    loggers = create_log_targets(
                        targets=targets, name_prefix=f"test_stdout_{uuid.uuid4()}"
                    )
                    self.assertEqual(len(loggers), 1)
                    log_json(loggers[0], "test.event", {"key": "value"})
                data = _parse_log_json(buf.getvalue().strip())
                self.assertIn("timestamp", data)
                self.assertEqual(data["event"], "test.event")
                self.assertEqual(data["key"], "value")

    def test_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loggers = create_log_targets(
                targets=[temp_dir], name_prefix=f"test_file_{uuid.uuid4()}"
            )
            self.assertEqual(len(loggers), 1)
            log_json(loggers, "file.event", {"data": 123})
            _flush_all(loggers)
            data = _read_log_file(temp_dir)
            self.assertIn("timestamp", data)
            self.assertEqual(data["event"], "file.event")
            self.assertEqual(data["data"], 123)

    def test_multiple_targets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                loggers = create_log_targets(
                    targets=["stdout", temp_dir],
                    name_prefix=f"test_multi_{uuid.uuid4()}",
                )
                self.assertEqual(len(loggers), 2)
                log_json(loggers, "multi.event", {"x": 1})
            _flush_all(loggers)
            stdout_data = _parse_log_json(buf.getvalue().strip())
            file_data = _read_log_file(temp_dir)
            self.assertEqual(stdout_data["event"], "multi.event")
            self.assertEqual(file_data["event"], "multi.event")
            self.assertEqual(stdout_data["x"], file_data["x"])


class TestRank0Logging(unittest.TestCase):
    def test_logs_when_distributed_is_not_initialized(self):
        logger = MagicMock()
        with patch.object(
            log_utils.torch.distributed, "is_initialized", return_value=False
        ):
            log_utils.log_info_on_rank0(logger, "hello")
            log_utils.log_debug_on_rank0(logger, "hello")
        logger.info.assert_called_once_with("hello")
        logger.debug.assert_called_once_with("hello")

    def test_logs_only_on_tp_rank_zero_when_initialized(self):
        for tp_rank, called in ((0, True), (1, False)):
            with self.subTest(tp_rank=tp_rank):
                logger = MagicMock()
                with (
                    patch.object(
                        log_utils.torch.distributed, "is_initialized", return_value=True
                    ),
                    patch.object(
                        log_utils,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_rank=tp_rank),
                    ),
                ):
                    log_utils.log_info_on_rank0(logger, "hello")
                    log_utils.log_debug_on_rank0(logger, "hello")
                if called:
                    logger.info.assert_called_once_with("hello")
                    logger.debug.assert_called_once_with("hello")
                else:
                    logger.info.assert_not_called()
                    logger.debug.assert_not_called()

    def test_falls_back_to_rank_zero_when_rank_check_fails(self):
        logger = MagicMock()
        with (
            patch.object(
                log_utils.torch.distributed, "is_initialized", return_value=True
            ),
            patch.object(log_utils, "get_parallel", side_effect=RuntimeError("boom")),
            patch.object(log_utils.torch.distributed, "get_rank", return_value=0),
        ):
            log_utils.log_info_on_rank0(logger, "hello")
            log_utils.log_debug_on_rank0(logger, "hello")
        logger.info.assert_called_once_with("hello (rank-check failed: boom)")
        logger.debug.assert_called_once_with("hello (rank-check failed: boom)")


class TestConfigureLoggerFromConfigPath(unittest.TestCase):
    def test_config_path_applies_without_other_logging_config_importers(self):
        """SGLANG_LOGGING_CONFIG_PATH must apply in a process where nothing
        else has imported ``logging.config``."""
        config = {
            "version": 1,
            "disable_existing_loggers": False,
            "loggers": {"custom": {"level": "ERROR"}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp, "logging.json")
            config_path.write_text(json.dumps(config))
            result = subprocess.run(
                [sys.executable, "-c", _CONFIGURE_LOGGER_WORKER],
                env={**os.environ, "SGLANG_LOGGING_CONFIG_PATH": str(config_path)},
                capture_output=True,
                text=True,
                timeout=300,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "ERROR")


def _parse_log_json(line: str) -> dict:
    """Strip the ``[YYYY-MM-DD HH:MM:SS] `` prefix added by the formatter."""
    return json.loads(_LOG_PREFIX_RE.sub("", line))


def _flush_all(loggers: list) -> None:
    for logger in loggers:
        for handler in logger.handlers:
            handler.flush()


def _read_log_file(temp_dir: str) -> dict:
    log_files = list(Path(temp_dir).glob("*.log"))
    assert len(log_files) == 1
    return _parse_log_json(log_files[0].read_text().strip())


if __name__ == "__main__":
    unittest.main()
