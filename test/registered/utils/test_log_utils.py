import io
import json
import logging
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

from sglang.srt.utils.log_utils import (
    configure_logger,
    create_log_targets,
    log_json,
    resolve_log_level,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")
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


class TestResolveLogLevel(unittest.TestCase):
    def test_valid_levels(self):
        cases = [
            ("debug", logging.DEBUG),
            ("INFO", logging.INFO),
            ("warning", logging.WARNING),
            ("warn", logging.WARNING),
            ("error", logging.ERROR),
            ("critical", logging.CRITICAL),
            ("fatal", logging.CRITICAL),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(resolve_log_level(name), expected)

    def test_invalid_level_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_log_level("bogus")
        message = str(ctx.exception)
        self.assertIn("log_level must be one of", message)
        self.assertIn("DEBUG, INFO, WARNING, ERROR, CRITICAL", message)
        self.assertIn("'bogus'", message)

    def test_configure_logger_rejects_invalid_level(self):
        with self.assertRaises(ValueError) as ctx:
            configure_logger(SimpleNamespace(log_level="bogus"))
        self.assertIn("log_level must be one of", str(ctx.exception))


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
