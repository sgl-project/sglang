"""Unit tests for sglang.srt.mem_cache.storage.npu_memcache.start_meta_service."""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


class _MetaConfig:
    def __init__(self):
        self.known = 1


def _write_json(directory, payload):
    path = os.path.join(directory, "meta.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


_meta_service = types.SimpleNamespace(setup=MagicMock(return_value=0), main=MagicMock())
_hybrid = types.ModuleType("memcache_hybrid")
setattr(_hybrid, "MetaConfig", _MetaConfig)
setattr(_hybrid, "MetaService", _meta_service)
# ``memcache_hybrid`` is not installable on CPU runners; the fake carries the
# real config/service objects the launcher exercises.
maybe_stub_modules(modules={_hybrid.__name__: _hybrid})

from sglang.srt.mem_cache.storage.npu_memcache import (  # noqa: E402
    start_meta_service as sms,
)


class TestLoadJsonConfig(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_object_is_returned(self):
        path = _write_json(self._tmp.name, {"a": 1})
        self.assertEqual(sms._load_json_config(path), {"a": 1})

    def test_non_object_is_rejected(self):
        path = _write_json(self._tmp.name, [1, 2])
        with self.assertRaisesRegex(ValueError, "JSON object"):
            sms._load_json_config(path)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            sms._load_json_config(os.path.join(self._tmp.name, "missing.json"))


class TestApplyMetaConfig(CustomTestCase):
    def test_known_keys_are_set_and_unknown_reported(self):
        config = _MetaConfig()
        unknown = sms._apply_meta_config(config, {"known": 2, "other": 3})
        self.assertEqual(config.known, 2)
        self.assertEqual(unknown, ["other"])

    def test_empty_config(self):
        self.assertEqual(sms._apply_meta_config(_MetaConfig(), {}), [])


class TestLaunchMetaService(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _meta_service.setup.reset_mock()
        _meta_service.setup.return_value = 0
        _meta_service.main.reset_mock()

    def test_bad_config_returns_one(self):
        self.assertEqual(
            sms.launch_meta_service(os.path.join(self._tmp.name, "missing.json")), 1
        )

    def test_setup_failure_returns_its_code(self):
        path = _write_json(self._tmp.name, {})
        _meta_service.setup.return_value = 5
        self.assertEqual(sms.launch_meta_service(path), 5)
        _meta_service.main.assert_not_called()

    def test_success_runs_service(self):
        path = _write_json(self._tmp.name, {"known": 7})
        self.assertEqual(sms.launch_meta_service(path), 0)
        _meta_service.setup.assert_called_once()
        _meta_service.main.assert_called_once_with()
        self.assertEqual(_meta_service.setup.call_args.args[0].known, 7)

    def test_keyboard_interrupt_returns_zero(self):
        path = _write_json(self._tmp.name, {})
        with patch.object(_meta_service, "main", side_effect=KeyboardInterrupt):
            self.assertEqual(sms.launch_meta_service(path), 0)

    def test_runtime_failure_returns_two(self):
        path = _write_json(self._tmp.name, {})
        with patch.object(_meta_service, "main", side_effect=RuntimeError("boom")):
            self.assertEqual(sms.launch_meta_service(path), 2)


class TestMain(CustomTestCase):
    def test_main_forwards_parsed_path_and_returns_code(self):
        with (
            patch.object(
                sys,
                "argv",
                ["start_meta_service.py", "--config_path", "some/path.json"],
            ),
            patch.object(sms, "launch_meta_service", return_value=7) as launch,
        ):
            self.assertEqual(sms.main(), 7)
        launch.assert_called_once_with("some/path.json")


if __name__ == "__main__":
    unittest.main()
