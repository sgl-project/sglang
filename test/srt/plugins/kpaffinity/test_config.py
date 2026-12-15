# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

from sglang.srt.plugins.kpaffinity.config import (
    CpuPolicy,
    DiagnosticLevel,
    PluginMode,
    load_plugin_config,
    load_plugin_mode,
)
from sglang.srt.plugins.kpaffinity.core.errors import PluginConfigError

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 has no standard-library TOML parser.
    tomllib = None


class PluginConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _write(self, value: object) -> Path:
        path = self.root / "config.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_defaults_are_immutable(self) -> None:
        config = load_plugin_config({})

        self.assertEqual(config.mode, PluginMode.AUTO)
        self.assertEqual(config.provider, "auto")
        self.assertEqual(config.cpu_policy, CpuPolicy.NODE)
        self.assertEqual(config.diagnostic_level, DiagnosticLevel.SUMMARY)
        with self.assertRaises(FrozenInstanceError):
            config.provider = "changed"  # type: ignore[misc]

    def test_environment_overrides_json_file(self) -> None:
        path = self._write(
            {
                "mode": "strict",
                "provider": "runtime-a",
                "cpu_policy": "exact",
                "diagnostic_level": "detail",
            }
        )

        config = load_plugin_config(
            {
                "KUNPENG_AFFINITY_CONFIG": str(path),
                "KUNPENG_AFFINITY_MODE": "auto",
                "KUNPENG_AFFINITY_PROVIDER": "runtime-b",
            }
        )

        self.assertEqual(config.mode, PluginMode.AUTO)
        self.assertEqual(config.provider, "runtime-b")
        self.assertEqual(config.cpu_policy, CpuPolicy.EXACT)
        self.assertEqual(config.diagnostic_level, DiagnosticLevel.DETAIL)
        self.assertEqual(config.config_file, path)

    def test_unknown_file_field_is_rejected(self) -> None:
        path = self._write({"mode": "auto", "unexpected": True})

        with self.assertRaisesRegex(PluginConfigError, "unknown.*unexpected"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

    def test_duplicate_file_field_is_rejected(self) -> None:
        path = self.root / "config.json"
        path.write_text('{"mode":"auto","mode":"strict"}', encoding="utf-8")

        with self.assertRaisesRegex(PluginConfigError, "duplicate.*mode"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

    def test_invalid_values_are_rejected(self) -> None:
        cases = (
            {"KUNPENG_AFFINITY_MODE": "sometimes"},
            {"KUNPENG_AFFINITY_PROVIDER": "bad provider"},
            {"KUNPENG_AFFINITY_CPU_POLICY": "socket"},
            {"KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL": "verbose"},
        )
        for environ in cases:
            with self.subTest(environ=environ), self.assertRaises(PluginConfigError):
                load_plugin_config(environ)

    def test_invalid_file_is_rejected(self) -> None:
        missing = self.root / "missing.json"
        with self.assertRaisesRegex(PluginConfigError, "cannot read"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(missing)})

        path = self.root / "config.json"
        path.write_bytes(b"\xff")
        with self.assertRaisesRegex(PluginConfigError, "UTF-8"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(PluginConfigError, "JSON object"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

    def test_unresolvable_config_path_is_a_config_error(self) -> None:
        with (
            patch.object(
                Path, "expanduser", side_effect=RuntimeError("home is unavailable")
            ),
            self.assertRaises(PluginConfigError) as captured,
        ):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": "~missing-user/config.json"})

        self.assertEqual(captured.exception.code, "CONFIG_FILE_PATH_INVALID")

    def test_environment_off_does_not_read_config_file(self) -> None:
        mode = load_plugin_mode(
            {
                "KUNPENG_AFFINITY_MODE": "off",
                "KUNPENG_AFFINITY_CONFIG": str(self.root / "missing.json"),
            }
        )

        self.assertEqual(mode, PluginMode.OFF)

    def test_file_off_is_resolved_without_environment_override(self) -> None:
        path = self._write({"mode": "off"})

        mode = load_plugin_mode({"KUNPENG_AFFINITY_CONFIG": str(path)})

        self.assertEqual(mode, PluginMode.OFF)

    def test_malformed_json_file_is_rejected(self) -> None:
        path = self.root / "config.json"
        path.write_text('{"mode": ', encoding="utf-8")

        with self.assertRaisesRegex(PluginConfigError, "valid JSON"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

    def test_non_string_field_value_is_rejected(self) -> None:
        path = self._write({"provider": 1})

        with self.assertRaisesRegex(PluginConfigError, "non-empty string"):
            load_plugin_config({"KUNPENG_AFFINITY_CONFIG": str(path)})

    def test_file_off_register_is_inert(self) -> None:
        path = self._write({"mode": "off"})
        script = (
            "from sglang.srt.plugins.kpaffinity.sglang_plugin import register; "
            "register(); "
            "assert not hasattr(register, '__kpaffinity_sglang_hook__')"
        )
        environment = dict(os.environ)
        environment.pop("KUNPENG_AFFINITY_MODE", None)
        environment["KUNPENG_AFFINITY_CONFIG"] = str(path)
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                (
                    str(Path(__file__).resolve().parents[4] / "python"),
                    environment.get("PYTHONPATH"),
                ),
            )
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_sglang_entry_point_metadata_targets_register(self) -> None:
        if tomllib is None:
            self.skipTest("tomllib is not available on Python 3.10")
        project = Path(__file__).resolve().parents[4]
        with (project / "python" / "pyproject_npu.toml").open("rb") as source:
            metadata = tomllib.load(source)

        entry_points = metadata["project"]["entry-points"]["sglang.srt.plugins"]
        self.assertEqual(
            entry_points.get("kpaffinity"),
            "sglang.srt.plugins.kpaffinity.sglang_plugin:register",
        )


if __name__ == "__main__":
    unittest.main()
