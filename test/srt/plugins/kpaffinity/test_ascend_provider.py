from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from sglang.srt.plugins.kpaffinity.core.errors import DeviceMappingError
from sglang.srt.plugins.kpaffinity.core.models import DeviceContext
from sglang.srt.plugins.kpaffinity.providers.ascend_sysfs import (
    ASCEND_VISIBLE_DEVICES,
    AscendSysfsProvider,
    parse_bdf_to_devid_table,
    parse_visible_device_ids,
)

TABLE = """0000:c1:00.0 ---> 0
0000:c2:00.0 ---> 1
0000:81:00.0 ---> 2
0000:82:00.0 ---> 3
"""


class AscendSysfsProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        devices = self.root / "bus/pci/devices"
        for bdf in ("0000:c1:00.0", "0000:c2:00.0"):
            path = devices / bdf
            path.mkdir(parents=True)
            (path / "devdrv_sysfs_bdf_to_devid").write_text(TABLE, encoding="ascii")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def contexts(self, count: int = 2) -> tuple[DeviceContext, ...]:
        return tuple(
            DeviceContext(framework="sglang", logical_device_id=index)
            for index in range(count)
        )

    def test_maps_non_contiguous_visible_ids_without_runtime_import(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "2,0"},
        )

        mappings = provider.map_all(self.contexts())

        self.assertEqual(
            [item.pci_bdf for item in mappings],
            ["0000:81:00.0", "0000:c1:00.0"],
        )
        self.assertEqual([item.physical_device_id for item in mappings], [2, 0])
        self.assertEqual(mappings[0].source, provider.name)

    def test_maps_by_logical_id_when_contexts_are_reordered(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "2,0"},
        )

        mappings = provider.map_all((self.contexts()[1], self.contexts()[0]))

        self.assertEqual(
            [(item.logical_device_id, item.physical_device_id) for item in mappings],
            [(1, 0), (0, 2)],
        )

    def test_probe_requires_explicit_visibility(self) -> None:
        provider = AscendSysfsProvider(sysfs_root=self.root, environ={})

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn(ASCEND_VISIBLE_DEVICES, result.reason or "")

    def test_probe_rejects_visibility_count_mismatch(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0"},
        )

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn("exposes 1 devices", result.reason or "")

    def test_probe_rejects_disagreeing_sysfs_tables(self) -> None:
        second = self.root / "bus/pci/devices/0000:c2:00.0/devdrv_sysfs_bdf_to_devid"
        second.write_text("0000:c1:00.0 ---> 1\n", encoding="ascii")
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn("disagree", result.reason or "")

    def test_probe_rejects_malformed_bdf(self) -> None:
        path = self.root / "bus/pci/devices/0000:c1:00.0/devdrv_sysfs_bdf_to_devid"
        path.write_text("00000000:10000:00.0 ---> 0\n", encoding="ascii")
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn("invalid Ascend", result.reason or "")

    def test_mapping_rejects_non_integer_logical_id(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )
        bad_context = DeviceContext(framework="sglang", logical_device_id="0")
        good_context = DeviceContext(framework="sglang", logical_device_id=1)

        with self.assertRaises(DeviceMappingError) as captured:
            provider.map_all((bad_context, good_context))

        self.assertEqual(captured.exception.code, "DEVICE_MAPPING_INVALID")

    def test_mapping_rejects_logical_id_outside_visible_range(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )

        contexts = (
            DeviceContext(framework="sglang", logical_device_id=0),
            DeviceContext(framework="sglang", logical_device_id=5),
        )
        with self.assertRaises(DeviceMappingError) as captured:
            provider.map_all(contexts)

        self.assertEqual(captured.exception.code, "DEVICE_MAPPING_INVALID")

    def test_mapping_rejects_physical_device_without_bdf(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,9"},
        )

        with self.assertRaises(DeviceMappingError) as captured:
            provider.map_all(self.contexts())

        self.assertEqual(captured.exception.code, "DEVICE_MAPPING_MISSING")

    def test_probe_reports_missing_sysfs_attribute(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        provider = AscendSysfsProvider(
            sysfs_root=empty, environ={ASCEND_VISIBLE_DEVICES: "0,1"}
        )

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn("was not found", result.reason or "")

    def test_probe_reports_non_ascii_sysfs_attribute(self) -> None:
        path = self.root / "bus/pci/devices/0000:c1:00.0/devdrv_sysfs_bdf_to_devid"
        path.write_bytes(b"\xff")
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )

        result = provider.probe(self.contexts())

        self.assertFalse(result.supported)
        self.assertIn("not ASCII", result.reason or "")

    def test_probe_reports_unreadable_sysfs_attribute(self) -> None:
        path = self.root / "bus/pci/devices/0000:c1:00.0/devdrv_sysfs_bdf_to_devid"
        original = path.read_bytes()
        os.chmod(path, 0)
        try:
            provider = AscendSysfsProvider(
                sysfs_root=self.root,
                environ={ASCEND_VISIBLE_DEVICES: "0,1"},
            )
            result = provider.probe(self.contexts())
        finally:
            os.chmod(path, 0o644)
            path.write_bytes(original)

        self.assertFalse(result.supported)
        self.assertIn("cannot read", result.reason or "")

    def test_mapping_reuses_probe_sample_once(self) -> None:
        provider = AscendSysfsProvider(
            sysfs_root=self.root,
            environ={ASCEND_VISIBLE_DEVICES: "0,1"},
        )
        contexts = self.contexts()

        self.assertTrue(provider.probe(contexts).supported)
        first = provider.map_all(contexts)
        second = provider.map_all(contexts)

        self.assertEqual(first, second)


class AscendParsingTest(unittest.TestCase):
    def test_parse_bdf_to_devid_table(self) -> None:
        self.assertEqual(
            parse_bdf_to_devid_table("00000000:C1:00.0 ---> 0\n"),
            {0: "0000:c1:00.0"},
        )

    def test_parse_short_bdf_to_devid_table(self) -> None:
        self.assertEqual(
            parse_bdf_to_devid_table("c1:00.0 ---> 0\n"),
            {0: "0000:c1:00.0"},
        )

    def test_parse_mixed_bdf_forms_to_devid_table(self) -> None:
        self.assertEqual(
            parse_bdf_to_devid_table("c1:00.0 ---> 0\n0000:C2:00.0 ---> 1\n"),
            {0: "0000:c1:00.0", 1: "0000:c2:00.0"},
        )

    def test_parse_visible_device_ids(self) -> None:
        self.assertEqual(parse_visible_device_ids("1, 4,7"), (1, 4, 7))

    def test_parse_visible_device_ids_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            parse_visible_device_ids("1,1")

    def test_parse_skips_blank_lines(self) -> None:
        self.assertEqual(
            parse_bdf_to_devid_table("\n0000:c1:00.0 ---> 0\n"),
            {0: "0000:c1:00.0"},
        )

    def test_parse_rejects_invalid_bdf(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            parse_bdf_to_devid_table("12345678:c1:00.0 ---> 0\n")

        self.assertEqual(captured.exception.code, "BDF_INVALID")

    def test_parse_rejects_duplicate_identity(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            parse_bdf_to_devid_table("c1:00.0 ---> 0\nc1:00.0 ---> 0\n")

        self.assertEqual(captured.exception.code, "RUNTIME_IDENTITY_CONFLICT")

    def test_parse_rejects_empty_table(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            parse_bdf_to_devid_table("")

        self.assertEqual(captured.exception.code, "RUNTIME_IDENTITY_UNAVAILABLE")

    def test_parse_visible_ids_rejects_invalid_entry(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            parse_visible_device_ids("1,bad")

        self.assertEqual(captured.exception.code, "RUNTIME_VISIBILITY_INVALID")


if __name__ == "__main__":
    unittest.main()
