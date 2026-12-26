"""
Unit tests for the ProfileMerger implementation.

Usage:
    python test_profile_merger.py
    python -m unittest test_profile_merger.py -v
"""

import gzip
import json
import os
import shutil
import tarfile
import tempfile
import unittest

from sglang.srt.utils.profile_merger import ProfileMerger, validate_pftrace_file
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestProfileMerger(CustomTestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.profile_id = "test_profile_123"
        self.merger = ProfileMerger(self.temp_dir, self.profile_id)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rank_extraction_and_labeling(self):
        # Test TP-only
        filename = f"{self.profile_id}-TP-0.trace.json.gz"
        rank_info = self.merger._extract_rank_info(filename)
        self.assertEqual(rank_info, {"tp_rank": 0})
        label = self.merger._create_rank_label(rank_info)
        self.assertEqual(label, "[TP00]")

        # Test all parallelism types
        filename = f"{self.profile_id}-TP-1-DP-2-PP-3-EP-4.trace.json.gz"
        rank_info = self.merger._extract_rank_info(filename)
        self.assertEqual(
            rank_info, {"tp_rank": 1, "dp_rank": 2, "pp_rank": 3, "ep_rank": 4}
        )
        label = self.merger._create_rank_label(rank_info)
        self.assertEqual(label, "[TP01-DP02-PP03-EP04]")

        # Test partial ranks
        filename = f"{self.profile_id}-TP-0-DP-1.trace.json.gz"
        rank_info = self.merger._extract_rank_info(filename)
        self.assertEqual(rank_info, {"tp_rank": 0, "dp_rank": 1})
        label = self.merger._create_rank_label(rank_info)
        self.assertEqual(label, "[TP00-DP01]")

        # Test no ranks
        filename = f"{self.profile_id}.trace.json.gz"
        rank_info = self.merger._extract_rank_info(filename)
        self.assertEqual(rank_info, {})
        label = self.merger._create_rank_label(rank_info)
        self.assertEqual(label, "[Unknown]")

    def test_discover_trace_files(self):
        # Create mock trace files
        trace_files = [
            f"{self.profile_id}-TP-0.trace.json.gz",  # Old format
            f"{self.profile_id}-TP-1.trace.json.gz",  # Old format
            f"{self.profile_id}-TP-0-DP-1.trace.json.gz",  # New format
        ]

        for filename in trace_files:
            filepath = os.path.join(self.temp_dir, filename)
            with gzip.open(filepath, "wt") as f:
                json.dump({"traceEvents": []}, f)

        discovered = self.merger._discover_trace_files()
        self.assertEqual(len(discovered), 3)

        # Check that all expected files are discovered
        discovered_basenames = {os.path.basename(f) for f in discovered}
        expected_basenames = {
            f"{self.profile_id}-TP-0.trace.json.gz",
            f"{self.profile_id}-TP-1.trace.json.gz",
            f"{self.profile_id}-TP-0-DP-1.trace.json.gz",
        }
        self.assertEqual(discovered_basenames, expected_basenames)

        # Test no matches
        empty_merger = ProfileMerger(self.temp_dir, "nonexistent")
        discovered = empty_merger._discover_trace_files()
        self.assertEqual(len(discovered), 0)

    def test_merge_chrome_traces(self):
        # Create multiple trace files in random order
        trace_files = [
            {
                "filename": f"{self.profile_id}-TP-1-DP-1.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op1", "pid": 83, "ts": 1000.0, "dur": 10.0}
                ],
            },
            {
                "filename": f"{self.profile_id}-TP-0.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op2", "pid": 84, "ts": 2000.0, "dur": 15.0}
                ],
            },
            {
                "filename": f"{self.profile_id}-TP-0-DP-1.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op3", "pid": 85, "ts": 3000.0, "dur": 20.0}
                ],
            },
        ]

        for trace_data in trace_files:
            filepath = os.path.join(self.temp_dir, trace_data["filename"])
            trace_content = {
                "schemaVersion": 1,
                "deviceProperties": [{"device_id": 0, "name": "GPU-0"}],
                "traceEvents": trace_data["events"],
            }
            with gzip.open(filepath, "wt") as f:
                json.dump(trace_content, f)

        # Test file ordering by capturing log messages
        import logging

        logger = logging.getLogger("sglang.srt.utils.profile_merger")
        with self.assertLogs(logger, level="INFO") as log_capture:
            merged_path = self.merger.merge_chrome_traces()

        # Verify files were processed in rank order
        log_messages = [
            record.getMessage()
            for record in log_capture.records
            if "Processing file:" in record.getMessage()
        ]
        self.assertIn("TP-0.trace.json.gz", log_messages[0])  # (0,0,0,0) comes first
        self.assertIn(
            "TP-0-DP-1.trace.json.gz", log_messages[1]
        )  # (0,1,0,0) comes second
        self.assertIn(
            "TP-1-DP-1.trace.json.gz", log_messages[2]
        )  # (1,1,0,0) comes last

        # Verify merged content
        self.assertTrue(os.path.exists(merged_path))
        with gzip.open(merged_path, "rt") as f:
            merged_data = json.load(f)

        self.assertEqual(len(merged_data["traceEvents"]), 3)
        self.assertEqual(len(merged_data["deviceProperties"]), 3)

        # Check rank labels in events
        events = merged_data["traceEvents"]
        pids = [event["pid"] for event in events]
        self.assertIn("[TP00] 84", pids)
        self.assertIn("[TP00-DP01] 85", pids)
        self.assertIn("[TP01-DP01] 83", pids)

        # Test merge summary
        summary = self.merger.get_merge_summary()
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["total_events"], 3)
        self.assertEqual(summary["profile_id"], self.profile_id)

        # Test no files error
        empty_merger = ProfileMerger(self.temp_dir, "nonexistent")
        with self.assertRaises(ValueError):
            empty_merger.merge_chrome_traces()


class TestProfileMergerEdgeCases(CustomTestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.profile_id = "test_edge_cases"
        self.merger = ProfileMerger(self.temp_dir, self.profile_id)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_error_handling_and_edge_cases(self):
        # Test malformed trace file
        filename = f"{self.profile_id}-TP-0.trace.json.gz"
        filepath = os.path.join(self.temp_dir, filename)
        with gzip.open(filepath, "wt") as f:
            f.write("invalid json content")

        merged_path = self.merger.merge_chrome_traces()
        self.assertTrue(os.path.exists(merged_path))

        with gzip.open(merged_path, "rt") as f:
            merged_data = json.load(f)
        self.assertEqual(len(merged_data["traceEvents"]), 0)

        # Test empty trace file
        with gzip.open(filepath, "wt") as f:
            json.dump({}, f)
        merged_path = self.merger.merge_chrome_traces()
        self.assertTrue(os.path.exists(merged_path))

        # Test missing device properties
        trace_data = {
            "schemaVersion": 1,
            "traceEvents": [
                {"ph": "X", "name": "test", "pid": 83, "ts": 1000.0, "dur": 10.0}
            ],
        }
        with gzip.open(filepath, "wt") as f:
            json.dump(trace_data, f)

        merged_path = self.merger.merge_chrome_traces()
        with gzip.open(merged_path, "rt") as f:
            merged_data = json.load(f)
        self.assertNotIn("deviceProperties", merged_data)

    def test_mixed_rank_scenarios(self):
        trace_scenarios = [
            {
                "filename": f"{self.profile_id}-TP-0.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op1", "pid": 83, "ts": 1000.0, "dur": 10.0}
                ],
            },
            {
                "filename": f"{self.profile_id}-TP-1-DP-0.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op2", "pid": 84, "ts": 2000.0, "dur": 15.0}
                ],
            },
            {
                "filename": f"{self.profile_id}-TP-0-DP-1-PP-0.trace.json.gz",
                "events": [
                    {"ph": "X", "name": "op3", "pid": 85, "ts": 3000.0, "dur": 20.0}
                ],
            },
        ]

        for scenario in trace_scenarios:
            filepath = os.path.join(self.temp_dir, scenario["filename"])
            trace_data = {
                "schemaVersion": 1,
                "deviceProperties": [{"device_id": 0, "name": "GPU-0"}],
                "traceEvents": scenario["events"],
            }
            with gzip.open(filepath, "wt") as f:
                json.dump(trace_data, f)

        merged_path = self.merger.merge_chrome_traces()
        self.assertTrue(os.path.exists(merged_path))

        with gzip.open(merged_path, "rt") as f:
            merged_data = json.load(f)

        self.assertEqual(len(merged_data["traceEvents"]), 3)
        events = merged_data["traceEvents"]
        pids = [event["pid"] for event in events]
        self.assertIn("[TP00] 83", pids)
        self.assertIn("[TP01-DP00] 84", pids)
        self.assertIn("[TP00-DP01-PP00] 85", pids)

    @staticmethod
    def _encode_varint(value: int) -> bytes:
        out = bytearray()
        while value > 0x7F:
            out.append((value & 0x7F) | 0x80)
            value >>= 7
        out.append(value & 0x7F)
        return bytes(out)

    @classmethod
    def _build_pftrace_bytes(
        cls,
        *,
        include_clock_snapshot: bool = True,
        machine_id: int | None = 0x12345678,
    ) -> bytes:
        pkt = bytearray()
        if machine_id is not None:
            pkt.extend(cls._encode_varint((98 << 3) | 0))
            pkt.extend(cls._encode_varint(machine_id))
        if include_clock_snapshot:
            # Minimal ClockSnapshot submessage: primary_trace_clock = BOOTTIME (6)
            clock_snap = cls._encode_varint((2 << 3) | 0) + cls._encode_varint(6)
            pkt.extend(cls._encode_varint((6 << 3) | 2))
            pkt.extend(cls._encode_varint(len(clock_snap)))
            pkt.extend(clock_snap)
        # Wrap as Trace.packet (field 1, wire type 2)
        return (
            cls._encode_varint((1 << 3) | 2) + cls._encode_varint(len(pkt)) + bytes(pkt)
        )

    def test_validate_pftrace_file(self):
        valid_path = os.path.join(self.temp_dir, "valid.pftrace")
        with open(valid_path, "wb") as f:
            f.write(self._build_pftrace_bytes(machine_id=0xCAFEBABE))
        self.assertEqual(validate_pftrace_file(valid_path), 0xCAFEBABE)

        no_clock_path = os.path.join(self.temp_dir, "no_clock.pftrace")
        with open(no_clock_path, "wb") as f:
            f.write(self._build_pftrace_bytes(include_clock_snapshot=False))
        with self.assertRaisesRegex(ValueError, "ClockSnapshot"):
            validate_pftrace_file(no_clock_path)

        no_machine_path = os.path.join(self.temp_dir, "no_machine.pftrace")
        with open(no_machine_path, "wb") as f:
            f.write(self._build_pftrace_bytes(machine_id=None))
        with self.assertRaisesRegex(ValueError, "machine_id"):
            validate_pftrace_file(no_machine_path)

        zero_machine_path = os.path.join(self.temp_dir, "zero_machine.pftrace")
        with open(zero_machine_path, "wb") as f:
            f.write(self._build_pftrace_bytes(machine_id=0))
        with self.assertRaisesRegex(ValueError, "machine_id"):
            validate_pftrace_file(zero_machine_path)

    def test_validate_compressed_packets_and_unknown_groups_pftrace(self):
        import zlib

        inner_trace = self._build_pftrace_bytes(machine_id=0x55AA55AA)
        cases = [(50, zlib.compress(inner_trace))]
        try:
            from compression import zstd as stdlib_zstd  # Python 3.14+

            # TracePacket.zstd_compressed_packets = 133 in trace_packet.proto
            cases.append((133, stdlib_zstd.compress(inner_trace)))
        except ImportError:
            pass

        unknown_group = (
            self._encode_varint((200 << 3) | 3)
            + self._encode_varint((1 << 3) | 0)
            + self._encode_varint(42)
            + self._encode_varint((200 << 3) | 4)
        )
        for field_num, compressed in cases:
            outer_pkt = (
                unknown_group
                + self._encode_varint((field_num << 3) | 2)
                + self._encode_varint(len(compressed))
                + compressed
            )
            outer_trace = (
                unknown_group
                + self._encode_varint((1 << 3) | 2)
                + self._encode_varint(len(outer_pkt))
                + outer_pkt
            )
            compressed_path = os.path.join(
                self.temp_dir, f"compressed_{field_num}.pftrace"
            )
            with open(compressed_path, "wb") as f:
                f.write(outer_trace)
            self.assertEqual(validate_pftrace_file(compressed_path), 0x55AA55AA)

    def test_merge_perfetto_traces_creates_rank_ordered_tar_without_substring_contamination(
        self,
    ):
        prefixed_merger = ProfileMerger(
            self.temp_dir, self.profile_id, profile_prefix="pref"
        )
        files = [
            (f"pref-{self.profile_id}-TP-1-DP-1.pftrace", 0x2002),
            (f"pref-{self.profile_id}-TP-0.pftrace", 0x1001),
            (f"pref-{self.profile_id}-TP-0-DP-1.pftrace", 0x2001),
            # Substring-overlapping IDs and prefixes that must NOT be ingested:
            (f"pref-1{self.profile_id}-TP-0.pftrace", 0x9001),
            (f"pref-{self.profile_id}0-TP-0.pftrace", 0x9002),
            (f"{self.profile_id}-TP-0.pftrace", 0x9003),
        ]
        for filename, machine_id in files:
            filepath = os.path.join(self.temp_dir, filename)
            with open(filepath, "wb") as f:
                f.write(self._build_pftrace_bytes(machine_id=machine_id))

        # Pre-existing Chrome merged file must not shadow get_merge_summary()
        with gzip.open(prefixed_merger.merged_trace_path, "wt") as f:
            json.dump({"traceEvents": []}, f)

        merged_tar = prefixed_merger.merge_perfetto_traces()
        self.assertTrue(merged_tar.endswith(".pftrace.tar"))
        self.assertTrue(os.path.exists(merged_tar))

        with tarfile.open(merged_tar, "r") as archive:
            names = [m.name for m in archive.getmembers() if m.isfile()]
        self.assertEqual(
            names,
            [
                f"pref-{self.profile_id}-TP-0.pftrace",
                f"pref-{self.profile_id}-TP-0-DP-1.pftrace",
                f"pref-{self.profile_id}-TP-1-DP-1.pftrace",
            ],
        )

        summary = prefixed_merger.get_merge_summary()
        self.assertEqual(summary["merged_file"], merged_tar)
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["source_files"], names)


if __name__ == "__main__":
    unittest.main()
