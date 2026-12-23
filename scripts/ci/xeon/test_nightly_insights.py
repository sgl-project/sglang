"""Offline checks for the Xeon nightly host telemetry report."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.ci.xeon.nightly_insights import parse_windows, perf_report


class TestNightlyInsights(unittest.TestCase):
    def test_measured_request_excludes_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "batch.log"
            log.write_text(
                "Running command: python3 -m sglang.benchmark.server_batch --model phi\n"
                '[2026-01-01 00:00:01] "POST /generate HTTP/1.1" 200 OK\n'
                '[2026-01-01 00:00:10] "POST /generate HTTP/1.1" 200 OK\n'
                "[METRIC] bench_latency=30.0 test=phi\n"
                "[METRIC] bench_last_ttft=2.5 test=phi\n"
                "\u2713 FTL 2.5 s\n"
                "Running ACCURACY test for phi\n"
                "[2026-01-01 00:00:41] Prefill batch\n"
                "[2026-01-01 00:00:52] Decode batch\n"
                "\u2713 Accuracy 0.94\n"
            )
            windows = {kind: (a, b) for _, kind, a, b in parse_windows([str(log)])}
        start = windows["benchmark"][0] + 9
        self.assertEqual(windows["prefill"], (start, start + 2.5))
        self.assertEqual(windows["decode"], (start + 2.5, start + 30))
        self.assertEqual(windows["accuracy"], (start + 31, start + 42))

    def test_socket_rates_use_actual_intervals_and_reset_at_each_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "perf-stat.csv").write_text(
                "# epoch=100\n"
                "1.0;S0;1;100;;cycles;100;100\n"
                "2.5;S0;1;12582912;;uncore_imc/event=0x05,umask=0xcf/;100;100\n"
                "2.5;S0;1;12582912;;uncore_imc/event=0x06,umask=0xcf/;100;100\n"
                "2.5;S0;128;150;;cycles;100;100\n"
                "2.5;S0;128;300;;instructions;100;100\n"
                "2.5;S1;1;45;;uncore_imc/event=0x05,umask=0xcf/;100;100\n"
                "2.5;S1;1;<not counted>;;uncore_imc/event=0x06,umask=0xcf/;0;0\n"
                "# epoch=103\n"
                "1.0;S0;128;50;;cycles;100;100\n"
                "1.0;S0;128;300;;instructions;100;100\n"
            )
            perf_report(tmp, [("phi", "decode", 101, 104)])
            sockets = json.loads(Path(tmp, "perf.json").read_text())[0]["sockets"]
        self.assertEqual(sockets["S0"]["read_gib_s"], 1)
        self.assertEqual(sockets["S0"]["ipc"], 3)
        self.assertIsNone(sockets["S1"]["read_gib_s"])
        self.assertIsNone(sockets["S0"]["total_gib_s"])
