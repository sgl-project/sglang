"""The prefill benchmark reports requests that finish during the drain."""

import asyncio
import csv
import io
import runpy
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillCompletionWindows(CustomTestCase):
    def test_csv_includes_completions_at_and_after_send_window_boundary(self):
        path = Path(__file__).resolve().parents[4] / "benchmark/prefill_only/util.py"
        benchmark = runpy.run_path(str(path))
        start = 1000.0

        async def report(offsets, send_duration, duration):
            queue = asyncio.Queue()
            for index, (offset, success) in enumerate(offsets):
                queue.put_nowait(
                    (index, 25.0 if success else 0, success, start + offset)
                )
            output = io.StringIO()
            with redirect_stdout(output):
                rows = await benchmark["process_results"](
                    queue,
                    num_requests=len(offsets),
                    send_duration=send_duration,
                    total_duration=offsets[-1][0],
                    rps=1,
                    duration_secs=duration,
                    item_count=1,
                    test_start_time=start,
                    config=benchmark["BenchmarkConfig"](),
                )
                benchmark["print_csv_results"](rows)
            csv_rows = output.getvalue().split("test_duration_secs,", 1)[1]
            data = csv.DictReader(io.StringIO("test_duration_secs," + csv_rows))
            return [
                tuple(
                    int(row[key])
                    for key in (
                        "minute_interval",
                        "successful_requests",
                        "failed_requests",
                    )
                )
                for row in data
            ]

        self.assertEqual(
            asyncio.run(report([(1, True), (59.99, False)], 59, 60)), [(1, 1, 1)]
        )
        self.assertEqual(
            asyncio.run(report([(59.99, True), (60, True), (185.25, False)], 59, 60)),
            [(1, 1, 0), (2, 1, 0), (3, 0, 0), (4, 0, 1)],
        )
        self.assertEqual(
            asyncio.run(report([(1, True)], 1, 65)), [(1, 1, 0), (2, 0, 0)]
        )


if __name__ == "__main__":
    unittest.main()
