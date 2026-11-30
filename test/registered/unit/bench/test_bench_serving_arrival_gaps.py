"""Finite-rate scheduling regression for the serving benchmark."""

import asyncio
import unittest
from unittest.mock import AsyncMock, call, patch

from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.serving import get_request
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBenchServingArrivalGaps(CustomTestCase):
    def test_finite_rate_only_waits_between_requests(self):
        """A final idle interval must not inflate the reported benchmark duration."""

        async def collect(rows, sleep):
            return [
                (row.prompt, sleep.await_count)
                async for row in get_request(rows, request_rate=2.0)
            ]

        rows = [
            DatasetRow(prompt=prompt, prompt_len=1, output_len=1)
            for prompt in ("first", "second", "third")
        ]
        for count in (0, 1, 3):
            with (
                self.subTest(count=count),
                patch(
                    "sglang.benchmark.serving.np.random.exponential", return_value=0.25
                ) as exponential,
                patch(
                    "sglang.benchmark.serving.asyncio.sleep", new_callable=AsyncMock
                ) as sleep,
            ):
                self.assertEqual(
                    asyncio.run(collect(rows[:count], sleep)),
                    [(row.prompt, index) for index, row in enumerate(rows[:count])],
                )
                gaps = max(0, count - 1)
                self.assertEqual(exponential.call_args_list, [call(0.5)] * gaps)
                self.assertEqual(sleep.await_args_list, [call(0.25)] * gaps)


if __name__ == "__main__":
    unittest.main()
