"""Unit tests for truncated native batch streams in server_batch.

A batched streaming /generate response can end after some rows emitted a
first token but before those rows sent a terminal finish_reason. Such a run
must be rejected instead of reporting the partial output as success, while
rows that finished (length, or an early stop) and rows that never started
keep their existing handling.
"""

import unittest

from sglang.benchmark.stream_metrics import BatchStreamRecorder
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _recorder(events, batch_size=2):
    recorder = BatchStreamRecorder(batch_size=batch_size)
    for i, (index, completion_tokens, finish_type) in enumerate(events):
        recorder.record_chunk(
            index=index,
            completion_tokens=completion_tokens,
            finish_type=finish_type,
            now=float(i + 1),
        )
    return recorder


class TestUnfinishedIndices(unittest.TestCase):
    def test_started_but_unfinished_row_is_reported(self):
        recorder = _recorder([(0, 1, None), (1, 1, None), (0, 2, "length")])

        self.assertEqual(recorder.missing_indices(), [])
        self.assertEqual(recorder.unfinished_indices(), [1])

    def test_finished_rows_are_not_unfinished(self):
        recorder = _recorder(
            [(0, 1, None), (1, 1, None), (0, 2, "length"), (1, 1, "stop")]
        )

        self.assertEqual(recorder.missing_indices(), [])
        self.assertEqual(recorder.unfinished_indices(), [])

    def test_never_started_row_is_missing_not_unfinished(self):
        recorder = _recorder([(0, 2, "length")])

        self.assertEqual(recorder.missing_indices(), [1])
        self.assertEqual(recorder.unfinished_indices(), [])


if __name__ == "__main__":
    unittest.main()
