"""PD decode with a DSpark runtime's deferred draft KV store: the prealloc queue has
the worker's runtime write a pending store, on the forward stream when the schedule
launches before the result, before it hands out KV slots."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation import decode
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Worker:
    def __init__(self):
        self.calls = 0

    def flush_deferred_draft_kv_before_slot_reuse(self) -> None:
        self.calls += 1


class TestPreallocFlush(CustomTestCase):
    def _flush(self, draft_worker, *, launches_before_result):
        stream_ctx = MagicMock()
        # the queue's flush reads only its scheduler
        queue = SimpleNamespace(
            scheduler=SimpleNamespace(
                draft_worker=draft_worker, forward_stream_ctx=stream_ctx
            )
        )
        schedule = SimpleNamespace(launches_before_result=launches_before_result)
        with patch.object(decode, "get_schedule", return_value=schedule):
            DecodePreallocQueue._flush_deferred_draft_kv_before_slot_reuse(queue)
        return stream_ctx

    def test_the_dspark_worker_is_flushed_on_the_forward_stream(self):
        worker = _Worker()
        stream_ctx = self._flush(worker, launches_before_result=True)
        self.assertEqual(worker.calls, 1)
        stream_ctx.__enter__.assert_called_once()

    def test_without_overlap_the_flush_runs_on_the_current_stream(self):
        worker = _Worker()
        stream_ctx = self._flush(worker, launches_before_result=False)
        self.assertEqual(worker.calls, 1)
        stream_ctx.__enter__.assert_not_called()

    def test_no_draft_worker_or_another_worker_is_a_no_op(self):
        for worker in (None, SimpleNamespace()):
            stream_ctx = self._flush(worker, launches_before_result=True)
            stream_ctx.__enter__.assert_not_called()


if __name__ == "__main__":
    unittest.main()
