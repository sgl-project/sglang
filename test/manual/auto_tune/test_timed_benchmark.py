"""Tests of the rounds of the all-reduce worker: they are accumulated in one frame and written once. CPU only, the
timing and the process group are replaced:

    cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_timed_benchmark.py' -v
"""

import argparse
import importlib.util
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

if importlib.util.find_spec("torch") is not None:
    from sglang.auto_tune import timed_benchmark as worker
    from sglang.auto_tune.raw_results import RawResults

BACKEND = "pkg.Comm"


def frame(value):
    return pd.DataFrame({"it": [0, 1], "rank": [0, 0], "size": [1024, 1024],
                         "t0": [1.0, 2.0], "t1": [1.0 + value, 2.0 + value], "calls": [1, 1],
                         "dev_us": [None, value * 1e6], "rel_l2": [0.0, 0.0], "max_abs": [0.0, 0.0],
                         "graph_rel_l2": [None, None], "graph_max_abs": [None, None]})  # fmt: skip


@unittest.skipIf(
    importlib.util.find_spec("torch") is None, "timed_benchmark imports torch"
)
class RoundsTest(unittest.TestCase):
    def run_rounds(self, tmp, n_iter, rounds):
        """Run ``n_iter`` rounds; ``rounds`` is the list of what each bench_impl call returns or raises."""
        # The mocked rounds are instant, real ones end seconds apart.
        clock = itertools.count()
        args = argparse.Namespace(reduce_backend=BACKEND, mode="eager", sizes=[1024], warmup=0,
                                  iters_small=1, iters_large=1, ingraph_calls=1, n_iter=n_iter,
                                  raw_results_dir=tmp, device_time=True)  # fmt: skip
        with mock.patch.object(worker, "bench_impl", side_effect=rounds) as bench, \
             mock.patch.object(worker, "gather_iterations", side_effect=lambda local, group: local), \
             mock.patch.object(worker.dist, "get_rank", return_value=0), \
             mock.patch.object(worker.dist, "broadcast_object_list"), \
             mock.patch.object(worker.RunMeta, "collect", return_value={"tp_size": "2"}), \
             mock.patch.object(RawResults, "timestamp", side_effect=lambda: f"2026-12-09T10:00:0{next(clock)}.000"), \
             mock.patch.object(RawResults, "write", wraps=RawResults.write) as write:  # fmt: skip
            try:
                worker.TimedBenchmark.run_rounds(args, object(), "cpu", None, 2)
                error = None
            except RuntimeError as raised:
                error = raised
        files = sorted(RawResults.files([tmp]))
        return bench.call_count, write.call_count, files, error

    def test_the_rounds_are_one_frame_written_once_with_a_timestamp_per_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, writes, files, _ = self.run_rounds(
                tmp, 3, [frame(1.0), frame(2.0), frame(3.0)]
            )
            self.assertEqual((calls, writes, len(files)), (3, 1, 1))
            csv = pd.read_csv(files[0][2])
            self.assertEqual(len(csv), 3 * 2)
            self.assertEqual(csv["timestamp"].nunique(), 3)
            self.assertEqual(RawResults.read_meta(files[0][2]), {"tp_size": "2"})
            self.assertEqual(
                list(Path(tmp).iterdir()), [files[0][2].parent]
            )  # no staging files

    def test_a_backend_that_declines_every_size_writes_nothing_and_stops_at_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, writes, files, _ = self.run_rounds(
                tmp, 3, [frame(1.0).iloc[0:0]] * 3
            )
            self.assertEqual((calls, writes, files), (1, 0, []))

    def test_a_round_that_raises_still_writes_the_finished_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, writes, files, error = self.run_rounds(
                tmp, 3, [frame(1.0), RuntimeError("boom")]
            )
            self.assertIsNotNone(error)
            self.assertEqual((calls, writes, len(files)), (2, 1, 1))
            self.assertEqual(len(pd.read_csv(files[0][2])), 2)


if __name__ == "__main__":
    unittest.main()
