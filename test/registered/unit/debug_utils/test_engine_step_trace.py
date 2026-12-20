import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.debug_utils.engine_step_trace import StepTrace
from sglang.srt.debug_utils.replay_engine_step import load_step, records, replay
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestEngineStepTrace(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "steps.jsonl"
        self.trace = StepTrace(self.path)
        self.addCleanup(self.trace.close)

    def request(self, rid, ids, temperature=0):
        req = SimpleNamespace(
            rid=rid,
            input_ids=ids,
            origin_input_ids=ids,
            output_ids=[],
            mm_inputs=None,
            sampling_params=SamplingParams(temperature=temperature),
            return_logprob=False,
        )
        self.trace.request(req)
        return req

    def step(self, number, mode, reqs, lengths, bucket=None):
        batch = SimpleNamespace(
            forward_iter=number,
            forward_mode=mode,
            reqs=reqs,
            seq_lens_cpu=torch.tensor(lengths),
        )
        self.trace.step(batch, bucket)

    def test_chunked_prefill_and_reordered_decode(self):
        a = self.request("a", [1, 2, 3])
        b = self.request("b", [4, 5])
        self.step(1, ForwardMode.EXTEND, [a], [2])
        a.output_ids.append(6)
        b.output_ids.append(7)
        self.step(2, ForwardMode.EXTEND, [a, b], [3, 2])
        a.output_ids.append(8)
        b.output_ids.append(9)
        self.step(3, ForwardMode.DECODE, [a, b], [4, 3])
        b.output_ids.append(10)
        a.output_ids.append(11)
        self.step(4, ForwardMode.DECODE, [b, a], [4, 5], 4)
        row, histories = load_step(self.path, 4)
        self.assertEqual(histories, [[4, 5, 7, 9], [1, 2, 3, 6, 8]])
        self.assertEqual(row["tokens"], [10, 11])
        self.assertEqual(row["graph_size"], 4)
        # An extra overlap step after completion has no committed token.
        self.step(5, ForwardMode.DECODE, [a], [6])
        with self.assertRaisesRegex(ValueError, "committed"):
            load_step(self.path, 5)

    def test_incomplete_history_and_non_greedy(self):
        req = self.request("a", [1], temperature=0.7)
        req.output_ids.extend([2, 3, 4, 5])
        self.step(1, ForwardMode.EXTEND, [req], [1])
        self.step(2, ForwardMode.DECODE, [req], [2])
        with self.assertRaisesRegex(ValueError, "greedy"):
            load_step(self.path, 2)
        self.step(4, ForwardMode.DECODE, [req], [4])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_step(self.path, 4)

    def test_padded_bucket_survives_overlap(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, reqs=[1, 2, 3])
        runner = SimpleNamespace(decode_cuda_graph_runner=SimpleNamespace(bs=4))
        bucket = self.trace.graph_size(batch, runner)
        runner.decode_cuda_graph_runner.bs = 1
        self.assertEqual(bucket, 4)

    def test_replay_checks_both_tokens_and_actual_batch(self):
        req = self.request("a", [1, 2])
        req.output_ids.extend([3, 4])
        self.step(1, ForwardMode.EXTEND, [req], [2])
        self.step(2, ForwardMode.DECODE, [req], [3], 4)
        target, _ = load_step(self.path, 2)
        for field, value in [
            (None, None),
            ("seq_lens", [4]),
            ("rids", ["b"]),
            ("graph_size", 1),
            ("tokens", [5]),
            ("prefill", 8),
        ]:
            with (
                self.subTest(field=field),
                patch("sglang.Engine", MagicMock()) as engine,
            ):
                actual = target.copy()
                if field:
                    actual[field] = value

                def generate(input_ids, rid, sampling_params):
                    self.assertEqual(input_ids, [[1, 2]])
                    self.assertEqual(sampling_params["max_new_tokens"], 2)
                    trace = Path(engine.call_args.kwargs["engine_step_trace"])
                    trace.write_text(json.dumps(actual) + "\n")
                    return [{"output_ids": [actual.get("prefill", 3), 4]}]

                engine.return_value.__enter__.return_value.generate.side_effect = (
                    generate
                )
                if field:
                    with self.assertRaisesRegex(ValueError, field):
                        replay(self.path, 2, "model")
                else:
                    replay(self.path, 2, "model")

    def test_killed_writer_and_partial_tail(self):
        path = self.path.with_name("killed.jsonl")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os, signal, sys
from sglang.srt.debug_utils.engine_step_trace import StepTrace
trace = StepTrace(sys.argv[1])
trace._write(step=1)
trace.file.write(b'{"step":')
os.kill(os.getpid(), signal.SIGKILL)
""",
                str(path),
            ]
        )
        self.assertEqual(result.returncode, -signal.SIGKILL)
        self.assertEqual(list(records(path)), [{"step": 1}])
        with self.assertRaises(FileExistsError):
            StepTrace(path)


if __name__ == "__main__":
    unittest.main()
