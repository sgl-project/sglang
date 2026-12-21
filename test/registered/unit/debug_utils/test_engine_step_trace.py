"""CPU checks for metadata capture and offline step reconstruction."""

import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.debug_utils import replay_engine_step as replay
from sglang.srt.debug_utils.engine_step_trace import StepTrace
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

    def step(self, number, reqs, lengths, prefixes=None, bucket=None):
        batch = SimpleNamespace(
            forward_iter=number,
            forward_mode=ForwardMode.DECODE if prefixes is None else ForwardMode.EXTEND,
            reqs=reqs,
            prefix_lens=prefixes,
            seq_lens_cpu=torch.tensor(lengths),
        )
        self.trace.step(batch, bucket)

    def test_chunked_prefill_and_reordered_decode(self):
        a = self.request("a", [1, 2, 3])
        b = self.request("b", [4, 5])
        self.step(1, [a], [2], [0])
        a.output_ids.append(6)
        b.output_ids.append(7)
        self.step(2, [a, b], [3, 2], [2, 0])
        a.output_ids.append(8)
        b.output_ids.append(9)
        self.step(3, [a, b], [4, 3])
        b.output_ids.append(10)
        a.output_ids.append(11)
        self.step(4, [b, a], [4, 5], bucket=4)
        first, final, before, after = replay.load_steps(self.path, [1, 2, 3, 4])
        self.assertEqual(first.tokens, [None])
        self.assertEqual(first.seq_lens, [2])
        self.assertEqual(final.prefix_lens, [2, 0])
        self.assertEqual(
            [list(x) for x in after.histories], [[4, 5, 7, 9], [1, 2, 3, 6, 8]]
        )
        self.assertEqual(after.tokens, [10, 11])
        self.assertFalse(after.can_continue(before))
        # An extra overlap step after completion has no committed token.
        self.step(5, [a], [6])
        with self.assertRaisesRegex(ValueError, "committed"):
            replay.load_steps(self.path, [5])

    def test_incomplete_history(self):
        req = self.request("a", [1])
        self.step(0, [req], [1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.load_steps(self.path, [0])
        req.output_ids.extend([2, 3, 4, 5])
        self.step(1, [req], [1], [0])
        self.step(4, [req], [4])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.load_steps(self.path, [4])
        with self.assertRaisesRegex(ValueError, "No completed"):
            replay.load_steps(self.path, [2])
        self.step(5, [req], [1], [1])
        with self.assertRaisesRegex(ValueError, "prefix"):
            replay.load_steps(self.path, [5])

    def test_prefill_graph_and_missing_prefix(self):
        a = self.request("a", [1, 2, 3])
        b = self.request("b", [4])
        b.output_ids.append(5)
        self.step(1, [a, b], [2, 1], [1, 0], bucket=4)
        (step,) = replay.load_steps(self.path, [1])
        fb = SimpleNamespace(
            rids=["a", "b"],
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.tensor([2, 4]),
            positions=torch.tensor([1, 0]),
            seq_lens_cpu=torch.tensor([2, 1]),
            extend_prefix_lens_cpu=[1, 0],
        )
        model = Mock()
        graph = model.prefill_cuda_graph_runner
        graph.raw_num_tokens = 2
        graph.capture_num_tokens = [4, 8]
        graph._pad_to_bucket.return_value = 4
        model.forward.return_value.can_run_graph = True
        model.sample.return_value = torch.tensor([99, 5])
        self.assertEqual(replay._run_target(model, step, fb, False), "TOKEN_MATCH")
        graph._pad_to_bucket.assert_called_once_with(2, [4, 8])
        # Older traces lack the prefix boundary. Do not assume a cold prefill.
        self.trace._write({"step": 2, "mode": "EXTEND"})
        with self.assertRaisesRegex(ValueError, "prefix_lens"):
            replay.load_steps(self.path, [2])

    def test_cached_and_cold_rows(self):
        a = self.request("a", [1, 2, 3, 4])
        b = self.request("b", [5, 6])
        a.output_ids.append(7)
        b.output_ids.append(8)
        self.step(1, [a, b], [4, 2], [3, 0])
        (step,) = replay.load_steps(self.path, [1])
        runner = Mock()
        batches = []

        def prepare(reqs, model):
            batches.append([(r.rid, r.prefix_len, r.extend_end) for r in reqs])
            return reqs, object()

        with self.batch_helpers(prepare):
            replay._prepare_batch(runner, step, None)
        self.assertEqual(batches, [[("a", 0, 3)], [("a", 3, 4), ("b", 0, 2)]])
        runner.torch_runner.forward.assert_called_once()
        runner.torch_runner.sample.assert_not_called()

    def batch_helpers(self, extend, decode=None):
        def req(**kwargs):
            return SimpleNamespace(prefix_len=0, **kwargs)

        return patch.dict(
            sys.modules,
            {
                "sglang.srt.managers.req": SimpleNamespace(Req=req),
                "sglang.benchmark.model_batch": SimpleNamespace(
                    prepare_extend_batch=extend, prepare_decode_batch=decode
                ),
            },
        )

    def test_recorded_tokens_drive_consecutive_decodes(self):
        req = self.request("a", [1, 2], temperature=0.8)
        req.output_ids.extend([3, 4, 5])
        self.step(1, [req], [2], [0])
        self.step(2, [req], [3], bucket=4)
        self.step(3, [req], [4], bucket=4)
        steps = replay.load_steps(self.path, [2, 3])
        runner = Mock()
        model = runner.torch_runner
        model.device = "cpu"
        model.decode_cuda_graph_runner.bs = 4
        model.forward.return_value = SimpleNamespace(can_run_graph=True)
        inputs = []

        def decode(ids, batch, model):
            inputs.append(ids.item())
            batch.length += 1
            return SimpleNamespace(
                rids=["a"],
                forward_mode=ForwardMode.DECODE,
                input_ids=ids,
                positions=torch.tensor([batch.length - 1]),
                seq_lens_cpu=torch.tensor([batch.length]),
            )

        extend = Mock(side_effect=lambda *_: (SimpleNamespace(length=2), object()))
        with (
            self.batch_helpers(extend, decode),
            patch.object(replay, "_load_runner", return_value=runner) as load,
        ):
            statuses = replay.replay(steps, "model", repeat=2)
        load.assert_called_once()
        self.assertEqual(extend.call_count, 2)
        self.assertEqual(inputs, [3, 4, 3, 4])
        self.assertEqual(statuses, ["FORWARD_ONLY"] * 4)
        model.sample.assert_not_called()

    def test_verify_inputs_bucket_and_output(self):
        req = self.request("a", [1, 2])
        req.output_ids.extend([3, 4])
        self.step(1, [req], [2], [0])
        self.step(2, [req], [3], bucket=4)
        (step,) = replay.load_steps(self.path, [2])
        fb = SimpleNamespace(
            rids=["a"],
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor([3]),
            positions=torch.tensor([2]),
            seq_lens_cpu=torch.tensor([3]),
        )
        model = Mock()
        model.forward.return_value.can_run_graph = True
        model.decode_cuda_graph_runner.bs = 4
        model.sample.return_value = torch.tensor([4])
        self.assertEqual(replay._run_target(model, step, fb, False), "TOKEN_MATCH")
        for field, value in [
            ("seq_lens_cpu", torch.tensor([4])),
            ("rids", ["b"]),
            ("positions", torch.tensor([3])),
            ("input_ids", torch.tensor([8])),
        ]:
            with (
                patch.object(fb, field, value),
                self.assertRaisesRegex(ValueError, "inputs"),
            ):
                replay._run_target(model, step, fb, False)
        model.decode_cuda_graph_runner.bs = 1
        with self.assertRaisesRegex(ValueError, "graph size"):
            replay._run_target(model, step, fb, False)
        model.forward.return_value.can_run_graph = False
        model.sample.return_value = torch.tensor([5])
        with self.assertRaisesRegex(ValueError, "expected token"):
            replay._run_target(model, step, fb, True)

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
trace._write({"step": 1})
trace.file.write(b'{"step":')
os.kill(os.getpid(), signal.SIGKILL)
""",
                str(path),
            ]
        )
        self.assertEqual(result.returncode, -signal.SIGKILL)
        self.assertEqual(list(replay.records(path)), [{"step": 1}])
        with self.assertRaises(FileExistsError):
            StepTrace(path)


if __name__ == "__main__":
    unittest.main()
