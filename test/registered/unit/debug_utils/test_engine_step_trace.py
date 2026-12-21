"""Exercise single-GPU step tracing and replay on CPU."""

import os
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.debug_utils import replay_engine_step as replay
from sglang.srt.debug_utils.engine_step_trace import StepTrace, execution_env
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEngineStepTrace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "steps.jsonl"
        self.req = SimpleNamespace(
            rid="a",
            input_ids=[1, 2, 3],
            origin_input_ids=[1, 2, 3],
            output_ids=[],
            mm_inputs=None,
            custom_logit_processor=None,
            sampling_params=SamplingParams(temperature=0.8, sampling_seed=42),
            filler_seed=17,
            return_logprob=False,
        )
        config = dict(original={}, launch_env={}, versions={}, resolved={}, runtime={})
        self.trace = StepTrace(self.path, config)
        self.addCleanup(self.trace.close)
        self.trace.request(self.req)

    def _start(self, step, length, prefix=None):
        batch = SimpleNamespace(
            forward_iter=step,
            forward_mode=ForwardMode.DECODE if prefix is None else ForwardMode.EXTEND,
            reqs=[self.req],
            prefix_lens=[prefix],
            seq_lens_cpu=torch.tensor([length]),
        )
        self.trace.start(batch)
        return batch

    def _load(self, *steps):
        rows = replay.records(self.path)
        replay.read_config(rows)
        return replay.load_steps(rows, steps)

    def _run(self, step, inputs, output, graph_size=None):
        fb = SimpleNamespace(
            rids=["a"],
            forward_mode=ForwardMode[step.mode],
            is_prefill_only=False,
            input_ids=torch.tensor(inputs),
            positions=torch.arange(step.prefix_lens[0], step.seq_lens[0]),
            seq_lens_cpu=torch.tensor(step.seq_lens),
            extend_prefix_lens_cpu=step.prefix_lens,
        )
        worker = Mock()
        result = worker.forward_batch_generation.return_value
        result.next_token_ids = torch.tensor([output])
        result.graph_size = graph_size
        result.can_run_cuda_graph = graph_size is not None
        return replay._run_target(worker, step, fb)

    def test_launch_settings(self):
        flags = {
            "SGLANG_FORCE_FUSED_OP_BACKEND": "torch",
            "SGLANG_OPT_USE_GUMBEL_SAMPLE": "0",
            "TORCH_BLAS_PREFER_CUBLASLT": "1",
        }
        with patch.dict(os.environ, flags, NVIDIA_API_KEY="private"):
            launch = execution_env()
            self.assertNotIn("NVIDIA_API_KEY", launch)
            for key in flags:
                del os.environ[key]
            env = replay._replay_env({"launch_env": launch})
            self.assertEqual({key: env[key] for key in flags}, flags)
        with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
            replay._replay_env({"launch_env": {"PYTHONPATH": "unsafe"}})
        with self.assertRaisesRegex(ValueError, "random_seed"):
            replay._check_settings({"random_seed": 42}, {"random_seed": 7})

    def test_chunked_prefill_and_decode(self):
        for step, (length, prefix, token) in enumerate(
            [(2, 0, None), (3, 2, 4), (4, None, 5), (5, None, 6)], start=1
        ):
            batch = self._start(step, length, prefix)
            if token is not None:
                self.req.output_ids.append(token)
            self.trace.finish(batch, 1 if prefix is None else None)

        chunk, prefill, first, second = self._load(1, 2, 3, 4)
        self.assertEqual(prefill.prefix_lens, [2])
        self.assertEqual(self._run(chunk, [1, 2], 99), "FORWARD_ONLY")
        self.assertTrue(second.can_continue(first))
        with self.assertRaisesRegex(ValueError, "graph size"):
            self._run(first, [4], 5, 4)
        with patch.object(sys, "stderr", new_callable=StringIO) as err:
            self.assertEqual(self._run(first, [4], 99, 1), "TOKEN_MISMATCH")
        self.assertIn("step=3 rid=a expected=5 actual=99", err.getvalue())
        self.assertEqual(self._run(second, [5], 6, 1), "TOKEN_MATCH")

    def test_interrupted_overlap(self):
        prefill = self._start(1, 3, 0)
        self._start(2, 4)
        # Both launches are visible before the first result reaches the CPU.
        source, target = self._load(2)
        self.assertEqual(self._run(source, [1, 2, 3], 7), "NO_REFERENCE")
        self.assertEqual(target.requests[0]["input_ids"][3], 7)
        _, request, first, second = replay.records(self.path)
        request["sampling_params"]["sampling_seed"] = None
        with self.assertRaisesRegex(ValueError, "unseeded"):
            replay.load_steps([request, first, second], [2])

        # A late prefill result supersedes recovery. Ignore a torn decode result.
        self.req.output_ids.append(8)
        self.trace.finish(prefill, 4)
        self.trace.file.write(b'{"step":2,"tokens":')
        with patch("builtins.print") as log:
            replay._inspect(replay.records(self.path))
        log.assert_called_once_with("last_completed=1 unfinished=[2]")
        (target,) = self._load(2)
        self.assertEqual(self._run(target, [8], 9, 1), "NO_REFERENCE")


if __name__ == "__main__":
    unittest.main()
