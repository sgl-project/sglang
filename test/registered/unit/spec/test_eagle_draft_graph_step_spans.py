"""The EAGLE draft graph replays emit the ``step[...]`` span ``ModelRunner.forward`` would.

A graph replay bypasses ``ModelRunner.forward``, so the worker opens the span
itself around ``execute``. The eager branches must not: there each forward
already gets its span from ``ModelRunner.forward``.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import eagle_draft_extend, eagle_worker_v2
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Spans:
    """Stand-in for ``forward_nvtx_range`` that records the spans it opens."""

    def __init__(self):
        self.opened = []
        self.active = []

    @contextlib.contextmanager
    def __call__(self, name):
        self.opened.append(name)
        self.active.append(name)
        try:
            yield
        finally:
            self.active.pop()


class _Runner:
    """Stand-in for a draft graph runner (or the eager draft model runner)."""

    def __init__(self, spans, result, can_run_graph=True):
        self._spans = spans
        self._result = result
        self._can_run_graph = can_run_graph
        self.canary_manager = None
        # Spans open at each execute / forward call.
        self.spans_at_execute = []
        self.spans_at_forward = []

    def can_run_graph(self, forward_batch):
        return self._can_run_graph

    def execute(self, *args):
        self.spans_at_execute.append(list(self._spans.active))
        return self._result

    def forward(self, forward_batch):
        self.spans_at_forward.append(list(self._spans.active))
        return SimpleNamespace(logits_output=self._result)


def _forward_batch(forward_mode):
    return SimpleNamespace(
        forward_mode=forward_mode,
        batch_size=2,
        extend_num_tokens=8,
        sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
        mark_forward_metadata_ready=lambda: None,
    )


class TestDraftDecodeReplaySpan(CustomTestCase):
    NUM_STEPS = 4

    def _draft(self, can_run_graph):
        spans = _Spans()
        draft_result = ("parents", "top_scores_index", "draft_tokens", None)
        worker = object.__new__(EAGLEWorkerV2)
        worker.req_to_token_pool = None
        worker.cuda_graph_runner = _Runner(spans, draft_result)
        worker.draft_runner = SimpleNamespace(canary_manager=None)
        worker.draft_attn_backend = SimpleNamespace(
            init_forward_metadata=lambda forward_batch: None
        )
        worker.draft_runtime = SimpleNamespace(begin_draft_round=lambda **kwargs: None)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(runner_ids=None)
        )
        worker.topk = 1
        worker.speculative_num_steps = self.NUM_STEPS
        worker.speculative_num_draft_tokens = self.NUM_STEPS + 1
        worker.seed_dsa_topk_from_draft_extend = False
        worker.tree_mask_mode = None
        worker.device = "cpu"
        eager_spans = []

        def draft_forward(forward_batch, *, greedy):
            eager_spans.append(list(spans.active))
            return draft_result

        worker.draft_forward = draft_forward
        forward_batch = _forward_batch(ForwardMode.DECODE)
        with (
            mock.patch.object(
                eagle_worker_v2,
                "prepare_for_draft",
                return_value=(forward_batch, can_run_graph, None),
            ),
            mock.patch.object(
                eagle_worker_v2, "build_eagle_verify_input", return_value="verify"
            ),
            mock.patch.object(eagle_worker_v2, "forward_nvtx_range", spans),
        ):
            self.assertEqual(
                worker.draft(SimpleNamespace(spec_info=SimpleNamespace())), "verify"
            )
        return spans, worker.cuda_graph_runner, eager_spans

    def test_replay_runs_inside_one_span_counting_the_inner_forwards(self):
        spans, runner, eager_spans = self._draft(can_run_graph=True)
        label = f"step[DRAFT bs=2 steps={self.NUM_STEPS - 1}]"
        self.assertEqual(spans.opened, [label])
        self.assertEqual(runner.spans_at_execute, [[label]])
        self.assertEqual(eager_spans, [])

    def test_eager_draft_opens_no_span_of_its_own(self):
        spans, runner, eager_spans = self._draft(can_run_graph=False)
        self.assertEqual(spans.opened, [])
        self.assertEqual(runner.spans_at_execute, [])
        self.assertEqual(eager_spans, [[]])


class TestDraftExtendReplaySpan(CustomTestCase):
    def _draft_extend(self, can_run_graph):
        spans = _Spans()
        logits_output = SimpleNamespace(
            next_token_logits=torch.zeros(8, 16), hidden_states=torch.zeros(8, 4)
        )
        graph_runner = _Runner(spans, logits_output, can_run_graph=can_run_graph)
        draft_runner = _Runner(spans, logits_output)
        top1 = (None, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))
        batch_result = SimpleNamespace(
            prepared_draft_extend_inputs=(
                torch.tensor([0, 0]),
                torch.tensor([0, 4]),
                torch.tensor([7, 9]),
            ),
            accept_lens=torch.tensor([1, 1]),
            logits_output=SimpleNamespace(hidden_states=torch.zeros(2, 4)),
            next_draft_input=SimpleNamespace(),
        )
        with (
            mock.patch.object(
                eagle_draft_extend,
                "prepare_for_draft_extend",
                return_value=_forward_batch(ForwardMode.DRAFT_EXTEND_V2),
            ),
            mock.patch.object(
                eagle_draft_extend,
                "get_spec",
                return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
            ),
            mock.patch.object(eagle_draft_extend, "forward_nvtx_range", spans),
        ):
            eagle_draft_extend.draft_extend_for_decode(
                SimpleNamespace(seq_lens=torch.tensor([5, 6])),
                batch_result,
                draft_runner=draft_runner,
                cuda_graph_runner_for_draft_extend=graph_runner,
                speculative_num_draft_tokens=4,
                topk=1,
                device="cpu",
                plan_stream=None,
                plan_stream_ctx=contextlib.nullcontext(),
                use_fused_draft_sample=False,
                draft_runtime=SimpleNamespace(
                    note_draft_extend=lambda: None,
                    extend_tokens=lambda **kwargs: top1,
                ),
            )
        self.assertIs(batch_result.next_draft_input.topk_index, top1[2])
        return spans, graph_runner, draft_runner

    def test_replay_runs_inside_one_span_without_a_step_count(self):
        spans, graph_runner, draft_runner = self._draft_extend(can_run_graph=True)
        self.assertEqual(spans.opened, ["step[DRAFT bs=2]"])
        self.assertEqual(graph_runner.spans_at_execute, [["step[DRAFT bs=2]"]])
        self.assertEqual(draft_runner.spans_at_forward, [])

    def test_eager_draft_extend_opens_no_span_of_its_own(self):
        spans, graph_runner, draft_runner = self._draft_extend(can_run_graph=False)
        self.assertEqual(spans.opened, [])
        self.assertEqual(graph_runner.spans_at_execute, [])
        self.assertEqual(draft_runner.spans_at_forward, [[]])


if __name__ == "__main__":
    unittest.main()
