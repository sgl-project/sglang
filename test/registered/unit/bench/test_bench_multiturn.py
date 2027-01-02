"""Verify HiCache multi-turn follow-up prompts and output budgets stay bound to each client regardless of response completion order."""

import queue
import random
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_BENCH_PATH = (
    Path(__file__).resolve().parents[4] / "benchmark/hicache/bench_multiturn.py"
)


class _StubTokenizer:
    vocab_size = 1000

    @staticmethod
    def decode(token_ids):
        return " ".join(str(t) for t in token_ids)


class _ReplayQueue(queue.Queue):
    def __init__(self, pbar):
        super().__init__()
        self._pbar = pbar

    def get(self, block=True, timeout=None):
        try:
            return super().get(block=False)
        except queue.Empty:
            self._pbar.n = self._pbar.total
            raise


def _ok_response(client_id, prompt_len, api_format):
    return SimpleNamespace(
        success=True,
        output_ids=[] if api_format == "openai" else [90 + client_id],
        generated_text=f"reply-{client_id}",
        ttft=0.1,
        tpot=None,
        itl=[],
        latency=0.2,
        prompt_len=prompt_len,
        cached_tokens=0,
        generated_len=1,
    )


def _failed_response():
    return SimpleNamespace(success=False, error="injected failure")


class TestBenchMultiturnFollowupAssignment(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = runpy.run_path(str(_BENCH_PATH))

    def setUp(self):
        super().setUp()
        py_state = random.getstate()
        np_state = np.random.get_state()
        self.addCleanup(random.setstate, py_state)
        self.addCleanup(np.random.set_state, np_state)

    def _make_args(self, **overrides):
        with patch.object(sys, "argv", ["bench_multiturn.py"]):
            args = self.bench["parse_args"]()
        vars(args).update(
            model_path="dummy",
            num_rounds=2,
            num_clients=2,
            range_ratio=0.5,
            request_length=16,
            output_length=16,
            disable_random_sample=True,
            sub_question_input_length=16,
            ready_queue_policy="fifo",
            max_parallel=4,
            seed=1,
        )
        vars(args).update(overrides)
        return args

    def _build_generator(self, args):
        random.seed(args.seed)
        np.random.seed(args.seed)
        workload_cls = self.bench["WorkloadGenerator"]
        with patch.dict(
            workload_cls.__init__.__globals__,
            {"get_tokenizer": lambda _: _StubTokenizer()},
        ):
            gen = workload_cls(args)
        self.addCleanup(gen.pbar.close)
        return gen

    def _run_completion_schedule(self, args, completion_steps):
        """Drive response_handler through completion_steps of (client_id, ok)."""
        gen = self._build_generator(args)
        pending = {}
        while (item := gen.ready_queue.pop()) is not None:
            cid, payload = item
            pending[cid] = payload

        produced = {}
        for batch in completion_steps:
            gen.response_queue = _ReplayQueue(gen.pbar)
            gen.pbar.n = 0
            for cid, ok in batch:
                if not ok:
                    gen.response_queue.put((cid, _failed_response()))
                    continue
                payload = pending.pop(cid)
                prompt_len = (
                    len(payload["input_ids"])
                    if args.api_format == "sglang"
                    else sum(len(m["content"].split()) for m in payload["messages"])
                )
                gen.response_queue.put(
                    (cid, _ok_response(cid, prompt_len, args.api_format))
                )
            gen.response_handler()
            while (item := gen.ready_queue.pop()) is not None:
                cid, payload = item
                pending[cid] = payload
                round_idx = gen.client_records[cid]["round"]
                if args.api_format == "sglang":
                    produced[(cid, round_idx)] = (
                        list(payload["input_ids"]),
                        payload["sampling_params"]["max_new_tokens"],
                    )
                else:
                    produced[(cid, round_idx)] = (
                        [dict(m) for m in payload["messages"]],
                        payload["max_tokens"],
                    )
        return produced, gen

    def test_sglang_followups_invariant_across_completion_orders_and_variable_rounds(
        self,
    ):
        args = self._make_args(
            api_format="sglang",
            num_clients=4,
            min_rounds=1,
            max_rounds=3,
            seed=7,
        )
        probe = self._build_generator(args)
        totals = list(probe.client_total_rounds)
        self.assertIn(1, totals)
        self.assertTrue(any(t >= 3 for t in totals))

        r0_asc = [(cid, True) for cid in range(args.num_clients)]
        r1_asc = [(cid, True) for cid in range(args.num_clients) if totals[cid] > 1]
        out_asc, gen_asc = self._run_completion_schedule(args, [r0_asc, r1_asc])

        fast = next(cid for cid, t in enumerate(totals) if t >= 3)
        others = [cid for cid in reversed(range(args.num_clients)) if cid != fast]
        out_interleaved, _ = self._run_completion_schedule(
            args,
            [
                [(fast, True)],
                [(fast, True)],
                [(cid, True) for cid in others],
                [(cid, True) for cid in others if totals[cid] > 1],
            ],
        )

        self.assertEqual(out_asc, out_interleaved)
        expected_keys = {
            (cid, r) for cid, total in enumerate(totals) for r in range(1, total)
        }
        self.assertEqual(set(out_asc.keys()), expected_keys)

        all_assigned_prompts = [
            tuple(sub_q.prompt)
            for cid, total in enumerate(totals)
            for sub_q in gen_asc.client_sub_questions[cid]
        ]
        self.assertEqual(len(all_assigned_prompts), len(set(all_assigned_prompts)))
        for cid, total in enumerate(totals):
            for r in range(1, total):
                sub_q = gen_asc.client_sub_questions[cid][r - 1]
                input_ids, max_new_tokens = out_asc[(cid, r)]
                self.assertEqual(
                    input_ids[-len(sub_q.prompt) :],
                    list(sub_q.prompt),
                )
                self.assertEqual(max_new_tokens, sub_q.output_len)

    def test_failed_client_does_not_shift_other_clients_followups(self):
        args = self._make_args(api_format="sglang", num_clients=2, num_rounds=2, seed=1)
        baseline, baseline_gen = self._run_completion_schedule(
            args, [[(0, True), (1, True)]]
        )
        self.assertNotEqual(
            baseline_gen.client_sub_questions[0][0].prompt,
            baseline_gen.client_sub_questions[1][0].prompt,
        )
        with_failure, _ = self._run_completion_schedule(args, [[(0, False), (1, True)]])
        self.assertNotIn((0, 1), with_failure)
        self.assertEqual(with_failure[(1, 1)], baseline[(1, 1)])

    def test_openai_followups_invariant_across_completion_orders(self):
        args = self._make_args(api_format="openai", num_clients=2, num_rounds=2, seed=1)
        out_01, gen_01 = self._run_completion_schedule(args, [[(0, True), (1, True)]])
        out_10, _ = self._run_completion_schedule(args, [[(1, True), (0, True)]])
        self.assertEqual(out_01, out_10)
        self.assertEqual(set(out_01.keys()), {(0, 1), (1, 1)})
        self.assertNotEqual(
            out_01[(0, 1)][0][-1]["content"], out_01[(1, 1)][0][-1]["content"]
        )
        for cid in range(args.num_clients):
            sub_q = gen_01.client_sub_questions[cid][0]
            messages, max_tokens = out_01[(cid, 1)]
            self.assertEqual(
                messages[-1]["content"],
                gen_01.tokenizer.decode(list(sub_q.prompt)),
            )
            self.assertEqual(max_tokens, sub_q.output_len)

    def test_single_round_and_short_pool_validation(self):
        args = self._make_args(api_format="sglang", num_clients=2, num_rounds=1, seed=1)
        produced, gen = self._run_completion_schedule(args, [[(0, True), (1, True)]])
        self.assertEqual(produced, {})
        self.assertEqual(gen.client_sub_questions, ((), ()))

        assign = self.bench["_assign_client_sub_questions"]
        self.assertEqual(
            assign(["a", "b", "c"], iter([1, 3, 2])), ((), ("a", "b"), ("c",))
        )
        self.assertEqual(assign(["a", "b"], [0, 3]), ((), ("a", "b")))
        self.assertEqual(assign([], []), ())
        with self.assertRaisesRegex(ValueError, "Expected at least 3"):
            assign(["only-one", "only-two"], [2, 3])
        with self.assertRaisesRegex(ValueError, "Expected at least 2"):
            assign(["only-one"], [0, 3])


if __name__ == "__main__":
    unittest.main()
