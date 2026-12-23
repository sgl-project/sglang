"""
Sessions of Qwen3Guard-Stream in the scheduler. No model, no server, runs on CPU.

The scheduler, the batches and the KV pools are real. The model is replaced by a worker
that writes token ids into a fake KV cache and answers with a running hash of the text it
reads back, so an answer is right only if the session sees exactly its own KV.

Usage:
python3 -m unittest test_qwen3_guard_session.TestQwen3GuardSession.test_next_call_computes_only_new_tokens
"""

import dataclasses
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.io_struct import AbortReq, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch, global_server_args_dict
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.chunk_cache import ChunkCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase

MAX_BATCH_SIZE = 4


def running_hash(tokens):
    """One row per token, each depends on every token up to it and on their order."""
    tokens = torch.as_tensor(tokens, dtype=torch.int64)
    return (tokens * torch.arange(1, len(tokens) + 1)).cumsum(0).unsqueeze(1).tolist()


class FakeGuardWorker:
    def __init__(self, req_to_token, kv_size):
        self.req_to_token = req_to_token
        self.kv = torch.zeros(kv_size + 1, dtype=torch.int64)
        self.computed = []

    def forward_stream_guard(self, batch):
        self.kv[batch.out_cache_loc] = batch.input_ids.long()
        self.computed.extend(batch.extend_seq_lens)
        rows = []
        for idx, seq_len, new_len in zip(
            batch.req_pool_indices, batch.seq_lens, batch.extend_seq_lens
        ):
            text = self.kv[self.req_to_token[idx, :seq_len].long()]
            rows += running_hash(text)[-new_len:]
        logits = torch.tensor(rows)
        output = SimpleNamespace(
            risk_level_logits=logits,
            category_logits=logits,
            query_risk_level_logits=logits,
            query_category_logits=logits,
            hidden_states=None,
        )
        return output, False


class GuardScheduler(Scheduler):
    """The real scheduler around the fake worker. What is not set here is off."""

    def __init__(self, kv_size, context_len, allow_auto_truncate):
        server_args = {f.name: f.default for f in dataclasses.fields(ServerArgs)}
        server_args["allow_auto_truncate"] = allow_auto_truncate
        self.server_args = SimpleNamespace(**server_args)
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForGuardModel"]),
            hf_eos_token_id=None,
            is_encoder_decoder=False,
            vocab_size=1000,
        )
        self.req_to_token_pool = ReqToTokenPool(
            MAX_BATCH_SIZE, context_len + 8, "cpu", False
        )
        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            kv_size, torch.float32, "cpu", None, False
        )
        self.tree_cache = ChunkCache(
            self.req_to_token_pool, self.token_to_kv_pool_allocator, page_size=1
        )
        self.policy = SchedulePolicy("fcfs", self.tree_cache, False, False, False)
        self.tp_worker = FakeGuardWorker(self.req_to_token_pool.req_to_token, kv_size)
        self.outputs = []
        self.send_to_detokenizer = SimpleNamespace(send_pyobj=self.outputs.append)
        self.send_to_tokenizer = SimpleNamespace(send_pyobj=lambda obj: None)
        self.log_prefill_stats = lambda *args: None

        self.waiting_queue, self.grammar_queue, self.sessions = [], [], {}
        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self.max_req_len, self.max_req_input_len = context_len, context_len - 5
        self.max_total_num_tokens, self.max_prefill_tokens = kv_size, 16384
        self.page_size, self.pp_size, self.new_token_ratio = 1, 1, 1.0
        self.forward_ct, self.return_health_check_ct = 0, 0
        self.disaggregation_mode = DisaggregationMode.NULL
        self.spec_algorithm = SpeculativeAlgorithm.NONE

        self.stream_queue, self.is_stream_guard = {}, True
        self.stream_session_ttl, self.stream_sweep_at = 300.0, 0.0

    def __getattr__(self, name):
        return None

    def step(self, *calls):
        """One turn of `event_loop_normal`. Returns {rid: (finish reason, rows)}."""
        for call in calls:
            self.handle_generate_request(call)
        self.cur_batch = batch = self.get_next_batch_to_run()
        if batch:
            self.process_batch_result(batch, self.run_batch(batch))
        self.last_batch = batch
        answers = {}
        for out in self.outputs:
            reasons = [reason["type"] for reason in out.finished_reasons]
            answers.update(zip(out.rids, zip(reasons, out.risk_level_logits)))
        self.outputs.clear()
        return answers


def call(rid, tokens, resumable=True, max_new_tokens=1):
    sampling_params = SamplingParams(max_new_tokens=max_new_tokens)
    sampling_params.normalize(None)
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=list(tokens),
        mm_inputs=None,
        sampling_params=sampling_params,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        resumable=resumable,
    )


class TestQwen3GuardSession(CustomTestCase):
    def setUp(self):
        args = {
            "attention_backend": "torch_native",
            "max_micro_batch_size": MAX_BATCH_SIZE,
        }
        for patcher in (
            patch.dict(global_server_args_dict, args),
            patch(
                "sglang.srt.managers.schedule_batch.get_tensor_model_parallel_rank",
                return_value=0,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.start()

    def start(self, kv_size=1000, context_len=300, allow_auto_truncate=False):
        self.scheduler = GuardScheduler(kv_size, context_len, allow_auto_truncate)

    def later(self, seconds):
        return patch("time.monotonic", return_value=time.monotonic() + seconds)

    def used_kv(self):
        allocator = self.scheduler.token_to_kv_pool_allocator
        return self.scheduler.max_total_num_tokens - allocator.available_size()

    def assert_nothing_held(self):
        self.assertEqual(self.scheduler.stream_queue, {})
        self.scheduler.check_memory()

    def talk(self, texts, part, max_steps=1000):
        """Clients send their texts part by part, each waits for the answer and checks it."""
        sent = dict.fromkeys(texts, 0)
        ready = list(texts)
        for _ in range(max_steps):
            calls = []
            for rid in ready:
                start, sent[rid] = sent[rid], min(sent[rid] + part, len(texts[rid]))
                resumable = sent[rid] < len(texts[rid])
                calls.append(call(rid, texts[rid][start : sent[rid]], resumable))
            ready = []
            for rid, (_, rows) in self.scheduler.step(*calls).items():
                whole = running_hash(texts[rid][: sent[rid]])
                self.assertEqual(rows, whole[-len(rows) :])
                self.assertEqual(len(rows), (sent[rid] - 1) % part + 1)
                if sent[rid] < len(texts[rid]):
                    ready.append(rid)
                else:
                    del sent[rid]
            if not sent:
                return
        self.fail(f"{len(sent)} of {len(texts)} sessions are stuck")

    def test_next_call_computes_only_new_tokens(self):
        self.talk({"a": range(1, 61)}, part=10)
        self.assertEqual(self.scheduler.tp_worker.computed, [10] * 6)
        self.assert_nothing_held()

    def test_max_new_tokens_does_not_matter(self):
        for max_new_tokens in (0, 1, 128, None):
            with self.subTest(max_new_tokens=max_new_tokens):
                answers = self.scheduler.step(
                    call("a", range(1, 11), False, max_new_tokens),
                    call("b", [], False, max_new_tokens),
                )
                self.assertEqual(answers["a"], ("length", running_hash(range(1, 11))))
                self.assertEqual(answers["b"][0], "abort")
                self.assert_nothing_held()

    def test_sessions_read_their_own_kv(self):
        # One call at a time: between two calls the pool row of a session goes to others.
        for end in (20, 40, 60):
            for i in range(2 * MAX_BATCH_SIZE):
                text = range(10 * i + 1, 10 * i + 61)
                part = call(f"s{i}", text[end - 20 : end], resumable=end < 60)
                _, rows = self.scheduler.step(part)[f"s{i}"]
                self.assertEqual(rows, running_hash(text[:end])[-20:])
        self.assert_nothing_held()

    def test_sessions_move_on_when_kv_runs_out(self):
        texts = {f"s{i}": range(i + 1, i + 291) for i in range(24)}
        self.talk(texts, part=50)
        self.assert_nothing_held()

    def test_only_one_session_of_the_last_batch_goes_on(self):
        # https://github.com/sgl-project/sglang/issues/29277
        self.scheduler.step(call("a", range(1, 11)), call("b", range(11, 21)))
        _, rows = self.scheduler.step(call("a", range(21, 31)))["a"]
        whole = running_hash([*range(1, 11), *range(21, 31)])
        self.assertEqual(rows, whole[-10:])

    def test_two_calls_in_a_row_are_served_as_one(self):
        self.scheduler.step(call("a", range(1, 11)))
        _, rows = self.scheduler.step(
            call("a", range(11, 21)), call("a", range(21, 31), resumable=False)
        )["a"]
        self.assertEqual(rows, running_hash(range(1, 31))[-20:])
        self.assertEqual(self.scheduler.tp_worker.computed, [10, 20])
        self.assert_nothing_held()

    def test_open_sessions_go_before_new_ones(self):
        self.scheduler.step(call("a", range(1, 281)), call("b", range(1, 281)))
        self.scheduler.step(call("c", range(1, 251)))
        # "d" comes first and would fit, but the open session goes ahead of it.
        answers = self.scheduler.step(
            call("d", range(1, 91)), call("c", range(1, 41), resumable=False)
        )
        self.assertEqual(list(answers), ["c"])
        self.assertEqual(list(self.scheduler.step()), ["d"])
        # A new session waits while it would leave the open ones less than a tenth.
        self.assertEqual(self.scheduler.step(call("e", range(1, 271))), {})
        self.scheduler.step(call("a", [1], resumable=False))
        self.assertEqual(list(self.scheduler.step()), ["e"])
        self.assertEqual(
            self.scheduler.tp_worker.computed, [280, 280, 250, 40, 90, 1, 270]
        )

    def test_silent_session_gives_its_kv_to_a_new_one(self):
        for rid in "abc":
            self.scheduler.step(call(rid, range(1, 281)))
        self.assertEqual(self.scheduler.step(call("d", range(1, 201))), {})
        with self.later(10):
            self.assertEqual(list(self.scheduler.step()), ["d"])
        # The text of the silent session is kept, its next call computes it anew.
        with self.later(20):
            _, rows = self.scheduler.step(call("a", range(281, 291)))["a"]
        self.assertEqual(rows, running_hash(range(1, 291))[-10:])
        self.assertEqual(self.scheduler.tp_worker.computed, [280, 280, 280, 200, 290])

    def test_short_kv_shortage_does_not_block_the_queue(self):
        allocator = self.scheduler.token_to_kv_pool_allocator
        held = allocator.alloc(900)
        self.assertEqual(self.scheduler.step(call("a", range(1, 201), False)), {})
        allocator.free(held)
        self.assertEqual(list(self.scheduler.step()), ["a"])
        self.assert_nothing_held()

    def test_abandoned_session_is_closed(self):
        self.scheduler.step(call("a", range(1, 101)))
        self.assertEqual(self.used_kv(), 100)
        with self.later(1000):
            self.scheduler.step()
        self.assert_nothing_held()

    def test_session_with_a_waiting_call_is_not_abandoned(self):
        self.scheduler.step(call("a", range(1, 101)))
        self.scheduler.handle_generate_request(call("a", range(1, 11)))
        with self.later(1000):
            self.scheduler.step()
        self.assertEqual(self.scheduler.tp_worker.computed, [100, 10])

    def test_aborted_call_closes_the_session(self):
        self.scheduler.step(call("a", range(1, 101)))
        self.scheduler.handle_generate_request(call("a", range(1, 11)))
        self.scheduler.abort_request(AbortReq(rid="a"))
        self.assert_nothing_held()

    def test_call_refused_by_the_full_queue_closes_the_session(self):
        self.scheduler.step(call("a", range(1, 101)))
        self.scheduler.max_queued_requests = 0
        self.scheduler.handle_generate_request(call("a", range(1, 11)))
        self.assert_nothing_held()

    def test_empty_call_closes_the_session(self):
        self.scheduler.step(call("a", range(1, 101)))
        reason, _ = self.scheduler.step(call("a", []))["a"]
        self.assertEqual(reason, "abort")
        self.assert_nothing_held()

    def test_session_longer_than_the_context(self):
        for allow_auto_truncate in (False, True):
            with self.subTest(allow_auto_truncate=allow_auto_truncate):
                self.start(context_len=100, allow_auto_truncate=allow_auto_truncate)
                for _ in range(3):
                    reason, _ = self.scheduler.step(call("a", range(1, 31)))["a"]
                    self.assertEqual(reason, "length")
                reason, _ = self.scheduler.step(call("a", range(1, 31)))["a"]
                self.assertEqual(reason, "abort")
                self.talk({"b": range(1, 61)}, part=10)
                self.assert_nothing_held()

    def test_rejected_call_does_not_inflate_the_kv_budget(self):
        self.start(kv_size=300, context_len=200)
        self.scheduler.step(call("a", range(1, 101)))
        answers = self.scheduler.step(
            call("a", range(1, 301)),
            call("b", range(1, 161), resumable=False),
            call("c", range(1, 161), resumable=False),
        )
        self.assertEqual(sorted(answers), ["a", "b"])
        self.assertEqual(list(self.scheduler.step()), ["c"])
        self.assert_nothing_held()

    def test_flush_cache_keeps_the_text_of_the_session(self):
        self.scheduler.step(call("a", range(1, 21)))
        self.assertTrue(self.scheduler.flush_cache())
        self.assertEqual(self.used_kv(), 0)
        _, rows = self.scheduler.step(call("a", range(21, 31), resumable=False))["a"]
        self.assertEqual(rows, running_hash(range(1, 31))[-10:])
        self.assert_nothing_held()


if __name__ == "__main__":
    unittest.main()
