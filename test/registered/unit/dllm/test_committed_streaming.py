"""Drive FDFO block results through the scheduler and detokenizer on CPU."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.scheduler import DllmManager, SchedulerDllmMixin
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import DetokenizeStateTable
from sglang.srt.managers.io_struct import AbortReq, row_output_ids
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import idle_penalty_status_pool

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _AsciiTokenizer:
    eos_token_id = ord("$")
    additional_stop_token_ids = None

    def encode(self, text, **kwargs):
        return list(text.encode("ascii"))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class TestCommittedStreaming(CustomTestCase):
    def setUp(self):
        args = enter_scope(self, published_topology(ranks={"dp_rank": 0}, device="cpu"))
        self.detok = DetokenizerManager.__new__(DetokenizerManager)
        self.detok.tokenizer = _AsciiTokenizer()
        self.detok.vocab_size = 128
        self.detok.disable_tokenizer_batch_decode = True
        self.detok.detokenize_state_table = DetokenizeStateTable(capacity=4)
        self.detok.is_tool_call_parser_gpt_oss = False
        self.detok.tool_close_token_ids = frozenset()

        self.scheduler = SchedulerDllmMixin()
        self.scheduler.dllm_config = DllmConfig(
            algorithm="LowConfidence",
            algorithm_config={},
            block_size=4,
            mask_id=ord("~"),
            max_running_requests=2,
            first_done_first_out_mode=True,
        )
        self.scheduler.model_config = SimpleNamespace(context_len=64)
        self.scheduler.token_to_kv_pool_allocator = Mock()
        self.scheduler.metrics_reporter = Mock(num_generated_tokens=0)
        self.aborts = []
        self.scheduler.request_retirer = RequestRetirer(
            tree_cache=Mock(),
            beam_coordinator=Mock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            penalty_status_pool=idle_penalty_status_pool(),
            send_abort_output=lambda abort, req: self.aborts.append(abort.rid),
            stream_output=None,
        )
        self.manager = DllmManager(
            self.scheduler.dllm_config, abort=self.scheduler._abort_dllm_req
        )
        self.payloads = []
        self.scheduler.output_streamer = SchedulerOutputStreamer(
            send_to_detokenizer=SimpleNamespace(send_output=self.payloads.append),
            tree_cache=None,
            server_args=args,
            is_generation=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            disaggregation_mode=DisaggregationMode.NULL,
            skip_tokenizer_init=False,
            enable_hicache_storage=lambda: False,
        )

    def request(self, rid, *, stream=True, **params):
        sampling = SamplingParams(**params)
        sampling.normalize(self.detok.tokenizer)
        req = Req(
            rid=rid,
            origin_input_text="?",
            origin_input_ids=array("q", [ord("?")]),
            sampling_params=sampling,
            dllm_config=self.scheduler.dllm_config,
            vocab_size=128,
            stream=stream,
        )
        req.tokenizer = self.detok.tokenizer
        self.manager.add_waiting_reqs([req])
        return req

    def run_round(self, *rows):
        # Each row is a four-token block returned by the worker and its accept length.
        reqs, blocks, accepted = zip(*rows)
        for req in reqs:
            req.init_next_round_input()
            req.extend_end = (
                req.dllm_block_offset + self.scheduler.dllm_config.block_size
            )
            req.prefix_len = req.dllm_block_offset
        self.payloads.clear()
        self.scheduler.process_batch_result_dllm(
            ScheduleBatch(reqs=list(reqs), device="cpu"),
            GenerationBatchResult(
                next_token_ids=[list(block.encode()) for block in blocks],
                accept_length_per_req_cpu=list(accepted),
            ),
        )
        output = {}
        for payload in self.payloads:
            decoded = self.detok.handle_batch_token_id_out(payload)
            for i, rid in enumerate(decoded.rids):
                self.assertNotIn(rid, output)
                output[rid] = (
                    bytes(row_output_ids(decoded, i).tolist()),
                    decoded.output_strs[i],
                    decoded.finished_reasons[i],
                )
        return output

    def test_early_departure_and_mid_block_stop(self):
        fast = self.request("fast", stop_token_ids=[ord("!")])
        slow = self.request("slow")
        # LowConfidence can fill its last mask one round before reporting acceptance.
        early = self.run_round((fast, "?abc", 4), (slow, "?Z$x", 0))
        self.assertEqual(early["fast"], (b"abc", "abc", None))
        self.assertEqual(early.get("slow", (b"", "", None)), (b"", "", None))

        final = self.run_round((fast, "d!xy", 4), (slow, "?Z$x", 4))
        self.assertEqual(
            final["fast"], (b"d!", "d", {"type": "stop", "matched": ord("!")})
        )
        self.assertEqual(
            final["slow"], (b"Z$", "Z", {"type": "stop", "matched": ord("$")})
        )

    def test_stop_string_across_blocks_matches_non_streaming(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                req = self.request("stop", stream=stream, stop=["STOP"])
                first = self.run_round((req, "?abc", 4))
                prefix, text, _ = first.get(req.rid, (b"", "", None))
                held = self.run_round((req, "deST", 4))
                held_ids, held_text, held_reason = held.get(req.rid, (b"", "", None))
                self.assertTrue("abcde".startswith(text + held_text))
                self.assertIsNone(held_reason)
                ids, tail, reason = self.run_round((req, "OPxy", 4))[req.rid]
                self.assertEqual(prefix + held_ids + ids, b"abcdeSTOP")
                self.assertEqual(text + held_text + tail, "abcde")
                self.assertEqual(reason, {"type": "stop", "matched": "STOP"})

    def test_cancel_between_rounds_preserves_only_committed_output(self):
        cancel = self.request("cancel")
        peer = self.request("peer")
        first = self.run_round((cancel, "?abc", 4), (peer, "?p~~", 0))
        self.assertEqual(first["cancel"], (b"abc", "abc", None))
        pending = self.run_round((cancel, "x~~~", 0), (peer, "?p~~", 0))
        self.assertEqual(pending.get("cancel", (b"", "", None)), (b"", "", None))

        self.manager.waiting_queue.abort(AbortReq(rid=cancel.rid))
        self.assertEqual(self.aborts, ["cancel"])
        self.assertEqual(bytes(cancel.output_ids.tolist()), b"abc")
        staged = self.manager.staged_reqs(ScheduleBatch(reqs=[cancel, peer]))
        self.assertEqual(staged, [peer])
        final = self.run_round((staged[0], "?p$x", 4))
        self.assertEqual(
            final, {"peer": (b"p$", "p", {"type": "stop", "matched": ord("$")})}
        )


if __name__ == "__main__":
    unittest.main()
