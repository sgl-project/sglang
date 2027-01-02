import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import RequestOutputStats
from sglang.srt.managers.req import Req, ReqLogprob
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REQUEST_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


class _FakeReq(FakeReq):
    def __init__(self, *, is_retracted: bool, max_new_tokens: int):
        self.rid = "req"
        self.http_worker_ipc = None
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.stream = False
        self.sampling_params = SimpleNamespace(
            max_new_tokens=max_new_tokens,
            stream_interval=None,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = []
        self.output_ids_through_stop = []
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.detokenize_header_sent = False
        self.origin_input_ids = []
        self.origin_input_ids_unpadded = array("q")
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.retraction_count = 0
        self.request_stats_retraction_count = None
        self.time_stats = SimpleNamespace(
            prefill_finished_time=0.0,
            decode_prebuilt_finish_time=0.0,
            enable_metrics=False,
        )
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = None
        self.is_retracted = is_retracted
        self.beam_group = None

        self.return_logprob = True
        self.input_logprob_sent = True
        self.logprob = SimpleNamespace(
            output_token_logprobs_val=[-0.5],
            output_token_logprobs_idx=[42],
            output_top_logprobs_val=[[(-0.5, 42)]],
            output_top_logprobs_idx=[[42]],
            output_token_ids_logprobs_val=[[-0.5]],
            output_token_ids_logprobs_idx=[[42]],
        )

    def finished(self):
        return False

    take_request_stats_due = Req.take_request_stats_due
    take_detokenize_header_due = Req.take_detokenize_header_due

    def get_mm_token_counts(self):
        return self.mm_image_tokens, self.mm_audio_tokens, self.mm_video_tokens


def _make_accumulator(
    *, output_sink: OutputSink = OutputSink.DETOKENIZER
) -> _GenerationStreamAccumulator:
    return _GenerationStreamAccumulator(
        return_logprob=True,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=1,
        build_request_stats=lambda req: _REQUEST_STATS,
        output_sink=output_sink,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version=None,
    )


class TestOutputStreamerLogprobs(unittest.TestCase):
    def test_retracted_empty_output_does_not_advance_logprob_offset(self):
        req = _FakeReq(is_retracted=True, max_new_tokens=16)
        accumulator = _make_accumulator()

        accumulator.accept(req=req)

        self.assertEqual(req.send_token_offset, 0)
        self.assertEqual(req.send_output_token_logprobs_offset, 0)
        self.assertEqual(accumulator.output_token_logprobs_val, [[]])

    def test_rust_server_mode_reports_cached_tokens_per_request(self):
        """The Rust frontend rejects a batch whose cached_tokens column is shorter than rids."""
        req = _FakeReq(is_retracted=False, max_new_tokens=16)
        req.cached_tokens = 7
        accumulator = _make_accumulator(output_sink=OutputSink.RUST)

        accumulator.accept(req=req)

        self.assertEqual(accumulator.rids, ["req"])
        self.assertEqual(accumulator.cached_tokens, [7])


class TestOutputStreamerReasoningUsage(unittest.TestCase):
    def test_reasoning_usage_matches_retained_prefix(self):
        # 99 closes reasoning; tokens after it are ordinary content.
        cases = (
            ([10, 11, 12, 13], 2, 2),  # Stop inside reasoning.
            ([10, 99, 20, 21], 1, 1),  # Stop before the reasoning end tag.
            ([10, 99, 20, 21], 2, 2),  # Stop at the end tag.
            ([10, 99, 20, 21], 3, 2),  # Stop inside content.
            ([10, 99, 20, 21], 4, 2),  # No discarded tokens.
        )
        for tokens, retained, expected in cases:
            for stream in (False, True):
                for rust in (False, True):
                    with self.subTest(
                        tokens=tokens, retained=retained, stream=stream, rust=rust
                    ):
                        req = _FakeReq(is_retracted=False, max_new_tokens=16)
                        req.output_ids = tokens
                        req._is_reasoning_over = False
                        req._think_end_matcher = None
                        req._think_end_match_len = 0
                        Req.update_reasoning_tokens(req, tokens, [99])
                        original_count = req.reasoning_tokens
                        req.finished_len = retained
                        req.output_ids_through_stop = Req.output_ids_through_stop.fget(
                            req
                        )
                        req.finished = lambda: True
                        req.finished_reason = SimpleNamespace(
                            to_json=lambda: {"type": "stop"}
                        )
                        req.stream = stream
                        # Streaming usage is cumulative, even after a prior emission.
                        req.send_token_offset = 1 if stream else 0
                        accumulator = _make_accumulator(
                            output_sink=(
                                OutputSink.RUST if rust else OutputSink.DETOKENIZER
                            )
                        )
                        accumulator.accept(req=req)
                        self.assertEqual(accumulator.reasoning_tokens, [expected])
                        self.assertEqual(req.reasoning_tokens, original_count)
                        self.assertEqual(
                            accumulator.output_ids_flat,
                            array("q", tokens[1 if stream else 0 : retained]),
                        )
                        if not rust:
                            self.assertEqual(accumulator.completion_tokens, [retained])


class TestZeroBudgetPrefillLogprobs(unittest.TestCase):
    def _make_logprob_req(
        self,
        *,
        rid: str,
        max_new_tokens: int,
        return_logprob: bool = True,
        token_ids_logprob=None,
        input_ids=None,
        finished: bool = True,
    ):
        req = _FakeReq(is_retracted=False, max_new_tokens=max_new_tokens)
        req.rid = rid
        req.is_prefill_only = max_new_tokens == 0
        req.return_logprob = return_logprob
        req.input_logprob_sent = False
        req.origin_input_ids = list(input_ids or [11, 12, 13, 14])
        req.origin_input_ids_unpadded = array("q", req.origin_input_ids)
        req.logprob_start_len = 0
        req.extend_logprob_start_len = 0
        req.extend_input_len = len(req.origin_input_ids)
        req.token_indices_to_pool = None
        req.multi_item_delimiter_indices = None
        req.return_flat_raw_top_logprobs = False
        req.input_token_logprobs = None
        req.temp_input_top_logprobs_val = None
        req.temp_input_top_logprobs_idx = None
        req.temp_input_top_logprobs_weights = None
        req.temp_input_logprob_columns = None
        req.temp_input_token_ids_logprobs_val = None
        req.temp_input_token_ids_logprobs_idx = None
        req.logprob = ReqLogprob(
            top_logprobs_num=2,
            token_ids_logprob=token_ids_logprob,
        )
        req.logprob.reset_output()
        req.finished = lambda: finished
        if finished:
            req.finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})
        return req

    def test_mixed_batch_zero_budget_no_phantom_output_logprob_and_preserves_scoring(
        self,
    ):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.scheduler_components.logprob_result_processor import (
            SchedulerLogprobResultProcessor,
        )
        from sglang.srt.runtime_context import reset_context
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        self.addCleanup(reset_context)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        proc = SchedulerLogprobResultProcessor(
            model_config=SimpleNamespace(token_id_vocab_size=32000)
        )
        for order in ("zero_first", "gen_first"):
            for neighbor_logprob in (True, False):
                with self.subTest(order=order, neighbor_logprob=neighbor_logprob):
                    r_zero = self._make_logprob_req(
                        rid="zero",
                        max_new_tokens=0,
                        token_ids_logprob=[5, 6],
                        input_ids=[11, 12, 13, 14],
                    )
                    r_gen = self._make_logprob_req(
                        rid="gen",
                        max_new_tokens=4,
                        return_logprob=neighbor_logprob,
                        input_ids=[21, 22, 23, 24],
                        finished=False,
                    )
                    r_gen.output_ids = [99]
                    r_gen.output_ids_through_stop = [99]
                    reqs = [r_zero, r_gen] if order == "zero_first" else [r_gen, r_zero]
                    logits_out = LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_logprobs=[-0.11, -0.22],
                        next_token_top_logprobs_val=[[-0.1, -0.5], [-0.2, -0.6]],
                        next_token_top_logprobs_idx=[[101, 102], [201, 202]],
                        next_token_token_ids_logprobs_val=[[-0.3, -0.4], [-0.7, -0.8]],
                        next_token_token_ids_logprobs_idx=[[5, 6], [5, 6]],
                        input_token_logprobs=(-1.0,) * 4 + (-2.0,) * 4,
                        input_top_logprobs_val=[[[-0.1, -0.2]] * 4] * 2,
                        input_top_logprobs_idx=[[[1, 2]] * 4] * 2,
                        input_token_ids_logprobs_val=[[[-0.3, -0.4]] * 4] * 2,
                        input_token_ids_logprobs_idx=[[[5, 6]] * 4] * 2,
                    )
                    pt = 0
                    for i, req in enumerate(reqs):
                        n_in = proc.calculate_num_input_logprobs(req, 4, 0, 0)
                        if req.return_logprob:
                            proc.add_logprob_return_values(
                                i, req, pt, [101, 201], n_in, logits_out
                            )
                        pt += n_in

                    self.assertEqual(r_zero.logprob.output_token_logprobs_val, [])
                    self.assertEqual(r_zero.logprob.output_token_logprobs_idx, [])
                    self.assertEqual(len(r_zero.logprob.output_top_logprobs_val), 1)
                    self.assertEqual(
                        len(r_zero.logprob.output_token_ids_logprobs_val), 1
                    )
                    self.assertEqual(len(r_zero.logprob.input_token_logprobs_val), 4)

                    acc = _make_accumulator()
                    for req in reqs:
                        acc.accept(req=req)
                    zi = 0 if order == "zero_first" else 1
                    gi = 1 - zi
                    self.assertEqual(acc.output_token_logprobs_val[zi], [])
                    self.assertEqual(acc.output_token_logprobs_idx[zi], [])
                    self.assertEqual(len(acc.output_top_logprobs_val[zi]), 1)
                    self.assertEqual(len(acc.output_token_ids_logprobs_val[zi]), 1)
                    self.assertEqual(r_zero.send_output_token_logprobs_offset, 0)
                    if neighbor_logprob:
                        self.assertEqual(len(acc.output_token_logprobs_val[gi]), 1)
                        self.assertEqual(r_gen.send_output_token_logprobs_offset, 1)

    def test_unfinished_zero_budget_does_not_emit_scoring_row_early(self):
        req = self._make_logprob_req(rid="zero_unfin", max_new_tokens=0, finished=False)
        req.logprob.output_top_logprobs_val = [[-0.1, -0.5]]
        req.logprob.output_top_logprobs_idx = [[101, 102]]
        req.logprob.output_token_ids_logprobs_val = [[-0.3]]
        req.logprob.output_token_ids_logprobs_idx = [[5]]
        acc = _make_accumulator()
        acc.accept(req=req)
        self.assertEqual(acc.output_token_logprobs_val, [[]])
        self.assertEqual(acc.output_top_logprobs_val, [[]])
        self.assertEqual(acc.output_token_ids_logprobs_val, [[]])
        self.assertEqual(req.send_output_token_logprobs_offset, 0)


if __name__ == "__main__":
    unittest.main()
