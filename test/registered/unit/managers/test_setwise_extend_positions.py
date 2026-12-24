"""Extend-relative slicing and logprob row counting for token_indices_to_pool."""

import unittest
from array import array
from dataclasses import MISSING, fields
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    extend_scoring_positions,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _logprob_processor():
    return SchedulerLogprobResultProcessor(
        model_config=SimpleNamespace(vocab_size=1000, token_id_vocab_size=1000)
    )


def _read(rid, anchors):
    params = SamplingParams(max_new_tokens=0)
    params.normalize(None)
    return Req(
        rid,
        "",
        array("q", range(800)),
        params,
        return_logprob=True,
        token_ids_logprob=[5],
        token_indices_to_pool=anchors,
    )


def _process_prefill(batch, result, logprobs=None, still_in_batch=lambda req: True):
    logprobs = logprobs or _logprob_processor()
    kwargs = dict.fromkeys(
        f.name for f in fields(SchedulerBatchResultProcessor) if f.default is MISSING
    )
    kwargs.update(
        is_generation=True,
        model_config=SimpleNamespace(
            self_opened_think_start_ids=None, think_end_ids=None
        ),
        token_to_kv_pool_allocator=Mock(),
        tree_cache=MagicMock(),
        request_retirer=Mock(),
        output_streamer=Mock(),
        logprob_result_processor=logprobs,
        still_in_batch=still_in_batch,
    )
    with published_topology():
        SchedulerBatchResultProcessor(**kwargs).process_batch_result_prefill(
            batch, result
        )
    return logprobs


class TestSetwiseExtendPositions(CustomTestCase):
    def test_an_uncached_read_from_the_start_keeps_its_positions(self):
        """The common shape: no cached prefix, one chunk, logprob start 0."""
        self.assertEqual(
            extend_scoring_positions(
                [3, 9], prefix_len=0, extend_logprob_start_len=0, extend_len=12
            ),
            [3, 9],
        )

    def test_mis_delimiters_keep_the_original_extend_coordinates(self):
        req = SimpleNamespace(
            is_prefill_only=True,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=[2, 7, 11],
        )
        with get_context().override_server_args(enable_mis=True):
            count = _logprob_processor().calculate_num_input_logprobs(
                req, extend_input_len=8, extend_logprob_start_len=1, prefix_len=16
            )
        self.assertEqual(count, 2)

    def test_chunks_read_each_anchor_once(self):
        """Chunks slice [start, end) and count rows using the forward's prefix_len."""
        anchors = [300, 556, 777]
        # Prompt 0..799, logprob_start_len=300: chunk 0 precedes start (start == end),
        # chunk 1 ends at boundary 556, chunk 2 starts at 556.
        chunks = [(0, 256, 256), (256, 44, 300), (556, 0, 244)]
        reads = [
            extend_scoring_positions(
                anchors, prefix_len=p, extend_logprob_start_len=s, extend_len=n
            )
            for p, s, n in chunks
        ]
        self.assertEqual(reads, [[], [44], [0, 221]])
        # Overlap scheduling advances req.prefix_len before result processing runs.
        req = SimpleNamespace(
            is_prefill_only=True,
            token_indices_to_pool=anchors,
            multi_item_delimiter_indices=None,
            prefix_len=800,
        )
        proc = _logprob_processor()
        counts = [proc.calculate_num_input_logprobs(req, n, s, p) for p, s, n in chunks]
        self.assertEqual(counts, [0, 1, 2])


class TestForwardBatchPositions(CustomTestCase):
    def _pooled(self, anchors, return_logprob, extend_logprob_start_len):
        req = SimpleNamespace(
            token_indices_to_pool=anchors,
            dimensions=None,
            return_pooled_hidden_states=False,
            multi_item_delimiter_indices=None,
            decision_layout=None,
            token_type_ids=None,
        )
        batch = SimpleNamespace(
            reqs=[req],
            model_config=SimpleNamespace(is_matryoshka=False),
            return_logprob=return_logprob,
            prefix_lens=[256],
            extend_logprob_start_lens=[extend_logprob_start_len],
            extend_lens=[544],
        )
        forward_batch = SimpleNamespace(is_prefill_only=True)
        with get_context().override_server_args():
            ForwardBatch._maybe_init_non_generation_fields(forward_batch, batch)
        return forward_batch.token_indices_to_pool[0].tolist()

    def test_dp_unpadding_preserves_pooled_rows_without_next_token_logits(self):
        # An independent LM head can score positions in a DP-padded extend.
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([5]),
            out_cache_loc=torch.arange(8),
            seq_lens_sum=5,
            positions=torch.arange(8),
            _original_num_tokens=5,
            token_indices_to_pool=[torch.tensor([1, 3])],
        )
        rows = [torch.tensor([[-0.4, -1.1], [-0.3, -1.4]])]
        output = LogitsProcessorOutput(
            next_token_logits=None, input_token_ids_logprobs_val=rows
        )
        batch.post_forward_mlp_sync_batch(output)
        self.assertIsNone(output.next_token_logits)
        self.assertIs(output.input_token_ids_logprobs_val, rows)
        self.assertEqual(len(batch.positions), 5)

    def test_logprob_read_slices_to_extend(self):
        self.assertEqual(self._pooled([300, 520, 777], True, 44), [44, 264, 521])

    def test_non_logprob_read_keeps_given_positions(self):
        """Embedding and classification reads have no logprob_start_len."""
        self.assertEqual(self._pooled([3, 9, 500], False, 544), [3, 9, 500])


class TestPrefillLogprobAssembly(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_two_in_flight_copies_wait_for_their_own_event(self):
        pending = []
        for i in range(2):
            batch = ScheduleBatch(
                reqs=[_read(f"{i}-{j}", [777]) for j in range(2)],
                spec_algorithm=SpeculativeAlgorithm.NONE,
                return_logprob=True,
                prefix_lens=[256, 256],
            )
            with torch.cuda.stream(torch.cuda.Stream()):
                rows = torch.arange(2, device="cuda", dtype=torch.float32) + 2 * i
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(
                        next_token_logits=None,
                        input_token_logprobs=rows,
                        input_token_ids_logprobs_val=list(rows.view(2, 1, 1)),
                        input_token_ids_logprobs_idx=[[[5]], [[5]]],
                    ),
                    next_token_ids=torch.zeros(2, dtype=torch.long, device="cuda"),
                    extend_input_len_per_req=[544, 544],
                    extend_logprob_start_len_per_req=[44, 44],
                    copy_done=Mock(wraps=torch.cuda.Event()),
                )
                result.copy_to_cpu(return_logprob=True)
                pending.append((batch, result))

        # Check ordering even if the actual copies completed before the host
        # reached the first batch. No sleep or dependence on GPU speed.
        for i, (batch, result) in enumerate(pending):
            output = result.logits_output
            self.assertTrue(all(t.is_cpu for t in output.input_token_ids_logprobs_val))
            finalize = output.finalize_input_logprobs

            def check_ready(result=result, finalize=finalize, **kwargs):
                result.copy_done.synchronize.assert_called_once()
                self.assertTrue(result.copy_done.query())
                finalize(**kwargs)

            output.finalize_input_logprobs = check_ready
            _process_prefill(batch, result)
            for j, req in enumerate(batch.reqs):
                self.assertEqual(
                    req.logprob.input_token_ids_logprobs_val, [[2 * i + j]]
                )

    def test_last_chunk_without_anchors_finalizes_earlier_rows(self):
        """A zero-anchor final chunk finalizes, rather than wipes, earlier rows."""
        req = _read("r", [3, 9])
        proc = _logprob_processor()
        first = LogitsProcessorOutput(
            next_token_logits=None,
            input_token_logprobs=(0.0, 0.0),
            input_token_ids_logprobs_val=[[[-1.0], [-2.0]]],
            input_token_ids_logprobs_idx=[[[5], [5]]],
        )
        last = LogitsProcessorOutput(
            next_token_logits=None,
            input_token_logprobs=(),
            input_token_ids_logprobs_val=[[]],
            input_token_ids_logprobs_idx=[[]],
        )
        with published_topology():
            proc.add_input_logprob_return_values(
                0, req, first, 0, 2, last_prefill_chunk=False
            )
            proc.add_logprob_return_values(0, req, 0, [0], 0, last)
        self.assertEqual(req.logprob.input_token_ids_logprobs_val, [[-1.0], [-2.0]])

    def test_row_that_left_batch_still_advances_cursor_by_its_extend_anchors(self):
        """An aborted row commits nothing while advancing logprob_pt past its rows."""
        left, kept = _read("left", [300, 520, 777]), _read("kept", [300, 777])
        batch = ScheduleBatch(
            reqs=[left, kept],
            spec_algorithm=SpeculativeAlgorithm.NONE,
            return_logprob=True,
            prefix_lens=[256, 256],
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                input_token_logprobs=torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0]),
                input_token_ids_logprobs_val=[
                    [[-1.0], [-2.0], [-3.0]],
                    [[-4.0], [-5.0]],
                ],
                input_token_ids_logprobs_idx=[[[5], [5], [5]], [[5], [5]]],
            ),
            next_token_ids=torch.tensor([0, 0]),
            extend_input_len_per_req=[544, 544],
            extend_logprob_start_len_per_req=[44, 44],
        )
        _process_prefill(batch, result, still_in_batch=lambda req: req.rid == "kept")
        self.assertIsNone(left.logprob.input_token_logprobs_val)
        self.assertEqual(kept.logprob.input_token_logprobs_val, [-4.0, -5.0])
        self.assertEqual(kept.logprob.input_token_ids_logprobs_val, [[-4.0], [-5.0]])

    def test_middle_chunk_counts_with_forwards_prefix_not_reqs_advanced_prefix(self):
        """Overlap advances req.prefix_len before the chunk's result is processed."""
        req = _read("split", [300, 520, 777])
        req.prefix_len = 556
        proc = _logprob_processor()
        middle_batch = ScheduleBatch(
            reqs=[req],
            spec_algorithm=SpeculativeAlgorithm.NONE,
            return_logprob=True,
            prefix_lens=[256],
            chunked_req=req,
        )
        middle_result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                input_token_logprobs=torch.tensor([-1.0, -2.0]),
                input_token_ids_logprobs_val=[
                    torch.tensor([[-1.0], [-2.0], [0.0]])[:2]
                ],
                input_token_ids_logprobs_idx=[[[5], [5]]],
            ),
            next_token_ids=torch.tensor([0]),
            extend_input_len_per_req=[300],
            extend_logprob_start_len_per_req=[44],
        )
        _process_prefill(middle_batch, middle_result, logprobs=proc)
        self.assertEqual(req.input_token_logprobs, [-1.0, -2.0])
        self.assertEqual(req.temp_input_token_ids_logprobs_val, [[[-1.0], [-2.0]]])
        self.assertIsNone(req.logprob.input_token_logprobs_val)

        final_batch = ScheduleBatch(
            reqs=[req],
            spec_algorithm=SpeculativeAlgorithm.NONE,
            return_logprob=True,
            prefix_lens=[556],
        )
        final_result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                input_token_logprobs=torch.tensor([-3.0]),
                input_token_ids_logprobs_val=[[[-3.0]]],
                input_token_ids_logprobs_idx=[[[5]]],
            ),
            next_token_ids=torch.tensor([0]),
            extend_input_len_per_req=[244],
            extend_logprob_start_len_per_req=[0],
        )
        _process_prefill(final_batch, final_result, logprobs=proc)
        self.assertEqual(req.logprob.input_token_logprobs_val, [-1.0, -2.0, -3.0])
        self.assertEqual(
            req.logprob.input_token_ids_logprobs_val, [[-1.0], [-2.0], [-3.0]]
        )


if __name__ == "__main__":
    unittest.main()
