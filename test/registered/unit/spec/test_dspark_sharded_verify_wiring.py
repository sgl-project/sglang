"""DSpark sharded verify (SGLANG_INKLING2_DSPARK_SHARDED_VERIFY): a sampled verify accepts on the rank's vocab shard of
the target logits; every batch that needs the whole vocab gathers it once after the forward."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import VocabShardView
from sglang.srt.layers.logits_layout import LogitsLayout
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.dspark import VocabShard
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    ShardVerify,
    TargetVerifyExecutor,
    _shard_row_align,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROWS, WIDTH, TP, VALID_LAST = 8, 24, 4, 20
VOCAB = WIDTH * TP


class _Processor:
    def __init__(self):
        self.gathers = 0

    def materialize_deferred_logits(self, logits_output):
        self.gathers += 1
        logits_output.replace_next_token_logits(torch.zeros(ROWS, VOCAB))


def _executor(processor, *, simulated=None, block_verification=False):
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.shard_verify = ShardVerify(processor=processor, row_align=8)
    executor._simulated_num_correct_drafts = simulated
    executor._block_verification = block_verification
    return executor


def _batch(*, facts=SamplingFacts(), mask=None, logprob=False):
    return SimpleNamespace(
        sampling_info=SimpleNamespace(facts=facts, sampling_mask_batch_indices=mask),
        return_logprob=logprob,
    )


def _draft_block(start):
    return SimpleNamespace(
        vocab_shard=VocabShard(start=start, width=WIDTH, gather=None),
        greedy_draft=False,
    )


def _shard_output(start, valid, dtype=torch.float32):
    return LogitsProcessorOutput(
        next_token_logits=torch.ones(ROWS, WIDTH, dtype=dtype),
        next_token_logits_layout=LogitsLayout(
            kind="vocab",
            vocab=VocabShardView(start=start, valid=valid, vocab_size=VOCAB),
        ),
    )


class TestShardRowAlign(CustomTestCase):
    def test_inkling2_layout_alternates(self):
        # 8 TP ranks of 25128 columns in a 201024-column row: even ranks start at a multiple of 16
        got = [
            _shard_row_align(start=r * 25128, width=25128, vocab=201024)
            for r in range(8)
        ]
        self.assertEqual(got, [8, 1, 8, 1, 8, 1, 8, 1])

    def test_aligned_stride_needs_no_hint(self):
        self.assertEqual(_shard_row_align(start=512, width=512, vocab=2048), 1)

    def test_no_matching_hint(self):
        # a 16-aligned shard stride cannot match a gathered row that is not 16-aligned
        self.assertIsNone(_shard_row_align(start=16, width=32, vocab=2050))
        # a 16-aligned gathered column and a stride with no 4-multiple
        self.assertIsNone(_shard_row_align(start=0, width=502, vocab=2016))


class TestTargetLogitsOnShard(CustomTestCase):
    def test_sampled_batch_keeps_the_shard_and_masks_padding(self):
        processor = _Processor()
        out = _shard_output(start=3 * WIDTH, valid=VALID_LAST)
        on_shard = _executor(processor).target_logits_on_shard(
            batch=_batch(), draft_block=_draft_block(3 * WIDTH), logits_output=out
        )
        self.assertTrue(on_shard)
        self.assertEqual(processor.gathers, 0)
        self.assertTrue(torch.isinf(out.next_token_logits[:, VALID_LAST:]).all())
        self.assertTrue((out.next_token_logits[:, :VALID_LAST] == 1).all())

    def test_full_shard_is_not_masked(self):
        out = _shard_output(start=0, valid=WIDTH)
        _executor(_Processor()).target_logits_on_shard(
            batch=_batch(), draft_block=_draft_block(0), logits_output=out
        )
        self.assertTrue(torch.isfinite(out.next_token_logits).all())

    def test_batches_that_need_the_whole_vocab_gather_once(self):
        cases = {
            "greedy row": dict(batch=_batch(facts=SamplingFacts(any_greedy=True))),
            "all greedy": dict(
                batch=_batch(facts=SamplingFacts(all_greedy=True, any_greedy=True))
            ),
            "penalties": dict(batch=_batch(facts=SamplingFacts(penalties=True))),
            "grammar": dict(batch=_batch(facts=SamplingFacts(grammar=True))),
            "top-p": dict(batch=_batch(facts=SamplingFacts(need_top_p=True))),
            "logprobs": dict(batch=_batch(logprob=True)),
            "sampling mask": dict(batch=_batch(mask=torch.zeros(1))),
            "simulated acceptance": dict(simulated=torch.zeros(1)),
            "block verification": dict(block_verification=True),
        }
        for name, case in cases.items():
            with self.subTest(name):
                processor = _Processor()
                out = _shard_output(start=0, valid=WIDTH)
                executor = _executor(
                    processor,
                    simulated=case.get("simulated"),
                    block_verification=case.get("block_verification", False),
                )
                on_shard = executor.target_logits_on_shard(
                    batch=case.get("batch", _batch()),
                    draft_block=_draft_block(0),
                    logits_output=out,
                )
                self.assertFalse(on_shard)
                self.assertEqual(processor.gathers, 1)
                self.assertIsNone(out.next_token_logits_layout)
                self.assertEqual(out.next_token_logits.shape, (ROWS, VOCAB))

    def test_a_shard_that_is_not_the_drafts_or_not_fp32_gathers(self):
        for start, dtype in ((WIDTH, torch.float32), (0, torch.bfloat16)):
            with self.subTest(start=start, dtype=dtype):
                processor = _Processor()
                out = _shard_output(start=0, valid=WIDTH, dtype=dtype)
                on_shard = _executor(processor).target_logits_on_shard(
                    batch=_batch(), draft_block=_draft_block(start), logits_output=out
                )
                self.assertFalse(on_shard)
                self.assertEqual(processor.gathers, 1)

    def test_gathered_logits_and_no_knob_are_untouched(self):
        processor = _Processor()
        out = LogitsProcessorOutput(next_token_logits=torch.ones(ROWS, VOCAB))
        self.assertFalse(
            _executor(processor).target_logits_on_shard(
                batch=_batch(), draft_block=_draft_block(0), logits_output=out
            )
        )
        off = _executor(processor)
        off.shard_verify = None
        out = _shard_output(start=0, valid=WIDTH)
        self.assertFalse(
            off.target_logits_on_shard(
                batch=_batch(), draft_block=_draft_block(0), logits_output=out
            )
        )
        self.assertEqual(processor.gathers, 0)
        self.assertEqual(out.next_token_logits.shape, (ROWS, WIDTH))


class TestAcceptOnShard(CustomTestCase):
    def _block(self):
        return DraftBlockResult(
            draft_tokens=torch.zeros(2, 3, dtype=torch.int64),
            corrected_logits=torch.zeros(2, 3, WIDTH),
            greedy_mask=torch.zeros(2, dtype=torch.bool),
            temperatures=torch.ones(2),
            greedy_draft=False,
            vocab_shard=VocabShard(start=WIDTH, width=WIDTH, gather=mock.Mock()),
            noise=SimpleNamespace(key=1, offset=torch.zeros(1, dtype=torch.int64)),
        )

    def _accept(self, facts, **kwargs):
        return dspark_verify.accept_draft_tokens(
            candidates=torch.zeros(2, 4, dtype=torch.int64),
            target_logits=torch.zeros(8, WIDTH),
            draft_block=self._block(),
            sampling_info=SimpleNamespace(facts=facts),
            draft_input=None,
            gamma=3,
            verify_num_draft_tokens=4,
            **kwargs,
        )

    def test_shard_is_read_at_column_zero_with_the_alignment_hint(self):
        zeros = torch.zeros(2, dtype=torch.int64)
        with mock.patch.object(
            dspark_verify, "accept_sampling_sharded", return_value=(zeros,) * 3
        ) as accept:
            self._accept(SamplingFacts(), target_shard_align=8)
            self._accept(SamplingFacts())
        shard_call, whole_call = accept.call_args_list
        self.assertEqual(shard_call.kwargs["target_col_offset"], 0)
        self.assertEqual(shard_call.kwargs["target_row_align"], 8)
        self.assertIsNone(whole_call.kwargs["target_col_offset"])
        self.assertEqual(whole_call.kwargs["target_row_align"], 1)

    def test_a_shard_needs_the_sharded_sampling_accept(self):
        with self.assertRaises(AssertionError):
            self._accept(SamplingFacts(any_greedy=True), target_shard_align=8)
        with self.assertRaises(AssertionError):
            self._accept(SamplingFacts(need_top_p=True), target_shard_align=8)


if __name__ == "__main__":
    unittest.main()
