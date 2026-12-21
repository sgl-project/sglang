"""DSpark sharded verify (SGLANG_INKLING2_DSPARK_SHARDED_VERIFY): a sampled verify accepts on the rank's vocab shard of
the target logits; every batch that needs the whole vocab gathers it once after the forward; the knob stays off at
startup where every step would gather."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import VocabShardView
from sglang.srt.environ import envs
from sglang.srt.layers.logits_layout import LogitsLayout
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.dspark import VocabShard
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify, dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    ShardVerify,
    TargetVerifyExecutor,
    _shard_row_align,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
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
    target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=None)
            )
        ),
        random_seed=0,
    )
    return TargetVerifyExecutor(
        target_worker=target_worker,
        gamma=3,
        verify_num_draft_tokens=4,
        model_runner=None,
        tp_sync=None,
        simulated_num_correct_drafts=simulated,
        block_verification=block_verification,
        shard_verify=ShardVerify(processor=processor, row_align=8),
    )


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


# Inkling-2's layout: 8 TP ranks of 25128 columns in a 201024-column row (rank 2 starts on a multiple of 16).
GATE_TP, GATE_RANK, GATE_WIDTH, GATE_VOCAB = 8, 2, 25128, 201024
GATE_WARNING = "SGLANG_INKLING2_DSPARK_SHARDED_VERIFY is set but off: "


class _TargetModel:
    def __init__(self, *modules):
        self._modules = modules

    def modules(self):
        return iter(self._modules)


class _LogitsProcessor:
    """What the gate reads from the target's LogitsProcessor (the worker module's name is patched to this class)."""

    def __init__(self, **attrs):
        self.vocab_size = GATE_VOCAB
        self.final_logit_softcapping = None
        self.do_tensor_parallel_all_gather = True
        self.use_attn_tp_group = False
        self.do_tensor_parallel_all_gather_dp_attn = False
        self.use_fp32_lm_head = True
        self.use_fp32_lm_head_output = False
        self.defer_verify_gather = False
        self.defer_plain_gather = False
        for name, value in attrs.items():
            setattr(self, name, value)


def _gate_worker(processor, *, compact=False, simulated=None, tp_rank=0):
    """What the gate reads from the worker, as a plain stand-in for ``self``."""
    shard = VocabShard(start=GATE_RANK * GATE_WIDTH, width=GATE_WIDTH, gather=None)
    return SimpleNamespace(
        _sharded_accept=True,
        _hosts_draft=True,
        _verify_epilogue=None,
        _simulated_num_correct_drafts=simulated,
        _target_tp_rank=tp_rank,
        _verify_planner=SimpleNamespace(is_compact_mode=compact),
        draft_model=SimpleNamespace(markov_head=SimpleNamespace(vocab_shard=shard)),
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=_TargetModel(processor))
        ),
    )


def _build_shard_verify(worker, *, enabled=True, block_verification=False):
    parallel = SimpleNamespace(
        tp_size=GATE_TP, tp_rank=GATE_RANK, attn_dp_enabled=False, pp_size=1
    )
    spec = SimpleNamespace(speculative_use_block_verification=block_verification)
    with (
        envs.SGLANG_INKLING2_DSPARK_SHARDED_VERIFY.override(enabled),
        mock.patch.object(dspark_worker_v2, "LogitsProcessor", _LogitsProcessor),
        mock.patch.object(dspark_worker_v2, "get_parallel", return_value=parallel),
        mock.patch.object(dspark_worker_v2, "get_spec", return_value=spec),
    ):
        return DSparkWorkerV2._build_shard_verify(worker)


class TestShardVerifyGate(CustomTestCase):
    """The knob is on only where some step can take the shard; a configuration where every step would gather after
    the forward (slower than the knob off) is refused once, with its reason, and leaves the target forward alone."""

    def test_off_by_default_touches_nothing(self):
        processor = _LogitsProcessor()
        with self.assertNoLogs(dspark_worker_v2.logger, "WARNING"):
            result = _build_shard_verify(_gate_worker(processor), enabled=False)
        self.assertIsNone(result)
        self.assertFalse(processor.defer_verify_gather)

    def test_a_config_whose_steps_can_take_the_shard_enables_it(self):
        for name, attrs in {
            "fp32 LM head": dict(),
            "fp32 LM-head output": dict(
                use_fp32_lm_head=False, use_fp32_lm_head_output=True
            ),
        }.items():
            with self.subTest(name):
                processor = _LogitsProcessor(**attrs)
                result = _build_shard_verify(_gate_worker(processor))
                self.assertIsInstance(result, ShardVerify)
                self.assertIs(result.processor, processor)
                self.assertEqual(result.row_align, 8)
                self.assertTrue(processor.defer_verify_gather)
                self.assertTrue(processor.defer_plain_gather)

    def test_configs_where_every_step_gathers_are_refused_once(self):
        cases = {
            "compact verify": (
                dict(worker=dict(compact=True)),
                "compact verify gathers the logits after every forward",
            ),
            "block verification": (
                dict(block_verification=True),
                "block verification accepts on the whole vocab",
            ),
            "simulated acceptance": (
                dict(worker=dict(simulated=torch.zeros(1, dtype=torch.int64))),
                "simulated acceptance reads the whole-vocab logits",
            ),
            "bf16 LM-head output": (
                dict(processor=dict(use_fp32_lm_head=False)),
                "the LM head does not output fp32 logits",
            ),
        }
        for name, (case, reason) in cases.items():
            with self.subTest(name):
                processor = _LogitsProcessor(**case.get("processor", {}))
                worker = _gate_worker(processor, **case.get("worker", {}))
                with self.assertLogs(dspark_worker_v2.logger, "WARNING") as logs:
                    result = _build_shard_verify(
                        worker, block_verification=case.get("block_verification", False)
                    )
                self.assertIsNone(result)
                # The target forward keeps its in-graph gather: nothing is deferred.
                self.assertFalse(processor.defer_verify_gather)
                self.assertFalse(processor.defer_plain_gather)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(GATE_WARNING + reason, logs.records[0].getMessage())

    def test_only_rank_zero_logs_the_refusal(self):
        processor = _LogitsProcessor(use_fp32_lm_head=False)
        with self.assertNoLogs(dspark_worker_v2.logger, "WARNING"):
            result = _build_shard_verify(_gate_worker(processor, tp_rank=1))
        self.assertIsNone(result)
        self.assertFalse(processor.defer_verify_gather)


if __name__ == "__main__":
    unittest.main()
