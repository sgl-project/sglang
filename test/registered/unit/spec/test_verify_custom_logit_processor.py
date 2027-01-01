"""Speculative verify runs a custom logit processor on each row's own history."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import (
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import BlockAccept, TreeAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.scheduler_test_utils import make_inflight_steps
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")
from sglang.test.verify_custom_logit_utils import (
    _batch,
    _chain,
    _CountUp,
    _CountUpWithoutUncommitted,
    _host_tree,
    _logits,
    _Req,
    _sampling_info,
    _tree,
    _verify,
    _verify_input,
)

VOCAB = 32
ROOT = 1


class TestPendingOutputIdsLeadDraftPath(CustomTestCase):
    def test_adjust_calls_the_barrier_once_before_the_grammar_mask(self):
        batch = _batch(_CountUp(), greedy=True, device="cpu")
        batch.sampling_info = msgspec.structs.replace(
            batch.sampling_info,
            facts=SamplingFacts(
                all_greedy=True,
                any_greedy=True,
                grammar=True,
                custom_logit_processor=True,
            ),
        )
        req = batch.reqs[0]
        events, seen = [], []

        def barrier():
            events.append("barrier")
            return {req: [ROOT]}

        module = "sglang.srt.sampling.sampling_pipeline"
        with (
            patch(
                f"{module}.build_verify_grammar_mask",
                side_effect=lambda **kwargs: events.append("grammar mask"),
            ),
            patch(
                f"{module}.apply_custom_logit_processor",
                side_effect=lambda t, info, **kwargs: seen.append(
                    kwargs["uncommitted_output_ids"]
                ),
            ),
        ):
            VerifyStep(
                batch=batch,
                rows=VerifyRows.block(torch.zeros(2, 3, dtype=torch.long)),
                watermark=None,
            ).adjust(
                LogitsProcessorOutput(next_token_logits=torch.zeros(6, VOCAB)),
                host_tree=_host_tree(_chain(), 2),
                barrier=barrier,
            )
        self.assertEqual(events, ["barrier", "grammar mask"])
        self.assertEqual(seen, [[[ROOT], [ROOT, 2], [ROOT, 2, 3], [], [2], [2, 3]]])


class TestSamplingBarrier(CustomTestCase):
    def test_the_barrier_merges_processor_runs_and_skips_prefill_only_results(self):
        processor_req, left, plain = _Req(), _Req(), _Req()
        for req in (processor_req, left):
            req.custom_logit_processor = "p"
        plain.custom_logit_processor = None

        def queued(mode, reqs, output_ids, has_grammar=False, is_prefill_only=False):
            batch = SimpleNamespace(
                forward_mode=mode,
                reqs=reqs,
                has_grammar=has_grammar,
                is_prefill_only=is_prefill_only,
            )
            return batch, output_ids

        queue = make_inflight_steps(
            queued(ForwardMode.DECODE, [processor_req, left], [[1, 2], [5]]),
            queued(ForwardMode.DECODE, [plain], [[7]], has_grammar=True),
            queued(ForwardMode.EXTEND, [plain, processor_req], [[3], [9]]),
            queued(
                ForwardMode.EXTEND,
                [processor_req],
                [[0]],
                has_grammar=True,
                is_prefill_only=True,
            ),
        )
        computed = []
        scheduler = SimpleNamespace(
            inflight_steps=queue,
            still_in_batch=lambda req: req is not left,
            _emits_output_at_grammar_barrier=lambda: False,
            batch_result_processor=SimpleNamespace(
                resolve_output_ids=lambda output_ids, batch: (
                    computed.append(output_ids) or output_ids
                )
            ),
        )
        self.assertEqual(
            Scheduler._sampling_barrier(scheduler), {processor_req: [1, 2, 9]}
        )
        self.assertEqual(computed, [[[1, 2], [5]], [[7]], [[3], [9]]])


class TestCustomLogitProcessorSync(CustomTestCase):
    def test_sync_without_the_barrier_for_a_first_row_only_processor_or_mixed(self):
        for name, processor, mixed_chunk, want in [
            (None, _CountUpWithoutUncommitted(), False, True),
            (None, _CountUp(), True, False),
            ("DFLY", _CountUp(), False, False),
            ("NGRAM", _CountUp(), False, True),
        ]:
            batch = SimpleNamespace(
                sampling_info=_sampling_info(processor, greedy=True, device="cpu"),
                spec_algorithm=SpeculativeAlgorithm.from_string(name),
            )
            with self.subTest(
                algorithm=name,
                processor=type(processor).__name__,
                mixed_chunk=mixed_chunk,
            ):
                self.assertEqual(
                    ScheduleBatch.custom_logit_processor_needs_sync(
                        batch, mixed_chunk=mixed_chunk
                    ),
                    want,
                )


class TestFirstRowOnlyAccept(CustomTestCase):
    def test_first_row_only_block_commits_one_token_and_counts_the_uncut_accept(self):
        """Request 0 accepted 2 drafts and was cut to one token, request 1 accepted
        none, request 2 is not first-row-only."""
        accept = BlockAccept(
            num_correct_drafts=torch.tensor([2, 0, 2]),
            bonus_tokens=torch.tensor([23, 31, 43]),
            cap_trim_lens=torch.tensor([1, 0, 0], dtype=torch.int32),
            accept_lens=torch.tensor([3, 1, 3], dtype=torch.int32),
            new_seq_lens=torch.tensor([13, 21, 33]),
            tokens=torch.tensor([[21, 22, 23], [31, 0, 0], [41, 42, 43]]),
        )
        cut = accept.first_row_only(torch.tensor([0, 1]))
        self.assertEqual(cut.accept_lens.tolist(), [1, 1, 3])
        self.assertEqual(cut.accept_lens.dtype, torch.int32)
        self.assertEqual(cut.bonus_tokens.tolist(), [21, 31, 43])
        self.assertEqual(cut.new_seq_lens.tolist(), [11, 21, 33])
        self.assertEqual(accept.accept_lens.tolist(), [3, 1, 3])
        self.assertEqual(accept.bonus_tokens.tolist(), [23, 31, 43])
        self.assertEqual(accept.new_seq_lens.tolist(), [13, 21, 33])
        self.assertEqual(cut.num_correct_drafts.tolist(), [2, 0, 2])
        self.assertEqual(cut.cap_trim_lens.tolist(), [1, 0, 0])
        block_accept_lens = DSparkWorkerV2._block_accept_lens(
            SimpleNamespace(_verify_epilogue=None),
            accept=cut,
            folded_accept=False,
            bs=3,
        )
        self.assertEqual(block_accept_lens.tolist(), [4, 1, 3])
        estimator = Mock()
        features = torch.zeros(3, 1)
        DSparkWorkerV2._observe_acceptance(
            SimpleNamespace(_acceptance_estimator=estimator, gamma=3),
            features=features,
            accept=cut,
            layout=None,
        )
        estimator.observe.assert_called_once()
        observed = estimator.observe.call_args.kwargs
        self.assertIs(observed["features"], features)
        self.assertEqual(observed["num_correct_drafts"].tolist(), [3, 0, 2])
        self.assertEqual(observed["num_graded_drafts"].tolist(), [3, 3, 3])

    def test_first_row_only_tree_returns_a_new_accept_and_leaves_the_input(self):
        accept = TreeAccept(
            tokens=torch.arange(6),
            accept_lens=torch.tensor([3, 2], dtype=torch.int32),
            accept_index=torch.tensor([[0, 1, 2], [3, 4, -1]], dtype=torch.int32),
        )
        cut = accept.first_row_only(torch.tensor([0]))
        self.assertEqual(cut.accept_lens.tolist(), [1, 2])
        self.assertEqual(cut.accept_index.tolist(), [[0, -1, -1], [3, 4, -1]])
        self.assertTrue(torch.equal(cut.accept_mask(), cut.accept_index >= 0))
        self.assertEqual(accept.accept_lens.tolist(), [3, 2])
        self.assertEqual(accept.accept_index.tolist(), [[0, 1, 2], [3, 4, -1]])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTreeVerifyCustomLogitProcessor(CustomTestCase):
    def test_processor_sees_each_rows_uncommitted_ids_or_commits_one_token(self):
        group = SimpleNamespace(world_size=1)
        parallel = SimpleNamespace(tp_group=group, attn_tp_group=group)
        spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        cases = [
            ("ngram", _tree()),
        ]
        # A processor reading uncommitted output ids accepts the whole path;
        # without the declaration, its request keeps the first token only.
        processors = [(_CountUp(), [2, 3, 4]), (_CountUpWithoutUncommitted(), [2])]
        for (kind, layout), ((processor, accept), greedy) in itertools.product(
            cases, itertools.product(processors, (True, False))
        ):
            with (
                self.subTest(
                    kind=kind,
                    greedy=greedy,
                    processor=type(processor).__name__,
                ),
                patch.object(eagle_utils, "get_spec", return_value=spec),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            ):
                batch = _batch(processor, greedy=greedy, device="cuda")
                # peaked so that temperature sampling is deterministic
                logits_output = LogitsProcessorOutput(
                    next_token_logits=_logits(layout, 2, peak=50.0)
                )
                verify_input = _verify_input(layout, kind=kind, bs=2)
                verify = _verify(batch, verify_input)
                logits, info = verify.adjust(
                    logits_output, host_tree=_host_tree(layout, 2), barrier=None
                )
                result = verify.commit(
                    accept_draft_tree(
                        batch,
                        logits,
                        info,
                        watermark=False,
                        verify_input=verify_input,
                        logits_output=logits_output,
                        speculative_runtime_hooks=None,
                    ),
                    logits_output=logits_output,
                )
                tokens = result.accept_tokens()
                self.assertEqual(
                    [
                        tokens[b, : result.accept_lens[b]].tolist()
                        for b in range(len(result.accept_lens))
                    ],
                    [accept, [2, 3, 4]],
                )


if __name__ == "__main__":
    unittest.main()
