"""Speculative verify runs a custom logit processor on each row's own history.
Under overlap, the committed tokens result processing has not appended to
req.output_ids yet lead every row's prefix."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.custom_logit_processor import (
    ROW_PREFIX_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import BlockAccept, TreeAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

VOCAB = 32
ROOT = 1


class _Req:
    """A request stub, hashable like Req: the barrier's tokens key on it."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class _CountUp(CustomLogitProcessor):
    """Forces the token after the last one the row sees, its draft prefix included."""

    supports_row_prefix = True

    def __call__(self, logits, custom_param_list):
        for i, params in enumerate(custom_param_list):
            req = params["__req__"]
            last = [*req.output_ids, *params.get(ROW_PREFIX_KEY, ())][-1]
            logits[i, :] = -float("inf")
            logits[i, last + 1] = 0.0
        return logits


class _CountUpWithoutRowPrefix(_CountUp):
    supports_row_prefix = False


def _chain():
    # root -> 2 -> 3; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 3],
        next_token=[1, 2, -1],
        next_sibling=[-1, -1, -1],
        argmax=[2, 3, 4],
    )


def _tree():
    # root -> {2 -> 3, 5}; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 5, 3],
        next_token=[1, 3, -1, -1],
        next_sibling=[-1, 2, -1, -1],
        argmax=[2, 3, 9, 4],
    )


def _host_tree(layout, bs):
    return HostVerifyTree.from_host(
        torch.tensor([layout["next_token"]] * bs),
        torch.tensor([layout["next_sibling"]] * bs),
        torch.tensor([layout["tokens"]] * bs),
    )


def _sampling_info(processor, *, greedy, device):
    # Request 0 runs the processor after its committed output; request 1 has none.
    req = _Req(output_ids=[5, ROOT])
    return SamplingBatchInfo(
        temperatures=torch.ones((2, 1), device=device),
        top_ps=torch.ones(2, device=device),
        top_ks=torch.full((2,), VOCAB, dtype=torch.int32, device=device),
        min_ps=torch.zeros(2, device=device),
        vocab_size=VOCAB,
        facts=SamplingFacts(
            all_greedy=greedy, any_greedy=greedy, custom_logit_processor=True
        ),
        custom_params=[{"__req__": req}, None],
        custom_logit_processors=[
            ProcessorRows(
                processor=processor,
                rows_host=[0],
                rows=torch.tensor([0], device=device),
            )
        ],
        device=device,
    )


def _batch(processor, *, greedy, device):
    info = _sampling_info(processor, greedy=greedy, device=device)
    return SimpleNamespace(
        reqs=[info.custom_params[0]["__req__"], _Req()],
        device=device,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([7, 11], device=device),
        sampling_info=info,
        req_pool_indices=torch.tensor([3, 5], device=device),
        return_logprob=False,
    )


def _verify(batch, verify_input):
    return VerifyStep(
        batch=batch,
        rows=VerifyRows.tree(verify_input, full_mask=False),
        watermark=None,
    )


class TestPendingOutputIdsLeadRowPrefixes(CustomTestCase):
    def test_block_and_tree_rows_start_with_the_pending_output_ids(self):
        block = HostVerifyTree.from_block(torch.tensor([[ROOT, 2, 3], [ROOT, 7, 8]]))
        self.assertEqual(
            block.row_prefixes([[], [6, ROOT]]),
            [[], [2], [2, 3], [6, ROOT], [6, ROOT, 7], [6, ROOT, 7, 8]],
        )
        self.assertEqual(
            _host_tree(_tree(), 1).row_prefixes([[6]]),
            [[6], [6, 2], [6, 5], [6, 2, 3]],
        )

    def test_adjust_calls_the_barrier_once_before_the_grammar_mask(self):
        batch = _batch(_CountUp(), greedy=True, device="cpu")
        batch.sampling_info.facts = SamplingFacts(
            all_greedy=True, any_greedy=True, grammar=True, custom_logit_processor=True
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
                    kwargs["row_prefixes"]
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


class TestResolveOutputIds(CustomTestCase):
    def _resolve(self, result, reqs, *, mode, accept, chunked_req=None, left=()):
        batch = SimpleNamespace(
            reqs=reqs,
            chunked_req=chunked_req,
            forward_mode=mode,
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
        )
        processor = SimpleNamespace(
            _rows_still_in_batch=lambda batch: [req not in left for req in batch.reqs],
            _accept_grammar_tokens=accept,
        )
        return SchedulerBatchResultProcessor.resolve_output_ids(
            processor, result, batch
        )

    def test_decode_holds_each_accepted_run_cut_by_the_grammar(self):
        """The grammar keeps the first token of the run it accepts; a grammar
        request that left the batch keeps its run and advances nothing."""
        plain, left = _Req(grammar=None), _Req(grammar=[])
        grammar = _Req(grammar=[], beam_group=None)
        result = SimpleNamespace(
            output_ids=None,
            copy_done=Mock(),
            next_token_ids=torch.tensor([1, 2, 0, 3, 4, 5, 6, 7, 0]),
            accept_lens=torch.tensor([2, 3, 2]),
            speculative_output_stride=3,
        )
        accept = lambda req, run: (req.grammar.append(run) or run[:1], False)
        output_ids = self._resolve(
            result,
            [plain, grammar, left],
            mode=ForwardMode.DECODE,
            accept=accept,
            left=(left,),
        )
        self.assertEqual(output_ids, [[1, 2], [3], [6, 7]])
        self.assertEqual((grammar.grammar, left.grammar), ([[3, 4, 5]], []))
        # Memoized: a second call neither waits on the copy nor advances again.
        self.assertIs(
            self._resolve(
                result, [plain, grammar, left], mode=ForwardMode.DECODE, accept=accept
            ),
            output_ids,
        )
        self.assertEqual(grammar.grammar, [[3, 4, 5]])
        result.copy_done.synchronize.assert_called_once()

    def test_extend_holds_the_sampled_token_and_nothing_for_a_middle_chunk(self):
        done, chunked = _Req(grammar=[]), _Req(grammar=[])
        result = SimpleNamespace(
            output_ids=None, copy_done=None, next_token_ids=torch.tensor([9, 4])
        )
        output_ids = self._resolve(
            result,
            [done, chunked],
            mode=ForwardMode.EXTEND,
            accept=lambda req, token: req.grammar.append(token),
            chunked_req=chunked,
        )
        self.assertEqual(output_ids, [[9], []])
        self.assertEqual((done.grammar, chunked.grammar), ([9], []))

    def test_the_barrier_merges_processor_runs_and_skips_results_it_needs_nothing_from(
        self,
    ):
        processor_req, left, plain = _Req(), _Req(), _Req()
        for req in (processor_req, left):
            req.custom_logit_processor = "p"
        plain.custom_logit_processor = None

        def queued(mode, reqs, output_ids, has_grammar=False):
            batch = SimpleNamespace(
                forward_mode=mode, reqs=reqs, has_grammar=has_grammar
            )
            return batch, output_ids

        queue = [
            queued(ForwardMode.DECODE, [processor_req, left], [[1, 2], [5]]),
            queued(ForwardMode.DECODE, [plain], [[6]]),
            queued(ForwardMode.DECODE, [plain], [[7]], has_grammar=True),
            queued(ForwardMode.PREBUILT, [processor_req], [[8]]),
            queued(ForwardMode.EXTEND, [plain, processor_req], [[3], [9]]),
        ]
        computed = []
        scheduler = SimpleNamespace(
            result_queue=queue,
            still_in_batch=lambda req: req is not left,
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
            ("EAGLE", _CountUp(), False, False),
            ("DFLASH", _CountUp(), False, False),
            ("DFLY", _CountUp(), False, False),
            ("EAGLE", _CountUpWithoutRowPrefix(), False, True),
            ("EAGLE", _CountUp(), True, True),
            ("NGRAM", _CountUp(), False, True),
            ("UNO", _CountUp(), False, True),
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
        block_accept_lens = DSparkWorkerV2._block_accept_lens(
            SimpleNamespace(_verify_epilogue=None),
            accept=cut,
            folded_accept=False,
            bs=3,
        )
        self.assertEqual(block_accept_lens.tolist(), [4, 1, 3])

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


def _verify_input(layout, *, kind, bs):
    n = len(layout["tokens"])
    tensors = dict(
        draft_token=torch.tensor(layout["tokens"] * bs, device="cuda"),
        retrieve_index=torch.arange(bs * n, device="cuda").view(bs, n),
        retrieve_next_token=torch.tensor([layout["next_token"]] * bs, device="cuda"),
        retrieve_next_sibling=torch.tensor(
            [layout["next_sibling"]] * bs, device="cuda"
        ),
        custom_mask=torch.ones(bs * n * n, dtype=torch.bool, device="cuda"),
        positions=None,
    )
    if kind == "ngram":
        return NgramVerifyInput(draft_token_num=n, **tensors)
    return SimpleNamespace(
        draft_token_num=n,
        max_tree_depth=3,
        tree_topk=1 if kind == "eagle-chain" else 2,
        draft_probs=None,
        **tensors,
    )


def _logits(layout, bs, *, peak):
    n = len(layout["tokens"])
    logits = torch.zeros((bs * n, VOCAB), device="cuda")
    for b in range(bs):
        for i, token in enumerate(layout["argmax"]):
            logits[b * n + i, token] = peak
    return logits


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTreeVerifyCustomLogitProcessor(CustomTestCase):
    def test_processor_sees_each_row_prefix_or_commits_one_token(self):
        group = SimpleNamespace(world_size=1)
        parallel = SimpleNamespace(tp_group=group, attn_tp_group=group)
        spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        cases = [
            ("eagle-chain", _chain()),
            ("eagle-tree", _tree()),
            ("ngram", _tree()),
        ]
        # A row-prefix processor accepts the whole path; without the declaration,
        # its request keeps the first token only.
        processors = [(_CountUp(), [2, 3, 4]), (_CountUpWithoutRowPrefix(), [2])]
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
