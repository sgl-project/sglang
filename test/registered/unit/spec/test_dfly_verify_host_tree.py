"""DFly's verify builds the host tree that grammar and custom logit processors
read, and commits each request's state from its last committed row."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.custom_logit_processor import (
    ROW_PREFIX_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.speculative.dfly_utils import DFlyRequestState
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

VOCAB = 32
ROOT = 1
WIDTH = 3
BS = 2
POOL_INDICES = [3, 5]
# Both requests draft root -> 2 -> 3; the target favors 2, 3, then the bonus 4.
CANDIDATES = [[ROOT, 2, 3]] * BS
ARGMAX = [2, 3, 4]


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


def _sampling_info(facts, processor=None):
    # Request 0 runs the processor after its committed output; request 1 has none.
    custom = {}
    if processor is not None:
        custom = dict(
            custom_params=[{"__req__": SimpleNamespace(output_ids=[5, ROOT])}, None],
            custom_logit_processors={
                0: ProcessorRows(
                    processor=processor,
                    rows=[0],
                    indices=torch.tensor([0], device="cuda"),
                )
            },
        )
    return SamplingBatchInfo(
        temperatures=torch.ones((BS, 1), device="cuda"),
        top_ps=torch.ones(BS, device="cuda"),
        top_ks=torch.full((BS,), VOCAB, dtype=torch.int32, device="cuda"),
        min_ps=torch.zeros(BS, device="cuda"),
        vocab_size=VOCAB,
        facts=facts,
        device="cuda",
        **custom,
    )


def _worker(sampling_info):
    """A DFly worker whose target forward drafts CANDIDATES into the verify
    rows and returns hidden row r filled with r."""
    rows = BS * WIDTH
    worker = object.__new__(DFlyWorkerV2)
    worker.device = torch.device("cuda")
    worker.block_size = WIDTH
    worker._tp_sync = SimpleNamespace(sync=lambda site, tensor: None)
    worker._topk_capture = torch.zeros((1, rows, 1), dtype=torch.int32, device="cuda")
    worker.state = DFlyRequestState(
        pool_size=8,
        hidden_size=4,
        num_layers=1,
        target_topk=1,
        dtype=torch.float32,
        device=torch.device("cuda"),
    )
    worker.dfly = SimpleNamespace(
        candidates_out=torch.zeros(rows, dtype=torch.int64, device="cuda")
    )
    worker.model_runner = SimpleNamespace(
        sampling_pipeline=SimpleNamespace(
            plan_verify=lambda batch, watermark_full_mask: VerifyStep(
                batch=batch,
                facts=batch.sampling_info.facts,
                watermark=None,
                watermark_full_mask=watermark_full_mask,
            )
        ),
        model=SimpleNamespace(model=SimpleNamespace(engram_hasher=None)),
    )
    worker._prepare_verify = lambda batch, draft_input: None

    def forward_batch_generation(**kwargs):
        worker.dfly.candidates_out.copy_(torch.tensor(CANDIDATES).view(-1))
        logits = torch.zeros((rows, VOCAB), device="cuda")
        for b in range(BS):
            for i, token in enumerate(ARGMAX):
                logits[b * WIDTH + i, token] = 50.0
        hidden = torch.arange(rows, dtype=torch.float32, device="cuda")
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=logits, hidden_states=hidden[:, None].repeat(1, 4)
            ),
            can_run_cuda_graph=False,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )

    worker._target_worker = SimpleNamespace(
        forward_batch_generation=forward_batch_generation
    )
    batch = SimpleNamespace(
        spec_info=make_draft_input_v2(
            bonus_tokens=torch.full((BS,), ROOT, device="cuda"),
            new_seq_lens=torch.tensor([7, 11], device="cuda"),
        ),
        seq_lens=torch.tensor([7, 11], device="cuda"),
        req_pool_indices=torch.tensor(POOL_INDICES, device="cuda"),
        sampling_info=sampling_info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        return_logprob=False,
    )
    return worker, batch


def _accepted(result):
    tokens = result.next_token_ids.view(BS, WIDTH)
    return [tokens[b, : result.accept_lens[b]].tolist() for b in range(BS)]


def _committed_rows(worker):
    return worker.state.hidden[POOL_INDICES, 0].long().tolist()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDFlyVerifyHostTree(CustomTestCase):
    def test_host_tree_only_when_the_verify_needs_one(self):
        """A grammar verify gets the drafted candidates as its host tree; a plain
        verify gets none."""
        for grammar in (True, False):
            with self.subTest(grammar=grammar):
                facts = SamplingFacts(all_greedy=True, any_greedy=True, grammar=grammar)
                worker, batch = _worker(_sampling_info(facts))
                seen = []

                def adjust(verify, logits_output, **kwargs):
                    seen.append(kwargs["host_tree"])
                    return logits_output.next_token_logits, verify.batch.sampling_info

                with patch.object(VerifyStep, "adjust", adjust):
                    worker._forward_decode(batch, on_publish=None)
                (host_tree,) = seen
                if grammar:
                    *_, draft_tokens = host_tree.resolve()
                    self.assertEqual(draft_tokens.tolist(), CANDIDATES)
                else:
                    self.assertIsNone(host_tree)

    def test_custom_processor_rows_and_first_row_cut(self):
        """A row-prefix processor accepts the whole block; without the
        declaration its request commits one token and row 0's state."""
        cases = [
            (_CountUp(), [2, 3, 4], 2),
            (_CountUpWithoutRowPrefix(), [2], 0),
        ]
        for processor, accept, committed_row in cases:
            with self.subTest(processor=type(processor).__name__):
                facts = SamplingFacts(
                    all_greedy=True, any_greedy=True, custom_logit_processor=True
                )
                worker, batch = _worker(_sampling_info(facts, processor))
                result = worker._forward_decode(batch, on_publish=None)
                self.assertEqual(_accepted(result), [accept, [2, 3, 4]])
                self.assertEqual(
                    result.next_draft_input.bonus_tokens.tolist(), [accept[-1], 4]
                )
                self.assertEqual(_committed_rows(worker), [committed_row, WIDTH + 2])


if __name__ == "__main__":
    unittest.main()
