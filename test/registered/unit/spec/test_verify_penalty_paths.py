"""VerifyStep.adjust tree penalty counts and multi-stage decode-order parity."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.custom_logit_processor import (
    UNCOMMITTED_OUTPUT_IDS_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.penalties import PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import (
    build_penalty_rows,
    dense_logit_bias_rows,
    make_sampling_req,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

VOCAB_SIZE = 16


def _step(num_reqs):
    reqs = [make_sampling_req(frequency_penalty=1.0) for _ in range(num_reqs)]
    pool = PenaltyStatePool(VOCAB_SIZE, "cpu")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return build_penalty_rows(reqs, pool)


def _sampling_info(bs, *, facts=None, **overrides):
    return SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.ones(bs, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        facts=facts or SamplingFacts(all_greedy=True, any_greedy=True),
        vocab_size=VOCAB_SIZE,
        device="cpu",
        **overrides,
    )


def _row_counts(logits, tokens):
    """Each row's count of `tokens`, read back from a frequency penalty of 1."""
    return (-logits[:, tokens]).round().long().tolist()


def _tree_input(draft_tokens, next_child, next_sibling):
    return SimpleNamespace(
        draft_token_num=draft_tokens.shape[1],
        draft_token=draft_tokens.reshape(-1),
        positions=None,
        retrieve_next_token=next_child,
        retrieve_next_sibling=next_sibling,
        custom_mask=None,
    )


def _adjust(batch, verify_input, logits_output, host_tree=None):
    rows = VerifyRows.tree(verify_input, full_mask=False)
    VerifyStep(batch=batch, rows=rows, watermark=None).adjust(
        logits_output, host_tree=host_tree, barrier=None
    )


class TestVerifyPenaltyPaths(CustomTestCase):
    def test_adjust_feeds_the_draft_tree(self):
        # Root 0 has children 1 and 2; node 3 is a child of 1.
        verify_input = _tree_input(
            torch.tensor([[9, 5, 6, 5]]),
            next_child=torch.tensor([[1, 3, -1, -1]]),
            next_sibling=torch.tensor([[-1, 2, -1, -1]]),
        )
        batch = SimpleNamespace(
            device="cpu",
            sampling_info=_sampling_info(
                1,
                penalties=_step(1),
                facts=SamplingFacts(all_greedy=True, any_greedy=True, penalties=True),
            ),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits_output = LogitsProcessorOutput(
            next_token_logits=torch.zeros(4, VOCAB_SIZE)
        )
        _adjust(batch, verify_input, logits_output)

        self.assertEqual(
            _row_counts(logits_output.next_token_logits, [5, 6, 9]),
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]],
        )

    def test_adjust_in_decoding_order_per_request_tree(self):
        bs, width = 2, 3
        verify_tokens = torch.tensor([[9, 5, 5], [9, 6, 5]])
        next_child = torch.tensor([[1, 2, -1]] * bs)
        next_sibling = torch.full((bs, width), -1)
        banned = torch.zeros(bs * width, VOCAB_SIZE, dtype=torch.bool)
        banned[:width, 4] = banned[width:, 6] = True
        grammar_mask = SimpleNamespace(
            apply=lambda t: t.masked_fill_(banned, float("-inf"))
        )
        generator = torch.Generator().manual_seed(0)
        logit_bias = torch.randn(bs, VOCAB_SIZE, generator=generator)
        info = _sampling_info(
            bs,
            penalties=_step(bs),
            logit_bias=dense_logit_bias_rows(logit_bias),
        )
        logits = (torch.randn(bs * width, VOCAB_SIZE, generator=generator) * 4).to(
            torch.bfloat16
        )

        verify_input = _tree_input(verify_tokens, next_child, next_sibling)
        expected = logits.clone()
        info.penalties.apply_verify(
            expected, VerifyRows.tree(verify_input, full_mask=False)
        )
        expected.masked_fill_(banned, float("-inf"))
        expected.view(bs, width, VOCAB_SIZE).add_(logit_bias[:, None, :])

        class _Record(CustomLogitProcessor):
            supports_uncommitted_output_ids = True

            def __call__(self, logits, custom_params):
                seen.append((logits.clone(), custom_params))
                return logits

        seen = []
        info = msgspec.structs.replace(
            info,
            facts=SamplingFacts(
                all_greedy=True,
                any_greedy=True,
                grammar=True,
                custom_logit_processor=True,
            ),
            custom_params=[{"req": 0}, {"req": 1}],
            custom_logit_processors=[
                ProcessorRows(
                    processor=_Record(), rows_host=[1], rows=torch.tensor([1])
                )
            ],
        )
        batch = SimpleNamespace(
            device="cpu",
            reqs=[make_sampling_req() for _ in range(bs)],
            sampling_info=info,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits_output = LogitsProcessorOutput(next_token_logits=logits)
        host_tree = HostVerifyTree.from_host(next_child, next_sibling, verify_tokens)
        with patch(
            "sglang.srt.sampling.sampling_pipeline.build_verify_grammar_mask",
            return_value=grammar_mask,
        ):
            _adjust(batch, verify_input, logits_output, host_tree=host_tree)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0][0], expected[width:]))
        self.assertEqual(
            seen[0][1],
            [
                {"req": 1, UNCOMMITTED_OUTPUT_IDS_KEY: prefix}
                for prefix in ([], [6], [6, 5])
            ],
        )

    def test_chain_penalty_matches_generic_tree_path(self):
        """The chain fast path (topk=1) reproduces the generic tree walk bit-for-bit."""
        bs, width = 2, 3
        # 0 -> 1 -> 2 per request; the repeated token makes later rows count it.
        verify_tokens = torch.tensor([[9, 5, 5], [9, 6, 5]])
        next_child = torch.tensor([[1, 2, -1]] * bs)
        next_sibling = torch.full((bs, width), -1)
        verify_input = _tree_input(verify_tokens, next_child, next_sibling)

        step = _step(bs)
        tables = step.pool.live_tables()
        params = step._params(tables).gather(step.penalty_indices)
        generator = torch.Generator().manual_seed(0)
        for base in (
            torch.randn(bs * width, VOCAB_SIZE, generator=generator),
            torch.zeros(bs * width, VOCAB_SIZE),
        ):
            generic = base.clone()
            step._apply_verify_torch(
                generic, VerifyRows.tree(verify_input, full_mask=False), tables, params
            )
            chain = base.clone()
            step._apply_verify_chain(
                chain,
                VerifyRows.tree(verify_input, full_mask=False, is_chain=True),
                tables,
                params,
            )
            self.assertTrue(torch.equal(generic, chain))
        # Row 1 adds node 1; row 2 adds nodes 1 and 2. The root (9) is the
        # last accepted token, already counted in the request history, so it
        # is never added again. The second request holds token 6 in node 1,
        # so token 5 only reaches its third row.
        self.assertEqual(
            _row_counts(generic, [5, 9]),
            [[0, 0], [1, 0], [2, 0], [0, 0], [0, 0], [1, 0]],
        )


if __name__ == "__main__":
    unittest.main()
