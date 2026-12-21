"""LogitsProcessor.compute_logprobs_at_positions unit tests."""

import unittest
from types import MethodType, SimpleNamespace

import torch

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.lora.layers import ParallelLMHeadWithLoRA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SEQ_LEN, VOCAB = 8, 5
POSITIONS = [2, 7]
TOKEN_IDS = [1, 3]


class TestPositionsReadWithoutInputIds(CustomTestCase):
    def test_same_rows_with_and_without_input_ids(self):
        """general_mm_embed_routine calls the language model with input_ids=None."""
        torch.manual_seed(0)
        hidden_states = torch.randn(SEQ_LEN, VOCAB)
        metadata = SimpleNamespace(
            extend_seq_lens_cpu=[SEQ_LEN],
            extend_token_ids_logprob=True,
            token_ids_logprobs=[TOKEN_IDS],
            extend_return_top_logprob=False,
            top_logprobs_nums=[0],
            extend_logprob_pruned_lens_cpu=None,
            mm_input_embeds=None,
        )
        processor = SimpleNamespace(
            _get_logits=lambda states, lm_head, metadata, **kwargs: states,
            input_logprob_processor=SimpleNamespace(
                enable_logprobs_chunk=True,
                logprobs_chunk_size=32,
                enable_fast_input_logprobs=False,
            ),
        )
        rows = torch.log_softmax(hidden_states[POSITIONS], dim=-1)[:, TOKEN_IDS]

        for input_ids in (torch.arange(SEQ_LEN), None):
            with self.subTest(input_ids=input_ids is not None):
                output = LogitsProcessor.compute_logprobs_at_positions(
                    processor,
                    input_ids,
                    hidden_states,
                    None,
                    metadata,
                    [torch.tensor(POSITIONS)],
                )
                self.assertTrue(
                    torch.equal(output.input_token_ids_logprobs_val[0], rows)
                )
                self.assertEqual(output.input_token_logprobs.shape, (len(POSITIONS),))

    def test_chunked_rows_match_full_scores_across_empty_and_split_requests(self):
        torch.manual_seed(1)
        hidden = torch.randn(4 * SEQ_LEN, VOCAB)
        anchors = [[0, 2, 3, 7], [], [1], [2, 2, 5]]
        metadata = SimpleNamespace(
            extend_seq_lens_cpu=[SEQ_LEN] * 4,
            extend_token_ids_logprob=True,
            token_ids_logprobs=[TOKEN_IDS, TOKEN_IDS, None, [4]],
            extend_return_top_logprob=True,
            top_logprobs_nums=[1, 2, 2, 0],
            mm_input_embeds=None,
        )
        sizes = []

        def get_logits(states, *args, use_logits_buffer):
            self.assertFalse(use_logits_buffer)
            sizes.append(len(states))
            return states

        for fast in (True, False):
            with self.subTest(fast=fast):
                sizes.clear()
                processor = SimpleNamespace(
                    _get_logits=get_logits,
                    input_logprob_processor=SimpleNamespace(
                        enable_logprobs_chunk=True,
                        logprobs_chunk_size=3,
                        enable_fast_input_logprobs=fast,
                    ),
                )
                output = LogitsProcessor.compute_logprobs_at_positions(
                    processor,
                    None,
                    hidden,
                    None,
                    metadata,
                    [torch.tensor(a, dtype=torch.long) for a in anchors],
                )
                self.assertEqual(sizes, [3, 3, 2])
                for i, positions in enumerate(anchors):
                    expected = torch.log_softmax(
                        hidden[i * SEQ_LEN :][positions], dim=-1
                    )
                    ids = metadata.token_ids_logprobs[i]
                    self.assertEqual(
                        output.input_token_ids_logprobs_idx[i],
                        [ids] * len(positions) if ids else [],
                    )
                    values = output.input_token_ids_logprobs_val[i]
                    if positions and ids:
                        torch.testing.assert_close(values, expected[:, ids])
                    else:
                        self.assertEqual(values, [])
                    top, idx = expected.topk(metadata.top_logprobs_nums[i])
                    self.assertEqual(output.input_top_logprobs_idx[i], idx.tolist())
                    if positions:
                        torch.testing.assert_close(
                            torch.tensor(output.input_top_logprobs_val[i]), top
                        )

    def test_lora_uses_matching_routing_for_each_lm_head_pass(self):
        chunk_size = 2048
        total = chunk_size + 1
        hidden = torch.randn(total, VOCAB)
        metadata = SimpleNamespace(
            extend_seq_lens_cpu=[total],
            extend_token_ids_logprob=True,
            token_ids_logprobs=[TOKEN_IDS],
            extend_return_top_logprob=False,
            mm_input_embeds=None,
        )
        # The pass selection under test, bound to a stand-in for the LoRA head.
        head = SimpleNamespace(
            lora_backend=SimpleNamespace(
                _lm_head_pass_idx=None,
                lm_head_batch_info=SimpleNamespace(
                    use_cuda_graph=False, expected_tokens=total
                ),
                lm_head_pass_batch_infos=[
                    SimpleNamespace(use_cuda_graph=False, expected_tokens=n)
                    for n in (chunk_size, 1)
                ],
            )
        )
        head.set_lm_head_pass = MethodType(
            ParallelLMHeadWithLoRA.set_lm_head_pass, head
        )
        head.reset_lm_head_pass = MethodType(
            ParallelLMHeadWithLoRA.reset_lm_head_pass, head
        )
        head._get_lm_head_batch_info = MethodType(
            ParallelLMHeadWithLoRA._get_lm_head_batch_info, head
        )
        passes = []

        def get_logits(states, lm_head, metadata, **kwargs):
            info = lm_head._get_lm_head_batch_info(len(states))
            passes.append(info.expected_tokens)
            return states

        for enabled in (True, False):
            with self.subTest(chunking=enabled):
                passes.clear()
                processor = SimpleNamespace(
                    _get_logits=get_logits,
                    input_logprob_processor=SimpleNamespace(
                        enable_logprobs_chunk=enabled,
                        logprobs_chunk_size=chunk_size,
                        enable_fast_input_logprobs=False,
                    ),
                )
                output = LogitsProcessor.compute_logprobs_at_positions(
                    processor, None, hidden, head, metadata, [torch.arange(total)]
                )
                self.assertEqual(passes, [chunk_size, 1] if enabled else [total])
                self.assertIsNone(head.lora_backend._lm_head_pass_idx)
                torch.testing.assert_close(
                    output.input_token_ids_logprobs_val[0],
                    torch.log_softmax(hidden, dim=-1)[:, TOKEN_IDS],
                )

    def test_empty_positions_skip_the_lm_head(self):
        """A chunk with no anchors skips the LM head and returns empty request lists."""
        torch.manual_seed(0)
        hidden_states = torch.randn(SEQ_LEN, VOCAB)
        processor = SimpleNamespace(
            _get_logits=lambda *_: self.fail("LM head must not run on zero positions")
        )
        for top in (False, True):
            with self.subTest(extend_return_top_logprob=top):
                metadata = SimpleNamespace(
                    extend_return_top_logprob=top,
                    extend_token_ids_logprob=True,
                    token_ids_logprobs=[TOKEN_IDS, TOKEN_IDS],
                    mm_input_embeds=None,
                )
                output = LogitsProcessor.compute_logprobs_at_positions(
                    processor,
                    torch.zeros(SEQ_LEN, dtype=torch.int64),
                    hidden_states,
                    None,
                    metadata,
                    [torch.tensor([], dtype=torch.int64)] * 2,
                )
                self.assertEqual(output.input_token_logprobs.shape, (0,))
                self.assertEqual(output.input_token_ids_logprobs_val, [[], []])
                rows = [[], []] if top else None
                self.assertEqual(output.input_top_logprobs_val, rows)
                self.assertEqual(output.input_top_logprobs_idx, rows)


if __name__ == "__main__":
    unittest.main()
