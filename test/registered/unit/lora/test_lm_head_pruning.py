# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Keep LoRA lm_head segmentation aligned with logits-state pruning."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.lora.utils import get_lm_head_pruned_lens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLMHeadPruning(CustomTestCase):
    def test_lora_segments_match_pruned_rows_per_request(self):
        """Equal total rows must not hide routing one request through another LoRA."""
        cases = (
            {
                "name": "without_logprobs",
                "is_prefill_only": False,
                "extend_seq_lens": [4, 5, 6],
                "return_logprob": False,
                "logprob_start_lens": None,
            },
            {
                "name": "with_logprobs",
                "is_prefill_only": False,
                "extend_seq_lens": [4, 5, 6],
                "return_logprob": True,
                "logprob_start_lens": [0, 5, 3],
            },
            {
                "name": "prefill_only_without_selected_positions",
                "is_prefill_only": True,
                "extend_seq_lens": [4, 5, 6],
                "return_logprob": True,
                "logprob_start_lens": [3, 4, 5],
            },
        )

        for case in cases:
            with self.subTest(case=case["name"]):
                extend_seq_lens = case["extend_seq_lens"]
                sequence_ids = torch.repeat_interleave(
                    torch.arange(len(extend_seq_lens)),
                    torch.tensor(extend_seq_lens),
                )
                hidden_states = sequence_ids[:, None].expand(-1, 4).float()
                metadata = LogitsMetadata(
                    forward_mode=ForwardMode.EXTEND,
                    extend_return_logprob=case["return_logprob"],
                    extend_seq_lens=torch.tensor(extend_seq_lens),
                    extend_seq_lens_cpu=extend_seq_lens,
                    extend_logprob_start_lens_cpu=case["logprob_start_lens"],
                )
                pruned_states = LogitsProcessor._get_pruned_states(
                    None, hidden_states, None, None, metadata
                )[0]
                actual_lens = torch.bincount(
                    pruned_states[:, 0].long(), minlength=len(extend_seq_lens)
                ).tolist()

                forward_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=len(extend_seq_lens),
                    is_prefill_only=case["is_prefill_only"],
                    token_indices_to_pool=None,
                    multi_item_delimiter_indices=None,
                    return_logprob=case["return_logprob"],
                    extend_seq_lens_cpu=extend_seq_lens,
                    extend_logprob_start_lens_cpu=case["logprob_start_lens"],
                )
                self.assertEqual(
                    get_lm_head_pruned_lens(forward_batch),
                    actual_lens,
                    "LoRA lm_head segment lengths must match the exact per-request "
                    "rows forwarded by logits pruning",
                )

    def test_position_scoring_matches_rows_sent_to_the_head(self):
        lengths = [4, 5]
        sequence_ids = torch.repeat_interleave(torch.arange(2), torch.tensor(lengths))
        hidden_states = sequence_ids[:, None].expand(-1, 4).float()
        input_ids = torch.arange(sum(lengths))
        processor = LogitsProcessor.__new__(LogitsProcessor)
        torch.nn.Module.__init__(processor)
        processor.expected_aux_hidden_states = None
        processor.sharded_verify = False
        processor.input_logprob_processor = SimpleNamespace(
            enable_logprobs_chunk=False,
            enable_fast_input_logprobs=False,
        )

        setwise = [torch.tensor([1, 3]), torch.tensor([2])]
        delimiters = [torch.tensor([2]), torch.tensor([1, 3])]
        cases = (
            ("setwise", setwise, None),
            ("multi_item", None, delimiters),
            ("setwise_takes_precedence", setwise, delimiters),
        )
        for case, anchors, boundaries in cases:
            with self.subTest(case=case):
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=len(lengths),
                    input_ids=input_ids,
                    req_pool_indices=torch.arange(len(lengths)),
                    seq_lens=torch.tensor(lengths),
                    out_cache_loc=input_ids,
                    seq_lens_sum=sum(lengths),
                    return_logprob=True,
                    is_prefill_only=True,
                    top_logprobs_nums=[0, 0],
                    token_ids_logprobs=[None, None],
                    extend_seq_lens_cpu=lengths,
                    extend_logprob_start_lens_cpu=[0, 0],
                    token_indices_to_pool=anchors,
                    multi_item_delimiter_indices=boundaries,
                )
                with patch.object(
                    processor,
                    "_get_logits",
                    side_effect=lambda rows, *_, **kwargs: rows,
                ) as project:
                    processor(input_ids, hidden_states, None, batch)
                project.assert_called_once()
                rows = project.call_args.args[0]
                actual_lens = torch.bincount(rows[:, 0].long(), minlength=2).tolist()
                self.assertEqual(get_lm_head_pruned_lens(batch), actual_lens)

    def test_lora_manager_rejects_prefill_cuda_graph_for_pooled_prefill(self):
        from sglang.srt.lora.lora_manager import LoRAManager

        manager = SimpleNamespace(
            attn_dp_enabled=False,
            lora_backend=SimpleNamespace(
                prefill_cuda_graph_max_bs=8,
                prefill_cuda_graph_max_tokens=128,
            ),
        )
        base_kwargs = dict(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(4),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            out_cache_loc=torch.arange(4),
            seq_lens_sum=4,
            extend_num_tokens=4,
        )
        self.assertFalse(
            LoRAManager.can_use_prefill_cuda_graph(
                manager,
                ForwardBatch(
                    token_indices_to_pool=[torch.tensor([1, 3])], **base_kwargs
                ),
            )
        )
        self.assertTrue(
            LoRAManager.can_use_prefill_cuda_graph(
                manager,
                ForwardBatch(token_indices_to_pool=None, **base_kwargs),
            )
        )


if __name__ == "__main__":
    unittest.main()
