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

import torch

from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.lora.backend.triton_backend import TritonLoRABackend
from sglang.srt.lora.layers import BaseLayerWithLoRA, ParallelLMHeadWithLoRA
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.utils import LoRABatchInfo, get_lm_head_pruned_lens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestLMHeadPruning(CustomTestCase):
    def test_lora_segments_match_pruned_rows_per_request(self):
        """Equal total rows must not hide routing one request through another LoRA."""
        cases = (
            {
                "name": "without_logprobs",
                "extend_seq_lens": [4, 5, 6],
                "return_logprob": False,
                "logprob_start_lens": None,
            },
            {
                "name": "with_logprobs",
                "extend_seq_lens": [4, 5, 6],
                "return_logprob": True,
                "logprob_start_lens": [0, 5, 3],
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

    def test_pooled_prefill_routes_lm_head_by_pooled_position_counts(self):
        extend_seq_lens = [83, 110]
        total_tokens = sum(extend_seq_lens)
        pooled_positions = [torch.tensor([73]), torch.tensor([40, 108])]
        pooled_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(total_tokens, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor(extend_seq_lens),
            out_cache_loc=torch.arange(total_tokens),
            seq_lens_sum=total_tokens,
            is_prefill_only=True,
            return_logprob=True,
            extend_num_tokens=total_tokens,
            extend_seq_lens_cpu=extend_seq_lens,
            extend_logprob_start_lens_cpu=[0, 0],
            token_indices_to_pool=pooled_positions,
        )
        regular_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(total_tokens, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor(extend_seq_lens),
            out_cache_loc=torch.arange(total_tokens),
            seq_lens_sum=total_tokens,
            is_prefill_only=False,
            return_logprob=True,
            extend_num_tokens=total_tokens,
            extend_seq_lens_cpu=extend_seq_lens,
            extend_logprob_start_lens_cpu=[0, 0],
        )

        self.assertEqual(get_lm_head_pruned_lens(pooled_batch), [1, 2])
        self.assertEqual(get_lm_head_pruned_lens(regular_batch), [83, 110])

        backend = TritonLoRABackend(2, torch.device("cpu"))
        base_routing = LoRABatchInfo(
            use_cuda_graph=False,
            bs=2,
            num_segments=2,
            seg_indptr=torch.tensor([0, 83, total_tokens], dtype=torch.int32),
            weight_indices=torch.tensor([0, 1], dtype=torch.int32),
            lora_ranks=torch.tensor([0, 0], dtype=torch.int64),
            scalings=torch.zeros(2, dtype=torch.float32),
            max_len=110,
            seg_lens=torch.tensor(extend_seq_lens, dtype=torch.int32),
            expected_tokens=total_tokens,
        )
        backend.batch_info = base_routing
        backend.lm_head_batch_info, backend.lm_head_pass_batch_infos = (
            backend._prepare_lm_head_batch_info(pooled_batch, [0, 1], base_routing)
        )
        self.assertEqual(backend.lm_head_batch_info.expected_tokens, 3)
        self.assertEqual(backend.lm_head_batch_info.seg_lens.tolist(), [1, 2])
        backend.run_lora_a_sgemm = lambda x, _w, pruned_batch_info=None: x
        backend.run_lora_b_sgemm = lambda *, base_output=None, **_kw: base_output

        base_head = torch.nn.Linear(4, 16, bias=False)
        head = ParallelLMHeadWithLoRA.__new__(ParallelLMHeadWithLoRA)
        BaseLayerWithLoRA.__init__(head, base_head, backend)
        head.set_lora_info(torch.zeros(2, 1, 4), torch.zeros(2, 16, 1))
        head.output_offset = torch.tensor([0, 16])
        head.output_offset_cpu = head.output_offset
        head.lora_offsets = (0, 16)
        head.set_lora = True

        projection = SimpleNamespace(
            _get_logits=lambda hidden, lm_head, _meta: lm_head(hidden)
        )
        meta = SimpleNamespace(
            extend_seq_lens_cpu=extend_seq_lens,
            token_ids_logprobs=None,
            extend_return_top_logprob=False,
            extend_token_ids_logprob=False,
            mm_input_embeds=None,
        )
        output = LogitsProcessor.compute_logprobs_at_positions(
            projection,
            pooled_batch.input_ids,
            torch.randn(total_tokens, 4),
            head,
            meta,
            pooled_positions,
        )
        self.assertEqual(output.input_token_logprobs.shape, (3,))

        fake_manager = SimpleNamespace(
            attn_dp_enabled=False,
            lora_backend=SimpleNamespace(
                prefill_cuda_graph_max_bs=8,
                prefill_cuda_graph_max_tokens=1024,
            ),
        )
        self.assertFalse(
            LoRAManager.can_use_prefill_cuda_graph(fake_manager, pooled_batch)
        )
        self.assertTrue(
            LoRAManager.can_use_prefill_cuda_graph(fake_manager, regular_batch)
        )


if __name__ == "__main__":
    unittest.main()
