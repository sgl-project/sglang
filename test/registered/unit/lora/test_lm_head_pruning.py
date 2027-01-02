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

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.lora.backend.lmhead_mixing import LoRABackendLmHeadMixing
from sglang.srt.lora.backend.torch_backend import TorchNativeLoRABackend
from sglang.srt.lora.utils import get_lm_head_pruned_lens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLMHeadPruning(CustomTestCase):
    def test_lm_head_passes_follow_chunk_size(self):
        backend = LoRABackendLmHeadMixing()
        for size, expected in (
            (0, None),
            (4, None),
            (3, [([1, 2], [2, 1]), ([2], [1])]),
        ):
            with self.subTest(size=size), envs.SGLANG_LOGPROB_CHUNK_SIZE.override(size):
                self.assertEqual(
                    backend._get_lm_head_pass_segments([1, 2], [2, 2]), expected
                )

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
            logprobs_chunk_size=0,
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


class TestTorchNativeLMHeadPruning(CustomTestCase):
    def test_pruned_and_chunked_logits_use_each_rows_adapter(self):
        """Pruned lm_head rows must use their request's adapter, not prefill row routing."""

        def pageable(factory):
            def allocate(*args, **kwargs):
                kwargs.pop("pin_memory", None)
                return factory(*args, **kwargs)

            return allocate

        # Isolate the host allocator only; routing, pruning, and GEMMs remain real.
        # CPU-only runners cannot allocate accelerator-pinned memory.
        with (
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
            patch.object(torch, "tensor", pageable(torch.tensor)),
            patch.object(torch, "zeros", pageable(torch.zeros)),
            torch.no_grad(),
        ):
            self._check_pruned_logits()

    def _check_pruned_logits(self):
        lengths = [4, 2, 5, 6, 3]
        adapters = [1, 1, 0, 2, 1]
        ranks = [0, 2, 1]
        scalings = [0.0, 0.5, 2.0]
        seq_lens = torch.tensor(lengths, dtype=torch.int32)
        backend = TorchNativeLoRABackend(max_device_loras=3, device=torch.device("cpu"))
        generator = torch.Generator().manual_seed(7)
        hidden = torch.randn(sum(lengths), 4, generator=generator)
        a = torch.randn(3, 2, 4, generator=generator)
        b = torch.randn(3, 6, 2, generator=generator)
        weight = torch.randn(6, 4, generator=generator)
        offsets = torch.tensor([0, 6], dtype=torch.int32)

        def project(rows, info=None):
            low_rank = backend.run_lora_a_sgemm(rows, a, pruned_batch_info=info)
            return backend.run_lora_b_sgemm(
                low_rank,
                b,
                offsets,
                base_output=rows @ weight.T,
                pruned_batch_info=info,
            )

        def reference(rows, slot):
            logits = rows @ weight.T
            rank = ranks[slot]
            if rank:
                logits += (rows @ a[slot, :rank].T @ b[slot, :, :rank].T) * scalings[
                    slot
                ]
            return logits

        def forward_batch(mode, starts=None):
            tokens = sum(lengths) if mode == ForwardMode.EXTEND else len(lengths)
            return ForwardBatch(
                forward_mode=mode,
                batch_size=len(lengths),
                input_ids=torch.arange(tokens),
                req_pool_indices=torch.arange(len(lengths)),
                seq_lens=seq_lens,
                out_cache_loc=torch.arange(tokens),
                seq_lens_sum=sum(lengths),
                return_logprob=starts is not None,
                extend_seq_lens=seq_lens,
                extend_seq_lens_cpu=lengths,
                extend_logprob_start_lens_cpu=starts,
            )

        for return_logprob, chunk_size in ((False, 0), (True, 0), (True, 3)):
            with (
                self.subTest(return_logprob=return_logprob, chunk_size=chunk_size),
                envs.SGLANG_LOGPROB_CHUNK_SIZE.override(chunk_size),
            ):
                starts = [0, 1, 5, 3, 2] if return_logprob else None
                batch = forward_batch(ForwardMode.EXTEND, starts)
                backend.prepare_lora_batch(
                    batch, adapters, ranks, scalings, use_cuda_graph=False
                )
                full_info = backend.batch_info
                full_lengths = full_info.seg_lens_cpu.clone()
                full_adapters = full_info.weight_indices_cpu.clone()
                metadata = LogitsMetadata(
                    forward_mode=ForwardMode.EXTEND,
                    extend_return_logprob=return_logprob,
                    extend_seq_lens=seq_lens,
                    extend_seq_lens_cpu=lengths,
                    extend_logprob_start_lens_cpu=starts,
                )
                pruned = LogitsProcessor._get_pruned_states(
                    None, hidden, None, None, metadata
                )[0]
                expected_rows = []
                expected_logits = []
                row_start = 0
                for i, (length, slot) in enumerate(zip(lengths, adapters)):
                    start = (
                        min(starts[i], length - 1) if starts is not None else length - 1
                    )
                    rows = hidden[row_start + start : row_start + length]
                    row_start += length
                    expected_rows.append(rows)
                    expected_logits.append(reference(rows, slot))
                torch.testing.assert_close(pruned, torch.cat(expected_rows))
                expected = torch.cat(expected_logits)

                torch.testing.assert_close(
                    project(pruned, backend.lm_head_batch_info), expected
                )
                if chunk_size:
                    chunks = pruned.split(chunk_size)
                    passes = backend.lm_head_pass_batch_infos
                    self.assertEqual(len(passes), len(chunks))
                    torch.testing.assert_close(
                        torch.cat(
                            [project(rows, info) for rows, info in zip(chunks, passes)]
                        ),
                        expected,
                    )
                else:
                    self.assertIsNone(backend.lm_head_pass_batch_infos)
                self.assertIs(backend.batch_info, full_info)
                torch.testing.assert_close(full_info.seg_lens_cpu, full_lengths)
                torch.testing.assert_close(full_info.weight_indices_cpu, full_adapters)

        backend.prepare_lora_batch(
            forward_batch(ForwardMode.DECODE),
            adapters,
            ranks,
            scalings,
            use_cuda_graph=False,
        )
        self.assertIsNone(backend.lm_head_batch_info)
        self.assertIsNone(backend.lm_head_pass_batch_infos)
        decode_rows = hidden[: len(adapters)]
        torch.testing.assert_close(
            project(decode_rows),
            torch.cat(
                [reference(row[None], slot) for row, slot in zip(decode_rows, adapters)]
            ),
        )


if __name__ == "__main__":
    unittest.main()
