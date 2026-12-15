# Copyright 2026 SGLang Team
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
"""Beam decode graph inputs: loading a batch, and which batches replay."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.beam_search import beam_decode_cuda_graph_runner
from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    BeamGraphInputs,
    FixedWidthGraphConfig,
    FixedWidthSharedContextInput,
    TrieLevelsInput,
)
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.beam_search.shared_context_attention import (
    BeamAttentionBucket,
    BeamAttentionMetadata,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.environ import envs

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CONFIG = FixedWidthGraphConfig(beam_width=2, max_context_len=4, max_decode_len=3)


def _inputs(max_rows, *, trie_head=True) -> BeamGraphInputs:
    return BeamGraphInputs(
        trie_levels_input=(
            TrieLevelsInput(max_rows=max_rows, device="cpu") if trie_head else None
        ),
        shared_context_input=FixedWidthSharedContextInput(
            max_rows=max_rows, device="cpu", config=CONFIG
        ),
        logits_in_lm_head_dtype=False,
    )


def _metadata(prompt_lens, decode_lens, width=2) -> BeamAttentionMetadata:
    groups, steps = len(prompt_lens), max(decode_lens)
    return BeamAttentionMetadata(
        num_rows=groups * width,
        buckets=[
            BeamAttentionBucket(
                row_indices=torch.arange(groups * width, dtype=torch.int32)
                .view(groups, width)
                .flip(1),
                context_slots=100 + torch.arange(sum(prompt_lens), dtype=torch.int32),
                context_cu_seqlens=torch.tensor(
                    [0, *itertools.accumulate(prompt_lens)], dtype=torch.int32
                ),
                decode_slots=200
                + torch.arange(groups * width * steps, dtype=torch.int32).view(
                    groups, width * steps
                ),
                beam_width=width,
                decode_lens=torch.tensor(decode_lens, dtype=torch.int32),
            )
        ],
    )


class TestBeamGraphInputs(CustomTestCase):
    def test_loading_refreshes_every_tensor_the_graph_reads(self):
        for trie_head in (True, False):
            with self.subTest(trie_head=trie_head):
                inputs = _inputs(8, trie_head=trie_head)
                captured = inputs.prepare_capture_inputs(4)
                batch = BeamForwardInputs(
                    torch.tensor([1, 2, 1, 2]) if trie_head else None,
                    _metadata(prompt_lens=[1, 2], decode_lens=[1, 2]),
                )
                self.assertTrue(inputs.can_replay(batch, graph_size=4))
                inputs.load_replay_inputs(batch)

                if trie_head:
                    self.assertEqual(captured.trie_levels.tolist(), [1, 2, 1, 2])
                captured_bucket = captured.attention_metadata.buckets[0]
                batch_bucket = batch.attention_metadata.buckets[0]
                tensors = 0
                for field in msgspec.structs.fields(BeamAttentionBucket):
                    value = getattr(batch_bucket, field.name)
                    if not isinstance(value, torch.Tensor):
                        continue
                    tensors += 1
                    loaded = getattr(captured_bucket, field.name)[
                        tuple(map(slice, value.shape))
                    ]
                    self.assertEqual(loaded.tolist(), value.tolist(), field.name)
                self.assertEqual(tensors, 5)

    def test_only_a_batch_that_fits_the_graph_replays(self):
        inputs = _inputs(8)
        levels = torch.zeros(4, dtype=torch.int64)
        at_capacity = _metadata(
            prompt_lens=[CONFIG.max_context_len] * 2,
            decode_lens=[CONFIG.max_decode_len, 1],
        )
        self.assertTrue(
            inputs.can_replay(BeamForwardInputs(levels, at_capacity), graph_size=4)
        )

        two_widths = _metadata(prompt_lens=[1, 1], decode_lens=[1, 1])
        two_widths.buckets.append(two_widths.buckets[0])
        rejected = {
            "fewer rows than the graph": (
                levels,
                _metadata(prompt_lens=[1], decode_lens=[1]),
                4,
            ),
            "decode steps past the capacity": (
                levels,
                _metadata(
                    prompt_lens=[1, 1], decode_lens=[CONFIG.max_decode_len + 1, 1]
                ),
                4,
            ),
            "another beam width": (
                levels,
                _metadata(prompt_lens=[1], decode_lens=[1], width=4),
                4,
            ),
            "two widths in the batch": (levels, two_widths, 4),
        }
        for name, (trie_levels, metadata, graph_size) in rejected.items():
            with self.subTest(name):
                self.assertFalse(
                    inputs.can_replay(
                        BeamForwardInputs(trie_levels, metadata),
                        graph_size=graph_size,
                    )
                )


class TestFixedWidthSharedContextInput(CustomTestCase):
    def test_capacity_includes_the_prefill_token(self):
        runner = SimpleNamespace(
            device="cpu",
            lora_manager=None,
            model_config=SimpleNamespace(context_len=16),
        )
        trie = TrieOutputHeadConfig(
            tensor_path="", token_start=0, codebook_size=4, num_codebooks=3
        )
        # A bundled trie fixes the output length even if the server specifies six.
        for head, capacity, last_step in (
            (None, 6, 5),
            (trie, 6, 2),
            (None, None, None),
        ):
            with (
                self.subTest(trie=head is not None, capacity=capacity),
                patch.object(
                    beam_decode_cuda_graph_runner,
                    "get_beam_trie_config",
                    return_value=head,
                ),
                envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(2),
                envs.SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY.override(capacity),
            ):
                inputs = FixedWidthSharedContextInput.create(runner, max_rows=4)
                if last_step is None:
                    self.assertIsNone(inputs)
                    continue

                # One group at the limit determines whether both can replay.
                for step, fits in ((last_step, True), (last_step + 1, False)):
                    metadata = _metadata(prompt_lens=[1, 1], decode_lens=[1, step])
                    self.assertEqual(inputs.can_replay(metadata, graph_size=4), fits)

    def test_a_smaller_graph_captures_on_its_own_values(self):
        """A smaller graph reads the shared buffers at other offsets; what a larger
        graph's batch left there must not be captured."""
        shared_context_input = FixedWidthSharedContextInput(
            max_rows=8, device="cpu", config=CONFIG
        )
        shared_context_input.prepare_capture_inputs(8)
        shared_context_input.load_replay_inputs(
            _metadata(
                prompt_lens=[CONFIG.max_context_len] * 4,
                decode_lens=[CONFIG.max_decode_len] * 4,
            )
        )
        bucket = shared_context_input.prepare_capture_inputs(4).buckets[0]
        self.assertEqual(sorted(bucket.row_indices.flatten().tolist()), [0, 1, 2, 3])
        prompt_offsets = bucket.context_cu_seqlens.tolist()
        self.assertEqual(prompt_offsets[0], 0)
        self.assertEqual(prompt_offsets, sorted(prompt_offsets))
        self.assertLessEqual(prompt_offsets[-1], bucket.context_slots.numel())
        for decode_len in bucket.decode_lens.tolist():
            self.assertIn(decode_len, range(1, CONFIG.max_decode_len + 1))


if __name__ == "__main__":
    unittest.main()
