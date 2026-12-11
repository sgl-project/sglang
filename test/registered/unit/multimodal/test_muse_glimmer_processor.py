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
"""Unit tests for MuseGlimmer multimodal processor image boundary tokens."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.muse_glimmer_processing import (
    MuseGlimmerImageProcessor,
    MuseGlimmerProcessor,
)
from sglang.srt.environ import envs
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.muse_glimmer import (
    MuseGlimmerMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMuseGlimmerProcessor(CustomTestCase):
    def test_init_registers_image_boundary_tokens(self):
        """MuseGlimmerProcessor registers <|image_start|> and <|image_end|> token IDs."""
        token_ids = {
            "<|patch|>": 200092,
            "<|image_start|>": 200080,
            "<|image_end|>": 200081,
        }
        fake_tokenizer = SimpleNamespace(
            convert_tokens_to_ids=lambda tok: token_ids[tok]
        )
        fake_image_processor = MuseGlimmerImageProcessor()
        with mock.patch(
            "sglang.srt.configs.muse_glimmer_processing.ProcessorMixin.__init__",
            return_value=None,
        ):
            proc = MuseGlimmerProcessor(
                image_processor=fake_image_processor,
                tokenizer=fake_tokenizer,
            )

        self.assertEqual(proc.image_token, "<|patch|>")
        self.assertEqual(proc.image_start_token, "<|image_start|>")
        self.assertEqual(proc.image_end_token, "<|image_end|>")
        self.assertEqual(proc.image_token_id, 200092)
        self.assertEqual(proc.image_start_token_id, 200080)
        self.assertEqual(proc.image_end_token_id, 200081)

    def test_replace_image_token_wraps_with_boundary_tokens(self):
        """Each <|patch|> span is wrapped in <|image_start|> and <|image_end|>."""
        fake_proc = SimpleNamespace(
            image_processor=SimpleNamespace(merge_size=2),
            image_token="<|patch|>",
            image_start_token="<|image_start|>",
            image_end_token="<|image_end|>",
        )
        image_inputs = {"image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 6]])}

        self.assertEqual(
            MuseGlimmerProcessor.replace_image_token(fake_proc, image_inputs, 0),
            "<|image_start|>" + "<|patch|>" * 4 + "<|image_end|>",
        )
        self.assertEqual(
            MuseGlimmerProcessor.replace_image_token(fake_proc, image_inputs, 1),
            "<|image_start|>" + "<|patch|>" * 3 + "<|image_end|>",
        )

    def test_process_and_combine_preserves_boundary_tokens_and_original_text_ids(self):
        """SGLANG_MM_AVOID_RETOKENIZE keeps original text IDs and wraps each image span."""
        processor = object.__new__(MuseGlimmerMultimodalProcessor)
        processor._processor = SimpleNamespace(tokenizer=SimpleNamespace())
        processor._tokenizer = processor._processor.tokenizer
        processor.processor_fingerprint = "test-fingerprint"
        processor._feature_transport = SimpleNamespace(
            precompute_hashes_before_cpu_transfer=lambda items: None,
            prepare_mm_items_for_transport=lambda items: items,
        )
        processor.precompute_hash_before_cpu_transfer = False
        processor.image_token_id = 200092
        processor.image_start_token_id = 200080
        processor.image_end_token_id = 200081

        # Processor output whose text tokens drifted (99/88 instead of 10/20) to
        # verify the zero-drift rebuild ran rather than falling back to it.
        drifted_processor_ids = torch.tensor(
            [
                99,
                200080,
                200092,
                200092,
                200092,
                200092,
                200081,
                15,
                200080,
                200092,
                200092,
                200092,
                200081,
                88,
            ]
        )
        expected_ids = torch.tensor(
            [
                10,
                200080,
                200092,
                200092,
                200092,
                200092,
                200081,
                15,
                200080,
                200092,
                200092,
                200092,
                200081,
                20,
            ]
        )
        base_output = BaseMultiModalProcessorOutput(
            input_text="hello <|patch|> mid <|patch|> world",
            input_ids=[10, 200092, 15, 200092, 20],
            images=[object(), object()],
            audios=[],
            videos=[],
        )
        mm_tokens = MultimodalSpecialTokens(
            image_token="<|patch|>",
            image_token_id=200092,
        )

        with (
            envs.SGLANG_MM_AVOID_RETOKENIZE.override(True),
            mock.patch.object(
                processor,
                "_process_and_collect_mm_items",
                return_value=([], drifted_processor_ids, {}),
            ),
            mock.patch.object(
                processor,
                "resolve_image_token_counts",
                return_value=[4, 3],
            ),
            mock.patch.object(
                processor,
                "_expand_input_ids",
                wraps=processor._expand_input_ids,
            ) as expand_spy,
        ):
            _, out_ids, _ = processor.process_and_combine_mm_data(
                base_output, mm_tokens
            )

        expand_spy.assert_called_once_with([10, 200092, 15, 200092, 20], [4, 3], 200092)
        torch.testing.assert_close(out_ids, expected_ids)

    def test_expand_input_ids_rejects_mismatched_placeholder_count(self):
        """Mismatched placeholder and image counts raise ValueError instead of drifting."""
        processor = object.__new__(MuseGlimmerMultimodalProcessor)
        processor.image_start_token_id = 200080
        processor.image_end_token_id = 200081

        with self.assertRaisesRegex(ValueError, "image placeholder"):
            processor._expand_input_ids([10, 200092, 20], [4, 3], 200092)


if __name__ == "__main__":
    unittest.main()
