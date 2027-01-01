"""Batch tokenization configuration and text-only input validation."""

import unittest

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context, get_serving


class TestTokenizerBatchEncode(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(enable_tokenizer_batch_encode=True)
        )

    def test_batch_encode_enabled(self):
        self.assertTrue(get_serving().enable_tokenizer_batch_encode)

    def test_batch_encode_disabled(self):
        with get_serving().override(enable_tokenizer_batch_encode=False):
            self.assertFalse(get_serving().enable_tokenizer_batch_encode)

    def _validate(self, **inputs):
        batch = GenerateReqInput(**inputs)
        batch.normalize_batch_and_arguments()
        TokenizerManager._validate_batch_tokenization_constraints(
            batch.batch_size, batch
        )

    def test_multimodal_input_validation(self):
        # Routing falls back before the text-only batch validator runs.
        with self.assertRaisesRegex(ValueError, "multimodal"):
            self._validate(text=["test"], image_data=[["image"]])

    def test_pretokenized_input_validation(self):
        with self.assertRaisesRegex(ValueError, "pre-tokenized"):
            self._validate(input_ids=[[1, 2, 3]])

    def test_input_embeds_validation(self):
        with self.assertRaisesRegex(ValueError, "input_embeds"):
            self._validate(input_embeds=[[[0.1, 0.2]]])

    def test_valid_text_only_requests_pass_validation(self):
        self._validate(text=["first", "second", "third"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
