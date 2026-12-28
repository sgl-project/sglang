"""Unit tests for bare-tekken checkpoint tokenizer routing — no server, no model loading."""

import os
import shutil
import tempfile
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

from sglang.srt.hf_transformers.mistral_utils import is_bare_tekken_checkpoint
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.utils.patch_tokenizer import decode_without_hf_kwargs

TEKKEN_REPO = "mistralai/Leanstral-1.5-119B-A6B"
PROMPT = "The capital of France is"
# Reference ids from mistral-common, which owns the tekken id space
# (1000 special-token slots precede the BPE vocab).
EXPECTED_IDS = [1784, 8961, 1307, 5498, 1395]


class TestBareTekkenDetection(CustomTestCase):
    def test_detects_bare_tekken_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(is_bare_tekken_checkpoint(d))
            with open(os.path.join(d, "tekken.json"), "w") as f:
                f.write("{}")
            self.assertTrue(is_bare_tekken_checkpoint(d))
            with open(os.path.join(d, "tokenizer.json"), "w") as f:
                f.write("{}")
            self.assertFalse(is_bare_tekken_checkpoint(d))


class TestTekkenRouting(CustomTestCase):
    def test_get_tokenizer_matches_mistral_common(self):
        from huggingface_hub import hf_hub_download
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        tekken = hf_hub_download(TEKKEN_REPO, "tekken.json")
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(tekken, os.path.join(d, "tekken.json"))
            tokenizer = get_tokenizer(d)
            ids = tokenizer.encode(PROMPT, add_special_tokens=False)
            self.assertEqual(ids, EXPECTED_IDS)

            # Verify fast Tekken decode matches reference Tekkenizer across ordinary
            # BPE spans, split multi-byte UTF-8 sequences, and special-token boundaries.
            self.assertTrue(callable(getattr(tokenizer, "_sglang_fast_decode", None)))
            tek = tokenizer.tokenizer.instruct_tokenizer.tokenizer
            utf8_ids = tokenizer.encode("Hello 🚀中文 world!", add_special_tokens=False)
            # Confirm we exercise at least one multi-token UTF-8 character boundary.
            self.assertTrue(
                any(
                    "\ufffd"
                    in tek.decode([tid], special_token_policy=SpecialTokenPolicy.IGNORE)
                    for tid in utf8_ids
                )
            )
            mixed_ids = [tek.bos_id, *utf8_ids, tek.eos_id]
            for skip_special_tokens in (True, False):
                policy = (
                    SpecialTokenPolicy.IGNORE
                    if skip_special_tokens
                    else SpecialTokenPolicy.KEEP
                )
                for seq in (utf8_ids, mixed_ids):
                    for k in range(len(seq) + 1):
                        prefix = seq[:k]
                        self.assertEqual(
                            decode_without_hf_kwargs(
                                tokenizer, prefix, skip_special_tokens
                            ),
                            tek.decode(prefix, special_token_policy=policy),
                        )
                    for i in range(len(seq)):
                        for j in range(i + 1, min(i + 4, len(seq) + 1)):
                            span = seq[i:j]
                            self.assertEqual(
                                decode_without_hf_kwargs(
                                    tokenizer, span, skip_special_tokens
                                ),
                                tek.decode(span, special_token_policy=policy),
                            )


if __name__ == "__main__":
    unittest.main()
