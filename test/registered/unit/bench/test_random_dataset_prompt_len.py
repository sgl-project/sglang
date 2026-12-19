"""Check prompt accounting for the text and token-ID benchmark requests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from sglang.benchmark.datasets.random import sample_random_requests
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRandomDatasetPromptLen(CustomTestCase):
    def test_counts_special_tokens_in_the_text_payload(self):
        vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}
        vocab.update({f"w{i}": i for i in range(3, 32)})
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="[UNK]",
            cls_token="[CLS]",
            sep_token="[SEP]",
        )
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "sharegpt.json"
            dataset_path.write_text(
                json.dumps(
                    [
                        {"conversations": [{"value": "w3 w4 w5 w6"}, {"value": "w7"}]},
                        {"conversations": [{"value": "w5 w6 w7 w8"}, {"value": "w9"}]},
                    ]
                ),
                encoding="utf-8",
            )
            for src, expected_rows in (("", 3), (str(dataset_path), 2)):
                for return_text in (True, False):
                    with self.subTest(return_text=return_text, random_sample=bool(src)):
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            rows = sample_random_requests(
                                input_len=8,
                                output_len=2,
                                num_prompts=3,
                                range_ratio=1,
                                tokenizer=tokenizer,
                                dataset_path=src,
                                random_sample=bool(src),
                                return_text=return_text,
                            )
                        lengths = [
                            len(tokenizer.encode(row.prompt))
                            if return_text
                            else len(row.prompt)
                            for row in rows
                        ]
                        self.assertEqual(lengths, [8] * expected_rows)
                        self.assertEqual([row.prompt_len for row in rows], lengths)
                        self.assertIn(
                            f"#Input tokens: {8 * expected_rows}", output.getvalue()
                        )
                        self.assertIn(
                            f"#Output tokens: {2 * expected_rows}", output.getvalue()
                        )


if __name__ == "__main__":
    unittest.main()
