import json
import tempfile
import unittest

from sglang.srt.tokenizer.tiktoken_tokenizer import EOS, PAD, SEP, TiktokenTokenizer
from sglang.srt.utils.patch_tokenizer import decode_without_hf_kwargs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestTiktokenTokenizer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        vocab = {
            "regular_tokens": [{"bytes": [i], "token": i} for i in range(256)],
            "special_tokens": [
                {"bytes": list(text.encode()), "token": 256 + i}
                for i, text in enumerate([PAD, SEP, EOS, "<|control1|>"])
            ],
            "word_split": "V1",
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as f:
            json.dump(vocab, f)
            f.flush()
            cls.tokenizer = TiktokenTokenizer(f.name)
        cls.text = f"A{PAD}B{EOS}C"
        cls.ids = cls.tokenizer.encode(cls.text)

    def test_decode_filters_ids_not_text(self):
        self.assertEqual(self.tokenizer.decode(self.ids), self.text)
        self.assertEqual(
            self.tokenizer.decode(self.ids, skip_special_tokens=False), self.text
        )
        self.assertEqual(
            self.tokenizer.decode(self.ids, skip_special_tokens=True), "ABC"
        )
        # Ordinary byte tokens can spell the same text as a special token.
        self.assertEqual(
            self.tokenizer.decode(list(EOS.encode()), skip_special_tokens=True), EOS
        )

    def test_batch_decode(self):
        batch = [self.ids, self.tokenizer.encode(SEP + "<|control1|>"), []]
        unfiltered = [self.text, SEP + "<|control1|>", ""]
        self.assertEqual(self.tokenizer.batch_decode(batch), unfiltered)
        self.assertEqual(
            self.tokenizer.batch_decode(batch, skip_special_tokens=False), unfiltered
        )
        self.assertEqual(
            self.tokenizer.batch_decode(batch, skip_special_tokens=True),
            ["ABC", "", ""],
        )
        self.assertEqual(
            self.tokenizer.batch_decode(self.ids, skip_special_tokens=True),
            ["A", "", "B", "", "C"],
        )

    def test_slow_detokenizer(self):
        self.assertEqual(
            decode_without_hf_kwargs(self.tokenizer, self.ids, True), "ABC"
        )
        self.assertEqual(
            decode_without_hf_kwargs(self.tokenizer, self.ids, False), self.text
        )


if __name__ == "__main__":
    unittest.main()
