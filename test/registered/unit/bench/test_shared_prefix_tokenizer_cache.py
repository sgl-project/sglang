"""The shared-prefix dataset cache must respect the active tokenizer."""

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.benchmark.datasets.generated_shared_prefix import (
    get_gen_prefix_cache_path,
    sample_generated_shared_prefix_requests,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def make_tokenizer(prefix):
    vocabulary = {"[UNK]": 0, **{f"{prefix}{i}": i for i in range(1, 16)}}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


class TestSharedPrefixTokenizerCache(CustomTestCase):
    def test_slow_tokenizer_mixed_vocabulary_has_canonical_cache_key(self):
        class SlowTokenizer:
            def __init__(self, vocabulary):
                self.vocabulary = vocabulary

            def get_vocab(self):
                return self.vocabulary

        def cache_key(items):
            return get_gen_prefix_cache_path(
                42, 1, 2, 4, 3, 2, SlowTokenizer(dict(items))
            )

        vocabulary = [(b"\xff", 1), ("ff", 2)]
        self.assertEqual(cache_key(vocabulary), cache_key(reversed(vocabulary)))
        self.assertNotEqual(cache_key(vocabulary), cache_key([("ff", 1), (b"\xff", 2)]))
        self.assertNotEqual(cache_key([(b"ff", 1)]), cache_key([("ff", 1)]))

    def test_distinct_tokenizers_do_not_share_cached_prompts(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        tokenizer_a = make_tokenizer("a")
        tokenizer_b = make_tokenizer("b")
        self.assertIs(type(tokenizer_a), type(tokenizer_b))
        self.assertEqual(tokenizer_a.vocab_size, tokenizer_b.vocab_size)

        def generate(home, tokenizer):
            random.seed(42)
            np.random.seed(42)
            with patch.object(Path, "home", return_value=home):
                return sample_generated_shared_prefix_requests(
                    num_groups=1,
                    prompts_per_group=2,
                    system_prompt_len=4,
                    question_len=3,
                    output_len=2,
                    range_ratio=1.0,
                    tokenizer=tokenizer,
                    seed=42,
                    ordered=True,
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = generate(root / "shared", tokenizer_a)
            reused = generate(root / "shared", tokenizer_b)
            clean = generate(root / "fresh", tokenizer_b)
            self.assertNotEqual(first, clean)
            self.assertEqual(reused, clean)
            self.assertEqual(generate(root / "shared", tokenizer_b), clean)


if __name__ == "__main__":
    unittest.main()
