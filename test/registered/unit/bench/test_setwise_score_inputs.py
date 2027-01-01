import runpy
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Tokenizer:
    all_special_ids = [0, 4]

    def get_vocab(self):
        return {"normal_2": 19, "anchor": 42, "pad": 0, "normal_1": 3, "eos": 4}


class TestSetwiseScoreInputs(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        cls.benchmark = runpy.run_path(
            str(root / "benchmark/prefill_only/bench_setwise_score.py")
        )

    def test_samples_only_content_tokens_with_one_anchor_per_candidate(self):
        content_ids = self.benchmark["_content_token_ids"](_Tokenizer(), 42)
        self.assertEqual(content_ids, [3, 19])
        query, (item,) = self.benchmark["_build_setwise_request"](
            query_tokens=8,
            item_tokens=4,
            anchor_id=42,
            n_candidates=3,
            content_token_ids=content_ids,
        )

        self.assertEqual(len(query), 8)
        self.assertEqual(len(item), 15)
        self.assertEqual(item[4::5], [42, 42, 42])
        self.assertEqual(item.count(42), 3)
        self.assertTrue((set(query) | (set(item) - {42})) <= set(content_ids))

    def test_anchor_only_candidates_need_no_content_vocabulary(self):
        self.assertEqual(
            self.benchmark["_build_setwise_request"](
                query_tokens=0,
                item_tokens=0,
                anchor_id=42,
                n_candidates=2,
                content_token_ids=[],
            ),
            ([], [[42, 42]]),
        )


if __name__ == "__main__":
    unittest.main()
