import unittest
from types import SimpleNamespace

from sglang.benchmark.goodput import calculate_goodput


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i for i, _ in enumerate(text.split())]


class TestCalculateGoodput(unittest.TestCase):
    def test_reported_output_len_is_used(self):
        out = SimpleNamespace(
            success=True,
            ttft=0.10,
            latency=0.18,
            output_len=3,
            output_len_reported=True,
            generated_text="one two three",
        )
        metrics = calculate_goodput([out], {"tpot": 10.0}, dur_s=1.0)
        self.assertEqual(metrics.slo_attainment, 0.0)
        self.assertEqual(metrics.slo_attainment_by_metric["tpot"], 0.0)

    def test_unreported_output_len_uses_retokenized_length(self):
        # Requested cap is 100, but only 3 tokens were generated at 100/140/180 ms
        # => effective TPOT is (180 - 100) / (3 - 1) = 40 ms > 10 ms SLO.
        out = SimpleNamespace(
            success=True,
            ttft=0.10,
            latency=0.18,
            output_len=100,
            output_len_reported=False,
            generated_text="one two three",
        )
        metrics = calculate_goodput(
            [out], {"tpot": 10.0}, dur_s=1.0, tokenizer=_FakeTokenizer()
        )
        self.assertEqual(metrics.slo_attainment, 0.0)
        self.assertEqual(metrics.slo_attainment_by_metric["tpot"], 0.0)

    def test_unreported_output_len_without_tokenizer_does_not_pass_tpot(self):
        out = SimpleNamespace(
            success=True,
            ttft=0.10,
            latency=0.18,
            output_len=100,
            output_len_reported=False,
            generated_text="one two three",
        )
        metrics = calculate_goodput([out], {"tpot": 10.0}, dur_s=1.0)
        self.assertEqual(metrics.slo_attainment, 0.0)
        self.assertEqual(metrics.slo_attainment_by_metric["tpot"], 0.0)

    def test_unreported_empty_text_does_not_pass_tpot(self):
        out = SimpleNamespace(
            success=True,
            ttft=0.10,
            latency=0.18,
            output_len=100,
            output_len_reported=False,
            generated_text="",
        )
        metrics = calculate_goodput(
            [out], {"tpot": 10.0, "e2el": 500.0}, dur_s=1.0, tokenizer=_FakeTokenizer()
        )
        self.assertEqual(metrics.slo_attainment, 0.0)
        self.assertEqual(metrics.slo_attainment_by_metric["tpot"], 0.0)
        self.assertEqual(metrics.slo_attainment_by_metric["e2el"], 1.0)


if __name__ == "__main__":
    unittest.main()
