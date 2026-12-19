import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.simple_eval_mmmu_vlm import _parse_multi_choice_response
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestParseMultiChoiceResponse(CustomTestCase):
    def parse(self, response, options):
        index2ans = {chr(ord("A") + i): opt for i, opt in enumerate(options)}
        return _parse_multi_choice_response(response, list(index2ans), index2ans)

    def test_word_after_answer_is_not_a_choice(self):
        options = ["$6", "$7", "$8", "$9"]
        self.assertEqual(
            self.parse("Answer: Based on the image, I choose A", options), "A"
        )
        self.assertEqual(self.parse("Answer: Choice A", options), "A")
        # No answer stated: falls back to the first choice, not B/C.
        self.assertEqual(
            self.parse("Answer: Based on the image, I cannot tell.", options), "A"
        )
        self.assertEqual(
            self.parse("Answer: Cannot determine from the image.", options), "A"
        )

    def test_option_text_after_answer(self):
        options = [
            "Cultural",
            "Biological",
            "Chemical",
            "Organic",
            "Don't know and don't want to guess",
        ]
        self.assertEqual(self.parse("Answer: Cultural", options), "A")
        self.assertEqual(self.parse("Answer: Organic", options), "D")

    def test_letter_formats_still_parse(self):
        options = ["$6", "$7", "$8", "$9"]
        self.assertEqual(self.parse("Answer: D", options), "D")
        self.assertEqual(self.parse("Answer: (D)", options), "D")
        self.assertEqual(self.parse("**Answer:** D", options), "D")
        self.assertEqual(self.parse("Answer: B)Because it is cheaper", options), "B")
        self.assertEqual(
            self.parse("Not (A).\nAnswer:\n**B**", options),
            "B",
        )
        # A later quoted non-answer must not override a valid answer.
        self.assertEqual(
            self.parse('Answer: B\nThe prompt said "Answer: Based on ..."', options),
            "B",
        )

    def test_options_differing_only_in_case(self):
        options = ["XAXA", "XAXa", "XaXa", "xaxa"]
        self.assertEqual(self.parse("Answer: XAXa", options), "B")
        self.assertEqual(self.parse("Answer: XaXa", options), "C")


if __name__ == "__main__":
    unittest.main()
