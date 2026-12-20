import json
import unittest

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import weather_and_search_tools
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")

WEATHER = (
    '<|action_start|> <|plugin|>\n{"name":"get_weather",'
    '"parameters":{"city":"Paris"}}<|action_end|>'
)
SEARCH = (
    '<|action_start|> <|plugin|>\n{"name":"search",'
    '"arguments":{"query":"trains"}}<|action_end|>'
)


class TestInternlmDetector(CustomTestCase):
    def setUp(self):
        self.parser = FunctionCallParser(weather_and_search_tools(), "interns1")

    def test_text_between_and_after_actions(self):
        text, calls = self.parser.parse_non_stream(
            f"Check.\n{WEATHER}Then search.\n{SEARCH}Done."
        )
        self.assertEqual(text, "Check.\nThen search.\nDone.")
        self.assertEqual(
            [(call.name, json.loads(call.parameters)) for call in calls],
            [("get_weather", {"city": "Paris"}), ("search", {"query": "trains"})],
        )

    def test_suffix_before_unfinished_action(self):
        text, calls = self.parser.parse_non_stream(f"{WEATHER}One more. {SEARCH[:-5]}")
        self.assertEqual(text, "One more.")
        self.assertEqual([call.name for call in calls], ["get_weather"])

    def test_no_complete_actions(self):
        for text in ("  Hello  ", f"Checking. {WEATHER[:-5]}"):
            with self.subTest(text=text):
                self.assertEqual(self.parser.parse_non_stream(text), (text, []))

    def test_adjacent_actions(self):
        text, calls = self.parser.parse_non_stream(f"  Checking.  {WEATHER}{SEARCH}")
        self.assertEqual(text, "Checking.")
        self.assertEqual([call.name for call in calls], ["get_weather", "search"])


if __name__ == "__main__":
    unittest.main()
