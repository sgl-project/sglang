import unittest

from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.function_call.hy4_structural_tag import get_hy4_forced_tool_tag
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class Hy4ForcedToolTest(unittest.TestCase):
    def grammar(self, names, parallel=True):
        tag = get_hy4_forced_tool_tag(
            names,
            calls_open="<tool_calls>",
            calls_close="</tool_calls>",
            call_open="<tool_call>",
            call_close="</tool_call>",
            key_open="<arg_key>",
            key_close="</arg_key>",
            value_open="<arg_value>",
            value_close="</arg_value>",
            think_close="</think>",
            thinking_mode=False,
            parallel_tool_calls=parallel,
        )
        return Grammar.from_structural_tag(tag)

    def test_specific_weather(self):
        grammar = self.grammar(["check_the_weather"])
        self.assertTrue(
            _is_grammar_accept_string(
                grammar,
                "<tool_calls><tool_call>check_the_weather</tool_call></tool_calls>",
            )
        )
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, "<tool_calls><tool_call>google_search</tool_call></tool_calls>"
            )
        )
        self.assertFalse(
            _is_grammar_accept_string(grammar, "请问你想查询哪个城市的天气？")
        )

    def test_required_search(self):
        grammar = self.grammar(["google_search", "check_the_weather"])
        search = "<tool_call>google_search<arg_key>query</arg_key><arg_value>猫咪图片</arg_value></tool_call>"
        weather = "<tool_call>check_the_weather</tool_call>"
        self.assertTrue(
            _is_grammar_accept_string(
                grammar, "<tool_calls>" + search + "</tool_calls>"
            )
        )
        self.assertTrue(
            _is_grammar_accept_string(
                grammar, "<tool_calls>" + weather + "</tool_calls>"
            )
        )
        self.assertFalse(
            _is_grammar_accept_string(grammar, "<tool_calls></tool_calls>")
        )
        self.assertFalse(_is_grammar_accept_string(grammar, "找到更多猫咪图片"))
        both = "<tool_calls>" + search + weather + "</tool_calls>"
        self.assertTrue(_is_grammar_accept_string(grammar, both))
        self.assertFalse(
            _is_grammar_accept_string(
                self.grammar(["google_search", "check_the_weather"], False), both
            )
        )


if __name__ == "__main__":
    unittest.main()
