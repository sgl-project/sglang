import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import jinja2
import msgspec
import pytest

from sglang.srt.parser.template_detection import (
    REASONING_PARSER_RULES,
    TOOL_CALL_PARSER_RULES,
    ReasoningToggleConfig,
    detect_reasoning_parser,
    detect_reasoning_pattern,
    detect_tool_call_parser,
    resolve_auto_parsers,
)
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _DummyTokenizer:
    def __init__(self, vocab, chat_template=None):
        self._vocab = vocab
        self.chat_template = chat_template

    def get_vocab(self):
        return {token: i for i, token in enumerate(self._vocab)}


def _patch_hf_transformers(get_tokenizer, get_config=None):
    module = ModuleType("sglang.srt.hf_transformers")
    module.get_tokenizer = get_tokenizer
    if get_config is not None:
        module.get_config = get_config
    return patch.dict(sys.modules, {module.__name__: module})


_GRANITE_THINKING_TOGGLES = (
    "{% set enable_thinking = enable_thinking if enable_thinking is defined else True %}\n"
    "{% set truncate_history_thinking = truncate_history_thinking"
    " if truncate_history_thinking is defined else True %}\n"
)
_GRANITE_DEFERRED_TOOL_LOADING = "{%- if tool.defer_loading is not defined or not tool.defer_loading %}{%- endif %}\n"
_XML_TOOL_CALL_BLOCK = (
    "<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>"
)
_GRANITE_42_TEMPLATE = (
    _GRANITE_THINKING_TOGGLES + _GRANITE_DEFERRED_TOOL_LOADING + _XML_TOOL_CALL_BLOCK
)


_GUARDED_DEFAULT = (
    "{%- if enable_thinking is not defined -%}"
    "{%- set enable_thinking = false -%}{%- endif -%}"
)


@pytest.mark.parametrize(
    "param,test,value",
    [
        ("enable_thinking", "is not defined", "false"),
        ("enable_thinking", "is not defined", "true"),
        ("enable_thinking", "not defined", "False"),
        ("enable_thinking", "is undefined", "True"),
        ("thinking", "is not defined", "false"),
        ("thinking", "is undefined", "true"),
    ],
)
def test_guarded_thinking_default(param, test, value):
    condition = (
        f"not {param} is defined" if test == "not defined" else f"{param} {test}"
    )
    template = f"{{%- if {condition} -%}}{{%- set {param} = {value} -%}}{{%- endif -%}}"
    expected = value.lower() == "true"
    assert detect_reasoning_pattern(template) == (
        False,
        ReasoningToggleConfig(toggle_param=param, default_enabled=expected),
    )
    rendered = jinja2.Template(template + "{{ " + param + " }}")
    assert rendered.render() == str(expected)
    for override in (False, True):
        assert rendered.render(**{param: override}) == str(override)


@pytest.mark.parametrize(
    "template",
    [
        "{% if enable_thinking is not defined %}text{% endif %}",
        _GUARDED_DEFAULT + "{% set enable_thinking = true %}",
        "{# " + _GUARDED_DEFAULT + " #}",
        "{% raw %}" + _GUARDED_DEFAULT + "{% endraw %}",
        "{{ " + repr(_GUARDED_DEFAULT) + " }}",
    ],
)
def test_guarded_default_requires_an_unambiguous_assignment(template):
    assert detect_reasoning_pattern(template) == (False, None)


@pytest.mark.parametrize(
    "markers,reasoning,tool",
    [
        (
            "<role>SYSTEM</role><|role_end|><role>ASSISTANT</role><arg_key><arg_value>",
            "ling3",
            "ling3",
        ),
        ("<arg_key><arg_value>", "poolside_v1", "poolside_v1"),
        ("You are MiMo", "mimo", "mimo"),
        ("<think></think>", "qwen3", "qwen"),
        (_XML_TOOL_CALL_BLOCK, "qwen3", "qwen3_coder"),
    ],
)
def test_guarded_default_preserves_parser_selection(markers, reasoning, tool):
    template = _GUARDED_DEFAULT + markers
    force, config = detect_reasoning_pattern(template)
    tokenizer = _DummyTokenizer([])
    assert detect_reasoning_parser(template, tokenizer, config, force) == reasoning
    assert detect_tool_call_parser(template, tokenizer, config, force) == tool


# The lines of Qwen4-35B-A3B's tokenizer-compat/chat_template.jinja that set it
# apart: the effort system line, its thinking kwargs, and the XML tool-call form.
_QWEN4_COMPAT_TEMPLATE = (
    "{%- set enable_thinking = enable_thinking | default(none) -%}\n"
    "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
    "{%- if enable_thinking is none -%}\n"
    "    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n"
    "{%- elif enable_thinking -%}\n"
    "    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n"
    "{%- else -%}\n"
    "    {%- set effort = 'off' -%}\n"
    "{%- endif -%}\n"
    "{%- set preserve_thinking = preserve_thinking | default(true) -%}\n"
    "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n"
    "{{- '<tool_call>\\n<function={function-name}>\\n<parameter={parameter-name}>\\n"
    "{parameter-value}\\n</parameter>\\n</function>\\n</tool_call>' -}}\n"
    "{{- '<think>' + reasoning + '</think>' + content -}}\n"
    "{%- if add_generation_prompt -%}\n"
    "    {{- '<|im_start|>assistant\\n' -}}{{- '<think>' -}}\n"
    "    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}\n"
    "{%- endif -%}\n"
)
# Neighbours sharing its tool-call form or its think tags.
_QWEN3_CODER_TEMPLATE = (
    "{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
    "{{- '<parameter=' + args_name + '>\\n' }}{{- '</parameter>\\n' }}"
)
_QWEN35_TEMPLATE = (
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}\n"
    "{%- set preserve_thinking = preserve_thinking | default(false) %}\n"
    + _QWEN3_CODER_TEMPLATE
)
_DEEPSEEK_R1_TEMPLATE = (
    "{{'<｜Assistant｜><think>\\n'}}{{ content.split('</think>')[-1] }}"
)


class TestTemplateManagerReasoningDetection(CustomTestCase):
    def _detect(self, template, vocab):
        force, config = detect_reasoning_pattern(template)
        parser = detect_reasoning_parser(
            template, _DummyTokenizer(vocab), config, force
        )
        return force, config, parser

    def test_qwen3_template_not_misclassified_as_glm45(self):
        template = """
        {% set enable_thinking = enable_thinking if enable_thinking is defined else true %}
        {% if '</think>' in content %}
        <tool_call>
        """
        _, config, parser = self._detect(
            template, ["<tool_call>", "<|endoftext|>", "</think>"]
        )

        self.assertEqual(
            config,
            ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True),
        )
        self.assertEqual(parser, "qwen3")

    def test_glm45_requires_glm_specific_template_markers(self):
        template = """
        [gMASK]<sop>
        {% set enable_thinking = enable_thinking if enable_thinking is defined else true %}
        /nothink
        <tool_call>
        """
        _, config, parser = self._detect(
            template, ["<tool_call>", "<|endoftext|>", "<|user|>"]
        )

        self.assertEqual(
            config,
            ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True),
        )
        self.assertEqual(parser, "glm45")

    def test_enable_thinking_default_filter_variants(self):
        cases = [
            # Jinja's documented alias for the default filter.
            ("{%- set enable_thinking = enable_thinking | d(true) -%}", True),
            # No whitespace around the pipe.
            ("{% set enable_thinking = enable_thinking|default(false) %}", False),
            # An explicit boolean=false second argument is equivalent to the
            # one-argument form.
            (
                "{%- set enable_thinking = enable_thinking | default(true, false) -%}",
                True,
            ),
            # Boolean mode with a false default still maps False -> False and
            # True -> True, so it is a working default-off toggle.
            (
                "{%- set enable_thinking = enable_thinking | default(false, true) -%}",
                False,
            ),
            (
                "{%- set enable_thinking = enable_thinking"
                " | default(false, boolean=true) -%}",
                False,
            ),
            # The filter also counts outside a set-assignment (gemma-4 style).
            ("{%- if enable_thinking | default(false) -%}x{%- endif -%}", False),
            # A commented-out assignment must not shadow the live one.
            (
                "{# {%- set enable_thinking = enable_thinking | default(false) -%} #}\n"
                "{%- set enable_thinking = enable_thinking | default(true) -%}",
                True,
            ),
            # Neither must a raw block or a string literal.
            (
                "{% raw %}{% set enable_thinking = enable_thinking"
                " | default(false) %}{% endraw %}\n"
                "{%- set enable_thinking = enable_thinking | default(true) -%}",
                True,
            ),
        ]
        for template, expected in cases:
            with self.subTest(template=template):
                _, config, _ = self._detect(template, [])
                self.assertEqual(
                    config,
                    ReasoningToggleConfig(
                        toggle_param="enable_thinking", default_enabled=expected
                    ),
                )

    def test_pathological_template_does_not_raise(self):
        # A template jinja cannot parse (RecursionError from deep nesting) must
        # degrade to no detection, not crash template loading.
        template = (
            "{% if a %}" * 5000 + "x" + "{% endif %}" * 5000 + "\n"
            "{%- set enable_thinking = enable_thinking | default(true) -%}"
        )
        _, config = detect_reasoning_pattern(template)
        self.assertIsNone(config)

    def test_non_string_template_degrades_cleanly(self):
        for template in ({}, {"default": "x"}, 123):
            with self.subTest(template=template):
                self.assertEqual(detect_reasoning_pattern(template), (False, None))
                self.assertIsNone(detect_reasoning_parser(template, None))
                self.assertIsNone(detect_tool_call_parser(template, None))

    def test_enable_thinking_collapsing_default_not_a_toggle(self):
        # default(true, true) / default(true, boolean=true) replace any falsy
        # value with True, so an explicit enable_thinking=false still renders
        # thinking on; the assignment is not a working toggle and must stay
        # undetected.
        for template in (
            "{%- set enable_thinking = enable_thinking | default(true, true) -%}",
            "{%- set enable_thinking = enable_thinking"
            " | default(true, boolean=true) -%}",
        ):
            with self.subTest(template=template):
                _, config, _ = self._detect(template, [])
                self.assertIsNone(config)

    def test_hybrid_enable_thinking_default_selects_qwen3(self):
        template = """
        {%- set enable_thinking = enable_thinking if enable_thinking is defined else 'hybrid' %}
        <zyphra_tool_call><function=name><parameter=key>value</parameter></function></zyphra_tool_call>
        {% if enable_thinking == 'hybrid' %}<think>{% elif enable_thinking %}<think>\n{% else %}<think></think>\n\n{% endif %}
        """
        _, config, parser = self._detect(template, ["<|endoftext|>"])

        self.assertEqual(
            config,
            ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True),
        )
        self.assertEqual(parser, "qwen3")
        self.assertEqual(detect_tool_call_parser(template, None), "zyphra_xml")

    MINIMAX_M3_TEMPLATE = (
        "{%- set ns_token = ']<]minimax[>[' -%}\n"
        "{%- set toolcall_begin_token = ns_token ~ '<tool_call>' -%}\n"
        "<mm:think>\n"
    )

    HYV4_TEMPLATE = (
        "{%- set reasoning_mode_token = '<｜reasoning_mode:opensource｜>' %}\n"
        "{%- if not reasoning_effort is defined %}\n"
        "    {%- set reasoning_effort = 'high' %}\n"
        "{%- elif reasoning_effort not in ['high', 'low', 'no_think'] %}\n"
        "{%- endif %}\n"
        "<tool_call:opensource>{{ name }}<arg_key:opensource>{{ k }}</arg_key:opensource>"
    )

    HYV4_VOCAB = [
        "<tool_calls:opensource>",
        "<tool_call:opensource>",
        "<arg_key:opensource>",
        "<arg_value:opensource>",
    ]


class TestTemplateDetectionRuleMatrix(unittest.TestCase):
    """Table-driven tests for REASONING_PARSER_RULES and REASONING_MODE_RULES."""

    def _detect(self, template, vocab=None):
        if vocab is None:
            vocab = []
        force, config = detect_reasoning_pattern(template)
        parser = detect_reasoning_parser(
            template, _DummyTokenizer(vocab), config, force
        )
        return force, config, parser

    PARSER_RULES_MATRIX = [
        # (name, template_snippet, vocab, expected_parser, expected_toggle_param)
        (
            "apertus2509_via_unique_vocab_token",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n",
            ["<|inner_prefix|>"],
            "apertus2509",
            "enable_thinking",
        ),
        (
            "deepseek_r1_think_tags",
            "<think>\nLet me reason about this\n</think>\nAnswer here",
            [],
            "deepseek-r1",
            None,  # matched by deepseek_r1_think_tags rule (has <think> text)
        ),
        (
            "deepseek_v3",
            "{% if not thinking is defined %}{% set thinking = false %}{% endif %}\n"
            "<think>",
            [],
            "deepseek-v3",
            "thinking",
        ),
        (
            "deepseek_v4_dsml_tool_calls",
            "{% if not thinking is defined %}{% set thinking = false %}{% endif %}\n"
            '<｜DSML｜tool_calls><｜DSML｜invoke name="tool"></｜DSML｜invoke>',
            [],
            "deepseek-v4",
            "thinking",
        ),
        (
            "hunyuan_interleaved_thinking",
            "{% set reasoning_effort = reasoning_effort | default('no_think', true) %}\n"
            "{% set interleaved_thinking = interleaved_thinking | default(false, true) %}\n"
            "<think>reasoning</think><tool_calls><tool_call>name<tool_sep>",
            ["<tool_calls>", "<tool_sep>", "<arg_key>", "<arg_value>"],
            "hunyuan",
            None,
        ),
        (
            "poolside_v1_enable_thinking_false",
            "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}\n"
            "<tool_call>{{ name }}\n<arg_key>{{ key }}</arg_key><arg_value>{{ value }}</arg_value>",
            ["<tool_call>", "<arg_key>", "<arg_value>"],
            "poolside_v1",
            "enable_thinking",
        ),
        (
            "poolside_v1_actual_template_shape",
            "{% set enable_thinking = enable_thinking | default(false) %}\n"
            "Wrap your thinking in '<think>', '</think>' tags, followed by a function call.\n"
            "For each function call, return an unescaped XML-like object with function name "
            "and arguments within '<tool_call>' and '</tool_call>' tags, like here:\n"
            "<tool_call>function-name\n"
            "<arg_key>argument-key</arg_key>\n"
            "<arg_value>value-of-argument-key</arg_value>\n"
            "</tool_call>",
            ["<tool_call>"],
            "poolside_v1",
            "enable_thinking",
        ),
        (
            "lfm2_not_deepseek_r1_from_history_cleanup",
            "{% set keep_past_thinking = keep_past_thinking | default(false) %}\n"
            "{% if not keep_past_thinking and '</think>' in content %}"
            "{{ content.split('</think>')[-1] }}{% endif %}\n"
            '<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>',
            ["<|tool_call_start|>", "<|tool_call_end|>"],
            None,
            None,
        ),
        (
            "qwen3_coder_actual_template_shape_has_no_reasoning",
            "<tools>\n"
            "<tool_call><function=get_weather>"
            "<parameter=city>Paris</parameter></function></tool_call>",
            ["<tool_call>"],
            None,
            None,
        ),
        (
            "step3p5_actual_template_shape",
            "{% if reasoning_effort is defined %}Reasoning: {{ reasoning_effort }}{% endif %}\n"
            "<tool_call><function=get_weather>"
            "<parameter=city>Paris</parameter></function></tool_call>\n"
            "{% if '<think>' in content %}{{ content.split('</think>')[-1] }}{% endif %}",
            ["<tool_call>", "<tool_calls>"],
            "step3p5",
            None,
        ),
        (
            "step3p5_think_tags",
            "Step3.5-Flash\n<function=tool><parameter=arg>value</parameter></function>\n<think>",
            [],
            "step3p5",
            None,
        ),
        (
            "step3_steptml",
            "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>"
            '<steptml:invoke name="tool"><steptml:parameter name="arg">value</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜><think>",
            [],
            "step3",
            None,
        ),
        (
            "qwen3_enable_thinking_true",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n",
            [],
            "qwen3",
            "enable_thinking",
        ),
        (
            "kimi_unicode_markers",
            "\u25c1think\u25b7some text\u25c1/think\u25b7",
            [],
            "kimi",
            None,
        ),
        (
            "mistral_reasoning_effort",
            "{% if reasoning_effort %}[THINK]{% endif %}",
            [],
            "mistral",
            None,  # special_case="mistral"
        ),
        (
            "gpt_oss_channel",
            "<|channel|>analysis<|message|>",
            [],
            "gpt-oss",
            None,  # special_case="always"
        ),
        (
            "beam_channel_with_xml_tool_calls",
            '<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="',
            [],
            "beam",
            None,  # special_case="always"
        ),
        (
            "kimi_k2_with_tool_vocab",
            "{% set thinking = thinking if thinking is defined else true %}\n<think>",
            ["<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"],
            "kimi_k2",
            "thinking",
        ),
        (
            "mimo_enable_thinking_false",
            "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}\n"
            "You are MiMo",
            [],
            "mimo",
            "enable_thinking",
        ),
    ]

    def test_parser_rules_matrix(self):
        for (
            name,
            template,
            vocab,
            expected_parser,
            expected_toggle,
        ) in self.PARSER_RULES_MATRIX:
            with self.subTest(name=name):
                _, config, parser = self._detect(template, vocab)
                self.assertEqual(
                    parser,
                    expected_parser,
                    f"Rule '{name}': expected parser '{expected_parser}', got '{parser}'",
                )
                if expected_toggle is not None:
                    self.assertIsNotNone(
                        config, f"Rule '{name}': expected config, got None"
                    )
                    self.assertEqual(
                        config.toggle_param,
                        expected_toggle,
                        f"Rule '{name}': expected toggle '{expected_toggle}', "
                        f"got '{config.toggle_param}'",
                    )

    def test_unrecognized_template_returns_none(self):
        template = "Hello {{ user_message }}, how can I help you?"
        _, config, parser = self._detect(template)

        self.assertIsNone(config)
        self.assertIsNone(parser)

    def test_empty_template_returns_none(self):
        _, config, parser = self._detect("")

        self.assertIsNone(config)
        self.assertIsNone(parser)

    def test_qwen3_precedence_over_deepseek_r1(self):
        """Template with enable_thinking=true but no <think> tag should be qwen3, not deepseek_r1."""
        template = "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}"
        _, config, parser = self._detect(template)

        self.assertEqual(parser, "qwen3")
        self.assertEqual(config.toggle_param, "enable_thinking")
        self.assertTrue(config.default_enabled)


class TestToolCallParserDetection(unittest.TestCase):
    """Tests for detect_tool_call_parser() using real model tokenizers."""

    def _detect_all(self, model_name):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        template = tok.chat_template
        force, config = detect_reasoning_pattern(template)
        rp = detect_reasoning_parser(template, tok, config, force)
        tcp = detect_tool_call_parser(template, tok, config, force)
        return rp, tcp

    def test_qwen3_detects_qwen_tool_call_parser(self):
        rp, tcp = self._detect_all("Qwen/Qwen3-0.6B")
        self.assertEqual(rp, "qwen3")
        self.assertEqual(tcp, "qwen")

    def test_tool_call_parser_rule_values_via_snippets(self):
        """Table-driven: verify tool-call rule values differ from reasoning where expected."""
        cases = [
            # (name, template, vocab, expected_tool_call)
            (
                "qwen_maps_from_qwen3_config",
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}",
                [],
                "qwen",
            ),
            ("gpt_oss", "<|channel|>analysis<|message|>", [], "gpt-oss"),
            (
                "beam",
                '<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="',
                [],
                "beam",
            ),
            ("gemma4", "<|channel>content", [], "gemma4"),
            ("minimax_maps_to_m2", "<minimax:tool_call>", [], "minimax-m2"),
            (
                "minimax_m3_ns_token_only",
                "{%- set ns_token = ']<]minimax[>[' -%}\n"
                "{%- set toolcall_begin_token = ns_token ~ '<tool_call>' -%}",
                [],
                "minimax-m3",
            ),
            (
                "deepseekv3",
                "{% if not thinking is defined %}{% set thinking = false %}{% endif %}",
                [],
                "deepseekv3",
            ),
            (
                "deepseekv31",
                (
                    "{% if not thinking is defined %}{% set thinking = false %}{% endif %}\n"
                    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>tool<｜tool▁sep｜>{}<｜tool▁call▁end｜>"
                ),
                [],
                "deepseekv31",
            ),
            (
                "deepseekv32",
                '<｜DSML｜function_calls><｜DSML｜invoke name="tool"></｜DSML｜invoke></｜DSML｜function_calls>',
                [],
                "deepseekv32",
            ),
            (
                "deepseekv4",
                '<｜DSML｜tool_calls><｜DSML｜invoke name="tool"></｜DSML｜invoke></｜DSML｜tool_calls>',
                [],
                "deepseekv4",
            ),
            (
                "kimi_k2",
                "{% set thinking = thinking if thinking is defined else true %}\n<think>",
                ["<|tool_calls_section_begin|>"],
                "kimi_k2",
            ),
            (
                "minicpm5",
                (
                    "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}"
                    '\n<function name="{{ tool.name }}">'
                    '\n<param name="{{ param.name }}">{{ param.value }}</param>'
                    "\n</function>"
                ),
                ["<function", "<param"],
                "minicpm5",
            ),
            (
                "lfm2",
                '<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>',
                ["<|tool_call_start|>", "<|tool_call_end|>"],
                "lfm2",
            ),
            (
                "hunyuan",
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call></tool_calls>",
                ["<tool_calls>", "<tool_sep>", "<arg_key>", "<arg_value>"],
                "hunyuan",
            ),
            (
                "poolside_v1",
                "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}\n"
                "<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
                ["<tool_call>", "<arg_key>", "<arg_value>"],
                "poolside_v1",
            ),
            (
                "poolside_v1_actual_template_shape",
                "{% set enable_thinking = enable_thinking | default(false) %}\n"
                "return an unescaped XML-like object with function name and arguments "
                "within '<tool_call>' and '</tool_call>' tags\n"
                "<tool_call>function-name\n"
                "<arg_key>argument-key</arg_key>\n"
                "<arg_value>value-of-argument-key</arg_value>\n"
                "</tool_call>",
                ["<tool_call>"],
                "poolside_v1",
            ),
            (
                "qwen3_coder",
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n"
                "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
                ["<tool_call>"],
                "qwen3_coder",
            ),
            (
                "step3p5",
                "Step3.5-Flash\n<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
                ["<tool_call>"],
                "step3p5",
            ),
            (
                "step3p5_actual_template_shape",
                "{% if reasoning_effort is defined %}Reasoning: {{ reasoning_effort }}{% endif %}\n"
                "<tool_call><function=get_weather>"
                "<parameter=city>Paris</parameter></function></tool_call>",
                ["<tool_call>", "<tool_calls>"],
                "step3p5",
            ),
            (
                "step3",
                "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>"
                '<steptml:invoke name="get_weather"><steptml:parameter name="city">Paris</steptml:parameter>'
                "</steptml:invoke><｜tool_call_end｜><｜tool_calls_end｜>",
                [],
                "step3",
            ),
            (
                "glm47_compact_tool_call",
                (
                    "[gMASK]<sop>\n"
                    "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n"
                    "{% for tc in m.tool_calls %}\n"
                    "{{- '<tool_call>' + tc.name -}}\n"
                    "{% set _args = tc.arguments %}"
                    "{% for k, v in _args.items() %}"
                    "<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>"
                    "{% endfor %}</tool_call>\n"
                    "{% endfor %}"
                ),
                ["<tool_call>", "<arg_key>", "<arg_value>", "<|endoftext|>"],
                "glm47",
            ),
            (
                "glm47_tilde_concat_tool_call",
                (
                    "[gMASK]<sop>\n"
                    "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n"
                    "{% for tc in m.tool_calls %}\n"
                    "{{- '<tool_call>' ~ tc.name -}}\n"
                    "{% set _args = tc.arguments %}"
                    "{% for k, v in _args.items() %}"
                    "<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>"
                    "{% endfor %}</tool_call>\n"
                    "{% endfor %}"
                ),
                ["<tool_call>", "<arg_key>", "<arg_value>", "<|endoftext|>"],
                "glm47",
            ),
            (
                "glm45_newline_tool_call",
                (
                    "[gMASK]<sop>\n"
                    "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}\n"
                    "{% for tc in m.tool_calls %}\n"
                    "{{ '\\n<tool_call>' + tc.name }}\n"
                    "{% set _args = tc.arguments %}\n"
                    "{% for k, v in _args.items() %}\n"
                    "<arg_key>{{ k }}</arg_key>\n<arg_value>{{ v }}</arg_value>\n"
                    "{% endfor %}\n</tool_call>\n"
                    "{% endfor %}"
                ),
                ["<tool_call>", "<arg_key>", "<arg_value>", "<|endoftext|>"],
                "glm",
            ),
            (
                "xml_kv_tool_call_via_vocab",
                "{% set reasoning_effort = reasoning_effort | default('high', true) %}\n<think>",
                ["<tool_call>", "<arg_key>", "<arg_value>", "<|endoftext|>"],
                "glm",
            ),
        ]
        for name, template, vocab, expected in cases:
            with self.subTest(name=name):
                force, config = detect_reasoning_pattern(template)
                result = detect_tool_call_parser(
                    template, _DummyTokenizer(vocab), config, force
                )
                self.assertEqual(result, expected)

    def test_glm45_rule_precedes_xml_kv_fallback(self):
        # The specific GLM-4.5 family check must run before the generic
        # xml_kv_tool_call fallback. Both currently map to "glm", so the
        # value-based test above can't catch a swap — assert positions directly.
        rule_index = {rule.name: i for i, rule in enumerate(TOOL_CALL_PARSER_RULES)}
        self.assertLess(rule_index["glm47"], rule_index["glm45"])
        self.assertLess(rule_index["glm45"], rule_index["xml_kv_tool_call"])

    def test_specific_rules_precede_broad_fallbacks(self):
        reasoning_index = {
            rule.name: i for i, rule in enumerate(REASONING_PARSER_RULES)
        }
        self.assertLess(reasoning_index["deepseek_v4"], reasoning_index["deepseek_v3"])
        self.assertLess(
            reasoning_index["glm45"], reasoning_index["deepseek_r1_think_tags"]
        )
        self.assertLess(
            reasoning_index["hunyuan"], reasoning_index["deepseek_r1_think_tags"]
        )
        self.assertLess(reasoning_index["poolside_v1"], reasoning_index["mimo"])
        self.assertLess(
            reasoning_index["step3p5"], reasoning_index["deepseek_r1_think_tags"]
        )
        self.assertLess(
            reasoning_index["step3"], reasoning_index["deepseek_r1_think_tags"]
        )

        tool_index = {rule.name: i for i, rule in enumerate(TOOL_CALL_PARSER_RULES)}
        self.assertLess(tool_index["deepseek_v31"], tool_index["deepseek_v3"])
        self.assertLess(tool_index["hunyuan"], tool_index["xml_kv_tool_call"])
        self.assertLess(tool_index["poolside_v1"], tool_index["xml_kv_tool_call"])
        self.assertLess(tool_index["step3p5"], tool_index["qwen3_coder"])
        self.assertLess(
            tool_index["granite_toolcall_parser"], tool_index["qwen3_coder"]
        )
        self.assertLess(tool_index["step3"], tool_index["deepseek_v3"])
        self.assertLess(tool_index["qwen3_coder"], tool_index["qwen"])

    def test_xml_kv_requires_both_arg_tokens(self):
        template = "Hello {{ user }}"
        force, config = detect_reasoning_pattern(template)
        for vocab in (["<arg_key>"], ["<arg_value>"], []):
            with self.subTest(vocab=vocab):
                result = detect_tool_call_parser(
                    template, _DummyTokenizer(vocab), config, force
                )
                self.assertIsNone(result)

    def test_none_template_returns_none(self):
        self.assertIsNone(detect_tool_call_parser(None, None))

    def test_unrecognized_template_returns_none(self):
        force, config = detect_reasoning_pattern("Hello {{ user }}")
        result = detect_tool_call_parser("Hello {{ user }}", None, config, force)
        self.assertIsNone(result)


def _declared(server_args, field):
    """What late resolution decided for `field` on this record.

    `resolve_auto_parsers` declares; the field keeps what the operator passed,
    so the decision is read through the resolution result -- the same surface
    the config bags are projected from.
    """
    from sglang.srt.arg_groups.overrides import resolution_result

    return resolution_result(server_args, field)


class TestResolveAutoParsers(CustomTestCase):
    """Tests for resolve_auto_parsers()."""

    qwen3_template = "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}"
    response_template = {
        "start_anchor": "<assistant>",
        "fields": {
            "content": {"content": "text"},
            "thinking": {
                "open": "<think>",
                "close": "</think>",
            },
            "tool_calls": {
                "open": "<call>",
                "close": "</call>",
                "content": "json",
                "transform": {
                    "function": {
                        "name": "tool",
                        "arguments": "{content}",
                    },
                },
            },
        },
    }

    def _make_server_args(
        self,
        reasoning_parser=None,
        tool_call_parser=None,
        chat_template=None,
        hf_chat_template_name=None,
    ):
        # The dummy model path skips resolution; the tokenizer / HF-config
        # loads that detection performs are patched per test.
        return ServerArgs(
            model_path="dummy",
            reasoning_parser=reasoning_parser,
            tool_call_parser=tool_call_parser,
            trust_remote_code=False,
            chat_template=chat_template,
            hf_chat_template_name=hf_chat_template_name,
        )

    def test_resolves_both_parsers_with_tokenizer_template(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        tokenizer = _DummyTokenizer([], chat_template=self.qwen3_template)

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_dict_chat_template_uses_default_first_entry(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        tokenizer = _DummyTokenizer(
            [],
            chat_template={
                "default": self.qwen3_template,
                "tool_use": "Hello {{ user }}",
            },
        )

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_dict_chat_template_selects_named_template(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
            hf_chat_template_name="tool_use",
        )
        tokenizer = _DummyTokenizer(
            [],
            chat_template={
                "default": "Hello {{ user }}",
                "tool_use": self.qwen3_template,
            },
        )

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_dict_chat_template_without_default_uses_first_entry(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        tokenizer = _DummyTokenizer(
            [],
            chat_template={
                "custom": self.qwen3_template,
                "other": "Hello {{ user }}",
            },
        )

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_dict_chat_template_first_entry_matches_template_manager_order(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        tokenizer = _DummyTokenizer(
            [],
            chat_template={
                "tool_use": self.qwen3_template,
                "default": "Hello {{ user }}",
            },
        )

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_dict_chat_template_missing_name_does_not_fall_back(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
            hf_chat_template_name="missing",
        )
        tokenizer = _DummyTokenizer([], chat_template={"default": self.qwen3_template})

        with (
            _patch_hf_transformers(Mock(return_value=tokenizer)),
            self.assertLogs(
                "sglang.srt.parser.template_detection", level="WARNING"
            ) as logs,
        ):
            resolve_auto_parsers(args)

        self.assertTrue(
            any("Specified chat template 'missing' not found" in m for m in logs.output)
        )
        self.assertIsNone(_declared(args, "reasoning_parser"))
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_dict_chat_template_empty_and_non_string_values_do_not_crash(self):
        cases = (
            ({}, None),
            ({"default": None}, None),
            ({"default": 123}, None),
            ({"default": {"nested": self.qwen3_template}}, None),
            ({"default": self.qwen3_template, "tool_use": 42}, "tool_use"),
        )
        for chat_template, template_name in cases:
            with self.subTest(
                chat_template=chat_template, hf_chat_template_name=template_name
            ):
                args = self._make_server_args(
                    reasoning_parser="auto",
                    tool_call_parser="auto",
                    hf_chat_template_name=template_name,
                )
                tokenizer = _DummyTokenizer([], chat_template=chat_template)

                with _patch_hf_transformers(Mock(return_value=tokenizer)):
                    resolve_auto_parsers(args)

                self.assertIsNone(_declared(args, "reasoning_parser"))
                self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_dict_chat_template_resolves_before_python_template_check(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
            hf_chat_template_name="tool_use",
        )
        tokenizer = _DummyTokenizer(
            [],
            chat_template={
                "default": "Hello {{ user }}",
                "tool_use": self.qwen3_template,
            },
        )
        check = Mock(return_value=None)

        with (
            _patch_hf_transformers(Mock(return_value=tokenizer)),
            patch(
                "sglang.srt.parser.template_detection._checkpoint_python_chat_template",
                check,
            ),
        ):
            resolve_auto_parsers(args)

        check.assert_called_once_with(args, self.qwen3_template)

    def test_existing_detection_takes_precedence_over_response_template(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
        )
        tokenizer = _DummyTokenizer([], chat_template=self.qwen3_template)
        tokenizer.response_template = self.response_template

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_tool_only_auto_selects_granite_tool_parser(self):
        args = self._make_server_args(tool_call_parser="auto")
        tokenizer = _DummyTokenizer([], chat_template=_GRANITE_42_TEMPLATE)

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "tool_call_parser"), "granite_toolcall_parser")
        self.assertIsNone(_declared(args, "reasoning_parser"))

    def test_response_template_fills_undetected_parsers(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
        )
        tokenizer = _DummyTokenizer([], chat_template="unrecognized")
        tokenizer.response_template = self.response_template

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "response_template")
        self.assertEqual(_declared(args, "tool_call_parser"), "response_template")

    def test_response_template_resolves_only_supported_parser_fields(self):
        for field_name in ("thinking", "reasoning_content"):
            with self.subTest(field_name=field_name):
                args = self._make_server_args(
                    reasoning_parser="auto",
                    tool_call_parser="auto",
                )
                tokenizer = _DummyTokenizer([], chat_template="unrecognized")
                tokenizer.response_template = {
                    "start_anchor": "<assistant>",
                    "fields": {
                        field_name: {"open": "<think>", "close": "</think>"},
                    },
                }

                with _patch_hf_transformers(Mock(return_value=tokenizer)):
                    resolve_auto_parsers(args)

                self.assertEqual(
                    _declared(args, "reasoning_parser"), "response_template"
                )
                self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_invalid_response_template_is_ignored(self):
        unsupported_fields = {
            "content": {"content": "text"},
            "metadata": {
                "open": "<metadata>",
                "close": "</metadata>",
                "content": "json",
            },
        }
        for fields in (unsupported_fields, "reasoning_content"):
            with self.subTest(fields=fields):
                args = self._make_server_args(
                    reasoning_parser="auto",
                    tool_call_parser="auto",
                )
                tokenizer = _DummyTokenizer([], chat_template="unrecognized")
                tokenizer.response_template = {
                    "start_anchor": "<assistant>",
                    "fields": fields,
                }

                with (
                    _patch_hf_transformers(Mock(return_value=tokenizer)),
                    self.assertLogs(
                        "sglang.srt.parser.template_detection", level="WARNING"
                    ) as logs,
                ):
                    resolve_auto_parsers(args)

                self.assertIn("Ignoring invalid response_template", logs.output[0])
                self.assertIsNone(_declared(args, "reasoning_parser"))
                self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_response_template_with_undelimited_tool_field_is_ignored(self):
        """A tool field without an opener leaves no text outside the calls, so
        the tool parser could never be constructed; auto must not select it."""
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
        )
        tokenizer = _DummyTokenizer([], chat_template="unrecognized")
        tokenizer.response_template = {
            "start_anchor": "<assistant>",
            "fields": {
                "tool_calls": {
                    "content": "json",
                    "transform": {"type": "function", "function": "{content}"},
                },
            },
        }

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertIsNone(_declared(args, "reasoning_parser"))
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_resolves_reasoning_parser_only(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser=None)
        tokenizer = _DummyTokenizer([], chat_template=self.qwen3_template)

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_resolves_tool_call_parser_only(self):
        args = self._make_server_args(reasoning_parser="qwen3", tool_call_parser="auto")
        tokenizer = _DummyTokenizer([], chat_template=self.qwen3_template)

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_neither_auto_is_noop(self):
        args = self._make_server_args(reasoning_parser="qwen3", tool_call_parser="qwen")
        resolve_auto_parsers(args)
        self.assertEqual(_declared(args, "reasoning_parser"), "qwen3")
        self.assertEqual(_declared(args, "tool_call_parser"), "qwen")

    def test_nonexistent_model_disables_both_parsers(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
        )
        msgspec.Struct.__setattr__(
            args, "model_path", "nonexistent/model-does-not-exist-xyz"
        )
        with _patch_hf_transformers(
            Mock(side_effect=RuntimeError("tokenizer unavailable")),
            Mock(side_effect=RuntimeError("config unavailable")),
        ):
            resolve_auto_parsers(args)

        self.assertIsNone(_declared(args, "reasoning_parser"))
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_none_chat_template_disables_both_parsers(self):
        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        tokenizer = _DummyTokenizer([])

        with _patch_hf_transformers(Mock(return_value=tokenizer)):
            resolve_auto_parsers(args)

        self.assertIsNone(_declared(args, "reasoning_parser"))
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_qwen4_compat_template_resolves_qwen4_parsers(self):
        """The checkpoint's Jinja template shares Qwen3-Coder's tool-call form
        and DeepSeek-R1's think tags; it must resolve to neither, and thinking
        must stay a per-request toggle rather than always on."""
        force, config = detect_reasoning_pattern(_QWEN4_COMPAT_TEMPLATE)
        self.assertFalse(force)
        self.assertEqual(
            config,
            ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True),
        )

        cases = (
            (_QWEN4_COMPAT_TEMPLATE, "qwen4", "qwen4"),
            (_QWEN3_CODER_TEMPLATE, None, "qwen3_coder"),
            (_QWEN35_TEMPLATE, "qwen3", "qwen3_coder"),
            (self.qwen3_template, "qwen3", "qwen"),
            (_DEEPSEEK_R1_TEMPLATE, "deepseek-r1", None),
        )
        for template, reasoning, tool_call in cases:
            with self.subTest(reasoning=reasoning, tool_call=tool_call):
                args = self._make_server_args(
                    reasoning_parser="auto", tool_call_parser="auto"
                )
                tokenizer = _DummyTokenizer([], chat_template=template)
                config = SimpleNamespace(architectures=None, model_type="")
                with _patch_hf_transformers(
                    Mock(return_value=tokenizer), Mock(return_value=config)
                ):
                    resolve_auto_parsers(args)
                self.assertEqual(_declared(args, "reasoning_parser"), reasoning)
                self.assertEqual(_declared(args, "tool_call_parser"), tool_call)

    def test_qwen4_checkpoints_use_qwen4_parsers(self):
        cases = (
            SimpleNamespace(architectures=None, model_type="qwen4_moe"),
            SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"],
                model_type="qwen4_exp",
                text_config=SimpleNamespace(source_model_type="qwen4"),
            ),
        )
        for config in cases:
            with self.subTest(model_type=config.model_type):
                args = self._make_server_args(
                    reasoning_parser="auto", tool_call_parser="auto"
                )
                with _patch_hf_transformers(
                    Mock(return_value=_DummyTokenizer([])), Mock(return_value=config)
                ):
                    resolve_auto_parsers(args)

                self.assertEqual(_declared(args, "reasoning_parser"), "qwen4")
                self.assertEqual(_declared(args, "tool_call_parser"), "qwen4")

        args = self._make_server_args(reasoning_parser="auto", tool_call_parser="auto")
        config = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            model_type="qwen4_exp",
            text_config=SimpleNamespace(source_model_type=None),
        )
        with _patch_hf_transformers(
            Mock(return_value=_DummyTokenizer([])), Mock(return_value=config)
        ):
            resolve_auto_parsers(args)
        self.assertIsNone(_declared(args, "reasoning_parser"))

    def test_explicit_non_jinja_template_skips_architecture_fallback(self):
        args = self._make_server_args(
            reasoning_parser="auto",
            tool_call_parser="auto",
            chat_template="chatml",
        )
        args.model_path = "deepseek-ai/DeepSeek-V3.2"
        tokenizer = _DummyTokenizer([])
        get_config = Mock()

        with _patch_hf_transformers(Mock(return_value=tokenizer), get_config):
            resolve_auto_parsers(args)

        get_config.assert_not_called()
        self.assertIsNone(_declared(args, "reasoning_parser"))
        self.assertIsNone(_declared(args, "tool_call_parser"))

    def test_explicit_jinja_template_takes_precedence(self):
        tokenizer = _DummyTokenizer([], chat_template=None)
        tokenizer.response_template = {
            "start_anchor": "<assistant>",
            "fields": {
                "thinking": {"open": "<think>", "close": "</think>"},
                "tool_calls": {
                    "open": "<call>",
                    "close": "</call>",
                    "content": "json",
                },
            },
        }

        with tempfile.NamedTemporaryFile("w", suffix=".jinja") as f:
            f.write(
                "{% if not thinking is defined %}{% set thinking = false %}{% endif %}\n"
                '<｜DSML｜function_calls><｜DSML｜invoke name="tool"></｜DSML｜invoke>'
            )
            f.flush()
            args = self._make_server_args(
                reasoning_parser="auto",
                tool_call_parser="auto",
                chat_template=f.name,
            )

            with _patch_hf_transformers(Mock(return_value=tokenizer)):
                resolve_auto_parsers(args)

        self.assertEqual(_declared(args, "reasoning_parser"), "deepseek-v3")
        self.assertEqual(_declared(args, "tool_call_parser"), "deepseekv32")


class TestChatTemplateWithoutTokenizer(CustomTestCase):
    def test_a_jinja_chat_template_loads_without_a_tokenizer(self):
        """With --skip-tokenizer-init there is no tokenizer; a Jinja chat
        template, explicit or a model's default, must not fail the launch."""
        with tempfile.NamedTemporaryFile("w", suffix=".jinja") as f:
            f.write("{% for message in messages %}{{ message.content }}{% endfor %}")
            f.flush()
            manager = TemplateManager()
            manager.load_chat_template(
                SimpleNamespace(tokenizer=None), f.name, model_path="unused"
            )
        self.assertEqual(manager.jinja_template_content_format, "string")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
