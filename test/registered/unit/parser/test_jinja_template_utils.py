"""Unit tests for srt/parser/jinja_template_utils.py"""

import copy
import unittest
from unittest.mock import patch

import transformers.utils.chat_template_utils as hf_chat_utils

from sglang.srt.multimodal.media_io import VideoData
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    jinja_template_may_reorder_tool_results,
    name_tool_results,
    process_content_for_template_format,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")


class TestTemplateContentFormatDetection(CustomTestCase):
    """Test template content format detection functionality."""

    def test_detect_tool_result_id_association(self):
        attribute_template = """
        {% for message in messages %}
            {{ message.tool_call_id }}
        {% endfor %}
        """
        item_template = "{{ messages[0]['tool_call_id'] }}"
        get_template = "{{ messages[0].get('tool_call_id') }}"
        select_template = (
            "{{ messages | selectattr('tool_call_id', 'equalto', 'call-a') | list }}"
        )
        self.assertTrue(jinja_template_may_reorder_tool_results(attribute_template))
        self.assertTrue(jinja_template_may_reorder_tool_results(item_template))
        self.assertTrue(jinja_template_may_reorder_tool_results(get_template))
        self.assertTrue(jinja_template_may_reorder_tool_results(select_template))

    def test_sort_by_tool_call_id_value_is_not_association(self):
        # sort/groupby order by the id string value, which message-order
        # canonicalization cannot reproduce, so they must not activate it.
        sort_template = "{{ messages | sort(attribute='tool_call_id') }}"
        groupby_template = "{{ messages | groupby('tool_call_id') }}"

        self.assertFalse(jinja_template_may_reorder_tool_results(sort_template))
        self.assertFalse(jinja_template_may_reorder_tool_results(groupby_template))

    def test_tool_call_id_text_does_not_enable_order_recovery(self):
        self.assertFalse(
            jinja_template_may_reorder_tool_results(
                "{# tool_call_id is mentioned only in a comment #}{{ messages }}"
            )
        )
        self.assertFalse(jinja_template_may_reorder_tool_results("{{{{ invalid"))
        self.assertFalse(jinja_template_may_reorder_tool_results(None))

    def test_detect_llama4_openai_format(self):
        """Test detection of llama4-style template (should be 'openai' format)."""
        llama4_pattern = """
{%- for message in messages %}
    {%- if message['content'] is string %}
        {{- message['content'] }}
    {%- else %}
        {%- for content in message['content'] %}
            {%- if content['type'] == 'image' %}
                {{- '<|image|>' }}
            {%- elif content['type'] == 'text' %}
                {{- content['text'] | trim }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{%- endfor %}
        """

        result = detect_jinja_template_content_format(llama4_pattern)
        self.assertEqual(result, "openai")

    def test_detect_deepseek_string_format(self):
        """Test detection of deepseek-style template (should be 'string' format)."""
        deepseek_pattern = """
{%- for message in messages %}
    {%- if message['role'] == 'user' %}
        {{- '<|User|>' + message['content'] + '<|Assistant|>' }}
    {%- endif %}
{%- endfor %}
        """

        result = detect_jinja_template_content_format(deepseek_pattern)
        self.assertEqual(result, "string")

    def test_detect_invalid_template(self):
        """Test handling of invalid template (should default to 'string')."""
        invalid_pattern = "{{{{ invalid jinja syntax }}}}"

        result = detect_jinja_template_content_format(invalid_pattern)
        self.assertEqual(result, "string")

    def test_detect_empty_template(self):
        """Test handling of empty template (should default to 'string')."""
        result = detect_jinja_template_content_format("")
        self.assertEqual(result, "string")

    def test_detect_msg_content_pattern(self):
        """Test detection of template with msg.content pattern (should be 'openai' format)."""
        msg_content_pattern = """
[gMASK]<sop>
{%- for msg in messages %}
    {%- if msg.role == 'system' %}
<|system|>
{{ msg.content }}
    {%- elif msg.role == 'user' %}
<|user|>{{ '\n' }}
        {%- if msg.content is string %}
{{ msg.content }}
        {%- else %}
            {%- for item in msg.content %}
                {%- if item.type == 'video' or 'video' in item %}
<|begin_of_video|><|video|><|end_of_video|>
                {%- elif item.type == 'image' or 'image' in item %}
<|begin_of_image|><|image|><|end_of_image|>
                {%- elif item.type == 'text' %}
{{ item.text }}
                {%- endif %}
            {%- endfor %}
        {%- endif %}
    {%- elif msg.role == 'assistant' %}
        {%- if msg.metadata %}
<|assistant|>{{ msg.metadata }}
{{ msg.content }}
        {%- else %}
<|assistant|>
{{ msg.content }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{% if add_generation_prompt %}<|assistant|>
{% endif %}
        """

        result = detect_jinja_template_content_format(msg_content_pattern)
        self.assertEqual(result, "openai")

    @staticmethod
    def _process_images(msg_dict, content_format="openai", **options):
        image_data = []
        result = process_content_for_template_format(
            msg_dict, content_format, image_data, [], [], [], **options
        )
        return result, image_data

    def test_process_content_openai_format(self):
        """Test content processing for openai format."""
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this image:"},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/image.jpg"},
                },
                {"type": "text", "text": "What do you see?"},
            ],
        }

        result, image_data = self._process_images(msg_dict)

        # Check that image_data was extracted
        self.assertEqual(len(image_data), 1)
        self.assertEqual(image_data[0].url, "http://example.com/image.jpg")

        # Check that content was normalized
        expected_content = [
            {"type": "text", "text": "Look at this image:"},
            {"type": "image"},  # normalized from image_url
            {"type": "text", "text": "What do you see?"},
        ]
        self.assertEqual(result["content"], expected_content)
        self.assertEqual(result["role"], "user")

    def test_process_content_preserves_image_content_hash(self):
        content_hash = "sha256:" + "ab" * 32
        result, image_data = self._process_images(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "http://example.com/image.jpg",
                            "content_hash": content_hash,
                        },
                    }
                ],
            }
        )
        self.assertEqual(result["content"], [{"type": "image"}])
        self.assertEqual(image_data[0].content_hash, content_hash)

    def test_process_content_string_format(self):
        """Test content processing for string format."""
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/image.jpg"},
                },
                {"type": "text", "text": "world"},
            ],
        }

        result, image_data = self._process_images(msg_dict, "string")

        # For string format, should flatten to text only
        self.assertEqual(result["content"], "Hello world")
        self.assertEqual(result["role"], "user")

        # Image data should not be extracted for string format
        self.assertEqual(len(image_data), 0)

    def test_process_content_with_audio(self):
        """Test content processing with audio content."""
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Listen to this:"},
                {
                    "type": "audio_url",
                    "audio_url": {"url": "http://example.com/audio.mp3"},
                },
            ],
        }

        audio_data = []
        result = process_content_for_template_format(
            msg_dict, "openai", [], [], audio_data, []
        )

        # Check that audio_data was extracted
        self.assertEqual(len(audio_data), 1)
        self.assertEqual(audio_data[0], "http://example.com/audio.mp3")

        # Check that content was normalized
        expected_content = [
            {"type": "text", "text": "Listen to this:"},
            {"type": "audio"},  # normalized from audio_url
        ]
        self.assertEqual(result["content"], expected_content)

    def test_process_content_already_string(self):
        """Test processing content that's already a string."""
        msg_dict = {"role": "user", "content": "Hello world"}

        result, image_data = self._process_images(msg_dict)

        # Should pass through unchanged
        self.assertEqual(result["content"], "Hello world")
        self.assertEqual(result["role"], "user")
        self.assertEqual(len(image_data), 0)

    def test_process_content_with_modalities(self):
        """Test content processing with modalities field."""
        msg_dict = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/image.jpg"},
                    "modalities": ["vision"],
                }
            ],
        }

        modalities = []
        process_content_for_template_format(msg_dict, "openai", [], [], [], modalities)

        # Check that modalities was extracted
        self.assertEqual(len(modalities), 1)
        self.assertEqual(modalities[0], ["vision"])

    def test_process_content_filter_none_values(self):
        """Test that None values are filtered out of processed messages."""
        msg_dict = {
            "role": "user",
            "content": "Hello",
            "name": None,
            "tool_call_id": None,
        }

        result = process_content_for_template_format(msg_dict, "string", [], [], [], [])

        # None values should be filtered out
        expected_keys = {"role", "content"}
        self.assertEqual(set(result.keys()), expected_keys)

    def test_process_content_with_video(self):
        """Test content processing with video_url content."""
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Watch this:"},
                {"type": "video_url", "video_url": {"url": "http://example.com/v.mp4"}},
            ],
        }
        video_data = []
        result = process_content_for_template_format(
            msg_dict, "openai", [], video_data, [], []
        )
        self.assertEqual(len(video_data), 1)
        self.assertEqual(video_data[0], "http://example.com/v.mp4")
        self.assertEqual(result["content"][1], {"type": "video"})

    def test_process_content_video_structured_fields_become_video_data(self):
        """video_url with mdp/fps-style fields lands in VideoData.preprocess_kwargs."""
        msg_dict = {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {
                        "url": "http://example.com/a.mp4",
                        "max_dynamic_patch": 4,
                    },
                },
                {
                    "type": "video_url",
                    "video_url": {
                        "url": "http://example.com/b.mp4",
                        "fps": 1.5,
                        "max_frames": 16,
                    },
                },
            ],
        }
        video_data = []
        process_content_for_template_format(msg_dict, "openai", [], video_data, [], [])
        self.assertEqual(
            [(item.url, item.preprocess_kwargs) for item in video_data],
            [
                ("http://example.com/a.mp4", {"max_dynamic_patch": 4}),
                ("http://example.com/b.mp4", {"fps": 1.5, "max_frames": 16}),
            ],
        )
        self.assertIsInstance(video_data[0], VideoData)

    def test_process_content_v32_encoding(self):
        """Test v32 encoding mode flattens text and ignores structured content parts."""
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/img.jpg"},
                },
                {"type": "text", "text": "World"},
            ],
        }
        result, image_data = self._process_images(msg_dict, use_dpsk_v32_encoding=True)
        # v32 encoding: content is joined text, not list
        self.assertEqual(result["content"], "Hello World")
        # Image data is still extracted
        self.assertEqual(len(image_data), 1)

    def test_process_content_v32_encoding_accepts_responses_input_text(self):
        msg_dict = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Hello"},
                {
                    "type": "input_image",
                    "image_url": "http://example.com/img.jpg",
                    "detail": "auto",
                },
                {"type": "input_text", "text": "World"},
            ],
        }
        result, image_data = self._process_images(msg_dict, use_dpsk_v32_encoding=True)

        self.assertEqual(result["content"], "Hello World")
        self.assertEqual(len(image_data), 1)
        self.assertEqual(image_data[0].url, "http://example.com/img.jpg")

    def test_process_content_invalid_format_raises(self):
        """Test that invalid content_format raises ValueError."""
        msg_dict = {
            "role": "user",
            "content": [{"type": "text", "text": "Hi"}],
        }
        with self.assertRaises(ValueError):
            process_content_for_template_format(
                msg_dict, "invalid_format", [], [], [], []
            )

    def test_process_content_video_with_modalities(self):
        """Test that video content with modalities field is extracted."""
        msg_dict = {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": "http://example.com/v.mp4"},
                    "modalities": ["video"],
                },
            ],
        }
        modalities = []
        process_content_for_template_format(msg_dict, "openai", [], [], [], modalities)
        self.assertEqual(len(modalities), 1)
        self.assertEqual(modalities[0], ["video"])

    def test_detect_template_with_filter(self):
        """Test that content access through a Jinja filter is detected as openai."""
        # Template with | trim filter on content iteration
        template = """
{%- for message in messages %}
    {%- for content in message['content'] | trim %}
        {{- content }}
    {%- endfor %}
{%- endfor %}
        """
        result = detect_jinja_template_content_format(template)
        self.assertEqual(result, "openai")

    def test_detect_template_with_is_test(self):
        """Test that 'is string' test on content triggers openai detection."""
        # Template with 'is string' test that also iterates content
        template = """
{%- for message in messages %}
    {%- if message['content'] is string %}
        {{- message['content'] }}
    {%- else %}
        {%- for item in message['content'] %}
            {{- item }}
        {%- endfor %}
    {%- endif %}
{%- endfor %}
        """
        result = detect_jinja_template_content_format(template)
        self.assertEqual(result, "openai")

    def test_detect_template_with_slice(self):
        """Test that content access through slice is detected as openai."""
        template = """
{%- for message in messages %}
    {%- for item in message['content'][:5] %}
        {{- item }}
    {%- endfor %}
{%- endfor %}
        """
        result = detect_jinja_template_content_format(template)
        self.assertEqual(result, "openai")

    def test_detect_template_no_content_loop_is_string(self):
        """Test that template without content iteration returns string format."""
        template = """
{%- for message in messages %}
    {{- message['role'] }}: {{ message['content'] }}
{%- endfor %}
        """
        # No "image"/"audio"/"video" keyword, no content loop → string
        result = detect_jinja_template_content_format(template)
        self.assertEqual(result, "string")

    def test_detect_msg_content_without_multimodal_keywords(self):
        """Test AST detection of 'for item in msg.content' without keyword shortcut.
        Templates that contain 'image'/'video'/'audio'/'vision' take a shortcut.
        This template deliberately avoids those keywords to test the AST path."""
        template = """
{%- for msg in messages %}
    {%- if msg.content is string %}
        {{- msg.content }}
    {%- else %}
        {%- for item in msg.content %}
            {{- item.text }}
        {%- endfor %}
    {%- endif %}
{%- endfor %}
        """
        result = detect_jinja_template_content_format(template)
        self.assertEqual(result, "openai")


# The tool-result part of the Muse Glimmer 1.5 and Muse Spark Open templates.
_TOOL_NAME_SCAN_TEMPLATE = """
{%- for message in messages -%}
    {%- if message['role'] == 'tool' -%}
        {%- set tname = message.get('name') -%}
        {%- if not tname -%}
            {%- set tcid = message.get('tool_call_id') -%}
            {%- set tns = namespace(name=tcid if tcid else '') -%}
            {%- for m in messages -%}
                {%- if m.get('tool_calls') -%}
                    {%- for tc in m['tool_calls'] -%}
                        {%- if tcid is not none and tc.id is defined and tc.id == tcid -%}
                            {%- set tns.name = tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
            {%- set tname = tns.name -%}
        {%- endif -%}
        {{- '<' ~ tname ~ '>' ~ message['content'] -}}
    {%- endif -%}
{%- endfor -%}
"""


class TestNameToolResults(CustomTestCase):
    def _messages(self):
        def call(call_id, name):
            return {"id": call_id, "type": "function", "function": {"name": name}}

        return [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("a", "f"), call("b", "g")],
            },
            {"role": "tool", "tool_call_id": "b", "content": "1"},
            {"role": "tool", "tool_call_id": "a", "content": "2"},
            {"role": "tool", "tool_call_id": "a", "name": "own", "content": "3"},
            {"role": "tool", "tool_call_id": "unknown", "content": "4"},
            {"role": "assistant", "content": "", "tool_calls": [call("a", "last")]},
            {"role": "tool", "tool_call_id": "a", "content": "5"},
        ]

    @patch(
        "sglang.srt.parser.jinja_template_utils._scans_for_tool_names",
        return_value=True,
    )
    def test_names_match_the_template(self, _scan):
        messages = self._messages()
        before = copy.deepcopy(messages)
        named = name_tool_results(_TOOL_NAME_SCAN_TEMPLATE, messages)
        self.assertEqual(messages, before)
        self.assertEqual(
            [m["name"] for m in named if m["role"] == "tool"],
            ["g", "last", "own", "unknown", "last"],
        )

        template = hf_chat_utils._compile_jinja_template(_TOOL_NAME_SCAN_TEMPLATE)
        self.assertEqual(
            template.render(messages=named), template.render(messages=messages)
        )

    @patch(
        "sglang.srt.parser.jinja_template_utils._scans_for_tool_names",
        return_value=True,
    )
    def test_result_without_an_id_is_left_to_the_template(self, _scan):
        messages = [{"role": "tool", "content": "1"}]
        self.assertEqual(
            name_tool_results(_TOOL_NAME_SCAN_TEMPLATE, messages), messages
        )

    def test_custom_template_reads_name_before_lookup(self):
        """Filling in the name changed an independent expression in the prompt."""
        source = (
            "{{ messages[-1].get('name') or 'anonymous' }}" + _TOOL_NAME_SCAN_TEMPLATE
        )
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "a", "function": {"name": "lookup"}}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "42"},
        ]
        template = hf_chat_utils._compile_jinja_template(source)
        self.assertEqual(
            template.render(messages=name_tool_results(source, messages)),
            "anonymous<lookup>42",
        )

    def test_other_templates_get_the_messages_as_they_are(self):
        messages = self._messages()
        different_lookup = _TOOL_NAME_SCAN_TEMPLATE.replace(
            "set tns.name", "set other.name"
        )
        for template in (
            "{{ messages[0]['name'] }}",
            None,
            {"default": "x"},
            different_lookup,
        ):
            with self.subTest(template=template):
                self.assertIs(name_tool_results(template, messages), messages)


if __name__ == "__main__":
    unittest.main()
