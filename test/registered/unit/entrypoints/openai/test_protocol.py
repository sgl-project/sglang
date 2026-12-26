# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for OpenAI API protocol models"""

import json
import unittest
from typing import List, Optional

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from sglang.srt.entrypoints.openai.protocol import (
    OPENAI_MAX_N,
    ChatCompletionMessageContentAudioPart,
    ChatCompletionMessageContentAudioURLPart,
    ChatCompletionMessageContentImageURL,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    CompletionRequest,
    DeltaMessage,
    Function,
    FunctionResponse,
    TokenizeRequest,
    Tool,
    ToolCall,
    UsageInfo,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCompletionRequest(CustomTestCase):
    """Test CompletionRequest protocol model"""

    def test_completion_request_validation_errors(self):
        """Test completion request validation errors"""
        with self.assertRaises(ValidationError):
            CompletionRequest()  # missing required fields

        with self.assertRaises(ValidationError):
            CompletionRequest(model="test-model")  # missing prompt

    def test_completion_n_bounds(self):
        """n outside [1, OPENAI_MAX_N] must be rejected before the response path."""
        for n in (-1, 0, OPENAI_MAX_N + 1):
            with self.subTest(n=n), self.assertRaises(ValidationError):
                CompletionRequest(model="test-model", prompt="Hello", n=n)
        for n in (1, OPENAI_MAX_N):
            self.assertEqual(
                CompletionRequest(model="test-model", prompt="Hello", n=n).n, n
            )


class TestAllowedTools(CustomTestCase):
    def _tool(self, name):
        return {"type": "function", "function": {"name": name, "parameters": {}}}

    def _choice(self, names, mode="auto"):
        return {
            "type": "allowed_tools",
            "allowed_tools": {"mode": mode, "tools": [self._tool(n) for n in names]},
        }

    def _request(self, names, **kwargs):
        return ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[self._tool("keep"), self._tool("drop")],
            tool_choice=self._choice(names),
            **kwargs,
        )

    def test_subset_is_normalized_before_generation(self):
        request = self._request(["keep"])
        self.assertEqual(request.tool_choice, "auto")
        self.assertEqual([t.function.name for t in request.tools], ["keep"])
        self.assertEqual(
            ChatCompletionRequest.model_validate(request.model_dump()).model_dump(),
            request.model_dump(),
        )
        empty = self._request([])
        self.assertEqual(empty.tool_choice, "auto")
        self.assertEqual(empty.tools, [])

    def test_message_declarations_are_filtered_without_rewriting_history(self):
        messages = [
            {"role": "system", "content": "", "tools": [self._tool("drop")]},
            {"role": "developer", "content": "", "tools": [self._tool("keep")]},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "old",
                        "type": "function",
                        "function": {"name": "drop", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old", "content": "done"},
        ]
        request = ChatCompletionRequest(
            messages=messages, tool_choice=self._choice(["keep"], mode="required")
        )
        self.assertEqual(request.tool_choice, "required")
        self.assertEqual(request.messages[0].tools, [])
        self.assertEqual(request.messages[1].tools[0].function.name, "keep")
        self.assertEqual(request.messages[2].tool_calls[0].function.name, "drop")
        self.assertEqual(messages[0]["tools"][0]["function"]["name"], "drop")
        params = request.to_sampling_params([], {}, ("json_schema", {"type": "object"}))
        self.assertIn("json_schema", params)

    def test_root_declarations_keep_only_allowed_tools_and_schema_fields(self):
        for strict in (None, False):
            with self.subTest(strict=strict):
                function = {"parameters": {"type": "object"}}
                if strict is not None:
                    function["strict"] = strict
                function.update(name="keep", description="kept schema")
                tools = [
                    {"type": "function", "function": function},
                    self._tool("drop"),
                ]
                request = ChatCompletionRequest(
                    messages=[{"role": "root", "content": "", "tools": tools}],
                    tool_choice=self._choice(["keep"], mode="required"),
                )
                self.assertEqual(request.tool_choice, "required")
                self.assertEqual(
                    [tool.function.name for tool in request.messages[0].tools],
                    ["keep"],
                )
                serialized = request.messages[0].tools[0].function.model_dump()
                self.assertEqual(serialized, function)
                self.assertEqual(list(serialized), list(function))
                self.assertEqual(len(tools), 2)

    def test_root_and_request_declarations_are_both_filtered(self):
        messages = [{"role": "root", "content": "", "tools": [self._tool("drop")]}]
        tools = [self._tool("keep"), self._tool("drop")]
        request = ChatCompletionRequest(
            messages=messages,
            tools=tools,
            tool_choice=self._choice(["keep"]),
        )
        self.assertEqual([tool.function.name for tool in request.tools], ["keep"])
        self.assertEqual(request.messages[0].tools, [])
        self.assertEqual(messages[0]["tools"][0]["function"]["name"], "drop")
        self.assertEqual(len(tools), 2)

    def test_allowed_mode_is_preserved_for_template_rendering(self):
        for mode in ("auto", "required"):
            for template_kwargs in (
                None,
                {},
                {"tool_choice": None},
                {"tool_choice": mode},
            ):
                with self.subTest(mode=mode, template_kwargs=template_kwargs):
                    original = (
                        None if template_kwargs is None else dict(template_kwargs)
                    )
                    request = ChatCompletionRequest(
                        messages=[{"role": "user", "content": "Hi"}],
                        tools=[self._tool("keep"), self._tool("drop")],
                        tool_choice=self._choice(["keep"], mode),
                        chat_template_kwargs=template_kwargs,
                    )
                    self.assertEqual(request.tool_choice, mode)
                    self.assertEqual(request.chat_template_kwargs["tool_choice"], mode)
                    self.assertEqual(template_kwargs, original)
                    self.assertEqual(
                        [tool.function.name for tool in request.tools], ["keep"]
                    )

    def test_invalid_subsets_are_rejected(self):
        for names, mode, expected in [
            (["missing"], "auto", "undeclared"),
            (["keep", "keep"], "auto", "unique"),
            ([], "required", "must not be empty"),
        ]:
            with self.subTest(names=names, mode=mode):
                with self.assertRaisesRegex(ValidationError, expected):
                    ChatCompletionRequest(
                        messages=[{"role": "user", "content": "Hi"}],
                        tools=[self._tool("keep")],
                        tool_choice=self._choice(names, mode),
                    )
        with self.assertRaisesRegex(ValidationError, "conflicts"):
            self._request(["keep"], chat_template_kwargs={"tool_choice": "required"})


class TestChatCompletionRequest(CustomTestCase):
    """Test ChatCompletionRequest protocol model"""

    def _chat_request(self, **params):
        return ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            **params,
        )

    def _assert_rejected_field(self, field, **params):
        with self.assertRaises(ValidationError) as ctx:
            self._chat_request(**params)
        self.assertEqual([error["loc"] for error in ctx.exception.errors()], [(field,)])

    def test_full_assistant_ebnf_preserves_explicit_output_constraints(self):
        constraint = ("full_assistant_ebnf", 'root ::= "generated"')
        for explicit in (
            {},
            {"ebnf": 'root ::= "OK"'},
            {"response_format": {"type": "json_object"}},
        ):
            with self.subTest(explicit=explicit):
                request = ChatCompletionRequest(
                    model="test",
                    messages=[{"role": "user", "content": "Hi"}],
                    tool_choice="required",
                    **explicit,
                )
                params = request.to_sampling_params([], {}, constraint)
                self.assertEqual(params.get("ebnf_full_assistant", False), not explicit)
                if "ebnf" in explicit:
                    self.assertEqual(params["ebnf"], explicit["ebnf"])
                elif "response_format" in explicit:
                    self.assertEqual(
                        json.loads(params["json_schema"]), {"type": "object"}
                    )
                else:
                    self.assertEqual(params["ebnf"], constraint[1])

    def test_json_schema_strict_requires_json_boolean(self):
        base_request = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                },
            },
        }

        for strict in (True, False, None):
            with self.subTest(strict=strict):
                response_format = dict(base_request["response_format"])
                response_format["json_schema"] = {
                    **response_format["json_schema"],
                    "strict": strict,
                }
                request = ChatCompletionRequest.model_validate(
                    {**base_request, "response_format": response_format}
                )
                self.assertIs(request.response_format.json_schema.strict, strict)

        for strict in ("yes", "false", 0, 1):
            with self.subTest(strict=strict), self.assertRaises(ValidationError):
                response_format = dict(base_request["response_format"])
                response_format["json_schema"] = {
                    **response_format["json_schema"],
                    "strict": strict,
                }
                ChatCompletionRequest.model_validate(
                    {**base_request, "response_format": response_format}
                )

    def test_image_content_hash_validation(self):
        digest = "sha256:" + "AB" * 32
        image = ChatCompletionMessageContentImageURL(
            url="https://example.com/image.jpg", content_hash=digest
        )
        self.assertEqual(image.content_hash, digest.lower())
        with self.assertRaises(ValidationError):
            ChatCompletionMessageContentImageURL(
                url="https://example.com/image.jpg", content_hash="not-a-hash"
            )

    def test_image_detail_default_is_auto(self):
        """Clients send detail="default"; it must parse as auto instead of a 400."""
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:,", "detail": "default"},
                        }
                    ],
                }
            ],
        )
        self.assertEqual(request.messages[0].content[0].image_url.detail, "auto")

    def test_image_url_may_be_a_bare_string(self):
        url = "https://example.com/a.png"
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": url}],
                },
            ],
        )
        self.assertEqual(request.messages[0].content[0].image_url.url, url)

    def test_chat_completion_tool_choice_validation(self):
        """Test tool choice validation logic"""
        messages = [{"role": "user", "content": "Hello"}]

        # No tools, tool_choice should default to "none"
        request1 = ChatCompletionRequest(model="test-model", messages=messages)
        self.assertEqual(request1.tool_choice, "none")

        # With tools, tool_choice should default to "auto"
        tools = [
            {
                "type": "function",
                "function": {"name": "test_func", "description": "Test function"},
            }
        ]
        request2 = ChatCompletionRequest(
            model="test-model", messages=messages, tools=tools
        )
        self.assertEqual(request2.tool_choice, "auto")

    def test_chat_completion_reasoning_effort(self):
        """Test chat completion with reasoning effort"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={
                "enabled": True,
                "reasoning_effort": "high",
            },
        )
        self.assertEqual(request.reasoning_effort, "high")
        self.assertEqual(
            request.chat_template_kwargs,
            {"thinking": True, "enable_thinking": True},
        )

    def test_chat_completion_reasoning_effort_none(self):
        """Test reasoning_effort='none' disables thinking"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning_effort="none",
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_chat_completion_reasoning_effort_none_from_reasoning_dict(self):
        """Test reasoning_effort='none' via nested reasoning dict"""
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={"effort": "none"},
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_reasoning_effort_off_is_the_none_tier(self):
        """Qwen4 documents reasoning_effort="off"; it is accepted wherever an
        effort is, and disables thinking like "none"."""
        messages = [{"role": "user", "content": "Hello"}]
        for body in (
            {"reasoning_effort": "off"},
            {"reasoning": {"effort": "off"}},
            {"thinking": {"effort": "off"}},
        ):
            with self.subTest(**body):
                request = ChatCompletionRequest(
                    model="test-model", messages=messages, **body
                )
                self.assertEqual(request.reasoning_effort, "none")
                self.assertIs(request.chat_template_kwargs["thinking"], False)
                self.assertIs(request.chat_template_kwargs["enable_thinking"], False)
        tokenize = TokenizeRequest(messages=messages, reasoning_effort="off")
        self.assertEqual(tokenize.reasoning_effort, "none")

    def test_chat_completion_reasoning_effort_none_overrides_enabled(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            reasoning={"enabled": True, "effort": "none"},
        )
        self.assertEqual(request.reasoning_effort, "none")
        self.assertFalse(request.chat_template_kwargs.get("thinking"))
        self.assertFalse(request.chat_template_kwargs.get("enable_thinking"))

    def test_chat_completion_extended_reasoning_effort_levels(self):
        """Extended effort levels work in both supported request forms."""
        from pydantic import ValidationError

        messages = [{"role": "user", "content": "Hello"}]
        for effort in ("xhigh", "ultra", "max"):
            with self.subTest(effort=effort, request_form="top-level"):
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=messages,
                    reasoning_effort=effort,
                )
                self.assertEqual(request.reasoning_effort, effort)

            with self.subTest(effort=effort, request_form="nested"):
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=messages,
                    reasoning={"effort": effort},
                )
                self.assertEqual(request.reasoning_effort, effort)

        # Unknown values still rejected.
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="test-model",
                messages=messages,
                reasoning_effort="extreme",
            )

    def test_chat_completion_reasoning_effort_is_strictly_validated(self):
        from pydantic import ValidationError

        messages = [{"role": "user", "content": "Hello"}]
        for request_kwargs, expected in (
            ({"reasoning_effort": 0.99}, 0.99),
            ({"reasoning": {"effort": 0.0}}, 0.0),
            # numeric strings coerce identically on BOTH request surfaces
            # (the top-level field's lax union already coerced them).
            ({"reasoning": {"effort": "0.5"}}, 0.5),
            ({"reasoning": {"effort": None, "reasoning_effort": 0.4}}, 0.4),
        ):
            request = ChatCompletionRequest(
                model="test-model", messages=messages, **request_kwargs
            )
            self.assertEqual(request.reasoning_effort, expected)

        for request_kwargs in (
            {"reasoning_effort": -0.1},
            # 0.99 is the maximum valid effort; 1.0 is out of range.
            {"reasoning_effort": 1.0},
            {"reasoning_effort": 1.1},
            {"reasoning_effort": float("nan")},
            {"reasoning_effort": True},
            {"reasoning": {"effort": "invalid"}},
            {"reasoning": {"effort": 1.0}},
            {"reasoning": {"effort": 1.1}},
            {"reasoning": {"effort": "1.5"}},
        ):
            with (
                self.subTest(request_kwargs=request_kwargs),
                self.assertRaises(ValidationError),
            ):
                ChatCompletionRequest(
                    model="test-model", messages=messages, **request_kwargs
                )

    def test_chat_completion_rejects_thinking_parts_outside_assistant(self):
        """Bug regression: adding the thinking part to the SHARED content-part
        union silently widened acceptance to every role (user/system/tool) and
        every model family, where downstream templates cannot render it —
        replacing the previous clean 422 with template-dependent behavior."""
        from pydantic import ValidationError

        for role in ("user", "system", "tool"):
            with self.subTest(role=role), self.assertRaises(ValidationError):
                ChatCompletionRequest(
                    model="test-model",
                    messages=[
                        {
                            "role": role,
                            "content": [{"type": "thinking", "thinking": "x"}],
                        }
                    ],
                )

    def test_assistant_reasoning_alias_folds_into_reasoning_content(self):
        for role, fields, expected in [
            ("assistant", {"reasoning": "r"}, "r"),
            ("assistant", {"reasoning": "r", "reasoning_content": "c"}, "c"),
            ("system", {"reasoning": "r"}, None),
        ]:
            with self.subTest(role=role, fields=fields):
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=[{"role": role, "content": "a", **fields}],
                )
                self.assertEqual(request.messages[0].reasoning_content, expected)

    def test_chat_completion_json_format(self):
        """Test chat completion json format"""
        transcript = "Good morning! It's 7:00 AM, and I'm just waking up. Today is going to be a busy day, "
        "so let's get started. First, I need to make a quick breakfast. I think I'll have some "
        "scrambled eggs and toast with a cup of coffee. While I'm cooking, I'll also check my "
        "emails to see if there's anything urgent."

        messages = [
            {
                "role": "system",
                "content": "The following is a voice message transcript. Only answer in JSON.",
            },
            {
                "role": "user",
                "content": transcript,
            },
        ]

        class VoiceNote(BaseModel):
            title: str = Field(description="A title for the voice note")
            summary: str = Field(
                description="A short one sentence summary of the voice note."
            )
            strict: Optional[bool] = True
            actionItems: List[str] = Field(
                description="A list of action items from the voice note"
            )

        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            top_k=40,
            min_p=0.05,
            separate_reasoning=False,
            stream_reasoning=False,
            chat_template_kwargs={"custom_param": "value"},
            response_format={
                "type": "json_schema",
                "schema": VoiceNote.model_json_schema(),
            },
        )
        res_format = request.response_format
        json_format = res_format.json_schema
        name = json_format.name
        schema = json_format.schema_
        strict = json_format.strict
        self.assertEqual(name, "VoiceNote")
        self.assertEqual(strict, True)
        self.assertNotIn("strict", schema["properties"])

        request = ChatCompletionRequest(
            model="test-model",
            messages=messages,
            top_k=40,
            min_p=0.05,
            separate_reasoning=False,
            stream_reasoning=False,
            chat_template_kwargs={"custom_param": "value"},
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "VoiceNote",
                    "schema": VoiceNote.model_json_schema(),
                    "strict": True,
                },
            },
        )
        res_format = request.response_format
        json_format = res_format.json_schema
        name = json_format.name
        schema = json_format.schema_
        strict = json_format.strict
        self.assertEqual(name, "VoiceNote")
        self.assertEqual(strict, True)

    def test_schema_derived_strict_false_constraint_gated_on_renderer(self):
        """A `strict` field on the user's model doubles as the protocol switch.

        set_json_schema pops `strict` out of the schema's properties and feeds
        its default into response_format. strict=False drops the sampling
        constraint only when the renderer forwards response_format to the
        model; otherwise the schema would be silently ignored, so the
        constraint stays installed.
        """

        class Note(BaseModel):
            title: str
            strict: bool = False

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "Return JSON"}],
            response_format={
                "type": "json_schema",
                "schema": Note.model_json_schema(),
            },
        )

        self.assertIs(request.response_format.json_schema.strict, False)
        self.assertNotIn(
            "strict", request.response_format.json_schema.schema_["properties"]
        )
        sampling_params = request.to_sampling_params(
            stop=[], model_generation_config={}
        )
        self.assertIn("json_schema", sampling_params)
        sampling_params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            renderer_handles_response_format=True,
        )
        self.assertNotIn("json_schema", sampling_params)

    def test_legacy_schema_must_be_an_object(self):
        """A non-object legacy `schema` is a validation error (400), not a 500."""
        for schema in (True, False):
            with self.subTest(schema=schema):
                with self.assertRaises(ValidationError):
                    self._chat_request(
                        response_format={"type": "json_schema", "schema": schema}
                    )

    def test_legacy_empty_schema_is_converted(self):
        """An empty legacy `schema` is a schema, not a missing one."""
        request = self._chat_request(
            response_format={"type": "json_schema", "schema": {}}
        )
        self.assertEqual(request.response_format.json_schema.schema_, {})
        sampling_params = request.to_sampling_params(
            stop=[], model_generation_config={}
        )
        self.assertEqual(json.loads(sampling_params["json_schema"]), {})

    def test_legacy_schema_properties_must_be_an_object(self):
        """A present non-object legacy `properties`, null included, is a 400.

        Accepting it let the grammar backend reject it later, which a streaming
        client saw as an SSE error under HTTP 200.
        """
        for properties in (["strict"], None):
            with self.subTest(properties=properties):
                with self.assertRaises(ValidationError):
                    self._chat_request(
                        response_format={
                            "type": "json_schema",
                            "schema": {"type": "object", "properties": properties},
                        }
                    )

    def test_legacy_schema_keeps_boolean_strict_property(self):
        """Only a model-field `strict` subschema is taken as the strict switch;
        a boolean `strict` subschema stays in the schema."""
        request = self._chat_request(
            response_format={
                "type": "json_schema",
                "schema": {"type": "object", "properties": {"strict": True}},
            }
        )
        json_schema = request.response_format.json_schema
        self.assertIsNone(json_schema.strict)
        self.assertEqual(json_schema.schema_["properties"], {"strict": True})

    def test_non_strict_response_format_constraint_gated_on_renderer(self):
        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "Return JSON"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                    "strict": False,
                },
            },
        )
        sampling_params = request.to_sampling_params(
            stop=[], model_generation_config={}
        )
        self.assertIn("json_schema", sampling_params)
        sampling_params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            renderer_handles_response_format=True,
        )
        self.assertNotIn("json_schema", sampling_params)

    def test_zero_output_limits_preserve_precedence(self):
        """An explicit zero completion limit must survive request conversion."""
        for params, expected in (
            ({}, None),
            ({"max_tokens": None, "max_completion_tokens": None}, None),
            ({"max_tokens": 0}, 0),
            ({"max_completion_tokens": 0}, 0),
            ({"max_tokens": 5, "max_completion_tokens": 0}, 0),
            ({"max_tokens": 0, "max_completion_tokens": 5}, 5),
            ({"max_tokens": 5, "max_completion_tokens": None}, 5),
        ):
            with self.subTest(params=params):
                request = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "Hello"}], **params
                )
                sampling_params = SamplingParams(**request.to_sampling_params([], {}))
                sampling_params.verify(vocab_size=32)
                self.assertEqual(sampling_params.max_new_tokens, expected)

    def test_out_of_range_sampling_params_are_rejected(self):
        """Out-of-range sampling values previously passed validation."""
        for field, value in (
            ("n", -1),
            ("n", 0),
            ("n", OPENAI_MAX_N + 1),
            ("top_logprobs", -1),
            ("temperature", -0.1),
            ("temperature", float("inf")),
        ):
            with self.subTest(field=field, value=value):
                self._assert_rejected_field(field, **{field: value}, logprobs=True)

    def test_invalid_output_limits_are_rejected(self):
        """Invalid limits must not be hidden by precedence or coerced from booleans."""
        for params, field in (
            ({"max_tokens": -1}, "max_tokens"),
            ({"max_completion_tokens": -1}, "max_completion_tokens"),
            ({"max_tokens": -1, "max_completion_tokens": 1}, "max_tokens"),
            ({"max_tokens": False}, "max_tokens"),
            ({"max_tokens": True}, "max_tokens"),
            (
                {"max_tokens": 5, "max_completion_tokens": False},
                "max_completion_tokens",
            ),
        ):
            with self.subTest(params=params):
                self._assert_rejected_field(field, **params)

    def test_sampling_param_boundaries_are_accepted(self):
        for params in (
            {"n": 1, "logprobs": True, "top_logprobs": 0},
            {"n": OPENAI_MAX_N, "logprobs": True, "top_logprobs": 20},
            {"temperature": 0.0},
        ):
            with self.subTest(params=params):
                self._chat_request(**params)
        self.assertIsNone(self._chat_request().temperature)

    def test_openai_limits_are_deliberately_not_enforced(self):
        """The engine applies these values as expected; they must not be rejected."""
        for params in (
            {"temperature": 3.0},
            {"logprobs": True, "top_logprobs": 50},
            {"top_logprobs": 3},
            {"logit_bias": {"1": -1000, "2": 1e4}},
        ):
            with self.subTest(params=params):
                self._chat_request(**params)


class TestAudioContentParts(CustomTestCase):
    """Test audio content parts and the input_audio conversion"""

    def _audio_part(self, part):
        """Validate a content part the way a request body would deliver it."""
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": [part]}],
        )
        return request.messages[0].content[0]

    def test_input_audio_converted_to_data_uri(self):
        part = self._audio_part(
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}
        )
        # Converted during validation, so the inline type does not survive.
        self.assertIsInstance(part, ChatCompletionMessageContentAudioURLPart)
        self.assertEqual(part.type, "audio_url")
        self.assertEqual(part.audio_url.url, "data:audio/wav;base64,QUJD")

    def test_input_audio_mp3_uses_registered_mime_type(self):
        part = self._audio_part(
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}}
        )
        self.assertEqual(part.audio_url.url, "data:audio/mpeg;base64,QUJD")

    def test_input_audio_rejects_unsupported_format(self):
        with self.assertRaises(ValidationError):
            self._audio_part(
                {
                    "type": "input_audio",
                    "input_audio": {"data": "QUJD", "format": "ogg"},
                }
            )

    def test_input_audio_requires_a_payload(self):
        with self.assertRaises(ValidationError):
            self._audio_part({"type": "input_audio"})

    def test_audio_url_requires_a_payload(self):
        with self.assertRaises(ValidationError):
            self._audio_part({"type": "audio_url"})

    def test_schema_advertises_both_spellings(self):
        """Accepting input_audio without publishing it would hide the feature.

        Each variant requires its own payload, so the schema states that exactly
        one of the two forms is expected rather than leaving both optional.
        """
        schema = TypeAdapter(ChatCompletionMessageContentAudioPart).json_schema()
        variants = {
            frozenset(schema["$defs"][ref["$ref"].rsplit("/", 1)[-1]]["required"])
            for ref in schema["anyOf"]
        }
        self.assertEqual(
            variants,
            {frozenset({"type", "audio_url"}), frozenset({"type", "input_audio"})},
        )


class TestModelSerialization(CustomTestCase):
    """Test model serialization with hidden states"""

    def _chat_payloads(self, tool_calls):
        response = ChatCompletionResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant", content="Hello", tool_calls=tool_calls
                    ),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        stream_response = ChatCompletionStreamResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=0,
                    delta=DeltaMessage(content="Hello", tool_calls=tool_calls),
                )
            ],
        )
        return (
            json.loads(response.model_dump_json())["choices"][0]["message"],
            json.loads(stream_response.model_dump_json())["choices"][0]["delta"],
        )

    def test_absent_tool_calls_are_omitted(self):
        """Chat responses omit absent tool calls instead of emitting null."""
        for payload in self._chat_payloads(None):
            self.assertNotIn("tool_calls", payload)

    def test_present_tool_calls_are_preserved(self):
        tool_call = ToolCall(
            id="call-1",
            function=FunctionResponse(name="get_weather", arguments="{}"),
        )
        for tool_calls in ([], [tool_call]):
            expected = [tool.model_dump() for tool in tool_calls]
            with self.subTest(tool_calls=expected):
                for payload in self._chat_payloads(tool_calls):
                    self.assertEqual(payload["tool_calls"], expected)

    def test_hidden_states_excluded_when_none(self):
        """Test that None hidden_states are excluded with exclude_none=True"""
        choice = ChatCompletionResponseChoice(
            index=0,
            message=ChatMessage(role="assistant", content="Hello"),
            finish_reason="stop",
            hidden_states=None,
        )

        response = ChatCompletionResponse(
            id="test-id",
            model="test-model",
            choices=[choice],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=1, total_tokens=6),
        )

        # Test exclude_none serialization (should exclude None hidden_states)
        data = response.model_dump(exclude_none=True)
        self.assertNotIn("hidden_states", data["choices"][0])

    def test_prompt_token_ids_and_meta_info_serialization(self):
        """Test that prompt_token_ids and meta_info serialize only when set."""
        default_choice = ChatCompletionResponseChoice(
            index=0,
            message=ChatMessage(role="assistant", content="Hello"),
            finish_reason="stop",
        )
        default_data = default_choice.model_dump()
        self.assertNotIn("prompt_token_ids", default_data)
        self.assertNotIn("response_token_ids", default_data)
        self.assertNotIn("meta_info", default_data)

        choice = ChatCompletionResponseChoice(
            index=0,
            message=ChatMessage(role="assistant", content="Hello"),
            finish_reason="stop",
            prompt_token_ids=[1, 2, 3],
            response_token_ids=[4, 5],
            meta_info={"prompt_tokens": 3},
        )
        data = choice.model_dump()
        self.assertEqual(data["prompt_token_ids"], [1, 2, 3])
        self.assertNotIn("token_ids", data)
        self.assertEqual(data["response_token_ids"], [4, 5])
        self.assertEqual(data["meta_info"], {"prompt_tokens": 3})


class TestFunctionDeferLoading(CustomTestCase):
    """Test defer_loading field behavior on Function/Tool."""

    def test_function_defer_loading_false_serialized(self):
        """defer_loading=False is an explicit value and must be preserved."""
        f = Function(name="foo", defer_loading=False)
        data = f.model_dump()
        self.assertIn("defer_loading", data)
        self.assertFalse(data["defer_loading"])

    def test_function_serialization_preserves_input_key_order(self):
        function = Function.model_validate(
            {
                "parameters": {"type": "object"},
                "name": "lookup",
                "strict": False,
                "description": "Look up a value.",
            }
        )
        self.assertEqual(
            list(function.model_dump(exclude_none=True)),
            ["parameters", "name", "strict", "description"],
        )

    def test_tool_level_defer_loading_propagates_to_function(self):
        """defer_loading at the Tool level should propagate to Function."""
        tool = Tool(
            type="function",
            defer_loading=True,
            function={"name": "search_db"},
        )
        self.assertTrue(tool.function.defer_loading)
        data = tool.model_dump()
        self.assertTrue(data["function"]["defer_loading"])

    def test_function_level_defer_loading_wins_over_tool_level(self):
        """Explicit function-level value is preserved when both set."""
        tool = Tool(
            type="function",
            defer_loading=True,
            function={"name": "search_db", "defer_loading": False},
        )
        self.assertFalse(tool.function.defer_loading)

    def test_tool_without_defer_loading_dumps_client_fields_only(self):
        """The dict passed to chat templates must not gain a null field."""
        raw = {
            "type": "function",
            "function": {
                "name": "search_db",
                "description": "Search the database.",
                "parameters": {"type": "object"},
            },
        }
        tool = Tool.model_validate(raw)
        self.assertEqual(tool.model_dump(), raw)
        self.assertEqual(json.loads(tool.model_dump_json()), raw)


class TestValidationEdgeCases(CustomTestCase):
    """Test edge cases and validation scenarios"""

    def test_negative_token_limits(self):
        """Test negative token limits"""
        with self.assertRaises(ValidationError):
            CompletionRequest(model="test-model", prompt="Hello", max_tokens=-1)


class TestAssistantToolCallNames(unittest.TestCase):
    """A tool call in the conversation history must name its function."""

    def _request(self, function):
        return ChatCompletionRequest(
            model="m",
            messages=[
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": function}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        )

    def test_nameless_tool_call_rejected(self):
        for label, function in {
            "missing": {"arguments": "{}"},
            "null": {"name": None, "arguments": "{}"},
            "empty": {"name": "", "arguments": "{}"},
        }.items():
            with self.subTest(case=label):
                with self.assertRaises(ValidationError) as ctx:
                    self._request(function)
                self.assertIn("'function.name' is required", str(ctx.exception))


class TestDeepSeekPrefixCompletion(unittest.TestCase):
    """The DeepSeek API spelling of prefix completion: a final assistant
    message with `prefix: true` means continue_final_message."""

    def _request(self, messages, **kwargs):
        return ChatCompletionRequest(model="m", messages=messages, **kwargs)

    def test_trailing_assistant_prefix_continues_the_message(self):
        request = self._request(
            [
                {"role": "user", "content": "Please write quick sort code"},
                {"role": "assistant", "content": "```python\n", "prefix": True},
            ]
        )
        self.assertTrue(request.continue_final_message)
        self.assertTrue(request.messages[-1].prefix)

    def test_prefix_wins_over_an_explicit_continue_final_message(self):
        request = self._request(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Sure,", "prefix": True},
            ],
            continue_final_message=False,
        )
        self.assertTrue(request.continue_final_message)

    def test_prefix_false_or_absent_leaves_the_default(self):
        for label, last in {
            "false": {"role": "assistant", "content": "Sure,", "prefix": False},
            "absent": {"role": "assistant", "content": "Sure,"},
        }.items():
            with self.subTest(case=label):
                request = self._request([{"role": "user", "content": "hi"}, last])
                self.assertFalse(request.continue_final_message)

    def test_role_matching_is_case_insensitive(self):
        """`_normalize_role` accepts any casing, and /v1/tokenize re-validates
        the normalized dump; a case-sensitive read here made the two endpoints
        disagree on the same messages."""
        request = self._request(
            [
                {"role": "user", "content": "hi"},
                {"role": "Assistant", "content": "Sure,", "prefix": True},
            ]
        )
        self.assertTrue(request.continue_final_message)

    def test_only_the_final_message_counts(self):
        request = self._request(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Sure,", "prefix": True},
                {"role": "user", "content": "go on"},
            ]
        )
        self.assertFalse(request.continue_final_message)


class TestThinkingObject(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def _request(self, **kwargs):
        return ChatCompletionRequest(model="m", messages=self.MESSAGES, **kwargs)

    def test_disabled_turns_reasoning_off(self):
        request = self._request(thinking={"type": "disabled"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)
        self.assertIs(request.chat_template_kwargs["enable_thinking"], False)

    def test_effort_outranks_reasoning_effort(self):
        request = self._request(
            reasoning_effort="max", thinking={"type": "enabled", "effort": "low"}
        )
        self.assertEqual(request.reasoning_effort, "low")

    def test_effort_outranks_reasoning_object(self):
        request = self._request(reasoning={"effort": "max"}, thinking={"effort": "low"})
        self.assertEqual(request.reasoning_effort, "low")

    def test_disabled_wins_over_an_effort_derived_toggle(self):
        request = self._request(reasoning_effort="high", thinking={"type": "disabled"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)

    def test_invalid_effort_names_the_thinking_field(self):
        with self.assertRaisesRegex(ValidationError, "invalid thinking effort"):
            self._request(thinking={"type": "enabled", "effort": "bogus"})

    def test_adaptive_is_treated_as_enabled(self):
        request = self._request(thinking={"type": "adaptive"})
        self.assertIs(request.chat_template_kwargs["thinking"], True)

    def test_explicit_none_effort_survives_a_thinking_object(self):
        request = self._request(reasoning_effort="none", thinking={"keep": "all"})
        self.assertIs(request.chat_template_kwargs["thinking"], False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
