import unittest

from sglang.srt.parser import deepseek_recipe_renderer as renderer
from sglang.srt.parser.deepseek_recipe_output import DeepSeekRecipeOutputParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


class TestPreNormalize(CustomTestCase):
    def test_history_translation(self):
        body = renderer.pre_normalize(
            {
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"location": "Paris", "days": 1.5},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
                    {"role": "assistant", "content": "It is"},
                ],
                "thinking": False,
                "continue_final_message": True,
                "response_format": {"type": "structural_tag", "structures": []},
            }
        )
        call = body["messages"][1]["tool_calls"][0]
        self.assertEqual(
            call["function"]["arguments"], '{"location":"Paris","days":1.5}'
        )
        self.assertTrue(body["messages"][3]["prefix"])
        self.assertNotIn("continue_final_message", body)
        self.assertNotIn("response_format", body)


class TestDeepSeekRecipe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tokenizers import Tokenizer

        cls.tokenizer = Tokenizer.from_file(_tokenizer_file())
        cls.deepseek_recipe = renderer.DeepSeekRecipe("dsv41", cls.tokenizer)

    def _ids(self, *tokens):
        return [self.tokenizer.token_to_id(token) for token in tokens]

    def test_encodes_with_the_served_vocabulary(self):
        self.assertEqual(
            self.deepseek_recipe.encode(
                {"messages": [{"role": "user", "content": ""}], "thinking": False}
            ),
            self._ids(
                "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"
            ),
        )
        thinking = self.deepseek_recipe.encode(
            {"messages": [{"role": "user", "content": "hi"}], "thinking": True}
        )
        self.assertEqual(thinking[-2:], self._ids("<｜Assistant｜>", "<think>"))

    def _history_tool_call_prompt(self, arguments):
        deepseek_recipe = renderer.DeepSeekRecipe("dsv4", self.tokenizer)
        prompt_ids = deepseek_recipe.encode(
            {
                "messages": [
                    {"role": "user", "content": "Run it."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "run", "arguments": arguments},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "done"},
                ],
                "thinking": False,
            }
        )
        return self.tokenizer.decode(prompt_ids, skip_special_tokens=False)

    def test_history_dict_arguments_expand_per_key(self):
        """History parameters must not teach the next call an extra arguments key."""
        prompt = self._history_tool_call_prompt({"src": "a.py", "dst": "b.py"})
        self.assertIn('parameter name="src" string="true">a.py<', prompt)
        self.assertIn('parameter name="dst" string="true">b.py<', prompt)
        self.assertNotIn('name="arguments"', prompt)

    def test_history_json_string_arguments_expand_per_key(self):
        prompt = self._history_tool_call_prompt('{"path": "/proj/a.py"}')
        self.assertIn('parameter name="path" string="true">/proj/a.py<', prompt)
        self.assertNotIn('name="arguments"', prompt)

    def test_history_non_string_values_marked_not_string(self):
        prompt = self._history_tool_call_prompt({"count": 3, "tags": ["a"]})
        self.assertIn('parameter name="count" string="false">3<', prompt)
        self.assertIn('parameter name="tags" string="false">["a"]<', prompt)
        self.assertNotIn('name="arguments"', prompt)

    def test_empty_history_arguments_produce_no_parameters(self):
        for arguments in ({}, "{}"):
            with self.subTest(arguments=arguments):
                prompt = self._history_tool_call_prompt(arguments)
                self.assertIn('<｜DSML｜invoke name="run">', prompt)
                self.assertNotIn("<｜DSML｜parameter", prompt)

    def test_tasks_replace_or_follow_the_generation_header(self):
        for thinking in (False, True):
            body = {
                "messages": [{"role": "user", "content": "hello"}],
                "thinking": thinking,
            }
            plain = self.deepseek_recipe.encode(body)
            for task, token in renderer.TASK_TOKENS.items():
                with self.subTest(thinking=thinking, task=task):
                    expected = (
                        plain + self._ids(token)
                        if task == "action"
                        else plain[:-2] + self._ids(token)
                    )
                    self.assertEqual(
                        self.deepseek_recipe.encode(body, task=task), expected
                    )
        continued = {
            "messages": [
                {"role": "user", "content": "count"},
                {"role": "assistant", "content": "1, 2,"},
            ],
            "thinking": False,
            "continue_final_message": True,
        }
        with self.assertRaisesRegex(ValueError, "end with a user message"):
            self.deepseek_recipe.encode(continued, task="query")

    def test_effort_budget_rewrites_the_effort_line(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "thinking": True}
        high = self.tokenizer.decode(
            self.deepseek_recipe.encode({**body, "reasoning_effort": "high"}),
            skip_special_tokens=False,
        )
        self.assertIn("Reasoning Effort: 75 (range 1-100", high)
        for budget in (1, 30, 100):
            with self.subTest(budget=budget):
                expected = high.replace(
                    "Reasoning Effort: 75 ", f"Reasoning Effort: {budget} ", 1
                )
                self.assertEqual(
                    self.deepseek_recipe.encode(body, effort_budget=budget),
                    self.tokenizer.encode(expected, add_special_tokens=False).ids,
                )
        # Chat mode renders no effort line, so the budget changes nothing.
        chat = {"messages": [{"role": "user", "content": "hi"}], "thinking": False}
        self.assertEqual(
            self.deepseek_recipe.encode(chat, effort_budget=30),
            self.deepseek_recipe.encode(chat),
        )

    def test_sliced_conversation_matches_full_prompt_prefix(self):
        """Dropped prompt configuration breaks prefix parity for sliced histories."""
        recipe = renderer.load_deepseek_recipe()
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
        for thinking in (True, False):
            body = {
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "thinking": thinking,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "weather",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                },
            }
            with self.subTest(thinking=thinking):
                conversation = self.deepseek_recipe.convert(body, effort_budget=30)
                full_ids = self.deepseek_recipe.encode_conversation(
                    conversation, effort_budget=30
                )
                self.assertEqual(
                    full_ids, self.deepseek_recipe.encode(body, effort_budget=30)
                )
                history = recipe.Conversation(
                    conversation.messages[:2],
                    thinking_mode=conversation.thinking_mode,
                    tools=conversation.tools,
                    tool_choice=conversation.tool_choice,
                    reasoning_effort=conversation.reasoning_effort,
                    response_schema=conversation.response_schema,
                    response_regex=conversation.response_regex,
                )
                prefix_ids = self.deepseek_recipe.encode_conversation(
                    history, effort_budget=30
                )
                think_token = "<think>" if thinking else "</think>"
                self.assertEqual(
                    prefix_ids[-2:], self._ids("<｜Assistant｜>", think_token)
                )
                self.assertEqual(full_ids[: len(prefix_ids) - 2], prefix_ids[:-2])

    def test_v4_rejects_tools_declared_in_messages(self):
        """V4's encoding has no place for message-declared tools and would drop them."""
        tool = {"type": "function", "function": {"name": "f"}}
        with self.assertRaisesRegex(ValueError, "tools declared in messages"):
            renderer.DeepSeekRecipe("dsv4", self.tokenizer).encode(
                {
                    "messages": [
                        {"role": "system", "content": "", "tools": [tool]},
                        {"role": "user", "content": "x"},
                    ],
                    "thinking": False,
                    "tool_choice": "auto",
                }
            )

    def test_message_tools_render_none_fields_as_absent(self):
        """A message-declared tool's None fields, its type among them, render as if
        absent, as the request's tools do; a null inside its schema stays."""

        def encode(role, tool):
            return self.deepseek_recipe.encode(
                {
                    "messages": [
                        {"role": role, "content": "s", "tools": [tool]},
                        {"role": "user", "content": "x"},
                    ],
                    "thinking": False,
                    "tool_choice": "auto",
                }
            )

        schema = {"type": "object", "properties": {"x": {"default": None}}}
        nulls = {"description": None, "strict": None, "parameters": None}
        for role in ("system", "developer"):
            for function in ({"name": "f"}, {"name": "f", "parameters": schema}):
                with self.subTest(role=role, schema="parameters" in function):
                    declared = encode(
                        role, {"type": None, "function": nulls | function}
                    )
                    self.assertEqual(declared, encode(role, {"function": function}))
                    self.assertEqual(
                        '"default": null'
                        in self.tokenizer.decode(declared, skip_special_tokens=False),
                        "parameters" in function,
                    )

    def test_fastokens_preserves_prompt_ids(self):
        try:
            from fastokens import Tokenizer, _ConfiguredTokenizerShim
        except ImportError:
            self.skipTest("fastokens is not installed")
        if not hasattr(Tokenizer, "encode_segments"):
            self.skipTest("fastokens has no segmented encoder")
        candidate = renderer.DeepSeekRecipe(
            "dsv41", _ConfiguredTokenizerShim(self.tokenizer)
        )
        self.assertIsNotNone(candidate._fast_prompt_tokenizer)
        message = {"role": "user", "content": "中文 👩🏽‍💻 <think>x</think>"}
        for thinking in (False, True):
            body = {"messages": [message], "thinking": thinking}
            with self.subTest(thinking=thinking):
                self.assertEqual(
                    candidate.encode(body), self.deepseek_recipe.encode(body)
                )

    SPLIT_CHARACTER_TEXTS = (
        "Electrons pass through the cytochrome b₆f complex and pump H⁺ ions.",
        "r = 2 × 6.674 × 10⁻¹¹ m³",
        "Nice work \U0001f642\U0001f680 and a naïve café crème brûlée.",
        "∫₀¹ x² dx ≈ ⅓, ∑ₖ k ≤ n²/2 → ∞ and ∀ε ∃δ ∴ ⇒ ⊆ ∪ ∩.",
        "שלום עולם, אמא ואבא.",
    )

    def _parser(self):
        return DeepSeekRecipeOutputParser(
            self.deepseek_recipe, thinking_stage=None, parse_tool_calls=True
        )

    def _split_outputs(self):
        for text in self.SPLIT_CHARACTER_TEXTS:
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            for end in range(1, len(ids)):
                decoded = self.tokenizer.decode(ids[:end])
                if decoded.endswith("\ufffd"):
                    yield ids[:end], decoded.rstrip("\ufffd")

    def test_split_outputs_exist(self):
        self.assertGreaterEqual(len(list(self._split_outputs())), 3)

    def test_whole_output_keeps_the_complete_characters(self):
        for ids, expected in self._split_outputs():
            with self.subTest(ids=ids):
                delta = self._parser().finish(ids, {"type": "length"})
                self.assertEqual(delta.content, expected)

    def test_split_character_fed_before_the_finish(self):
        for ids, expected in self._split_outputs():
            with self.subTest(ids=ids):
                parser = self._parser()
                content = parser.feed(ids).content
                content += parser.finish([], {"type": "length"}).content
                self.assertEqual(content, expected)

    def test_streamed_output_keeps_the_complete_characters(self):
        for ids, expected in self._split_outputs():
            with self.subTest(ids=ids):
                parser = self._parser()
                content = ""
                for start in range(0, len(ids) - 1, 2):
                    content += parser.feed(
                        ids[start : min(start + 2, len(ids) - 1)]
                    ).content
                content += parser.finish(ids[-1:], {"type": "length"}).content
                self.assertEqual(content, expected)

    def test_held_bytes_complete_in_the_next_chunk(self):
        for text in self.SPLIT_CHARACTER_TEXTS:
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            for cut in range(1, len(ids)):
                if self.tokenizer.decode(ids[:cut]).endswith("\ufffd"):
                    with self.subTest(ids=ids, cut=cut):
                        parser = self._parser()
                        content = parser.feed(ids[:cut]).content
                        content += parser.finish(ids[cut:], {"type": "length"}).content
                        self.assertEqual(content, text)

    def test_output_ending_on_a_whole_character_is_unchanged(self):
        for text in self.SPLIT_CHARACTER_TEXTS:
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            delta = self._parser().finish(ids, {"type": "length"})
            self.assertEqual(delta.content, text)

    def test_string_stop_preserves_preceding_split_character(self):
        prefix, stop = "say 🧪", "END"
        ids = self.tokenizer.encode(prefix + stop, add_special_tokens=False).ids
        self.assertTrue(self.tokenizer.decode(ids[:-2]).endswith("\ufffd"))
        for streaming in (False, True):
            for keep_stop in (False, True):
                with self.subTest(streaming=streaming, keep_stop=keep_stop):
                    parser = DeepSeekRecipeOutputParser(
                        self.deepseek_recipe,
                        thinking_stage=None,
                        parse_tool_calls=True,
                        stop=[stop],
                    )
                    content = ""
                    if streaming:
                        content = "".join(parser.feed([i]).content for i in ids[:-1])
                    content += parser.finish(
                        ids[-1:] if streaming else ids,
                        {"type": "stop", "matched": stop},
                        keep_matched_stop=keep_stop,
                    ).content
                    self.assertEqual(content, prefix + (stop if keep_stop else ""))


if __name__ == "__main__":
    unittest.main()
