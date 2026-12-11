import os
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.openai import encoding_infix_v1
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_infix_v1 import (
    InfiXChatEncodingAdapter,
    _dump_tool,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MODEL = os.environ.get("INFIX_TEST_MODEL_PATH")


def _tokenizer_file():
    if MODEL is None:
        if is_in_ci():
            raise RuntimeError(
                "INFIX_TEST_MODEL_PATH must point to an InfiX checkpoint"
            )
        raise unittest.SkipTest("INFIX_TEST_MODEL_PATH is required")
    return os.path.join(MODEL, "tokenizer.json")


def _serving(test, tokenizer):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    test.addCleanup(reset_context)
    model_path = MODEL
    args = ServerArgs(
        model_path=model_path,
        reasoning_parser="infix_v1",
        tool_call_parser="infix_v1",
    )
    publish(args, role="tokenizer")
    manager = SimpleNamespace(
        model_path=model_path,
        served_model_name=model_path,
        server_args=args,
        tokenizer=tokenizer,
        model_config=SimpleNamespace(
            is_multimodal=False,
            vocab_size=len(tokenizer),
            context_len=131072,
            hf_config=SimpleNamespace(
                model_type="infix_v1",
                architectures=["InfixV1ForCausalLM"],
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=None,
        create_abort_task=lambda request: None,
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=None,
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=False,
    )
    return OpenAIServingChat(manager, template_manager)


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Return the input text.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                "strict": False,
            },
        }
    ]


class TestInfiXChatEncodingAdapter(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())

    def test_adapter_uses_deepseek_chat_and_infix_output_parsers(self):
        chat = _serving(self, self.tokenizer)
        adapter = chat._encoding_adapter
        self.assertIsInstance(adapter, InfiXChatEncodingAdapter)
        self.assertEqual(adapter._spec, "dsv4")
        self.assertIsNone(adapter.output)
        self.assertEqual(adapter._effort("max"), ("low", None))
        self.assertEqual(chat.reasoning_parser, "infix_v1")
        self.assertEqual(chat.tool_call_parser, "infix_v1")

    def test_all_efforts_render_same_prompt(self):
        chat = _serving(self, self.tokenizer)
        for tools in (None, _tools()):
            prompt_ids = []
            for effort in ("low", "high", "max"):
                request = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "hello"}],
                    tools=tools,
                    reasoning_effort=effort,
                    chat_template_kwargs={"thinking": True},
                )
                prompt_ids.append(chat._process_messages(request, False).prompt_ids)
            self.assertEqual(prompt_ids[0], prompt_ids[1])
            self.assertEqual(prompt_ids[0], prompt_ids[2])

    def test_plain_chat_inherits_deepseek_encoding(self):
        chat = _serving(self, self.tokenizer)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort="max",
            chat_template_kwargs={"thinking": True},
        )
        processed = chat._process_messages(request, False)
        expected = chat._encoding_adapter.deepseek_recipe.encode(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "thinking": True,
                "reasoning_effort": "low",
            }
        )
        self.assertEqual(processed.prompt_ids, expected)

    def test_tool_prompt_uses_infix_encoding(self):
        chat = _serving(self, self.tokenizer)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "echo hello"}],
            tools=_tools(),
            reasoning_effort="max",
            chat_template_kwargs={"thinking": True},
        )
        processed = chat._process_messages(request, False)
        wire = [
            {
                "role": "system",
                "content": "",
                "tools": [_dump_tool(request.tools[0])],
            },
            {"role": "user", "content": "echo hello"},
        ]
        expected = self.tokenizer.encode(
            encoding_infix_v1.encode_messages(
                wire,
                thinking_mode="thinking",
            )
        )
        self.assertEqual(processed.prompt_ids, expected)
        self.assertNotIn('"strict"', self.tokenizer.decode(processed.prompt_ids))

    def test_named_tool_choice_filters_prompt_tools(self):
        chat = _serving(self, self.tokenizer)
        tools = _tools() + [
            {
                "type": "function",
                "function": {
                    "name": "other_tool",
                    "description": "Another tool.",
                    "parameters": {"type": "object"},
                },
            }
        ]
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "echo"}},
            chat_template_kwargs={"thinking": True},
        )
        processed = chat._process_messages(request, False)
        wire = [
            {
                "role": "system",
                "content": "",
                "tools": [_dump_tool(request.tools[0])],
            },
            {"role": "user", "content": "hello"},
        ]
        expected = self.tokenizer.encode(
            encoding_infix_v1.encode_messages(wire, thinking_mode="thinking")
        )
        prompt = self.tokenizer.decode(processed.prompt_ids)
        self.assertEqual(processed.prompt_ids, expected)
        self.assertIn("echo", prompt)
        self.assertNotIn("other_tool", prompt)
        self.assertNotIn('"strict"', prompt)

    def test_dump_tool_dict_matches_model(self):
        payload = _tools()[0]
        payload["function"]["description"] = None
        payload["function"]["parameters"]["description"] = None
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hello"}], tools=[payload]
        )
        tool = request.tools[0]
        dumped = _dump_tool(tool.model_dump())
        self.assertEqual(dumped, _dump_tool(tool))
        self.assertEqual(list(dumped["function"]), ["name", "parameters"])
        self.assertNotIn("description", dumped["function"])
        self.assertIn("description", dumped["function"]["parameters"])
        self.assertIsNone(dumped["function"]["parameters"]["description"])
        self.assertNotIn("strict", dumped["function"])

    def test_task_prompt_and_continuation(self):
        chat = _serving(self, self.tokenizer)
        task_request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "classify this"}],
            task="action",
        )
        task_result = chat._process_messages(task_request, False)
        self.assertIn("<｜action｜>", self.tokenizer.decode(task_result.prompt_ids))

        continue_request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "echo hello"},
                {"role": "assistant", "content": "prefix"},
            ],
            tools=_tools(),
            continue_final_message=True,
        )
        continue_result = chat._process_messages(continue_request, False)
        self.assertTrue(
            self.tokenizer.decode(continue_result.prompt_ids).endswith("prefix")
        )

    def test_enable_thinking_is_normalized_before_reasoning(self):
        chat = _serving(self, self.tokenizer)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hello"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        self.assertIsNone(chat._validate_request(request))
        self.assertTrue(request.chat_template_kwargs["thinking"])
        self.assertFalse(request.skip_special_tokens)
        self.assertTrue(chat._get_reasoning_from_request(request))


if __name__ == "__main__":
    unittest.main()
