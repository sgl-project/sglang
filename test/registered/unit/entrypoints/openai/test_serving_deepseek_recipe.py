import asyncio
import json
import re
import unittest
from copy import deepcopy
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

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


def _serving(
    test, tokenizer, *, is_multimodal=False, handler=None, engine=None, **server_args
):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    test.addCleanup(reset_context)
    args = ServerArgs(
        model_path="dummy",
        reasoning_parser="deepseek-v41",
        tool_call_parser="deepseekv41",
        **server_args,
    )
    publish(args, role="tokenizer")
    manager = SimpleNamespace(
        model_path="dummy",
        served_model_name="dummy",
        server_args=args,
        tokenizer=tokenizer,
        model_config=SimpleNamespace(
            is_multimodal=is_multimodal,
            vocab_size=len(tokenizer),
            context_len=131072,
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DeepseekV41ForCausalLM"],
                to_dict=lambda: {},
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=engine,
        create_abort_task=lambda request: None,
        request_logger=SimpleNamespace(log_requests=False),
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=None,
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=False,
    )
    return (handler or OpenAIServingChat)(manager, template_manager)


class TestHandlerRequestSemantics(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())

    def _token(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)

    def _prompt(self, chat, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}], **fields
        )
        return chat._process_messages(request, False)

    def test_tool_result_images_follow_prompt_order(self):
        """Out-of-order tool results render in call order; their images must follow."""
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        chat = _serving(self, self.tokenizer, is_multimodal=True)
        names = ("a", "b")
        urls = {name: f"https://example.com/{name}.png" for name in names}
        calls = [
            {
                "id": name,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            for name in names
        ]
        results = [
            {
                "role": "tool",
                "tool_call_id": name,
                "content": [
                    {"type": "text", "text": f"result {name}"},
                    {"type": "image_url", "image_url": {"url": urls[name]}},
                ],
            }
            for name in reversed(names)
        ]
        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "both?"},
                {"role": "assistant", "content": "", "tool_calls": calls},
                *results,
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": name, "parameters": {"type": "object"}},
                }
                for name in names
            ],
        )
        processed = chat._process_messages(request, True)
        prompt = self.tokenizer.decode(processed.prompt_ids)
        self.assertLess(prompt.index("result a"), prompt.index("result b"))
        self.assertEqual(
            [image.url for image in processed.image_data], [urls["a"], urls["b"]]
        )

    def test_quoted_image_placeholder_is_text(self):
        """A message that quotes the image placeholder renders it as text: the request
        is accepted, and only real images get a placeholder slot (#39274)."""
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        placeholder = "<｜deepseek_image｜>"
        url = "https://example.com/a.png"
        chat = _serving(self, self.tokenizer, is_multimodal=True)
        request = ChatCompletionRequest(
            messages=[
                {"role": "system", "content": f"Never print {placeholder}."},
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": f"It printed {placeholder}.",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "get", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c", "content": f"out {placeholder}"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Is {placeholder} this image?"},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "get", "parameters": {"type": "object"}},
                }
            ],
        )
        processed = chat._process_messages(request, True)
        self.assertEqual(processed.prompt_ids.count(self._token(placeholder)), 1)
        self.assertEqual([image.url for image in processed.image_data], [url])
        self.assertEqual(
            self.tokenizer.decode(processed.prompt_ids).count(placeholder), 5
        )

    def _parse(self, chat, text, *, matched=None, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        eos = self._token("<｜end▁of▁sentence｜>")
        request = ChatCompletionRequest(
            messages=fields.pop("messages", [{"role": "user", "content": "hi"}]),
            **fields,
        )
        output_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if matched is None:
            output_ids.append(eos)
        reasoning, content, tool_calls, _ = chat._encoding_output().parse_chat_response(
            request=request,
            output_ids=output_ids,
            finish_reason={"type": "stop", "matched": matched or eos},
        )
        return reasoning, content, tool_calls

    def test_output_parsing_starts_where_the_prompt_ends(self):
        chat = _serving(self, self.tokenizer)
        thinking = {"chat_template_kwargs": {"thinking": True}}
        answer = "Let me think.</think>Hello"
        self.assertEqual(
            self._parse(chat, answer, **thinking)[:2], ("Let me think.", "Hello")
        )
        # Thinking is off by default and a task replaces the thinking header,
        # so the output is all answer.
        self.assertIsNone(self._parse(chat, answer)[0])
        self.assertEqual(
            self._parse(chat, "A title", task="title", **thinking)[:2],
            (None, "A title"),
        )
        continued = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        self.assertEqual(
            self._parse(
                chat,
                " world",
                messages=continued,
                continue_final_message=True,
                **thinking,
            )[:2],
            (None, " world"),
        )

    def test_logprob_bytes_are_the_token_bytes(self):
        """The vocabulary is byte-level even though its first ids are special tokens,
        also behind fastokens' backend, whose decoder carries no type, and when the
        ByteLevel decoder sits in a Sequence (LFM2)."""
        from tokenizers import decoders
        from transformers import PreTrainedTokenizerFast

        for backend in ("huggingface", "fastokens", "sequence decoder"):
            with self.subTest(backend):
                tokenizer = self.tokenizer
                if backend == "sequence decoder":
                    tokenizer = PreTrainedTokenizerFast(
                        tokenizer_file=_tokenizer_file()
                    )
                    tokenizer.backend_tokenizer.decoder = decoders.Sequence(
                        [decoders.ByteLevel()]
                    )
                if backend == "fastokens":
                    try:
                        from sglang.srt.hf_transformers.tokenizer import (
                            _shim_fastokens_backend,
                        )

                        tokenizer = _shim_fastokens_backend(
                            PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())
                        )
                    except ImportError:
                        self.skipTest("fastokens is not installed")
                chat = _serving(self, tokenizer)
                [logprob] = chat._build_token_logprobs_from_raw(
                    [(-0.1, self._token("ð"), "�")], None
                )
                self.assertEqual(logprob.bytes, [0xF0])

    def test_reasoning_effort_matches_across_endpoints(self):
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            ResponsesRequest,
            TokenizeRequest,
        )
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )
        from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize

        chat = _serving(self, self.tokenizer)
        responses = OpenAIServingResponses(
            chat.tokenizer_manager, chat.template_manager
        )
        tokenize = OpenAIServingTokenize.__new__(OpenAIServingTokenize)
        tokenize.chat_serving = chat
        tokenize.tokenizer_manager = chat.tokenizer_manager

        for effort, native_effort, budget in (
            ("low", None, 50),
            ("max", None, 100),
            (30, None, 30),
            ("low", "max", 50),
            (None, "low", 50),
        ):
            with self.subTest(effort=effort, native_effort=native_effort):
                template_kwargs = {"thinking": True}
                if effort is not None:
                    template_kwargs["reasoning_effort"] = effort
                body = dict(
                    model=MODEL,
                    messages=[{"role": "user", "content": "hi"}],
                    reasoning_effort=native_effort,
                    chat_template_kwargs=template_kwargs,
                )
                generated, _ = chat._convert_to_internal_request(
                    ChatCompletionRequest(**deepcopy(body))
                )
                token_ids = asyncio.run(
                    tokenize._tokenize_chat_request(TokenizeRequest(**deepcopy(body)))
                )
                _, _, engine_prompts, _ = asyncio.run(
                    responses._make_request(
                        ResponsesRequest(
                            model=MODEL,
                            input="hi",
                            reasoning=(
                                {"effort": native_effort} if native_effort else None
                            ),
                            chat_template_kwargs=template_kwargs,
                        ),
                        None,
                        self.tokenizer,
                    )
                )
                self.assertIn(
                    f"Reasoning Effort: {budget} ",
                    self.tokenizer.decode(
                        generated.input_ids, skip_special_tokens=False
                    ),
                )
                self.assertEqual(token_ids, generated.input_ids)
                self.assertEqual(engine_prompts, [generated.input_ids])


SEARCH_TOOL = {"type": "tool_search", "execution": "client"}
STRING = {"type": "string"}
WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Weather",
    "parameters": {
        "type": "object",
        "properties": {"city": STRING, "unit": STRING},
        "required": ["city"],
    },
}
DEFERRED_WEATHER = {**WEATHER_TOOL, "defer_loading": True}
NAMED_WEATHER = {"type": "function", "name": "get_weather"}
APPLY_PATCH_TOOL = {"type": "custom", "name": "apply_patch"}
SHELL_TOOL = {"type": "custom", "name": "shell_exec", "description": "Run a command"}
SEARCH_DOCS_TOOL = {
    "name": "search_docs",
    "description": "Search",
    "input_schema": {"type": "object", "properties": {"q": STRING}},
}
TICKET_TOOL = {
    "name": "create_ticket",
    "description": "Ticket",
    "input_schema": {
        "type": "object",
        "properties": {"order": STRING},
        "required": ["order"],
    },
    "strict": True,
    "defer_loading": True,
}
ASK_TICKET = {"role": "user", "content": "Open a ticket for A-1"}
SAID = {"role": "assistant", "content": "Done"}
SEARCHED_DOCS = {
    "role": "assistant",
    "content": [{"type": "tool_use", "id": "t", "name": "search_docs", "input": {}}],
}


def _function(name, **properties):
    parameters = {"type": "object", "properties": properties}
    return {"type": "function", "name": name, "parameters": parameters}


def _crm(*members, **fields):
    return {"type": "namespace", "name": "crm", "tools": list(members), **fields}


TICKET_MEMBER = {**_function("create_ticket", order=STRING), "description": "Ticket"}
CRM_NAMESPACE = _crm(TICKET_MEMBER, description="CRM")


def _addition(tool):
    return {"role": "system", "content": [{"type": "tool_addition", "tool": tool}]}


ADD_TICKET = _addition({"type": "tool_reference", "name": "create_ticket"})
DEFINE_TICKET = _addition(
    {
        "type": "tool_definition",
        "definition": {k: v for k, v in TICKET_TOOL.items() if k != "defer_loading"},
    }
)


def _tool_result(content):
    block = {"type": "tool_result", "tool_use_id": "t", "content": content}
    return {"role": "user", "content": [block]}


def _search_history(found_tools, call_id="search"):
    """A question, a client search call and the result that found `found_tools`."""
    search = {"call_id": call_id, "execution": "client"}
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {"type": "tool_search_call", "arguments": {"query": "weather"}, **search},
        {"type": "tool_search_output", "tools": found_tools, **search},
    ]


def _result(call_id):
    return {"type": "function_call_output", "call_id": call_id, "output": "ok"}


def _invoke(name, **arguments):
    parameters = "".join(
        f'<｜DSML｜ parameter name="{key}" string="true">{value}</｜DSML｜ parameter>\n'
        for key, value in arguments.items()
    )
    return f'<｜DSML｜ invoke name="{name}">\n{parameters}</｜DSML｜ invoke>\n'


def _dsml_calls(*invokes):
    return "<｜DSML｜ calls>\n" + "".join(invokes) + "</｜DSML｜ calls>"


def _dsml_call(name, **arguments):
    return _dsml_calls(_invoke(name, **arguments))


def _schemas(prompt):
    """The schema lines the prompt shows, initially or as updates."""
    return re.findall(r'^\{"name": .*$', prompt, flags=re.MULTILINE)


def _schema_names(prompt):
    return " ".join(re.findall(r'^\{"name": "([^"]+)"', prompt, flags=re.MULTILINE))


async def _sse_payloads(stream):
    return [
        json.loads(line.removeprefix("data: "))
        async for chunk in stream
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


def _recipe_v41():
    """recipe's own conversion options and V4.1 encoding, with the served image
    token."""
    import deepseek_recipe as recipe

    from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN

    special = recipe.SpecialTokens(image=IMAGE_TOKEN)
    options = recipe.ConversionOptions().with_special_tokens(special)
    encoding = (
        recipe.DeepseekV41Encoding()
        .with_special_tokens(special)
        .with_tokenizer(recipe.Tokenizer.from_file(_tokenizer_file()))
    )
    return options, encoding


class _Engine:
    """Answers each request with its next scripted output and keeps its prompt;
    `chunk_tokens` splits the output into chunks of that many tokens, and
    `before_output` is awaited once, ahead of the next output."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.outputs = []
        self.prompts = []
        self.requests = []
        self.chunk_tokens = None
        self.before_output = None

    def __call__(self, adapted_request, raw_request):
        self.requests.append(adapted_request)
        self.prompts.append(self.tokenizer.decode(adapted_request.input_ids))
        eos = self.tokenizer.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
        output_ids = self.tokenizer.encode(
            self.outputs.pop(0), add_special_tokens=False
        ) + [eos]
        step = self.chunk_tokens or len(output_ids)
        ends = [*range(step, len(output_ids), step), len(output_ids)]

        async def generate():
            before, self.before_output = self.before_output, None
            if before is not None:
                await before()
            # The engine's default streaming: each chunk holds the output so far.
            for end in ends:
                yield {
                    "text": "",
                    "output_ids": output_ids[:end],
                    "meta_info": {
                        "id": "rid",
                        "prompt_tokens": len(adapted_request.input_ids),
                        "completion_tokens": end,
                        "cached_tokens": 0,
                        "weight_version": "default",
                        "finish_reason": (
                            {"type": "stop", "matched": eos}
                            if end == len(output_ids)
                            else None
                        ),
                    },
                }

        return generate()


class TestNativeToolLoading(CustomTestCase):
    """Responses and Messages requests that load tools mid-conversation render once,
    through recipe's conversion of their own wire form."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())

    def _responses(self, **model):
        """`respond(output, **fields)`, the response to a Responses request the
        engine answers with `output`, a streamed one as its events; then the engine
        and the handler."""
        from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )

        engine = _Engine(self.tokenizer)
        serving = _serving(
            self,
            self.tokenizer,
            handler=OpenAIServingResponses,
            engine=engine,
            enable_response_store=True,
            **model,
        )

        def respond(output, **fields):
            engine.outputs.append(output)
            request = ResponsesRequest(model="dummy", **fields)
            response = asyncio.run(serving.create_responses(request))
            return asyncio.run(_sse_payloads(response)) if request.stream else response

        return respond, engine, serving

    def _queued(self, serving, **fields):
        """A background Responses request, stored as received and never run."""
        from unittest.mock import AsyncMock, patch

        from sglang.srt.entrypoints.openai.protocol import ResponsesRequest

        request = ResponsesRequest(model="dummy", background=True, **fields)
        with patch.object(serving, "_run_background_request", AsyncMock()):
            queued = asyncio.run(serving.create_responses(request))
        self.assertEqual(queued.status, "queued")
        return queued.id

    def _messages(self, **model):
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        engine = _Engine(self.tokenizer)
        chat = _serving(self, self.tokenizer, engine=engine, **model)
        return AnthropicServing(chat), engine

    def _messages_request(self, messages, **fields):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest

        fields = {"tools": [SEARCH_DOCS_TOOL, TICKET_TOOL], **fields}
        return AnthropicMessagesRequest(
            model="dummy", max_tokens=64, messages=messages, **fields
        )

    def _assert_rejected(self, response, param, error):
        self.assertEqual(response.status_code, 400)
        rejected = json.loads(response.body)["error"]
        self.assertEqual(rejected["param"], param)
        self.assertIn(error, rejected["message"])

    def test_prompt_is_recipes_rendering_in_sglang_settings(self):
        """The prompt is recipe's encoding of the request in SGLang's settings: the
        effort, images in placeholder order around a tool update, and a trailing
        assistant turn re-sent as a user turn beside the answer schema."""
        import deepseek_recipe as recipe

        options, encoding = _recipe_v41()

        def converted(request_type, body):
            request = request_type({"model": "DeepSeek-V4.1-Flash", **body})
            return request.convert(options).conversation

        def image(url):
            return {"type": "input_image", "image_url": url}

        urls = ["https://example.com/0.png", "https://example.com/1.png"]
        asked = [image(urls[0]), {"type": "input_text", "text": "Weather here?"}]
        body = {
            "tools": [SEARCH_TOOL],
            "input": [
                {"role": "user", "content": asked},
                *_search_history([WEATHER_TOOL])[1:],
                {"role": "user", "content": [image(urls[1])]},
            ],
            "reasoning": {"effort": "low"},
        }
        respond, engine, _ = self._responses(is_multimodal=True)
        respond("Sunny.", **body)
        sent = engine.requests[-1]
        self.assertEqual(
            sent.input_ids, encoding.encode(converted(recipe.ResponsesRequest, body))
        )
        self.assertEqual([data.url for data in sent.image_data], urls)
        self.assertEqual(_schema_names(engine.prompts[-1]), "tool_search get_weather")

        found = _tool_result([{"type": "tool_reference", "tool_name": "create_ticket"}])
        history = [ASK_TICKET, SEARCHED_DOCS, found]
        schema = {"type": "object", "properties": {"answer": STRING}}
        anthropic, _ = self._messages()
        chat_request = anthropic._convert_to_chat_completion_request(
            self._messages_request(
                [*history, {"role": "assistant", "content": "It is"}],
                thinking={"type": "adaptive"},
                output_config={
                    "effort": "xhigh",
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        )
        # Anthropic's `xhigh` is SGLang's `max`.
        conversation = converted(
            recipe.MessagesRequest,
            {
                "tools": [SEARCH_DOCS_TOOL, TICKET_TOOL],
                "messages": [*history, {"role": "user", "content": "It is"}],
                "output_config": {"effort": "max"},
            },
        )
        expected = recipe.Conversation(
            conversation.messages,
            thinking_mode=conversation.thinking_mode,
            tools=conversation.tools,
            tool_choice=conversation.tool_choice,
            reasoning_effort=conversation.reasoning_effort,
            response_schema=schema,
        )
        self.assertEqual(chat_request.input_ids, encoding.encode(expected))
        self.assertEqual(
            [(tool.function.name, tool.function.strict) for tool in chat_request.tools],
            [("search_docs", False), ("create_ticket", True)],
        )

    def test_responses_search_results_reuse_exact_definitions(self):
        """Search results that repeat a definition exactly, in one result, across
        results, after its declaration or in parallel results in either order,
        render as recipe renders the request, and reported call names follow the
        members recipe registers: `true` for `1` is a new version, `0.0` for
        `-0.0` is not, and a member named like a next version keeps its name."""
        import deepseek_recipe as recipe

        def lookup(default, name="lookup"):
            return _function(name, q={"type": "string", "default": default})

        sibling = lookup(1, name="lookup_1")
        ticket = {**WEATHER_TOOL, "name": "create_ticket"}
        first = _crm(lookup(1), sibling, sibling, lookup(-0.0, "rate"))
        again = _crm(sibling, lookup(True), lookup(0.0, "rate"))
        body = {
            "tools": [SEARCH_TOOL, WEATHER_TOOL, _crm(lookup(1))],
            "input": _search_history([WEATHER_TOOL, first, ticket])
            + _search_history([ticket, again], "again")[1:],
        }
        respond, engine, _ = self._responses()
        response = respond(
            _dsml_calls(
                _invoke("crm::lookup_1", q="A-1"), _invoke("crm::lookup_2", q="B-2")
            ),
            **body,
        )
        options, encoding = _recipe_v41()

        def recipes_prompt(body):
            request = recipe.ResponsesRequest({"model": "DeepSeek-V4.1-Flash", **body})
            converted = request.convert(options.with_default_thinking_mode(False))
            return encoding.encode(converted.conversation)

        self.assertEqual(engine.requests[-1].input_ids, recipes_prompt(body))
        self.assertEqual(
            _schema_names(engine.prompts[-1]),
            "tool_search get_weather crm::lookup crm::lookup_1 crm::rate "
            "create_ticket crm::lookup_2",
        )
        self.assertEqual(
            [(item.namespace, item.name) for item in response.output],
            [("crm", "lookup_1"), ("crm", "lookup")],
        )

        ask, search, found = _search_history([WEATHER_TOOL])
        other = {"call_id": "again"}
        for results in ([found, {**found, **other}], [{**found, **other}, found]):
            parallel = {
                "tools": [SEARCH_TOOL],
                "input": [ask, search, {**search, **other}, *results],
            }
            respond("Sunny.", **parallel)
            self.assertEqual(engine.requests[-1].input_ids, recipes_prompt(parallel))
            self.assertEqual(
                _schema_names(engine.prompts[-1]), "tool_search get_weather"
            )

    def test_responses_deferred_tools_load_by_name_and_replay_as_loaded(self):
        """A search result naming a deferred tool loads its declaration where the
        result stands, and the stored result keeps that definition: a continuation
        that drops the declaration or redeclares it strict, or that continues a
        background response not yet run, renders the resolved history. A strict
        deferred namespace member loads the same way in one conversion, beside a
        search tool that renders as without strict tools."""
        from unittest.mock import patch

        from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

        tools = [SEARCH_TOOL, DEFERRED_WEATHER]
        respond, engine, serving = self._responses()
        events = respond(
            _dsml_call("tool_search", query="weather"),
            stream=True,
            tools=tools,
            input="Weather in Paris?",
        )
        search = [event["item"] for event in events if "item" in event]
        self.assertEqual(
            [(item["type"], item["status"], item["arguments"]) for item in search],
            [
                ("tool_search_call", "in_progress", {}),
                ("tool_search_call", "completed", {"query": "weather"}),
            ],
        )
        (search_schema,) = _schemas(engine.prompts[-1])

        found = {
            **_search_history([NAMED_WEATHER])[2],
            "call_id": search[-1]["call_id"],
        }
        called = respond(
            _dsml_call("get_weather", city="Paris"),
            previous_response_id=events[-1]["response"]["id"],
            tools=tools,
            input=[{"type": "reasoning", "content": []}, found],
        )
        prompt = engine.prompts[-1]
        loaded = prompt.index("### Updated Tool Schemas")
        self.assertGreater(loaded, prompt.index("</tool_result>"))
        self.assertIn('"required": ["city"]', prompt[loaded:])
        (call,) = called.output
        self.assertEqual(
            (call.name, json.loads(call.arguments)), ("get_weather", {"city": "Paris"})
        )

        result = _result(call.call_id)
        native_prompts = []
        prepare = serving.prepare_native_prompt

        def capture_prompt(*args, **kwargs):
            prompt = prepare(*args, **kwargs)
            native_prompts.append(prompt)
            return prompt

        for later in ([], [{**DEFERRED_WEATHER, "strict": True}]):
            with patch.object(
                serving, "prepare_native_prompt", side_effect=capture_prompt
            ):
                respond(
                    "Sunny.",
                    previous_response_id=called.id,
                    tools=[SEARCH_TOOL, *later],
                    input=[result],
                )
            weather = next(
                tool
                for tool in native_prompts[-1].tools
                if tool.function.name == "get_weather"
            )
            self.assertNotEqual(weather.function.strict, True)
        sent_back = [
            {"role": "user", "content": "Weather in Paris?"},
            search[-1],
            {**found, "tools": [WEATHER_TOOL]},
            call.model_dump(exclude_none=True),
            result,
        ]
        respond("Sunny.", store=False, tools=[SEARCH_TOOL], input=sent_back)
        self.assertEqual(engine.prompts[2:], [engine.prompts[-1]] * 3)

        queued = self._queued(
            serving, tools=tools, input=_search_history([NAMED_WEATHER])
        )
        respond(
            "Sunny.", previous_response_id=queued, tools=[SEARCH_TOOL], input="And?"
        )
        self.assertEqual(len(engine.prompts), 6)
        self.assertIn('"required": ["city"]', engine.prompts[-1])

        member = {**TICKET_MEMBER, "strict": True, "defer_loading": True}
        named = _crm({"type": "function", "name": "create_ticket"})
        with patch.object(
            DeepSeekRecipe,
            "_converted",
            autospec=True,
            side_effect=DeepSeekRecipe._converted,
        ) as conversions:
            response = respond(
                _dsml_call("crm::create_ticket", order="A-1"),
                tools=[SEARCH_TOOL, _crm(member, description="CRM")],
                input=_search_history([named]),
            )
        self.assertEqual(conversions.call_count, 1)
        search_shown, loaded = _schemas(engine.prompts[-1])
        self.assertEqual(search_shown, search_schema)
        self.assertIn('"description": "CRM\\nTicket"', loaded)
        self.assertIn('"additionalProperties": false', loaded)
        (item,) = response.output
        self.assertEqual((item.namespace, item.name), ("crm", "create_ticket"))

    def test_output_keeps_only_what_the_prompt_allows(self):
        """A call to a tool the prompt does not offer is dropped, streamed or not: an
        offered call after it keeps its arguments, and under `none`, or `auto` with
        no tool loaded, the answer ends where the call starts. A JSON answer keeps a
        call marker spelled in one of its strings."""
        unloaded = _invoke("create_ticket", order="A-1")
        unclosed = "Grüße ☃ 你好<｜DSML｜ calls>\n" + unloaded.partition("</")[0]
        answer = [("message", "Grüße ☃ 你好")]
        spelled = '{"answer":"<｜DSML｜ calls>"}'
        schema = {"type": "object", "properties": {"answer": STRING}}
        searched = {"tools": [SEARCH_TOOL], "input": _search_history([WEATHER_TOOL])}
        loaded = {"tools": [SEARCH_TOOL, WEATHER_TOOL], "input": "hi"}
        both = _dsml_calls(unloaded, _invoke("get_weather", city="Paris"))
        called = [("function_call", '{"city": "Paris"}')]
        json_answer = {"type": "json_schema", "name": "out", "schema": schema}
        for output, chunk_tokens, fields, expected in (
            (both, None, loaded, called),
            (both, 1, loaded, called),
            (unclosed, 1, {**searched, "tool_choice": "none"}, answer),
            (unclosed, None, {"tools": [DEFERRED_WEATHER], "input": "hi"}, answer),
            (
                spelled,
                1,
                {**loaded, "text": {"format": json_answer}},
                [("message", spelled)],
            ),
        ):
            with self.subTest(fields=fields, chunk=chunk_tokens):
                respond, engine, _ = self._responses()
                engine.chunk_tokens = chunk_tokens
                stream = chunk_tokens is not None
                response = respond(output, stream=stream, **fields)
                final = response[-1]["response"] if stream else response.model_dump()
                self.assertEqual(final["status"], "completed")
                shown = [
                    (item["type"], item.get("arguments") or item["content"][0]["text"])
                    for item in final["output"]
                ]
                self.assertEqual(shown, expected)

        anthropic, engine = self._messages()
        engine.chunk_tokens, engine.outputs = 1, [unclosed]
        request = self._messages_request(
            [ASK_TICKET, ADD_TICKET], tool_choice={"type": "none"}, stream=True
        )
        response = asyncio.run(anthropic.handle_messages(request, None))
        events = asyncio.run(_sse_payloads(response.body_iterator))
        deltas = [event["delta"] for event in events if "delta" in event]
        self.assertEqual("".join(d.get("text", "") for d in deltas), "Grüße ☃ 你好")
        self.assertEqual(
            [d["stop_reason"] for d in deltas if "stop_reason" in d], ["end_turn"]
        )

    def test_native_responses_applies_template_effort_before_rendering(self):
        respond, engine, _ = self._responses()
        respond(
            "Sunny.",
            input="Weather in Paris?",
            tools=[SEARCH_TOOL, DEFERRED_WEATHER],
            reasoning={"effort": "max"},
            chat_template_kwargs={"thinking": True, "reasoning_effort": "low"},
        )
        self.assertIn("Reasoning Effort: 50 ", engine.prompts[-1])

    def test_strict_recursive_anyof_ref_and_defs_convert_across_protocols(self):
        """Strict tool and json_schema output schemas using recursive `anyOf` `$ref`
        with `$defs`/`definitions` convert across Chat, Responses, and Messages
        without HTTP 400 and preserve normalized `$defs`/`definitions`."""
        from unittest.mock import patch

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        schema = {
            "type": "object",
            "properties": {
                "label": STRING,
                "child": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                "tag": {"anyOf": [{"$ref": "#/$defs/Tag"}, {"type": "null"}]},
                "meta": {"anyOf": [{"$ref": "#/definitions/Meta"}, {"type": "null"}]},
            },
            "required": ["label", "child", "tag", "meta"],
            "additionalProperties": False,
            "$defs": {"Tag": {"type": "object", "properties": {"k": STRING}}},
            "definitions": {"Meta": {"type": "object", "properties": {"v": STRING}}},
        }

        def assert_preserved(parameters):
            self.assertEqual(
                parameters["properties"]["child"]["anyOf"],
                [{"$ref": "#"}, {"type": "null"}],
            )
            self.assertIn("Tag", parameters.get("$defs", {}))
            self.assertIn("Meta", parameters.get("definitions", {}))
            self.assertFalse(parameters["$defs"]["Tag"]["additionalProperties"])
            self.assertFalse(parameters["definitions"]["Meta"]["additionalProperties"])

        chat = _serving(self, self.tokenizer)
        tool_processed = chat._process_messages(
            ChatCompletionRequest(
                messages=[{"role": "user", "content": "tree"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "submit_tree",
                            "strict": True,
                            "parameters": schema,
                        },
                    }
                ],
            ),
            False,
        )
        (rendered_tool,) = [
            json.loads(line)
            for line in _schemas(self.tokenizer.decode(tool_processed.prompt_ids))
        ]
        assert_preserved(rendered_tool["parameters"])
        fmt_processed = chat._process_messages(
            ChatCompletionRequest(
                messages=[{"role": "user", "content": "tree"}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "tree_out",
                        "strict": True,
                        "schema": schema,
                    },
                },
            ),
            False,
        )
        fmt_prompt = self.tokenizer.decode(fmt_processed.prompt_ids)
        self.assertIn('"$defs"', fmt_prompt)
        self.assertIn('"definitions"', fmt_prompt)

        respond, _, serving = self._responses()
        native_prompts = []
        prepare = serving.prepare_native_prompt

        def capture_prompt(*args, **kwargs):
            prompt = prepare(*args, **kwargs)
            native_prompts.append(prompt)
            return prompt

        with patch.object(serving, "prepare_native_prompt", side_effect=capture_prompt):
            response = respond(
                "Done.",
                tools=[
                    SEARCH_TOOL,
                    {
                        "type": "function",
                        "name": "submit_tree",
                        "strict": True,
                        "parameters": schema,
                    },
                ],
                input="tree",
            )
        self.assertEqual(response.status, "completed")
        resp_tool = next(
            t for t in native_prompts[-1].tools if t.function.name == "submit_tree"
        )
        assert_preserved(resp_tool.function.parameters)

        anthropic, _ = self._messages()
        msg_tool = {
            "name": "submit_tree",
            "description": "Tree",
            "input_schema": schema,
            "strict": True,
            "defer_loading": True,
        }
        found = _tool_result([{"type": "tool_reference", "tool_name": "submit_tree"}])
        converted = anthropic._convert_to_chat_completion_request(
            self._messages_request(
                [ASK_TICKET, SEARCHED_DOCS, found],
                tools=[SEARCH_DOCS_TOOL, msg_tool],
                output_config={
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        )
        anth_tool = next(t for t in converted.tools if t.function.name == "submit_tree")
        assert_preserved(anth_tool.function.parameters)

    def test_dsv41_natural_stop_truncated_call_never_returns_completed_or_tool_calls(
        self,
    ):
        """A DSML tool call truncated by a stop string on DeepSeek-V4.1 must
        never report finish_reason='tool_calls', Responses status='completed',
        or Anthropic stop_reason='tool_use' / silent input={}; length
        truncation stays finish_reason='length' / status='incomplete'."""
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )

        truncated = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">alpha ZZSTOPZZ'
        )
        token_ids = self.tokenizer.encode(truncated, add_special_tokens=False)

        def make_engine(finish_reason, *, chunk_tokens=None):
            step = chunk_tokens or len(token_ids)
            ends = [*range(step, len(token_ids), step), len(token_ids)]

            def engine(adapted_request, raw_request):
                async def generate():
                    for end in ends:
                        yield {
                            "text": "",
                            "output_ids": token_ids[:end],
                            "meta_info": {
                                "id": "rid-dsv41-trunc",
                                "prompt_tokens": len(adapted_request.input_ids),
                                "completion_tokens": end,
                                "cached_tokens": 0,
                                "weight_version": "default",
                                "finish_reason": (
                                    finish_reason if end == len(token_ids) else None
                                ),
                            },
                        }

                return generate()

            return engine

        stop_fr = {"type": "stop", "matched": "ZZSTOPZZ"}
        length_fr = {"type": "length", "length": len(token_ids)}
        chat_tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }

        # 1. Chat non-stream: stop -> HTTP 500 tool_call_parse_error; length -> finish_reason="length".
        chat_stop = _serving(self, self.tokenizer, engine=make_engine(stop_fr))
        req = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "weather?"}],
            tools=[chat_tool],
            stop=["ZZSTOPZZ"],
            stream=False,
        )
        resp = asyncio.run(chat_stop.handle_request(req, None))
        self.assertEqual(resp.status_code, 500)
        body = json.loads(bytes(resp.body))
        self.assertEqual(body["code"], "tool_call_parse_error")

        chat_len = _serving(self, self.tokenizer, engine=make_engine(length_fr))
        len_resp = asyncio.run(chat_len.handle_request(req, None))
        self.assertEqual(len_resp.choices[0].finish_reason, "length")
        self.assertIsNone(len_resp.choices[0].message.tool_calls)

        async def _stream_chat_chunks(handler, request):
            stream_resp = await handler.handle_request(request, None)
            return [chunk async for chunk in stream_resp.body_iterator]

        # 2. Chat stream: stop -> typed SSE error frame; length -> finish_reason="length".
        chat_stream_stop = _serving(
            self, self.tokenizer, engine=make_engine(stop_fr, chunk_tokens=2)
        )
        req_stream = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "weather?"}],
            tools=[chat_tool],
            stop=["ZZSTOPZZ"],
            stream=True,
        )
        raw_chunks = asyncio.run(_stream_chat_chunks(chat_stream_stop, req_stream))
        payloads = [
            json.loads(line.removeprefix("data: "))
            for chunk in raw_chunks
            for line in chunk.splitlines()
            if line.startswith("data: ") and line.strip() != "data: [DONE]"
        ]
        errors = [p["error"] for p in payloads if "error" in p]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["code"], "tool_call_parse_error")
        finishes = [
            c["finish_reason"]
            for p in payloads
            for c in p.get("choices", [])
            if c.get("finish_reason")
        ]
        self.assertEqual(finishes, [])

        chat_stream_len = _serving(
            self, self.tokenizer, engine=make_engine(length_fr, chunk_tokens=2)
        )
        len_chunks = asyncio.run(_stream_chat_chunks(chat_stream_len, req_stream))
        len_payloads = [
            json.loads(line.removeprefix("data: "))
            for chunk in len_chunks
            for line in chunk.splitlines()
            if line.startswith("data: ") and line.strip() != "data: [DONE]"
        ]
        self.assertFalse(any("error" in p for p in len_payloads))
        len_finishes = [
            c["finish_reason"]
            for p in len_payloads
            for c in p.get("choices", [])
            if c.get("finish_reason")
        ]
        self.assertEqual(len_finishes, ["length"])

        # 3. Responses non-stream & stream: stop -> failed (tool_call_parse_error); length -> incomplete.
        for finish_reason, expected_status in (
            (stop_fr, "failed"),
            (length_fr, "incomplete"),
        ):
            for stream in (False, True):
                with self.subTest(
                    api="responses", status=expected_status, stream=stream
                ):
                    serving = _serving(
                        self,
                        self.tokenizer,
                        handler=OpenAIServingResponses,
                        engine=make_engine(
                            finish_reason, chunk_tokens=2 if stream else None
                        ),
                        enable_response_store=True,
                    )
                    from sglang.srt.entrypoints.openai.protocol import ResponsesRequest

                    r_req = ResponsesRequest(
                        model="dummy",
                        input="weather?",
                        tools=[WEATHER_TOOL],
                        stop=["ZZSTOPZZ"],
                        stream=stream,
                    )

                    async def _run_responses(handler=serving, request=r_req):
                        res = await handler.create_responses(request)
                        return await _sse_payloads(res) if request.stream else res

                    result = asyncio.run(_run_responses())
                    if stream:
                        events = result
                        self.assertEqual(
                            events[-1]["type"], f"response.{expected_status}"
                        )
                        final = events[-1]["response"]
                    else:
                        final = result.model_dump()
                    self.assertEqual(final["status"], expected_status)
                    self.assertEqual(final["output"][0]["status"], "incomplete")
                    if expected_status == "failed":
                        self.assertEqual(
                            final["error"]["code"], "tool_call_parse_error"
                        )

        # 4. Anthropic non-stream & stream over DSV4.1: natural stop -> explicit error, never {} / tool_use.
        anth_tool = {
            "name": "get_weather",
            "description": "Weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
        anth_non_stream = AnthropicServing(
            _serving(self, self.tokenizer, engine=make_engine(stop_fr))
        )
        anth_req = AnthropicMessagesRequest(
            model="dummy",
            max_tokens=64,
            messages=[{"role": "user", "content": "weather?"}],
            tools=[anth_tool],
            stop_sequences=["ZZSTOPZZ"],
            stream=False,
        )
        anth_resp = asyncio.run(anth_non_stream.handle_messages(anth_req, None))
        self.assertEqual(anth_resp.status_code, 500)
        anth_body = json.loads(bytes(anth_resp.body))
        self.assertEqual(anth_body["type"], "error")
        self.assertEqual(anth_body["error"]["type"], "api_error")
        self.assertIn("tool_call_parse_error", anth_body["error"]["message"])

        anth_stream = AnthropicServing(
            _serving(self, self.tokenizer, engine=make_engine(stop_fr, chunk_tokens=2))
        )
        anth_stream_req = AnthropicMessagesRequest(
            model="dummy",
            max_tokens=64,
            messages=[{"role": "user", "content": "weather?"}],
            tools=[anth_tool],
            stop_sequences=["ZZSTOPZZ"],
            stream=True,
        )

        async def _run_anth_stream():
            resp = await anth_stream.handle_messages(anth_stream_req, None)
            return await _sse_payloads(resp.body_iterator)

        anth_events = asyncio.run(_run_anth_stream())
        anth_types = [ev["type"] for ev in anth_events]
        self.assertIn("error", anth_types)
        self.assertNotIn("message_delta", anth_types)
        self.assertEqual(anth_types[-1], "message_stop")

    def test_dsv41_responses_stream_two_valid_calls_both_complete(self):
        """Two valid DeepSeek calls split across chunks must emit
        output_item.done with status='completed' for both calls and preserve
        status='completed' in response.completed.output[]; a valid first call
        followed by a truncated second call still marks the first completed."""
        from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )

        two_calls = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        mixed_calls = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Par ZZSTOPZZ'
        )

        def run_stream(text, finish_reason, *, chunk_tokens=3):
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            ends = [*range(chunk_tokens, len(token_ids), chunk_tokens), len(token_ids)]

            def engine(adapted_request, raw_request):
                async def generate():
                    for end in ends:
                        yield {
                            "text": "",
                            "output_ids": token_ids[:end],
                            "meta_info": {
                                "id": "rid-dsv41-two-calls",
                                "prompt_tokens": len(adapted_request.input_ids),
                                "completion_tokens": end,
                                "cached_tokens": 0,
                                "weight_version": "default",
                                "finish_reason": (
                                    finish_reason if end == len(token_ids) else None
                                ),
                            },
                        }

                return generate()

            serving = _serving(
                self,
                self.tokenizer,
                handler=OpenAIServingResponses,
                engine=engine,
                enable_response_store=True,
            )
            req = ResponsesRequest(
                model="dummy",
                input="weather in Tokyo and Paris?",
                tools=[WEATHER_TOOL],
                stop=["ZZSTOPZZ"],
                stream=True,
            )

            async def _run():
                res = await serving.create_responses(req)
                return await _sse_payloads(res)

            return asyncio.run(_run())

        events = run_stream(two_calls, {"type": "stop", "matched": None})
        done_items = [
            ev["item"] for ev in events if ev.get("type") == "response.output_item.done"
        ]
        self.assertEqual(len(done_items), 2)
        self.assertEqual(
            [item["status"] for item in done_items], ["completed", "completed"]
        )
        self.assertEqual(
            [json.loads(item["arguments"]) for item in done_items],
            [{"city": "Tokyo"}, {"city": "Paris"}],
        )
        self.assertEqual(events[-1]["type"], "response.completed")
        final_output = events[-1]["response"]["output"]
        self.assertEqual(
            [item["status"] for item in final_output], ["completed", "completed"]
        )

        mixed_events = run_stream(mixed_calls, {"type": "stop", "matched": "ZZSTOPZZ"})
        mixed_done = [
            ev["item"]
            for ev in mixed_events
            if ev.get("type") == "response.output_item.done"
        ]
        self.assertEqual(len(mixed_done), 2)
        self.assertEqual(
            [item["status"] for item in mixed_done], ["completed", "incomplete"]
        )
        self.assertEqual(mixed_events[-1]["type"], "response.failed")
        self.assertEqual(
            mixed_events[-1]["response"]["error"]["code"], "tool_call_parse_error"
        )


if __name__ == "__main__":
    unittest.main()
