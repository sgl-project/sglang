"""Fill tests/fixtures/reasoning_parity/*.json with SGLang's reasoning splits.

Each fixture names a `--reasoning-parser` and chunked outputs; this records
`ReasoningParser`'s streaming steps and one-shot split for every combination of
forced reasoning and `stream_reasoning`.

Run from rust/sglang-processor in a SGLang Python environment:
    python tests/scripts/generate_reasoning_parity.py
"""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

# Record this checkout's SGLang, not whichever one is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))

from fixture_json import dump

from sglang.srt.parser.reasoning_parser import ReasoningParser

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/reasoning_parity"


def split(parser, force, stream, chunks, nonempty=False, previous_content=None):
    # The request fields `ReasoningParser` reads.
    kwargs = {"force_nonempty_content": True} if nonempty else {}
    if previous_content is not None:
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": previous_content},
            ],
            continue_final_message=True,
            chat_template_kwargs=kwargs,
        )
    else:
        request = SimpleNamespace(
            chat_template_kwargs=kwargs, continue_final_message=False
        )
    streaming = ReasoningParser(
        parser, stream_reasoning=stream, force_reasoning=force, request=request
    )
    steps = [list(streaming.parse_stream_chunk(chunk)) for chunk in chunks]
    steps.append(list(streaming.parse_stream_end()))
    unary = ReasoningParser(
        parser, stream_reasoning=False, force_reasoning=force, request=request
    )
    whole = unary.parse_non_stream("".join(chunks))
    as_text = lambda pair: [part or "" for part in pair]
    return {"steps": [as_text(step) for step in steps], "unary": as_text(whole)}


def glm_serving_cases():
    # The serving handler chooses its initial reasoning state from the loaded
    # checkpoint template and the request (including an assistant continuation).
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.parser.template_manager import TemplateManager
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    parity_fixtures = Path(__file__).resolve().parents[1] / "fixtures/parity"
    checkpoint = json.loads((parity_fixtures / "glm-5.3-flash.json").read_text())
    toggleable_template = (
        "{%- if not enable_thinking is defined %}{% set enable_thinking = true %}{% endif -%}"
        "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>"
        "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}{% endif %}"
    )
    templates = [
        ("glm53_always", checkpoint["chat_template"]),
        ("glm45_toggleable", toggleable_template),
    ]
    results = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        (Path(tmp_dir) / "config.json").write_text(json.dumps(checkpoint["config"]))
        for template_name, template_source in templates:
            reset_context()
            server_args = ServerArgs(
                model_path=tmp_dir,
                reasoning_parser="glm45",
                chunked_prefill_size=4096,
            )
            publish(server_args, role="tokenizer")
            tokenizer = SimpleNamespace(
                chat_template=template_source,
                apply_chat_template=lambda *args, **kwargs: "",
                get_vocab=lambda: {},
                eos_token_id=None,
            )
            tokenizer_manager = SimpleNamespace(
                tokenizer=tokenizer,
                processor=None,
                server_args=server_args,
                served_model_name=server_args.served_model_name,
                model_path=tmp_dir,
                model_config=SimpleNamespace(
                    is_multimodal=False,
                    hf_config=SimpleNamespace(
                        model_type=checkpoint["config"].get("model_type"),
                        architectures=checkpoint["config"].get("architectures"),
                    ),
                    hf_eos_token_id=None,
                    vocab_size=None,
                    get_default_sampling_params=lambda: {},
                ),
                config_value=lambda name: getattr(server_args, name),
                request_logger=SimpleNamespace(log_requests=False),
                create_abort_task=lambda obj: None,
            )
            template_manager = TemplateManager()
            template_manager.load_chat_template(
                tokenizer_manager, None, checkpoint["model"]
            )
            server = OpenAIServingChat(tokenizer_manager, template_manager)
            server.reasoning_parser = "glm45"
            server._reasoning_detector = ReasoningParser(
                "glm45", tokenizer=tokenizer
            ).detector
            for enabled, continuation in [
                (True, None),
                (False, None),
                (True, "done</think> answer"),
            ]:
                body = {
                    "messages": [{"role": "user", "content": "red"}],
                    "chat_template_kwargs": {"enable_thinking": enabled},
                }
                if continuation:
                    body["messages"].append(
                        {"role": "assistant", "content": continuation}
                    )
                    body["continue_final_message"] = True
                request = ChatCompletionRequest(**body)
                chunks = ["plan", "<tool", "_call>tool</think>answer"]
                parsers = {}
                steps = [
                    server._process_reasoning_stream(0, chunk, parsers, {}, request)
                    for chunk in chunks
                ]
                steps.append(
                    server._process_reasoning_stream(
                        0, "", parsers, {}, request, "stop"
                    )
                )
                force = (
                    server.template_manager.force_reasoning
                    or server._get_reasoning_from_request(request)
                )
                unary = ReasoningParser(
                    "glm45",
                    stream_reasoning=False,
                    force_reasoning=force,
                    request=request,
                    tokenizer=tokenizer,
                ).parse_non_stream("".join(chunks))
                results.append(
                    dict(
                        template=template_name,
                        chat_template=(
                            template_source if template_name != "glm53_always" else None
                        ),
                        request=body,
                        chunks=chunks,
                        force=force,
                        steps=[[a or "", b or ""] for a, b in steps],
                        unary=[value or "" for value in unary],
                    )
                )
    return results


for path in sorted(FIXTURES.glob("*.json")):
    fixture = json.loads(path.read_text())
    fixture["cases"] = [
        {
            "input": index,
            "force": force,
            "stream": stream,
            **({"nonempty": True} if nonempty else {}),
            **split(
                fixture["parser"],
                force,
                stream,
                case["chunks"],
                nonempty,
                case.get("previous_content"),
            ),
        }
        for index, case in enumerate(fixture["inputs"])
        for force in (True, False)
        for stream in (True, False)
        # `force_nonempty_content` cases only for the inputs that ask for them.
        for nonempty in (
            (False, True) if case.get("force_nonempty_content") else (False,)
        )
    ]
    if fixture["parser"] == "glm45":
        fixture["serving"] = glm_serving_cases()
    path.write_text(dump(fixture))
