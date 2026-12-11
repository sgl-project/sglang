"""Fill tests/fixtures/reasoning_parity/*.json with SGLang's reasoning splits.

Each fixture names a `--reasoning-parser` and chunked outputs; this records
`ReasoningParser`'s streaming steps and one-shot split for every combination of
forced reasoning and `stream_reasoning`.

Run from rust/sglang-processor in a SGLang Python environment:
    python tests/scripts/generate_reasoning_parity.py
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

# Record this checkout's SGLang, not whichever one is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))

from fixture_json import dump

from sglang.srt.parser.reasoning_parser import ReasoningParser

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/reasoning_parity"


def split(parser, force, stream, chunks, nonempty=False):
    # The request fields `ReasoningParser` reads.
    kwargs = {"force_nonempty_content": True} if nonempty else {}
    request = SimpleNamespace(chat_template_kwargs=kwargs, continue_final_message=False)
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
    from generate_parity import FIXTURES as inputs
    from generate_parity import get_tokenizer, serving_chat

    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    checkpoint = json.loads((inputs / "glm-5.3-flash.json").read_text())
    path = str(inputs.parent / "tiny-chat")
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
    for template_name, template_source in templates:
        tokenizer = get_tokenizer(path)
        tokenizer.chat_template = template_source
        server = serving_chat(
            checkpoint["model"], path, None, checkpoint["config"], tokenizer, None
        )
        server.reasoning_parser = "glm45"
        server._reasoning_detector = ReasoningParser("glm45", tokenizer=tokenizer).detector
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
                body["messages"].append({"role": "assistant", "content": continuation})
                body["continue_final_message"] = True
            request = ChatCompletionRequest(**body)
            chunks = ["plan", "<tool", "_call>tool</think>answer"]
            parsers = {}
            steps = [
                server._process_reasoning_stream(0, chunk, parsers, {}, request)
                for chunk in chunks
            ]
            steps.append(
                server._process_reasoning_stream(0, "", parsers, {}, request, "stop")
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
                    chat_template=template_source if template_name != "glm53_always" else None,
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
            **split(fixture["parser"], force, stream, case["chunks"], nonempty),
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
