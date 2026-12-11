"""Fill tests/fixtures/parity/*.json from SGLang's own serving path.

Each fixture names a checkpoint (`model`, `revision`, optionally the server's
`tool_call_parser`) and request `cases`, each optionally with the server's
`default_chat_template_kwargs`. This validates and renders every case with
`OpenAIServingChat` on that checkpoint and records the prompt and its token ids,
or the error SGLang raises, plus the `config.json` fields the processor reads
and the Jinja template a checkpoint renders with, with the special tokens its
context carries. The tokenizer comes from SGLang's `get_tokenizer`.

MiniMax cases may also supply `chat_template` for a server-side template override.
A fixture with `"multimodal": true` is served as a multimodal model and also
records the image and video URLs the processor receives, in order.

Run from rust/sglang-processor in a SGLang Python environment with the
checkpoints cached:
    python tests/scripts/generate_parity.py [tests/fixtures/parity/<model>.json ...]
"""

import asyncio
import copy
import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import snapshot_download

# Fixtures must not depend on the generating machine's environment.
os.environ["SGLANG_DEFAULT_THINKING"] = "false"
os.environ["SGLANG_DSV4_REASONING_EFFORT"] = ""
os.environ["SGLANG_DSV41_REASONING_EFFORT"] = ""

# Record this checkout's SGLang, not whichever one is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))

from sglang.srt.entrypoints.openai import chat_encoding
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    TokenizeRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize
from sglang.srt.hf_transformers.mistral_utils import is_mistral_common_tokenizer
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    jinja_template_reads_reasoning_content,
    jinja_template_reads_variable,
)
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.template_detection import is_qwen4_checkpoint
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/parity"


class RecordingTokenizer:
    """Records the text the serving path encodes, which is the rendered prompt."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.texts = []

    def encode(self, text, **kwargs):
        self.texts.append(text)
        return self.tokenizer.encode(text, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        # Kimi K3 tokenizes inside the template; record its text instead.
        if kwargs.get("tokenize"):
            text = self.tokenizer.apply_chat_template(
                *args, **kwargs | {"tokenize": False}
            )
            self.texts.append(text)
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    @property
    def chat_template(self):
        return self.tokenizer.chat_template

    @chat_template.setter
    def chat_template(self, value):
        self.tokenizer.chat_template = value

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def serving_chat(
    model,
    path,
    revision,
    config,
    tokenizer,
    tool_call_parser,
    is_multimodal=False,
    chat_template_name=None,
):
    """The state `OpenAIServingChat.__init__` resolves for this checkpoint, without
    a reasoning parser."""
    server = object.__new__(OpenAIServingChat)
    hf_config = SimpleNamespace(
        model_type=config.get("model_type"),
        architectures=config.get("architectures"),
    )
    server.tokenizer_manager = SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_path=path,
        served_model_name=model,
        config_value=lambda name: get_context().config_leaf(name),
        model_config=SimpleNamespace(
            is_multimodal=is_multimodal,
            hf_config=hf_config,
            # `_validate_request` bounds `top_logprobs` by it.
            vocab_size=config.get("vocab_size")
            or config.get("text_config", {}).get("vocab_size")
            or tokenizer.vocab_size,
        ),
    )
    server.template_manager = TemplateManager()
    server.template_manager.load_chat_template(
        server.tokenizer_manager, chat_template_name, model
    )
    server.tool_call_parser = tool_call_parser
    server.reasoning_parser = None
    server._reasoning_detector = None
    server.default_chat_template_kwargs = {}
    model_type = config.get("model_type")
    server.is_gpt_oss = model_type == "gpt_oss"
    server.is_gemma4 = model_type in ("gemma4", "gemma4_text", "gemma4_unified")
    server.is_minimax_m3 = model_type == "minimax_m3_vl"
    server.is_gigachat4 = model_type == "gigachat4"
    raw_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    server.is_qwen4_tokenizer = any(
        cls.__name__.startswith("Qwen4Tokenizer")
        for cls in type(raw_tokenizer).__mro__
    )
    server.uses_qwen4_thinking_kwargs = (
        server.is_qwen4_tokenizer
        or server.reasoning_parser == "qwen4"
        or is_qwen4_checkpoint(hf_config)
    )
    server._doc_splitter = None
    server.chat_encoding_spec = chat_encoding.resolve_chat_encoding_spec(
        hf_config=hf_config,
        tokenizer=tokenizer,
        tool_call_parser=tool_call_parser,
    )
    server._encoding_adapter = server._build_chat_encoding_adapter()
    server._tokenizer_auto_adds_specials = len(tokenizer.encode("")) > 0
    server._prompt_text_round_trip_is_lossy = (
        server.is_qwen4_tokenizer or server._probe_prompt_text_round_trip()
    )
    server._uses_mistral_common_tokenizer = is_mistral_common_tokenizer(tokenizer)
    server._template_reads_reasoning_content = jinja_template_reads_reasoning_content(
        server._default_chat_template()
    )
    server._template_states_response_format = False
    server._answer_frame_off = False
    server._chat_template_cache = OrderedDict()
    return server


def media_urls(items):
    """`ImageData`, `VideoData` or a bare URL, as the URL."""
    return [getattr(item, "url", item) for item in items or []]


def generate(fixture_path):
    fixture = json.loads(fixture_path.read_text())
    source = fixture.get("tokenizer_fixture")
    path = (
        str(FIXTURES.parent / source)
        if source
        else snapshot_download(
            fixture["model"],
            revision=fixture["revision"],
            local_files_only=True,
            allow_patterns=["*.json", "*.jinja", "*.py", "*.model", "*.tiktoken"],
        )
    )
    config = json.loads(Path(path, "config.json").read_text())
    # The server args `_validate_request` reads.
    reset_context()
    publish(ServerArgs(model_path=path), role="tokenizer")
    # SGLang's loader, whose fixes for transformers v5 the engine's tokenizer gets.
    tok = RecordingTokenizer(get_tokenizer(path, trust_remote_code=True))
    # Legacy fixtures use only the tokenizer and the explicit conversation template.
    if fixture.get("chat_template_name") and isinstance(tok.chat_template, dict):
        tok.tokenizer.chat_template = next(iter(tok.chat_template.values()))
    server = serving_chat(
        fixture["model"],
        path,
        fixture.get("revision"),
        config,
        tok,
        fixture.get("tool_call_parser"),
        is_multimodal=fixture.get("multimodal", False),
        chat_template_name=fixture.get("chat_template_name"),
    )
    # What the processor reads from config.json.
    fixture["config"] = {
        key: config[key] for key in ("model_type", "architectures") if key in config
    }
    fixture["bos_token_id"] = tok.bos_token_id
    # Jinja checkpoints render with their template; keep it so the test runs offline,
    # with the special tokens the template context carries.
    if server.chat_encoding_spec is None:
        fixture["chat_template"] = tok.chat_template
        special_tokens = {
            name: getattr(tok, name)
            for name in (
                "bos_token",
                "eos_token",
                "unk_token",
                "pad_token",
                "cls_token",
                "sep_token",
                "mask_token",
            )
            if getattr(tok, name, None) is not None
        }
        additional = getattr(tok, "additional_special_tokens", None)
        if additional:
            special_tokens["additional_special_tokens"] = list(additional)
        fixture["special_tokens"] = special_tokens
    checkpoint_template = tok.chat_template
    inputs = (
        "name",
        "request",
        "default_chat_template_kwargs",
        "known_gap",
        "chat_template",
        "model_type",
        "reasoning_parser",
        "render_fallback",
        "encode_only",
        "tokenize",
    )
    fixture["cases"] = [{k: c[k] for k in inputs if k in c} for c in fixture["cases"]]
    base_model_type = config.get("model_type")
    for case in fixture["cases"]:
        tok.texts.clear()
        # A server-side --chat-template override keeps the checkpoint's model
        # type, but content normalization follows the replacement template.
        if "chat_template" in case and not (server.is_minimax_m3 or source):
            raise ValueError(
                "Per-case chat templates are currently supported for MiniMax-M3"
            )
        if source:
            mt = case.get("model_type", base_model_type)
            server.tokenizer_manager.model_config.hf_config.model_type = mt
            server.is_gpt_oss = mt == "gpt_oss"
            server.is_gemma4 = mt in ("gemma4", "gemma4_text", "gemma4_unified")
            server.is_minimax_m3 = mt == "minimax_m3_vl"
            server.is_gigachat4 = mt == "gigachat4"
        if server.is_minimax_m3:
            template = case.get("chat_template", fixture["chat_template"])
            tok.tokenizer.chat_template = template
            server.template_manager._jinja_template_content_format = (
                detect_jinja_template_content_format(template)
            )
        if source:
            template = case.get("chat_template", checkpoint_template)
            if isinstance(template, list):
                template = {entry["name"]: entry["template"] for entry in template}
            tok.tokenizer.chat_template = template
            server.template_manager = TemplateManager()
            server.template_manager.load_chat_template(
                server.tokenizer_manager,
                fixture.get("chat_template_name"),
                fixture["model"],
            )
        server.reasoning_parser = case.get("reasoning_parser")
        server.uses_qwen4_thinking_kwargs = (
            server.is_qwen4_tokenizer
            or server.reasoning_parser == "qwen4"
            or is_qwen4_checkpoint(server.tokenizer_manager.model_config.hf_config)
        )
        server._reasoning_detector = (
            ReasoningParser(server.reasoning_parser, tokenizer=tok).detector
            if server.reasoning_parser
            else None
        )
        server.default_chat_template_kwargs = (
            case.get("default_chat_template_kwargs") or {}
        )
        server._template_reads_reasoning_content = (
            jinja_template_reads_reasoning_content(server._default_chat_template())
        )
        answer_frame = (
            server._reasoning_detector.get_answer_frame()
            if server._reasoning_detector is not None
            else None
        )
        server._template_states_response_format = (
            answer_frame is not None and answer_frame.reads_format_from_template
        )
        server._answer_frame_off = (
            server._template_states_response_format
            and not jinja_template_reads_variable(
                server._default_chat_template(), "response_format"
            )
        )
        try:
            if "tokenize" in case:
                serving = object.__new__(OpenAIServingTokenize)
                serving.chat_serving = server
                serving.tokenizer_manager = server.tokenizer_manager
                result = None
                ids = asyncio.run(
                    serving._tokenize_chat_request(
                        TokenizeRequest(
                            **copy.deepcopy(case["request"]),
                            **copy.deepcopy(case["tokenize"]),
                        )
                    )
                )
            else:
                result = generate_chat_result(server, case["request"])
                ids = result.prompt_ids
        except AttributeError:
            raise
        except Exception as error:
            case["error"] = f"{type(error).__name__}: {error}"
            continue
        rendered = "".join(tok.texts)
        decoded = (
            tok.decode(ids, skip_special_tokens=False)
            if server._encoding_adapter is not None
            else None
        )
        decoded_only = decoded is not None and rendered != decoded
        case.update(
            prompt=decoded if decoded_only else rendered,
            **({"prompt_source": "decoded_ids"} if decoded_only else {}),
            **(
                {"token_ids": list(ids)}
                if source or (fixture.get("tokenizer_files") and len(ids) <= 256)
                else {}
            ),
            token_count=len(ids),
            token_sha256=hashlib.sha256(
                b"".join(i.to_bytes(4, "little") for i in ids)
            ).hexdigest(),
        )
        if fixture.get("multimodal") and result is not None:
            case.update(
                image_data=media_urls(result.image_data),
                video_data=media_urls(result.video_data),
            )
    keys = (
        "model",
        "revision",
        "tokenizer_fixture",
        "tokenizer_files",
        "tokenizer_file_sha256",
        "chat_template_name",
        "tool_call_parser",
        "multimodal",
        "config",
        "bos_token_id",
        "special_tokens",
        "chat_template",
    )
    head = {k: fixture[k] for k in keys if k in fixture}
    fixture_path.write_text(
        json.dumps(head)[:-1]
        + ', "cases": [\n'
        + ",\n".join(
            json.dumps(c, ensure_ascii=False, separators=(",", ":"))
            for c in fixture["cases"]
        )
        + "\n]}\n"
    )
    print(f"{fixture_path.name}: {len(fixture['cases'])} cases")


def generate_chat_result(server, body):
    request = ChatCompletionRequest(**copy.deepcopy(body))
    invalid = server._validate_request(request)
    if invalid:
        raise ValueError(invalid)
    process_messages = server._process_messages

    class PromptReady(Exception):
        pass

    def capture_prompt(*args, **kwargs):
        raise PromptReady(process_messages(*args, **kwargs))

    # Run the real chat conversion, including model-specific effort rules.
    # Stop before sampling or generation, after the prompt is fully prepared.
    server._process_messages = capture_prompt
    try:
        server._convert_to_internal_request(request)
    except PromptReady as result:
        return result.args[0]
    finally:
        server._process_messages = process_messages
    raise RuntimeError("Chat conversion did not process messages")


if __name__ == "__main__":
    for path in sys.argv[1:] or sorted(FIXTURES.glob("*.json")):
        generate(Path(path))
