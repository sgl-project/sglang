"""Fill tests/fixtures/parity/*.json from SGLang's own serving path.

Each fixture names a Hugging Face checkpoint (`model`, `revision`, and optional
`tokenizer_files` / `tokenizer_file_sha256`) or a committed offline directory
(`tokenizer_fixture` under `tests/fixtures/`), plus optional server settings
(`chat_template_name`, `tool_call_parser`, `reasoning_parser`, `multimodal`)
and request `cases` (each optionally with `default_chat_template_kwargs`,
`reasoning_parser`, `model_type`, `tokenize`, `with_images`, or `chat_template`).
Each case is validated and rendered with `OpenAIServingChat` (or
`OpenAIServingTokenize` for `tokenize` cases), recording the prompt and its
token ids (or the error SGLang raises), plus the `config.json` fields the
processor reads and the Jinja template and special tokens its context carries.
The tokenizer comes from SGLang's `get_tokenizer`.

Per-case `chat_template` overrides are supported on MiniMax-M3 and local
`tokenizer_fixture` fixtures. A fixture with `"multimodal": true` is served as
a multimodal model and also records the image and video URLs the processor
receives, in order. A MiniMax case with `with_images: true` is served the same
way and records its image URLs.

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
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import snapshot_download

# Fixtures must not depend on the generating machine's environment.
os.environ["SGLANG_DEFAULT_THINKING"] = "false"
os.environ["SGLANG_DSV4_REASONING_EFFORT"] = ""
os.environ["SGLANG_DSV41_REASONING_EFFORT"] = ""

# Record this checkout's SGLang, not whichever one is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    TokenizeRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize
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

CASE_INPUT_KEYS = (
    "name",
    "request",
    "default_chat_template_kwargs",
    "known_gap",
    "chat_template",
    "with_images",
    "model_type",
    "reasoning_parser",
    "render_fallback",
    "encode_only",
    "tokenize",
)

FIXTURE_HEAD_KEYS = (
    "model",
    "revision",
    "tokenizer_fixture",
    "tokenizer_files",
    "tokenizer_file_sha256",
    "chat_template_name",
    "tool_call_parser",
    "reasoning_parser",
    "multimodal",
    "config",
    "bos_token_id",
    "special_tokens",
    "chat_template",
)

SPECIAL_TOKEN_ATTRS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "cls_token",
    "sep_token",
    "mask_token",
)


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
    config,
    tokenizer,
    server_args,
    is_multimodal=False,
    chat_template_name=None,
):
    """Build a real `OpenAIServingChat` over the stub `tokenizer_manager`."""
    hf_config = SimpleNamespace(
        model_type=config.get("model_type"),
        architectures=config.get("architectures"),
    )
    tokenizer_manager = SimpleNamespace(
        server_args=server_args,
        tokenizer=tokenizer,
        processor=None,
        mm_processor=None,
        model_path=path,
        served_model_name=getattr(server_args, "served_model_name", model),
        config_value=lambda name: get_context().config_leaf(name),
        model_config=SimpleNamespace(
            is_multimodal=is_multimodal,
            hf_config=hf_config,
            # `_validate_request` bounds `top_logprobs` by it.
            vocab_size=config.get("vocab_size")
            or config.get("text_config", {}).get("vocab_size")
            or tokenizer.vocab_size,
            get_default_sampling_params=lambda: {},
        ),
    )
    template_manager = TemplateManager()
    template_manager.load_chat_template(tokenizer_manager, chat_template_name, model)
    server = OpenAIServingChat(tokenizer_manager, template_manager)
    inner_tok = getattr(tokenizer, "tokenizer", tokenizer)
    server.is_qwen4_tokenizer = any(
        cls.__name__.startswith("Qwen4Tokenizer") for cls in type(inner_tok).__mro__
    )
    if server.is_qwen4_tokenizer:
        server.uses_qwen4_thinking_kwargs = True
        server._prompt_text_round_trip_is_lossy = True
    return server


def media_urls(items):
    """`ImageData`, `VideoData` or a bare URL, as the URL."""
    return [getattr(item, "url", item) for item in items or []]


def resolve_checkpoint(fixture):
    source = fixture.get("tokenizer_fixture")
    if source:
        return source, str(FIXTURES.parent / source)
    return None, snapshot_download(
        fixture["model"],
        revision=fixture["revision"],
        local_files_only=True,
        allow_patterns=["*.json", "*.jinja", "*.py", "*.model", "*.tiktoken"],
    )


def build_server_args(path, config, fixture):
    architectures = config.get("architectures") or []
    return ServerArgs(
        model_path=path,
        tool_call_parser=fixture.get("tool_call_parser"),
        reasoning_parser=fixture.get("reasoning_parser"),
        chunked_prefill_size=4096,
        # Step3p7 requires trust_remote_code for config loading; Step5's
        # `model_overrides/step5.py` requires language_model_only on text runs.
        trust_remote_code="Step3p7ForConditionalGeneration" in architectures,
        language_model_only=(
            not fixture.get("multimodal", False)
            and "Step5ForConditionalGeneration" in architectures
        ),
    )


def populate_fixture_metadata(fixture, config, tok, server):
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
            for name in SPECIAL_TOKEN_ATTRS
            if getattr(tok, name, None) is not None
        }
        additional = getattr(tok, "additional_special_tokens", None)
        if additional:
            special_tokens["additional_special_tokens"] = list(additional)
        fixture["special_tokens"] = special_tokens


def configure_case_server(
    server, tok, fixture, case, source, base_model_type, checkpoint_template
):
    tok.texts.clear()
    server._chat_template_cache.clear()
    # A server-side --chat-template override keeps the checkpoint's model
    # type, but content normalization follows the replacement template.
    if "chat_template" in case and not (server.is_minimax_m3 or source):
        raise ValueError(
            "Per-case chat templates are supported only for MiniMax-M3 or local tokenizer fixtures"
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
    server.reasoning_parser = case.get("reasoning_parser") or fixture.get(
        "reasoning_parser"
    )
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
    server.default_chat_template_kwargs = case.get("default_chat_template_kwargs") or {}
    server.tokenizer_manager.model_config.is_multimodal = fixture.get(
        "multimodal", False
    ) or case.get("with_images", False)
    server._template_reads_reasoning_content = jinja_template_reads_reasoning_content(
        server._default_chat_template()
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


def record_case_result(server, tok, fixture, case, source):
    try:
        if "tokenize" in case:
            serving = OpenAIServingTokenize(server.tokenizer_manager)
            serving.chat_serving = server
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
        return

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
    elif case.get("with_images") and result is not None:
        case["image_data"] = media_urls(result.image_data)


def write_fixture(fixture_path, fixture):
    head = {k: fixture[k] for k in FIXTURE_HEAD_KEYS if k in fixture}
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


def generate(fixture_path):
    fixture = json.loads(fixture_path.read_text())
    source, path = resolve_checkpoint(fixture)
    config = json.loads(Path(path, "config.json").read_text())
    # The server args `_validate_request` reads.
    reset_context()
    server_args = build_server_args(path, config, fixture)
    publish(server_args, role="tokenizer")
    # SGLang's loader, whose fixes for transformers v5 the engine's tokenizer gets.
    tok = RecordingTokenizer(get_tokenizer(path, trust_remote_code=True))
    server = serving_chat(
        fixture["model"],
        path,
        config,
        tok,
        server_args,
        is_multimodal=fixture.get("multimodal", False),
        chat_template_name=fixture.get("chat_template_name"),
    )
    populate_fixture_metadata(fixture, config, tok, server)
    checkpoint_template = tok.chat_template
    fixture["cases"] = [
        {k: c[k] for k in CASE_INPUT_KEYS if k in c} for c in fixture["cases"]
    ]
    base_model_type = config.get("model_type")
    for case in fixture["cases"]:
        configure_case_server(
            server, tok, fixture, case, source, base_model_type, checkpoint_template
        )
        record_case_result(server, tok, fixture, case, source)
    write_fixture(fixture_path, fixture)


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
