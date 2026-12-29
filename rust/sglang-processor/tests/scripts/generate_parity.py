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
records the image and video URLs the processor receives, in order. A MiniMax case
with `with_images: true` is served the same way and records its image URLs.

Run from rust/sglang-processor in a SGLang Python environment with the
checkpoints cached:
    python tests/scripts/generate_parity.py [tests/fixtures/parity/<model>.json ...]
"""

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

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.runtime_context import publish, reset_context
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
    config,
    tokenizer,
    server_args,
    is_multimodal,
    chat_template_name=None,
):
    """`OpenAIServingChat` as the server builds it for this checkpoint, without a
    reasoning parser."""
    tokenizer_manager = SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        mm_processor=None,
        server_args=server_args,
        served_model_name=server_args.served_model_name,
        model_path=path,
        model_config=SimpleNamespace(
            is_multimodal=is_multimodal,
            hf_config=SimpleNamespace(
                model_type=config.get("model_type"),
                architectures=config.get("architectures"),
            ),
            # `_validate_request` bounds `top_logprobs` by it.
            vocab_size=config.get("vocab_size")
            or config.get("text_config", {}).get("vocab_size")
            or tokenizer.vocab_size,
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(server_args, name),
        request_logger=SimpleNamespace(log_requests=False),
        create_abort_task=lambda obj: None,
    )
    template_manager = TemplateManager()
    template_manager.load_chat_template(tokenizer_manager, chat_template_name, model)
    return OpenAIServingChat(tokenizer_manager, template_manager)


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
    server_args = ServerArgs(
        model_path=path,
        tool_call_parser=fixture.get("tool_call_parser"),
        chunked_prefill_size=4096,
        # Step3p7 requires trust_remote_code for config loading; Step5's
        # `model_overrides/step5.py` requires language_model_only on text runs.
        trust_remote_code=(
            "Step3p7ForConditionalGeneration" in (config.get("architectures") or [])
        ),
        language_model_only=(
            not fixture.get("multimodal", False)
            and "Step5ForConditionalGeneration" in (config.get("architectures") or [])
        ),
    )
    publish(server_args, role="tokenizer")
    # SGLang's loader, whose fixes for transformers v5 the engine's tokenizer gets.
    tok = RecordingTokenizer(get_tokenizer(path, trust_remote_code=True))
    server = serving_chat(
        fixture["model"],
        path,
        config,
        tok,
        server_args,
        fixture.get("multimodal", False),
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
        fixture["special_tokens"] = {
            name: getattr(tok, name)
            for name in ("bos_token", "eos_token", "unk_token")
            if getattr(tok, name) is not None
        }
    inputs = (
        "name",
        "request",
        "default_chat_template_kwargs",
        "known_gap",
        "chat_template",
        "with_images",
    )
    fixture["cases"] = [{k: c[k] for k in inputs if k in c} for c in fixture["cases"]]
    for case in fixture["cases"]:
        tok.texts.clear()
        server._chat_template_cache.clear()
        # A server-side --chat-template override keeps the checkpoint's model
        # type, but content normalization follows the replacement template.
        if "chat_template" in case and not server.is_minimax_m3:
            raise ValueError(
                "Per-case chat templates are currently supported for MiniMax-M3"
            )
        if server.is_minimax_m3:
            template = case.get("chat_template", fixture["chat_template"])
            tok.tokenizer.chat_template = template
            server.template_manager._jinja_template_content_format = (
                detect_jinja_template_content_format(template)
            )
        server.default_chat_template_kwargs = (
            case.get("default_chat_template_kwargs") or {}
        )
        server.tokenizer_manager.model_config.is_multimodal = fixture.get(
            "multimodal", False
        ) or case.get("with_images", False)
        try:
            result = generate_chat_result(server, case["request"])
            ids = result.prompt_ids
        except AttributeError:
            raise  # The stand-in tokenizer manager lacks what this path reads; extend it.
        except Exception as error:
            case["error"] = f"{type(error).__name__}: {error}"
            continue
        case.update(
            # An encoding adapter tokenizes with its own library, not `encode`.
            prompt=(
                tok.decode(ids, skip_special_tokens=False)
                if server._encoding_adapter is not None
                else "".join(tok.texts)
            ),
            **({"token_ids": list(ids)} if source else {}),
            token_count=len(ids),
            token_sha256=hashlib.sha256(
                b"".join(i.to_bytes(4, "little") for i in ids)
            ).hexdigest(),
        )
        if fixture.get("multimodal"):
            case.update(
                image_data=media_urls(result.image_data),
                video_data=media_urls(result.video_data),
            )
        elif case.get("with_images"):
            case["image_data"] = media_urls(result.image_data)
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
