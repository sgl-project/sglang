"""Regenerate Kimi IDs with SGLang and the pinned checkpoint tokenizer.

Run from sgl-router in a SGLang Python environment.
"""

import base64
import copy
import hashlib
import json
import pathlib
import sys
import tempfile

from huggingface_hub import hf_hub_download
from tokenizers import AddedToken

REVISION = "f831ab66814297da540d832a5235f8e904f29d06"
for name in ("encoding_k3.py", "tokenization_kimi.py"):
    source = hf_hub_download("moonshotai/Kimi-K3", name, revision=REVISION)
sys.path.insert(0, str(pathlib.Path(source).parent))
from tokenization_kimi import TikTokenTokenizer  # noqa: E402

# The processor's parity generator builds the same OpenAIServingChat stub.
sys.path.insert(
    0,
    str(
        pathlib.Path(__file__).resolve().parents[3]
        / "rust/sglang-processor/tests/scripts"
    ),
)
from generate_parity import RecordingTokenizer, serving_chat  # noqa: E402

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

fixture = pathlib.Path(__file__).resolve().parents[1] / "fixtures/kimi_k3"
config = json.loads((fixture / "tokenizer_config.json").read_text())
config["added_tokens_decoder"] = {
    int(k): AddedToken(**v) for k, v in config["added_tokens_decoder"].items()
}
tokens = [bytes([b]) for b in range(256)]
tokens += [s.encode() for s in (fixture / "merges.txt").read_text().split()]
vocab = "".join(
    f"{base64.b64encode(token).decode()} {rank}\n" for rank, token in enumerate(tokens)
)
with tempfile.NamedTemporaryFile(suffix=".model", mode="w+") as model:
    model.write(vocab)
    model.flush()
    tokenizer = TikTokenTokenizer(model.name, **config)

from huggingface_hub import snapshot_download  # noqa: E402

snapshot = snapshot_download(
    "moonshotai/Kimi-K3",
    revision=REVISION,
    local_files_only=True,
    allow_patterns=["*.json", "*.jinja", "*.py", "*.model", "*.tiktoken"],
)
reset_context()
publish(ServerArgs(model_path=snapshot), role="tokenizer")
# A server without a reasoning parser, as the router renders: the assistant
# prefix is appended with no answer opener.
server = serving_chat(
    "moonshotai/Kimi-K3",
    str(fixture),
    REVISION,
    {"model_type": "kimi_k3", "architectures": ["KimiK3ForConditionalGeneration"]},
    RecordingTokenizer(tokenizer),
    None,
    False,
)
server.default_chat_template_kwargs = None
cases = json.loads((fixture / "prompts.json").read_text())
for case in cases:
    data = copy.deepcopy(case["request"])
    if "repeat" in case:
        data["messages"][0]["content"] *= case["repeat"]
    request = ChatCompletionRequest(**data)
    # `_prepare_reasoning_effort` runs before `_process_messages` and lets the
    # kwargs effort replace the request effort.
    if request.chat_template_kwargs:
        effort = request.chat_template_kwargs.pop("reasoning_effort", None)
        if effort is not None:
            request.reasoning_effort = effort
    invalid = server._validate_request(request)
    if invalid:
        raise ValueError(f"{case['name']}: {invalid}")
    result = server._process_messages(request, is_multimodal=False)
    ids = result.prompt_ids
    case["token_count"] = len(ids)
    case["sha256"] = hashlib.sha256(
        b"".join(token.to_bytes(4, "little") for token in ids)
    ).hexdigest()
(fixture / "prompts.json").write_text(
    "[\n"
    + ",\n".join(
        json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in cases
    )
    + "\n]\n"
)
