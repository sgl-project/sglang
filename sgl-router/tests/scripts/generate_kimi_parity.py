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

# Both fixture suites exercise the same serving entry point with different vocabularies.
sys.path.insert(
    0,
    str(
        pathlib.Path(__file__).resolve().parents[3]
        / "rust/sglang-processor/tests/scripts"
    ),
)
from generate_parity import (  # noqa: E402
    generate_chat_result,
    publish,
    reset_context,
    serving_chat,
)

from sglang.srt.server_args import ServerArgs  # noqa: E402

REVISION = "f831ab66814297da540d832a5235f8e904f29d06"
for name in ("encoding_k3.py", "tokenization_kimi.py"):
    source = hf_hub_download("moonshotai/Kimi-K3", name, revision=REVISION)
sys.path.insert(0, str(pathlib.Path(source).parent))
from tokenization_kimi import TikTokenTokenizer  # noqa: E402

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
checkpoint = str(pathlib.Path(source).parent)
model = "moonshotai/Kimi-K3"
reset_context()
server_args = ServerArgs(
    model_path=checkpoint,
    tool_call_parser="kimi_k3",
    chunked_prefill_size=4096,
)
publish(server_args, role="tokenizer")
server = serving_chat(
    model=model,
    path=checkpoint,
    config={"model_type": "kimi_k3"},
    tokenizer=tokenizer,
    server_args=server_args,
)
cases = json.loads((fixture / "prompts.json").read_text())
for case in cases:
    data = copy.deepcopy(case["request"])
    if "repeat" in case:
        data["messages"][0]["content"] *= case["repeat"]
    for field in ("error", "token_count", "sha256"):
        case.pop(field, None)
    try:
        ids = generate_chat_result(server=server, body=data).prompt_ids
    except ValueError as error:
        case["error"] = str(error)
        continue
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
