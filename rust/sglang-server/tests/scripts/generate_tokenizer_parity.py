"""Fill tests/fixtures/tokenizer_parity/*.json with the ids SGLang's Python path encodes.

Each fixture pins a checkpoint (`model`, `revision`) from the local HF cache and
records, for every case, the ids of:
- `text`: `tokenizer.encode(text, add_special_tokens=...)`, as `/generate`
  (`_tokenize_texts`) and `/tokenize` encode a raw prompt;
- `chat`: the rendered prompt encoded without special tokens, then the
  continuation through `_append_assistant_prefix_to_prompt_ids`.

Ids longer than `MAX_INLINE_IDS` are stored as `token_count` + `token_sha256`
(little-endian u32), like the processor's parity fixtures.

Run from rust/sglang-server in a Python environment that imports `sglang`,
with the checkpoints cached:
    HF_HUB_OFFLINE=1 python tests/scripts/generate_tokenizer_parity.py
"""

import hashlib
import json
import struct
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

from sglang.srt.hf_transformers.tokenizer import get_tokenizer

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tokenizer_parity"
MAX_INLINE_IDS = 64

MODELS = {
    "deepseek-v3": (
        "deepseek-ai/DeepSeek-V3",
        "e815299b0bcbac849fa540c768ef21845365c9eb",
    ),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "glm-5.3": ("zai-org/GLM-5.3", "aca966e4e02791568aa6a4ced368624b3d897f42"),
    "minimax-m3": ("MiniMaxAI/MiniMax-M3", "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"),
    "step-3.5-flash": (
        "stepfun-ai/Step-3.5-Flash",
        "ab446a3de5e171ea341227e24bb1f090e1b771f7",
    ),
    "kimi-k3": ("moonshotai/Kimi-K3", "f831ab66814297da540d832a5235f8e904f29d06"),
}


def cases(bos, eos):
    text = [
        ("plain", "Hello, world!"),
        ("empty", ""),
        ("unicode", "héllo 世界 \U0001f642"),
        ("eos_literal", f"Hi{eos}"),
        # tokenization_kimi.py splits runs past 25k chars; BPE is not chunk-invariant.
        ("long_whitespace", {"repeat": " ", "times": 30_000, "then": "x"}),
        # ...and encodes 400k-char windows; the cut lands between a space and a word.
        ("long_text", {"repeat": "word ", "times": 100_000, "then": "x"}),
    ]
    if bos:
        text.append(("bos_literal", f"{bos}Hi"))
    out = [
        {
            "name": f"{name}/{'specials' if add else 'bare'}",
            "kind": "text",
            "text": value,
            "add_special_tokens": add,
        }
        for name, value in text
        for add in (True, False)
    ]
    chat = [
        ("no_continuation", "User: hi\nAssistant:", ""),
        ("continuation", "User: hi\nAssistant:", " Sure"),
        ("special_in_prompt", f"User: hi{eos}\nAssistant:", " Sure"),
    ]
    if bos:
        chat += [
            ("bos_prompt", f"{bos}User: hi\nAssistant:", " Sure"),
            ("bos_continuation", "User: hi\nAssistant:", f"{bos}Sure"),
        ]
    out += [
        {"name": f"chat/{name}", "kind": "chat", "prompt": prompt, "continuation": cont}
        for name, prompt, cont in chat
    ]
    return out


def expand(text):
    if isinstance(text, str):
        return text
    return text["repeat"] * text["times"] + text["then"]


def chat_ids(tokenizer, prompt, continuation):
    """`serving_chat`'s template encode, then `_append_assistant_prefix_to_prompt_ids`."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not continuation:
        return ids
    encoded = tokenizer.encode(continuation)
    if encoded and encoded[0] == tokenizer.bos_token_id:
        encoded = encoded[1:]
    return ids + encoded


def expected(ids):
    if len(ids) <= MAX_INLINE_IDS:
        return {"ids": ids}
    digest = hashlib.sha256(b"".join(struct.pack("<I", i) for i in ids)).hexdigest()
    return {"token_count": len(ids), "token_sha256": digest}


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for slug, (model, revision) in MODELS.items():
        # Snapshots may hold only the tokenizer files, which `snapshot_download` rejects.
        path = (
            Path(HF_HUB_CACHE)
            / f"models--{model.replace('/', '--')}"
            / "snapshots"
            / revision
        )
        try:
            tokenizer = get_tokenizer(str(path), trust_remote_code=True)
        except Exception as error:  # noqa: BLE001 - report and keep the other models
            print(f"{slug}: skipped, SGLang cannot load it here: {error}")
            continue
        fixture = {
            "model": model,
            "revision": revision,
            "bos_token_id": tokenizer.bos_token_id,
            "cases": [],
        }
        for case in cases(tokenizer.bos_token, tokenizer.eos_token or ""):
            if case["kind"] == "text":
                ids = tokenizer.encode(
                    expand(case["text"]), add_special_tokens=case["add_special_tokens"]
                )
            else:
                ids = chat_ids(tokenizer, case["prompt"], case["continuation"])
            fixture["cases"].append({**case, **expected(list(ids))})
        out = FIXTURES / f"{slug}.json"
        out.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
        print(f"{slug}: {len(fixture['cases'])} cases -> {out.name}")


if __name__ == "__main__":
    main()
