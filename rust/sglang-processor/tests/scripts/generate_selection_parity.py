"""Generate tests/fixtures/selection_parity.json from SGLang's Python serving path.

Records Python-generated prompts, token IDs, counts, and SHA-256 digests for:
1. Checkpoint template discovery layouts (embedded, root chat_template.jinja,
   additional_chat_templates/*.jinja) and `--hf-chat-template-name` selection
   (`"default"` vs `"tool_use"`) with verbatim reading (no `\\n` unescape).
2. `tool_call_parser` overrides on the same checkpoint:
   - Offline DeepSeek-V4 checkpoint (default HF Jinja vs `tool_call_parser="deepseekv4"`).
   - Real `moonshotai/Kimi-K3` checkpoint with neutral `config.json` and
     `tool_call_parser="kimi_k3"`.

Run from rust/sglang-processor in a SGLang Python environment with Kimi-K3 cached:
    HF_HUB_CACHE=<hub cache> HF_HUB_OFFLINE=1 python tests/scripts/generate_selection_parity.py
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

os.environ["SGLANG_DEFAULT_THINKING"] = "false"
os.environ["SGLANG_DSV4_REASONING_EFFORT"] = ""
os.environ["SGLANG_DSV41_REASONING_EFFORT"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))

from generate_parity import (
    FIXTURES,
    RecordingTokenizer,
    generate_chat_result,
    get_tokenizer,
    publish,
    reset_context,
    serving_chat,
)

from sglang.srt.server_args import ServerArgs

TINY = FIXTURES.parent / "tiny-chat"
OUT = FIXTURES.parent / "selection_parity.json"


def digest_ids(ids):
    return hashlib.sha256(
        b"".join(int(i).to_bytes(4, "little") for i in ids)
    ).hexdigest()


def run_serving(
    model_dir,
    model_name,
    request,
    tool_call_parser=None,
    hf_chat_template_name=None,
):
    config = json.loads((Path(model_dir) / "config.json").read_text())
    reset_context()
    server_args = ServerArgs(
        model_path=str(model_dir),
        tool_call_parser=tool_call_parser,
        hf_chat_template_name=hf_chat_template_name,
        chunked_prefill_size=4096,
    )
    publish(server_args, role="tokenizer")
    tok = RecordingTokenizer(get_tokenizer(str(model_dir), trust_remote_code=True))
    server = serving_chat(
        model=model_name,
        path=str(model_dir),
        config=config,
        tokenizer=tok,
        server_args=server_args,
        is_multimodal=False,
    )
    tok.texts.clear()
    ids = generate_chat_result(server=server, body=request).prompt_ids
    prompt = (
        tok.decode(ids, skip_special_tokens=False)
        if server._encoding_adapter is not None
        else "".join(tok.texts)
    )
    return {
        "prompt": prompt,
        "token_ids": [int(i) for i in ids],
        "token_count": len(ids),
        "token_sha256": digest_ids(ids),
    }


def generate_checkpoint_layouts():
    # Use real tiny-chat vocabulary tokens (prefix=18, suffix=19, red=7, blue=8,
    # RED=16, BLUE=17) so every layout produces distinct, non-UNK IDs and the
    # verbatim `\\n` token distinguishes raw reads from unescaped newlines.
    request = {"messages": [{"role": "user", "content": "red"}]}
    specs = [
        ("embedded_only", True, False, False, None),
        ("embedded_plus_additional", True, False, True, None),
        ("root_plus_additional", False, True, True, None),
        ("embedded_plus_root", True, True, False, None),
        ("named_default", True, True, True, "default"),
        ("named_tool_use", True, True, True, "tool_use"),
    ]
    embedded_template = "BLUE {{ messages[0]['content'] }}"
    root_template = "prefix \\n {{ messages[0]['content'] }}"
    additional_template = "suffix {{ messages[0]['content'] }}"
    layouts = []
    for name, has_embedded, has_root, has_additional, template_name in specs:
        with tempfile.TemporaryDirectory(prefix=f"sglang-layout-{name}-") as tmp:
            d = Path(tmp)
            shutil.copy(TINY / "tokenizer.json", d / "tokenizer.json")
            shutil.copy(TINY / "config.json", d / "config.json")
            tc = json.loads((TINY / "tokenizer_config.json").read_text())
            if has_embedded:
                tc["chat_template"] = embedded_template
            else:
                tc.pop("chat_template", None)
            (d / "tokenizer_config.json").write_text(json.dumps(tc))
            if has_root:
                (d / "chat_template.jinja").write_text(root_template)
            if has_additional:
                extra = d / "additional_chat_templates"
                extra.mkdir()
                (extra / "tool_use.jinja").write_text(additional_template)
            result = run_serving(
                model_dir=d,
                model_name=f"layout-{name}",
                request=request,
                hf_chat_template_name=template_name,
            )
            entry = {
                "name": name,
                "has_embedded": has_embedded,
                "has_root": has_root,
                "has_additional": has_additional,
                "request": request,
                **result,
            }
            if template_name is not None:
                entry["hf_chat_template_name"] = template_name
            layouts.append(entry)
    return {
        "embedded_template": embedded_template,
        "root_template": root_template,
        "additional_template": additional_template,
        "cases": layouts,
    }


def generate_deepseek_override():
    request = {"messages": [{"role": "user", "content": "red"}]}
    specials = [
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
    ]
    with tempfile.TemporaryDirectory(prefix="sglang-dsv4-override-") as tmp:
        d = Path(tmp)
        for name in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copy(TINY / name, d / name)
        tok_json = json.loads((TINY / "tokenizer.json").read_text())
        next_id = max(tok_json["model"]["vocab"].values()) + 1
        for special in specials:
            tok_json["model"]["vocab"][special] = next_id
            tok_json["added_tokens"].append(
                {
                    "id": next_id,
                    "content": special,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            )
            next_id += 1
        (d / "tokenizer.json").write_text(json.dumps(tok_json))
        default_res = run_serving(
            model_dir=d,
            model_name="dsv4-override",
            request=request,
            tool_call_parser=None,
        )
        override_res = run_serving(
            model_dir=d,
            model_name="dsv4-override",
            request=request,
            tool_call_parser="deepseekv4",
        )
    return {
        "request": request,
        "special_tokens": specials,
        "default": default_res,
        "deepseekv4": override_res,
    }


def generate_kimi_neutral_override():
    kimi_fixture = json.loads((FIXTURES / "kimi-k3.json").read_text())
    model = kimi_fixture["model"]
    revision = kimi_fixture["revision"]
    snap = Path(
        snapshot_download(
            model,
            revision=revision,
            local_files_only=True,
            allow_patterns=["*.json", "*.py", "*.model", "*.tiktoken"],
        )
    )
    request = {
        "messages": [{"role": "user", "content": "red"}],
        "reasoning_effort": "low",
    }
    # `deepseek_v3` is recognized by both Transformers and Dynamo's tiktoken
    # loader (KIMI_PATTERN) without identifying the checkpoint as Kimi K3.
    neutral_config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "deepseek_v3",
        "vocab_size": 163840,
    }
    with tempfile.TemporaryDirectory(prefix="sglang-kimi-neutral-") as tmp:
        d = Path(tmp)
        for f in snap.iterdir():
            if f.is_file() and f.name != "config.json":
                shutil.copy(f, d / f.name)
        (d / "config.json").write_text(json.dumps(neutral_config))
        result = run_serving(
            model_dir=d,
            model_name="kimi-neutral",
            request=request,
            tool_call_parser="kimi_k3",
        )
    return {
        "model": model,
        "revision": revision,
        "neutral_config": neutral_config,
        "request": request,
        "tool_call_parser": "kimi_k3",
        **result,
    }


def main():
    payload = {
        "checkpoint_layouts": generate_checkpoint_layouts(),
        "deepseek_v4_override": generate_deepseek_override(),
        "kimi_k3_neutral_override": generate_kimi_neutral_override(),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
