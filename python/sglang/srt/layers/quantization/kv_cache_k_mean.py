"""Static per-channel key mean for low-precision K caches (``--kv-cache-k-mean-path``).

Some models carry a large bias in their post-RoPE keys, shared by all tokens of a layer and KV head (Qwen2-family
models in their first layer). A low-precision K cache spends its range on the bias and loses the part that differs
between tokens. Subtracting a static mean ``mu`` before quantization removes it, and softmax attention is unchanged:
every score of a query moves by the same ``q . mu``.

The file is a safetensors file with one fp32 tensor ``layers.{i}.k_mean`` of shape ``[num_kv_heads, head_dim]``
(all KV heads of the model) per layer. Create it with

    python -m sglang.srt.layers.quantization.kv_cache_k_mean --model-path Qwen/Qwen2.5-7B-Instruct \\
        --output qwen2.5-7b-instruct-k-mean.safetensors

which runs the model with Hugging Face transformers over calibration text (8 x 2048 tokens of wikitext-2 train by
default, or ``--text-file``) and averages the cached keys over positions >= 4 (the first tokens are attention sinks
with outlying keys).
"""

from __future__ import annotations

import argparse
from typing import List

import torch

_KEY = "layers.{}.k_mean"
SKIP_POSITIONS = 4


def load_k_mean(
    path: str, num_layers: int, total_kv_heads: int, head_dim: int
) -> List[torch.Tensor]:
    """Per-layer ``[total_kv_heads, head_dim]`` fp32 means from ``path``, checked against the model."""
    from safetensors.torch import load_file

    tensors = load_file(path)
    out = []
    for i in range(num_layers):
        t = tensors.get(_KEY.format(i))
        if t is None:
            raise ValueError(
                f"{path}: no '{_KEY.format(i)}' (the model has {num_layers} layers)"
            )
        if tuple(t.shape) != (total_kv_heads, head_dim):
            raise ValueError(
                f"{path}: '{_KEY.format(i)}' has shape {tuple(t.shape)}, the model needs "
                f"({total_kv_heads}, {head_dim})"
            )
        if not torch.isfinite(t).all():
            raise ValueError(f"{path}: '{_KEY.format(i)}' is not finite")
        out.append(t.float())
    if _KEY.format(num_layers) in tensors:
        raise ValueError(
            f"{path}: more layers than the model's {num_layers} (a mean of another model?)"
        )
    return out


def local_heads(
    mean: torch.Tensor, tp_rank: int, tp_size: int, local_kv_heads: int
) -> torch.Tensor:
    """The rows of the KV heads held by attention-TP rank ``tp_rank`` (KV heads are split across ranks, or
    replicated when there are more ranks than KV heads)."""
    total = mean.shape[0]
    if tp_size >= total:
        first = tp_rank * total // tp_size
    else:
        first = tp_rank * local_kv_heads
    return mean[first : first + local_kv_heads].contiguous()


def _text_ids(tok, text_file, prompts: int, tokens: int) -> torch.Tensor:
    if text_file:
        with open(text_file, encoding="utf-8") as f:
            text = f.read()
    else:
        from datasets import load_dataset

        text = "\n\n".join(
            load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")[
                "text"
            ]
        )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    need = prompts * tokens
    if ids.numel() < need:
        raise ValueError(
            f"calibration text has {ids.numel()} tokens, need {need} ({prompts} x {tokens})"
        )
    return ids[:need].view(prompts, tokens)


@torch.no_grad()
def compute_k_mean(model, tok, ids: torch.Tensor, device) -> List[torch.Tensor]:
    """Per-layer mean of the post-RoPE cached keys over positions >= SKIP_POSITIONS: ``[num_kv_heads, head_dim]``."""
    sums, count = None, 0
    bos = tok.bos_token_id
    for row in ids:
        x = row[None].to(device)
        if bos is not None:
            x = torch.cat([torch.tensor([[bos]], device=device), x[:, :-1]], 1)
        cache = model(x, use_cache=True).past_key_values
        layers = (
            [(lay.keys, lay.values) for lay in cache.layers]
            if hasattr(cache, "layers")
            else list(cache)
        )
        s = [k[0, :, SKIP_POSITIONS:].float().sum(1) for k, _ in layers]
        sums = s if sums is None else [a + b for a, b in zip(sums, s)]
        count += x.shape[1] - SKIP_POSITIONS
    return [(t / count).cpu() for t in sums]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Compute the static K mean for --kv-cache-k-mean-path."
    )
    p.add_argument("--model-path", required=True)
    p.add_argument("--output", required=True, help="output .safetensors file")
    p.add_argument(
        "--text-file", default=None, help="calibration text (default: wikitext-2 train)"
    )
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--trust-remote-code", action="store_true")
    a = p.parse_args(argv)

    from safetensors.torch import save_file
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tok = AutoTokenizer.from_pretrained(
        a.model_path, trust_remote_code=a.trust_remote_code
    )
    hf_config = AutoConfig.from_pretrained(
        a.model_path, trust_remote_code=a.trust_remote_code
    )
    # Vision-language models (e.g. Qwen2.5-VL) load through their image-text class;
    # the calibration text runs through the language model alone.
    auto_cls = (
        AutoModelForImageTextToText
        if type(hf_config) in AutoModelForImageTextToText._model_mapping
        and type(hf_config) not in AutoModelForCausalLM._model_mapping
        else AutoModelForCausalLM
    )
    # No device_map: it needs `accelerate`, which SGLang does not depend on.
    model = (
        auto_cls.from_pretrained(
            a.model_path,
            dtype=torch.bfloat16,
            trust_remote_code=a.trust_remote_code,
        )
        .to(a.device)
        .eval()
    )
    means = compute_k_mean(
        model, tok, _text_ids(tok, a.text_file, a.prompts, a.tokens), a.device
    )
    save_file(
        {_KEY.format(i): m.contiguous() for i, m in enumerate(means)},
        a.output,
        metadata={
            "model": a.model_path,
            "prompts": str(a.prompts),
            "tokens": str(a.tokens),
            "skip_positions": str(SKIP_POSITIONS),
            "text": a.text_file or "wikitext-2-raw-v1 train",
        },
    )
    norms = " ".join(f"{m.norm(dim=-1).mean():.1f}" for m in means)
    print(f"wrote {a.output}: {len(means)} layers; mean |mu| per layer: {norms}")


if __name__ == "__main__":
    main()
