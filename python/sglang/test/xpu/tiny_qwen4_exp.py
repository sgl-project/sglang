"""A tiny random Qwen4-Exp (QSA + GDN) checkpoint and its HF reference scores.

No small Qwen4-Exp is published, so XPU tests build one from the public config:
3 GDN layers, 1 QSA layer, a PLE layer and 8 experts, with the real QSA indexer
geometry (budget 2048, compress ratio 4). HF transformers implements the QSA
indexer, so its fp32 forward is the reference.
"""

import json
import os
import shutil

import torch

CONFIG_REPO = "nvidia/Qwen3.8-Flash-Next-NVFP4"
# The Qwen4-Exp repo ships no image processor; Qwen3.5 uses the same patch
# size 16 and spatial merge 2.
PROCESSOR_REPO = "Qwen/Qwen3.5-0.8B"
INDEXER_BUDGET = 2048


def build_tiny_qwen4_exp(path: str) -> None:
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig
    from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    with open(hf_hub_download(CONFIG_REPO, "config.json")) as f:
        config = json.load(f)
    config.pop("quantization_config", None)
    config["text_config"].update(
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_lowrank=32,
        ple_embed_dim=512,
        ple_layer_ids=[2],
        ngram_vocab_size_base=4096,
        split_ngram_parts=4,
    )
    config["vision_config"].update(
        depth=1,
        hidden_size=128,
        intermediate_size=256,
        num_heads=2,
        out_hidden_size=512,
    )
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    torch.manual_seed(0)
    model = Qwen4ExpForConditionalGeneration(AutoConfig.from_pretrained(path))
    model.to(torch.bfloat16).save_pretrained(path)
    for repo, name in (
        (CONFIG_REPO, "tokenizer.json"),
        (CONFIG_REPO, "tokenizer_config.json"),
        (CONFIG_REPO, "chat_template.jinja"),
        (PROCESSOR_REPO, "preprocessor_config.json"),
        (PROCESSOR_REPO, "video_preprocessor_config.json"),
    ):
        shutil.copy(hf_hub_download(repo, name), path)


def hf_reference_logprobs(
    path: str, sequences: list[list[int]], num_scored: int, device: str = "cpu"
) -> list[list[float]]:
    """fp32 logprobs of the last ``num_scored`` tokens of each sequence, each
    given every token before it."""
    from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    model = Qwen4ExpForConditionalGeneration.from_pretrained(
        path, dtype=torch.float32
    ).to(device)
    result = []
    with torch.no_grad():
        for ids in sequences:
            tokens = torch.tensor([ids], device=device)
            # Logits for every position of a long prompt would not fit in memory.
            logits = model(input_ids=tokens, logits_to_keep=num_scored + 1).logits
            logprobs = torch.log_softmax(logits[0, :-1].float(), -1)
            scored = tokens[0, -num_scored:]
            result.append(logprobs.gather(1, scored[:, None])[:, 0].tolist())
    return result
