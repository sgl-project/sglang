# SPDX-License-Identifier: Apache-2.0
"""Export the Ideogram 4.6 Magic Prompt model as a BF16 Qwen3-VL checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import init_empty_weights
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLModel


@torch.inference_mode()
def export_model(model_dir: Path, output_dir: Path, lm_head: Path | None) -> None:
    encoder_dir = model_dir / "text_encoder"
    adapter_dir = model_dir / "magic_prompt_lora"
    config = json.loads((encoder_dir / "config.json").read_text())
    if config.get("ideogram_fp8_weight_only") or config.get("quantization_config"):
        raise ValueError(
            "Use the BF16 Ideogram-4.6-dev snapshot to prepare the enhancer."
        )
    if output_dir.exists():
        raise FileExistsError(output_dir)

    encoder = Qwen3VLModel.from_pretrained(encoder_dir, dtype=torch.bfloat16)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(encoder.config)
    model.model = encoder
    head = load_file(lm_head or adapter_dir / "lm_head.safetensors")["lm_head.weight"]
    if head.shape != model.lm_head.weight.shape:
        raise ValueError(f"Unexpected LM head shape {tuple(head.shape)}")
    model.lm_head.weight = torch.nn.Parameter(
        head.to(torch.bfloat16), requires_grad=False
    )
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload(
        safe_merge=True
    )
    processor = AutoProcessor.from_pretrained(adapter_dir)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        export = Path(tmp) / "model"
        model.save_pretrained(export)
        processor.save_pretrained(export)
        export.rename(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="Local BF16 generator snapshot"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New checkpoint directory"
    )
    parser.add_argument(
        "--lm-head",
        type=Path,
        help="Optional standalone enhancer LM head safetensors file",
    )
    args = parser.parse_args()
    export_model(args.model_dir, args.output_dir, args.lm_head)
