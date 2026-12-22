# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loader for the YuE2 AR-NAR music model."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig
from sglang.srt.models.yue2.modeling_yue2 import YuE2ForCausalLM
from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer


@dataclass
class Yue2Runtime:
    model_dir: Path
    vae_dir: Path
    device: torch.device
    model: YuE2ForCausalLM
    vae: YuE2VAE
    tokenizer: YuE2TextTokenizer

    @classmethod
    def from_paths(
        cls,
        model_dir: str | Path,
        vae_dir: str | Path,
        device: torch.device | None = None,
    ) -> "Yue2Runtime":
        model_dir, vae_dir = Path(model_dir), Path(vae_dir)
        device = device or torch.device("cuda", torch.cuda.current_device())

        # NOTE (yiakwy) : delta as INT8 repository for ar_int8.safetensors
        # NOTE (yiakwy) : SGLANG_YUE2_BASE_MODEL for full bf16 repository
        delta_config = None
        delta_weights = model_dir / "ar_int8.safetensors"
        quant_config_path = model_dir / "quant_config.json"
        if quant_config_path.exists() and delta_weights.exists():
            import json

            delta_config = json.loads(quant_config_path.read_text())
            base = (
                os.environ.get("SGLANG_YUE2_BASE_MODEL")
                or delta_config.get("base_model")
                or delta_config.get("source_model")
            )
            if not base or not Path(base).is_dir():
                raise ValueError(
                    "INT8 delta checkpoint needs a valid base model in "
                    "quant_config.json:base_model/source_model or "
                    "SGLANG_YUE2_BASE_MODEL"
                )
            base_model_dir = Path(base)
        else:
            # NOTE (yiakwy) : int8 ar weights has been merged into bf16 repo
            base_model_dir = model_dir

        model = YuE2ForCausalLM.from_pretrained(
            str(base_model_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device)
        model.eval()

        # ROCm: route batch-1 bf16 decode linears through the JIT GEMV
        # (SGLANG_YUE2_JIT_GEMV=1). No-op on CUDA or when disabled.
        from sglang.srt.models.yue2.gemv_amdgpu import patch_linear_modules

        patched = patch_linear_modules(model)
        if patched:
            import logging

            logging.getLogger(__name__).info(
                "YuE2 JIT GEMV enabled on %d bf16 linear layers", patched
            )

        if delta_config is not None:
            from sglang.srt.models.yue2.int8_h128 import patch_ar_int8_from_delta

            n = patch_ar_int8_from_delta(model, delta_weights, delta_config)
            import logging

            logging.getLogger(__name__).info(
                "YuE2 INT8 delta checkpoint loaded on %d linears", n
            )
        else:
            from sglang.srt.models.yue2.int8_h128 import (
                enabled as int8_h128_enabled,
                patch_ar_int8,
            )

            if int8_h128_enabled():
                import logging

                n = patch_ar_int8(model)
                logging.getLogger(__name__).info(
                    "YuE2 INT8 H128/block128 AR path enabled on %d linears", n
                )

        vae_config = YuE2VAEConfig.from_pretrained(str(vae_dir), local_files_only=True)
        vae = YuE2VAE(vae_config)
        from safetensors.torch import load_file

        state = load_file(str(vae_dir / "model.safetensors"))
        vae.load_state_dict(state, strict=True)
        vae.to(device=device, dtype=torch.float32).eval()

        tokenizer_dir = model_dir
        if not (tokenizer_dir / "qwen.tiktoken").exists():
            tokenizer_dir = base_model_dir
        tokenizer = YuE2TextTokenizer(tokenizer_dir / "qwen.tiktoken")
        return cls(model_dir, vae_dir, device, model, vae, tokenizer)
