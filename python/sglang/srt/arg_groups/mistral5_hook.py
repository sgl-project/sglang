# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Default launch arguments for Mistral 5 Nano & Flash ("NemoChonk")."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    is_attention_backend_not_set,
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.mistral5 import TEXT_MODEL_TYPE
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def apply_mistral5_launch_defaults(server_args: Any) -> None:
    """Resolve safe attention, MoE, and MTP defaults for Mistral 5; explicit CLI flags win."""
    model_config = model_config_of(server_args)
    text_config = model_config.hf_text_config
    if getattr(text_config, "model_type", None) != TEXT_MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    platform = get_platform()
    defaults: dict[str, Any] = {}

    if cfg.dtype == "auto":
        defaults["dtype"] = "bfloat16"

    if cfg.quantization is None and not cfg._quantization_explicitly_unset:
        if model_config.quantization is not None:
            defaults["quantization"] = model_config.quantization
    resolved_quantization = defaults.get("quantization", cfg.quantization)

    if is_attention_backend_not_set(cfg):
        # Mistral5DsaAttnBackend pairs DeepGEMM paged FP8 DSA indexer with
        # FlashInfer TRT-LLM sparse MQA (head_dim=256, topk=2048). Hopper has no
        # TRT-LLM kernels: over FA3 the factory picks Mistral5DsaTritonBackend,
        # which reads FA3's page table and runs the sparse MQA on Triton.
        defaults["attention_backend"] = "fa3" if platform.is_sm90 else "trtllm_mha"
    if cfg.page_size is None:
        defaults["page_size"] = 64

    if (
        cfg.kv_cache_dtype == "auto"
        and getattr(text_config, "dsa_fp8_kv_cache", False)
        and (platform.is_sm90 or platform.is_sm100)
    ):
        defaults["kv_cache_dtype"] = "fp8_e4m3"

    if cfg.moe_runner_backend == "auto":
        # Mistral 5 routed experts use MXFP4 + non-gated soft-clamped squared
        # ReLU (relu(16 * tanh(x / 16))^2). Prefer FlashInfer CuteDSL on SM100
        # Blackwell (B200/GB200/B300/GB300) when MXFP4 + none A2A + 128-aligned
        # per-rank dimensions hold; on Hopper keep the experts 4-bit on Humming
        # W4A8 (Triton dequantizes them to BF16, 4x the bytes: Flash then needs
        # TP8); fall back to Triton elsewhere.
        moe_tp_size = max(1, (cfg.tp_size or 1) // max(1, cfg.ep_size or 1))
        moe_inter_per_rank = (
            getattr(text_config, "moe_intermediate_size", 0) // moe_tp_size
        )
        moe_latent = getattr(text_config, "moe_latent_size", 0)
        is_mxfp4 = resolved_quantization in ("mistral5_mxfp4", "mxfp4")
        no_a2a = cfg.moe_a2a_backend in (None, "none")
        # Both W4A8 paths quantize GEMM inputs in groups of 128 along K.
        k_aligned = (
            moe_inter_per_rank > 0
            and moe_inter_per_rank % 128 == 0
            and moe_latent > 0
            and moe_latent % 128 == 0
        )
        if (
            platform.is_sm100
            and platform.has_flashinfer
            and is_mxfp4
            and no_a2a
            and k_aligned
        ):
            defaults["moe_runner_backend"] = "flashinfer_cutedsl"
        elif (
            platform.is_sm90
            # Only Mistral5QuantConfig hands Humming the W4A8 input config.
            and resolved_quantization == "mistral5_mxfp4"
            and no_a2a
            and k_aligned
        ):
            defaults["moe_runner_backend"] = "humming"
        else:
            defaults["moe_runner_backend"] = "triton"

    if cfg.speculative_algorithm is not None:
        if cfg.max_running_requests is None:
            # SGLang's generic speculative hook otherwise caps
            # max_running_requests (and decode/verify CUDA graphs) at 48,
            # queuing c=64 interactive/throughput batches.
            defaults["max_running_requests"] = 128
        if cfg.speculative_draft_model_path is None:
            defaults["speculative_draft_model_path"] = cfg.model_path
        resolved_kv_dtype = defaults.get("kv_cache_dtype", cfg.kv_cache_dtype)
        if (
            resolved_kv_dtype == "fp8_e4m3"
            and cfg.speculative_draft_kv_cache_dtype is None
        ):
            # Mistral 5 params.json sets mtp.dsa.fp8_kv_cache=false (BF16 draft KV);
            # keep MTP draft in bfloat16 by default unless explicitly overridden.
            mtp_dsa = getattr(text_config, "mtp_dsa_config", None) or {}
            if not mtp_dsa.get("fp8_kv_cache", False):
                defaults["speculative_draft_kv_cache_dtype"] = "bfloat16"
        if cfg.speculative_moe_runner_backend is None:
            defaults["speculative_moe_runner_backend"] = defaults.get(
                "moe_runner_backend",
                "triton"
                if cfg.moe_runner_backend == "auto"
                else cfg.moe_runner_backend,
            )
        if (
            cfg.speculative_num_steps is None
            and cfg.speculative_eagle_topk is None
            and cfg.speculative_num_draft_tokens is None
        ):
            steps = getattr(text_config, "num_nextn_predict_layers", 3) or 3
            defaults.update(
                speculative_num_steps=steps,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=steps + 1,
            )

    if defaults:
        declare_resolution(server_args, "mistral5_launch_defaults", **defaults)
        logger.info("Mistral 5 launch defaults: %s", defaults)
