"""Configuration supported by the development server."""

import re
import sys

from sglang.srt.environ import envs


def validate_config(cfg, *, platform, attention_dp):
    errors = []
    if sys.version_info < (3, 12):
        errors.append("Python < 3.12")
    if not cfg.admin_api_key:
        errors.append("missing --admin-api-key")
    if (
        not platform.is_cuda
        or platform.is_hip
        or not re.fullmatch(r"cuda(?::\d+)?", cfg.device or "cuda")
    ):
        errors.append("non-NVIDIA CUDA device")
    if envs.SGLANG_RUST_SERVER.get():
        errors.append("SGLANG_RUST_SERVER")
    if (
        cfg.cuda_graph_persistence is not None
        or cfg.cuda_graph_persistence_config is not None
    ):
        errors.append("persistent CUDA graph archives")
    if cfg.disaggregation_mode != "null" or attention_dp:
        errors.append("disaggregation or attention DP")
    if cfg.startup_weight_load_mode == "overlap":
        errors.append("overlapping weight load")
    if "unlimited_ocr_v2" in (
        cfg.attention_backend,
        cfg.prefill_attention_backend,
        cfg.decode_attention_backend,
    ):
        errors.append("Unlimited-OCR v2")
    single = (
        "nnodes",
        "pp_size",
        "dp_size",
        "dcp_size",
        "tokenizer_worker_num",
        "detokenizer_worker_num",
    )
    excluded = (
        "encoder_only",
        "skip_tokenizer_init",
        "speculative_algorithm",
        "enable_lora",
        "lora_paths",
        "enable_hierarchical_cache",
        "enable_unified_memory",
        "enable_eplb",
        "elastic_ep_backend",
        "enable_megakernel",
        "enable_amd_monokernel",
        "enable_torch_compile",
        "use_ray",
        "grpc_mode",
        "enable_pd_role_switch",
    )
    errors.extend("--" + k.replace("_", "-") for k in single if getattr(cfg, k) > 1)
    errors.extend("--" + k.replace("_", "-") for k in excluded if getattr(cfg, k))
    if errors:
        raise ValueError("--enable-live-update does not support " + ", ".join(errors))
