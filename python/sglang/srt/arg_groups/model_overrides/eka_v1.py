"""EKA-1 uses Triton for its 256 + 64 MLA cache and BF16 experts."""

import torch

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    register_model_override,
    resolving_view,
)
from sglang.srt.configs.mamba_utils import mamba2_state_dtype


@register_model_override("EkaV1ForCausalLM")
def _eka_v1_overrides(server_args, hf_config) -> dict:
    from sglang.srt.configs.model_config import _get_and_verify_dtype
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.model_runner_components.load_model_utils import (
        legacy_gpu_dtype,
    )

    cfg = resolving_view(server_args)
    if (
        cfg.tp_size != 1
        or cfg.pp_size != 1
        or cfg.attn_dp_size != 1
        or cfg.ep_size != 1
    ):
        raise ValueError("EKA-1 currently supports single-GPU inference only")
    dtype = legacy_gpu_dtype(cfg.device) or _get_and_verify_dtype(hf_config, cfg.dtype)
    if dtype != torch.bfloat16 or cfg.quantization is not None:
        raise ValueError("EKA-1 requires unquantized BF16 weights")
    if not hf_config.use_mla:
        raise ValueError("EKA-1 requires MLA")
    if not hf_config.mamba_num_groups == hf_config.mamba_n_groups == hf_config.n_groups:
        raise ValueError("EKA-1 Mamba groups must agree with the cache layout")
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("EKA-1 requires a BF16 KV cache")
    state_dtype = mamba2_state_dtype(hf_config)
    if state_dtype.conv != torch.bfloat16:
        raise ValueError(
            "EKA-1 requires BF16 convolution state. Set SGLANG_MAMBA_CONV_DTYPE=bfloat16."
        )
    # The serving hook applies --mamba-ssm-dtype only to the temporal state.
    bf16_state = (
        cfg.mamba_ssm_dtype == "bfloat16"
        if cfg.mamba_ssm_dtype is not None
        else state_dtype.temporal == torch.bfloat16
    )
    if not bf16_state:
        raise ValueError(
            "EKA-1 requires BF16 recurrent state. Set --mamba-ssm-dtype bfloat16."
        )
    if cfg.speculative_algorithm is not None:
        raise ValueError("EKA-1 does not support speculative decoding")
    if cfg.enable_paged_experts:
        raise ValueError("EKA-1 does not support --enable-paged-experts")
    if (
        cfg.cuda_graph_config is not None
        and cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
    ):
        raise ValueError("EKA-1 requires eager prefill. Disable prefill CUDA graphs.")
    if any(backend not in (None, "triton") for backend in attention_backends_of(cfg)):
        raise ValueError("EKA-1 requires the Triton attention backend")
    if cfg.moe_runner_backend not in ("auto", "triton"):
        raise ValueError("EKA-1 requires the Triton MoE runner")
    defaults = {}
    if cfg.attention_backend is None:
        defaults["attention_backend"] = "triton"
    if cfg.moe_runner_backend == "auto":
        defaults["moe_runner_backend"] = "triton"
    return defaults
