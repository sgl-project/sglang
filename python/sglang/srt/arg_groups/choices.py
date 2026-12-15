"""Shared config choices, re-exported by server_args for plugin compatibility."""

import argparse
from types import MappingProxyType
from typing import Any, Callable, Optional

from sglang.srt.sampling.watermarking.config import ALGORITHM_CONFIG_FIELDS

LOAD_FORMAT_CHOICES = [
    "auto",
    "pt",
    "safetensors",
    "instanttensor",
    "npcache",
    "dummy",
    "sharded_state",
    "presharded",
    "gguf",
    # Experimental and intentionally narrow: expert_pack is validated only for
    # DeepSeek-V4-Flash-0731 MXFP4 GGUF (MXFP4 experts, FP8 dense weights)
    # and KIMI-K3-MXP4-DERISKED-Q2_K-*.gguf (Q2_K gate/up, Q3_K down weights):
    # https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF
    # https://huggingface.co/Blackfrost-AI/KIMI-K3-Q2_K-GGUF-ABLITERATED
    "expert_pack",
    "bitsandbytes",
    "mistral",
    "layered",
    "flash_rl",
    "remote",
    "remote_instance",
    "fastsafetensors",
    "private",
    "runai_streamer",
]

# Offline checkpoint formats for `--quantization`, plus dual-mode formats and
# the closed transitional runtime-only compatibility entries below. New
# runtime-only quantization methods must be registered in
# `ONLINE_QUANTIZATION_CHOICES` only.
QUANTIZATION_CHOICES = [
    "awq",
    "fp8",  # MOE + linear online quantization.
    "mxfp8",  # MOE + linear online quantization.
    "gptq",
    "gptq_marlin",
    "awq_marlin",
    "bitsandbytes",
    "gguf",
    # Modelopt has some online quantization support through ModelOptModelLoader.
    "modelopt",
    "modelopt_fp8",
    "modelopt_fp4",
    "nvfp4_online",
    "modelopt_mixed",
    "petit_nvfp4",
    "w8a8_int8",  # mentioned in quantization.md documentation, supporting compressed-tensors quant_method.
    "w8a8_fp8",  # mentioned in quantization.md documentation, supporting compressed-tensors quant_method.
    "moe_wna16",  # custom loading logic for gptq/awq checkpoints (likely untested/unused)
    "w4afp8",
    "mxfp4",  # MOE-only.
    "auto-round",
    "auto-round-int8",
    "compressed-tensors",  # for Ktransformers
    "modelslim",  # for NPU
    "mxfp_w4a8",  # for NPU W4A8 (MXFP4 weights + MXFP8 activations)
    "quark",  # AMD Quark quantizer (FP8 / MXFP4 / Int4FP8 etc.)
    "quark_int4fp8_moe",
    "quark_mxfp4",  # Online MOE + linear quantization (incl. NVFP4 -> MXFP4 requantization).
    # Apple Silicon MLX backend — on-the-fly quantization of fp16 weights at load
    # time via mlx.nn.quantize. Only takes effect when SGLANG_USE_MLX=1.
    "mlx_q4",  # 4 bits, group_size=64 (mlx-community default)
    "mlx_q8",  # 8 bits, group_size=64
    "unquant",
    "humming",
]

_DUAL_MODE_QUANTIZATION_METHODS = (
    "fp8",
    "mxfp8",
    "mxfp4",
    "bitsandbytes",
    "mlx_q4",
    "mlx_q8",
)
DUAL_MODE_QUANTIZATION_METHODS = frozenset(_DUAL_MODE_QUANTIZATION_METHODS)

ONLINE_QUANTIZATION_CHOICES = [
    # Dual-mode formats (valid for both --quantization and --online-quantization)
    *_DUAL_MODE_QUANTIZATION_METHODS,
    # Pure runtime quantization targets
    "nvfp4",
    "nvfp4_online",  # Deprecated alias for "nvfp4"
    "mxfp_w4a8",
    "quark_mxfp4",
]

ONLINE_QUANTIZATION_ALIASES = {
    "nvfp4_online": "nvfp4",
}

# Closed transitional compatibility map for legacy `--quantization <online>`
# callers. Do not add new runtime-only quantization methods here; register new
# runtime-only methods in `ONLINE_QUANTIZATION_CHOICES` only.
DEPRECATED_QUANTIZATION_TO_ONLINE = MappingProxyType(
    {
        "nvfp4_online": "nvfp4",
        "mxfp_w4a8": "mxfp_w4a8",
        "quark_mxfp4": "quark_mxfp4",
    }
)

DEPRECATED_QUANTIZATION_ONLINE_TARGETS = MappingProxyType(
    {
        **DEPRECATED_QUANTIZATION_TO_ONLINE,
        "modelopt_fp4": "nvfp4",
    }
)


def quantization_flags(is_draft_model: bool = False) -> tuple[str, str]:
    """Return `(quantization_flag, online_quantization_flag)` for target or draft."""
    if is_draft_model:
        return (
            "--speculative-draft-model-quantization",
            "--speculative-draft-model-online-quantization",
        )
    return ("--quantization", "--online-quantization")


def warn_deprecated_quantization_for_online(
    method: str, *, is_draft_model: bool = False
) -> str:
    """Warn once when `--quantization <method>` triggers runtime quantization."""
    from sglang.srt.utils.log_utils import print_warning_once

    lowered = method.lower()
    target = DEPRECATED_QUANTIZATION_ONLINE_TARGETS.get(lowered, lowered)
    quant_flag, online_flag = quantization_flags(is_draft_model)
    print_warning_once(
        f"`{quant_flag} {lowered}` is deprecated for runtime weight "
        "quantization and will be removed in a future release. Use "
        f"`{online_flag} {target}` instead."
    )
    return target


def normalize_online_quantization(
    method: Optional[str], *, is_draft_model: bool = False
) -> Optional[str]:
    """Normalize an --online-quantization value and warn once on deprecated aliases."""
    if method is None:
        return None
    lowered = method.lower()
    canonical = ONLINE_QUANTIZATION_ALIASES.get(lowered, lowered)
    if canonical != lowered:
        from sglang.srt.utils.log_utils import print_warning_once

        _, online_flag = quantization_flags(is_draft_model)
        print_warning_once(
            f"`{online_flag} {method}` is deprecated and will be removed "
            f"in a future release. Use `{online_flag} {canonical}` instead."
        )
    return canonical


BUILT_IN_KV_CACHE_DTYPES = (
    "auto",
    "fp8_e5m2",
    "fp8_e4m3",
    "mxfp8",
    "bf16",
    "bfloat16",
    "int8",
    "nvfp4",
    "fp4_mx_block16",
    "fp4_e4m3_block16",
)
KV_CACHE_DTYPE_CHOICES = list(BUILT_IN_KV_CACHE_DTYPES)

ATTENTION_BACKEND_CHOICES = [
    # Common
    "triton",
    "torch_native",
    "flex_attention",
    "dsa",
    "qsa",
    "unlimited_ocr_v2",
    "dsv4",
    "ernie55",
    # NVIDIA specific
    "fa3",
    "fa4",
    "flashinfer",
    "llada2_cfg_flashinfer",
    "flashmla",
    "trtllm_mla",
    "cutedsl_mla",
    "trtllm_mha",
    "hpc_ops",  # HPC-Ops (https://github.com/Tencent/hpc-ops), Hopper (SM90) only, requires --page-size 64
    "minicpm_flashattn",
    "minicpm_flashinfer",
    # AMD specific
    "aiter",
    "wave",
    # Other platforms
    "intel_amx",
    "ascend",
    "intel_xpu",
    "mlu",
]

_REMOVED_ATTENTION_BACKENDS = {
    "compressed": "dsv4",
    "nsa": "dsa",
    "tokenspeed_mla": "cutedsl_mla with --kv-cache-dtype fp8_e4m3 "
    "(trtllm_mla for prefill), and --speculative-attention-mode decode "
    "with speculative decoding",
}
_REMOVED_MOE_A2A_BACKENDS = {"flashinfer": "flashinfer_nvlink_one_sided"}

# Choice values that were removed, by field, each with what to pass instead:
# argparse's own "invalid choice" error would not name the replacement. The
# CLI checks them in `reject_removed_choice`, startup in
# `validate_removed_options` for the Python API.
REMOVED_CHOICES = {
    "attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "decode_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "prefill_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "speculative_draft_attention_backend": _REMOVED_ATTENTION_BACKENDS,
    "moe_a2a_backend": _REMOVED_MOE_A2A_BACKENDS,
    "speculative_moe_a2a_backend": _REMOVED_MOE_A2A_BACKENDS,
    "tool_call_parser": {"qwen25": "qwen", "glm45": "glm"},
}


def removed_choice_message(field: str, value: Any) -> Optional[str]:
    """Why ``value`` of ``field`` no longer works, or None if it still does."""
    replacement = REMOVED_CHOICES[field].get(value)
    if replacement is None:
        return None
    return f"{value} was removed in SGLang 1.0; use {replacement}"


def reject_removed_choice(field: str) -> Callable[[str], str]:
    """An argparse ``type`` that stops on a removed value of ``field``."""

    def parse(value: str) -> str:
        message = removed_choice_message(field, value)
        if message is not None:
            raise argparse.ArgumentTypeError(message)
        return value

    return parse


# trtllm_mha is valid for decode-only dense-MQA drafts. DFLASH rejects it
# earlier when its per-layer attention requirements are not met.
DRAFT_ATTENTION_BACKEND_CHOICES = [
    "flashinfer",
    "fa3",
    "fa4",
    "triton",
    "ascend",
    "trtllm_mha",
    "intel_xpu",
]

DFLASH_MLA_ONLY_DRAFT_BACKENDS = ("cutedsl_mla", "trtllm_mla")

DETERMINISTIC_ATTENTION_BACKEND_CHOICES = [
    "ascend",
    "fa3",
    "fa4",
    "flashinfer",
    "intel_xpu",
    "triton",
]

DISAGG_TRANSFER_BACKEND_CHOICES = [
    "mooncake",
    "nixl",
    "ascend",
    "fake",
    "mori",
    "mooncake_tcp",
]

GRAMMAR_BACKEND_CHOICES = ["xgrammar", "outlines", "llguidance", "none"]

BUILT_IN_SAMPLING_BACKENDS = frozenset({"flashinfer", "pytorch", "ascend", "intel_xpu"})
SAMPLING_BACKEND_CHOICES = set(BUILT_IN_SAMPLING_BACKENDS)

# Each name has an adapter in sampling/watermarking/runtime.py.
WATERMARK_ALGORITHM_CHOICES = list(ALGORITHM_CONFIG_FIELDS)

MOE_RUNNER_BACKEND_CHOICES = [
    "auto",
    "deep_gemm",
    "triton",
    "flashinfer_trtllm",
    "experimental_sgl_trtllm",
    "flashinfer_trtllm_routed",
    "flashinfer_cutlass",
    "flashinfer_mxfp4",
    "flashinfer_cutedsl",
    "flashinfer_megamoe",
    "cutlass",
    "aiter",
    "marlin",
    "humming",
    "experimental_sgl_marlin",
    "lora_cutedsl",
    "lora_triton",
    "lora_marlin",
    "hpc_ops",  # HPC-Ops (https://github.com/Tencent/hpc-ops), FP8 MoE on Hopper (SM90) only
    "gluon",
    "megamoe",
    "intel_xpu",
]

MXFP8_MOE_RUNNER_BACKEND_CHOICES = [
    "cutlass",
    "deep_gemm",
    "flashinfer_cutedsl",
    "flashinfer_megamoe",
    "flashinfer_trtllm",
    "flashinfer_trtllm_routed",
]

FP8_GEMM_RUNNER_BACKEND_CHOICES = [
    "auto",
    "deep_gemm",
    "flashinfer_trtllm",
    "flashinfer_cutlass",
    "flashinfer_deepgemm",
    "flashinfer_cutedsl",
    "cutlass",
    "triton",
    "aiter",
    "halops",
    "xpu_scaled_mm",
]

FP4_GEMM_RUNNER_BACKEND_CHOICES = [
    "auto",
    "flashinfer_cudnn",
    "flashinfer_cutedsl",
    "flashinfer_cutlass",
    "flashinfer_trtllm",
    "marlin",
]

RADIX_EVICTION_POLICY_CHOICES = [
    "lru",
    "lfu",
    "slru",
    "priority",
    "tlru",
    "joint_lru",
    "state_cost",
]

RL_ON_POLICY_TARGET_CHOICES = ["fsdp"]

LORA_BACKEND_CHOICES = [
    "triton",
    "csgmv",
    "ascend",
    "torch_native",
    "triton_v2",
    "intel_xpu",
]

LINEAR_ATTN_KERNEL_BACKEND_CHOICES = [
    "triton",
    "cutedsl",
    "flashinfer",
    "flashkda",
    "flydsl",
    "nvidia_kda",
    "ptx_kda",
    "helion",
    "intel_xpu",
]


# --------------------------------------------------------------------------
# Extension points: out-of-tree platforms and plugins extend these lists
# before ServerArgs is constructed. Each list owns its adder on the line
# below it. A list with no adder is not an extension point -- inline it into
# the field's Arg(choices=...) instead of hoisting it here.
# --------------------------------------------------------------------------

# --- Model loading and quantization ---

add_load_format_choices = LOAD_FORMAT_CHOICES.extend
# NOTE: LoadFormat.IPC_CACHE intentionally has no public --load-format choice.
# It is an internal dispatch format set automatically by ModelRunner when the
# weight cache is enabled (weight_cache_mode != "off"). Exposing it as a CLI
# choice let users create contradictory combos (see _handle_load_format).

add_quantization_method_choices = QUANTIZATION_CHOICES.extend
add_online_quantization_method_choices = ONLINE_QUANTIZATION_CHOICES.extend

# Use register_kv_cache_dtype, which also records the value's storage dtype.
add_kv_cache_dtype_choices = KV_CACHE_DTYPE_CHOICES.extend

# --- Attention backends ---

add_attention_backend_choices = ATTENTION_BACKEND_CHOICES.extend

add_draft_attention_backend_choices = DRAFT_ATTENTION_BACKEND_CHOICES.extend

# Attention backends whose kernels read the chunked prefix-cache layout.
# Out-of-tree platforms may extend this list (via
# add_chunked_prefix_cache_attention_backend) before ServerArgs construction;
# the chunked-prefix gate is evaluated during resolution.
CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS = [
    "flashinfer",
    "fa3",
    "fa4",
    "flashmla",
    "cutedsl_mla",
    "trtllm_mla",
    "mlu",
]
add_chunked_prefix_cache_attention_backend = (
    CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS.append
)

add_deterministic_attention_backend_choices = (
    DETERMINISTIC_ATTENTION_BACKEND_CHOICES.extend
)

RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND = ["ascend", "fa3", "fa4", "triton"]
add_radix_supported_deterministic_attention_backend_choices = (
    RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND.extend
)

# --- Context parallelism ---

CP_STRATEGY_CHOICES = ["zigzag", "interleave"]
CP_KV_LAYOUT_CHOICES: list[str] = []
add_cp_kv_layout_choices = CP_KV_LAYOUT_CHOICES.extend

# --- Transport ---

add_disagg_transfer_backend_choices = DISAGG_TRANSFER_BACKEND_CHOICES.extend

# --- Sampling and grammar ---

add_grammar_backend_choices = GRAMMAR_BACKEND_CHOICES.extend


# --- MoE and GEMM runners ---

add_moe_runner_backend_choices = MOE_RUNNER_BACKEND_CHOICES.extend

add_mxfp8_moe_runner_backend_choices = MXFP8_MOE_RUNNER_BACKEND_CHOICES.extend

add_fp8_gemm_runner_backend_choices = FP8_GEMM_RUNNER_BACKEND_CHOICES.extend

add_fp4_gemm_runner_backend_choices = FP4_GEMM_RUNNER_BACKEND_CHOICES.extend

# --- Cache and scheduling policy ---

add_radix_eviction_policy_choices = RADIX_EVICTION_POLICY_CHOICES.extend

# --- Reinforcement learning ---

add_rl_on_policy_target_choices = RL_ON_POLICY_TARGET_CHOICES.extend

# --- Linear attention ---

add_linear_attn_kernel_backend_choices = LINEAR_ATTN_KERNEL_BACKEND_CHOICES.extend

# --------------------------------------------------------------------------
# Add new extension points at the end of the matching group above. A new
# choice list is inlined into its field by default; hoisting one here makes
# it public API for out-of-tree code and is a deliberate decision.
# --------------------------------------------------------------------------
