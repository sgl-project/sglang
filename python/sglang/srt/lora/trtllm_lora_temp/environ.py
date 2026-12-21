"""Experimental TRT-LLM LoRA switches.

With ``SGLANG_EXPERIMENTAL_LORA_OPTI`` off, booleans are false and the token
limit reads its default. With it on, Qwen3.5 (FP8) and Kimi (NVFP4) share
the default-on optimizations. Model-specific optimizations are opt-in.
"""

import os

from sglang.srt.environ import envs


def experimental_lora_enabled() -> bool:
    return envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()


_TRUE = {"1", "true", "yes", "on"}


class _GatedField:
    def __set_name__(self, owner, name: str):
        self._name = name


class _GatedBool(_GatedField):
    def __init__(self, default: bool):
        self._default = default

    def get(self) -> bool:
        if not experimental_lora_enabled():
            return False
        raw = os.environ.get(self._name)
        if raw is None:
            return self._default
        return raw.strip().lower() in _TRUE


class _GatedInt(_GatedField):
    def __init__(self, default: int):
        self._default = default

    def get(self) -> int:
        # Only consulted on the experimental path; return the default otherwise.
        if not experimental_lora_enabled():
            return self._default
        raw = os.environ.get(self._name)
        return int(raw) if raw is not None else self._default


class _LoraEnvs:
    # ---- common (qwen3.5 ∩ kimi): default True when experimental is on ----
    SGLANG_ENABLE_LORA_SHRINK_SPLIT_K = _GatedBool(True)
    SGLANG_OPT_LORA_FUSED_MERGED_ALIGN = _GatedBool(True)
    SGLANG_OPT_LORA_FUSED_TOPK_PACK = _GatedBool(True)
    SGLANG_OPT_LORA_QKV_B_STORE = _GatedBool(True)
    # F1-①: prefill routing reuse — unify the A (shrink) stage's routing BLOCK_SIZE_M with
    # the B stage's at prefill (>=512 tokens) so the per-layer routing_cache key matches
    # across stages and the Triton align/sort runs once per layer-forward instead of once
    # per stage (4x at prefill). Dtype-agnostic (the chain is shared by fp8/nvfp4/bf16).
    # Decode (<512) keeps the opt1 fused merged-align path and its tuned shrink block.
    SGLANG_OPT_LORA_PREFILL_ROUTING_REUSE = _GatedBool(True)

    # ---- non-shared: default False, set explicitly in the launch env ----
    # kimi (NVFP4):
    SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN = _GatedBool(False)
    # qwen3.5 (FP8):
    SGLANG_OPT_LORA_OVERLAP_MAIN_ALLOC = _GatedBool(False)
    SGLANG_OPT_LORA_SHARED_ADD_OVERLAP = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS_A = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS_B = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS_GATE_UP = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS_QKV = _GatedBool(False)
    SGLANG_OPT_LORA_CUBLAS_KV_B = _GatedBool(False)
    # diagnostics / tuning:
    SGLANG_OPT_LORA_SHRINK_TUNE = _GatedBool(False)

    # Kimi NVFP4 permute and quantization fusion.
    SGLANG_OPT_FUSED_PERMUTE_QUANT = _GatedBool(False)

    # ---- integer knob ----
    # decode two-stream token ceiling (consulted only on the experimental path).
    SGLANG_TWO_STREAM_MAX_TOKENS = _GatedInt(256)


lora_envs = _LoraEnvs()

# ---------------------------------------------------------------------------
# C++-getenv-only flags (read via getenv in jit_kernel .cu launchers, NOT in Python).
# Set them in the launch env on the model that needs them; default off:
#   SGLANG_OPT_FUSED_MOE_ACTIVATION_QUANT_FUSE (kimi NVFP4 act+down-quant fuse)
#   SGLANG_OPT_FUSED_MOE_ACTIVATION_VEC      (kimi NVFP4 vectorized activation)
# ---------------------------------------------------------------------------
