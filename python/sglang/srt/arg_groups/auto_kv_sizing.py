# SPDX-License-Identifier: Apache-2.0
"""Whether to size the KV cache automatically after CUDA graph capture.

When ``--mem-fraction-static`` is not set, SGLang can reserve the KV pool as a
CUDA VMM range, capture CUDA graphs, measure the worst-shape transient, and
back the pool from the memory that is actually left ("post-capture KV
sizing"). A wrong decision here fails as an out-of-memory error while serving,
so the feature is enabled only for an explicit, validated allowlist of
platforms, parallel layouts, model architectures and speculative algorithms,
on top of the hard capability conditions the pools and graphs need. Widen the
allowlist by validation (KV-saturating load without OOM, unchanged accuracy),
not by default.

``SGLANG_ENABLE_POST_CAPTURE_KV_SIZING``:
- unset: the allowlist and the capability conditions decide;
- ``0``: always off;
- ``1``: also enabled outside the allowlist, with a warning, to validate new
  configurations; the capability conditions still apply.

An explicit ``--mem-fraction-static`` always keeps the fraction-based sizing.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import msgspec

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import caller_supplied, max_prefill_buffer_tokens
from sglang.srt.configs.model_config import (
    is_minimax_sparse,
    uses_compressed_kv_attention,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

_BREAKABLE_PREFILL_HINT = (
    "; pass --cuda-graph-backend-prefill breakable to capture prefill graphs"
)

# Architectures validated on the final code. Each entry states its evidence:
# KV-saturating load (random 32K in / 2K out, 400 requests, concurrency 300)
# without OOM and unchanged GSM8K, plus any prerequisite.
VALIDATED_ARCHITECTURES: dict[str, str] = {
    "GptOssForCausalLM": (
        "gpt-oss-120b, 1x B300 TP1: KV tokens +12.4%, 400/400, GSM8K "
        "0.885 = 0.885; with EAGLE3 also a 2000-request 1K/512 load"
    ),
    "Qwen3NextForCausalLM": (
        "Qwen3-Next-80B-A3B, 1x B300 TP1: KV tokens +30.2%, 400/400, GSM8K "
        "0.950 = 0.950; with MTP also a 2000-request 1K/512 load"
    ),
    "GlmMoeDsaForCausalLM": (
        "GLM-5.3 FP8, 4x B300 TP4: KV tokens +16.4%, 400/400 and 20/20 "
        "long-context requests; DSA keeps breakable prefill graphs by default"
    ),
    "KimiK31ForConditionalGeneration": (
        "Kimi-K3.1-Pro, 8x B300 TP8 with DFlash: KV tokens 2.7x, 400/400, "
        "GSM8K 0.990 = 0.990; needs breakable prefill graphs, which the KDA "
        "rule turns off by default"
    ),
    "DeepseekV3ForCausalLM": (
        "DeepSeek-V3, 4x B300 TP4 with breakable prefill graphs: KV tokens "
        "+17.0%, GSM8K 0.970; sm100 trtllm_mla turns prefill graphs off by "
        "default, which keeps the fraction-based sizing (400/400)"
    ),
    # Muse Spark is not listed: its post-capture runs predate the final code
    # (measured on an earlier base with a 1 GiB margin) and wait for a rerun.
}

# Speculative algorithms validated with post-capture sizing: EAGLE covers
# NEXTN/MTP (Qwen3-Next), EAGLE3 (gpt-oss), DFLASH (Kimi-K3.1).
VALIDATED_SPECULATIVE_ALGORITHMS = frozenset(
    {
        SpeculativeAlgorithm.NONE,
        SpeculativeAlgorithm.EAGLE,
        SpeculativeAlgorithm.EAGLE3,
        SpeculativeAlgorithm.DFLASH,
    }
)


class AutoKVSizingDecision(msgspec.Struct, frozen=True):
    active: bool
    reason: str
    # Enabled by SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1 despite an allowlist miss.
    outside_allowlist: bool = False


class AutoKVSizingInputs(msgspec.Struct, frozen=True, kw_only=True):
    """Everything the decision reads, gathered from the resolved server args."""

    caller_set_mem_fraction: bool
    env_switch: Optional[bool]
    is_cuda: bool
    is_datacenter_blackwell: bool
    tp_size: int
    ep_size: int
    pp_size: int
    attn_dp_size: int
    dcp_size: int
    nnodes: int
    disaggregation_mode: str
    enable_unified_memory: bool
    architectures: tuple[str, ...]
    speculative_algorithm: Any
    enable_kv_cache_sharding: bool
    enable_memory_saver: bool
    prefill_only_disable_kv_cache: bool
    mla_enabled: bool
    enable_hisparse: bool
    enable_dsa_cache_layer_split: bool
    kv_cache_dtype: str
    mooncake_custom_mem_pool: bool
    disaggregation_transfer_backend: str
    mooncake_protocol: str
    compressed_kv_or_minimax_sparse: bool
    decode_graph_backend: Any
    prefill_graph_backend: Any
    prefill_graph_max_tokens: int
    chunked_prefill_size: int
    max_prefill_buffer_tokens: int


def _inputs_from(server_args: Any) -> AutoKVSizingInputs:
    cfg = resolving_view(server_args)
    platform = get_platform()
    hf_config = model_config_of(server_args).hf_config
    graphs = cfg.cuda_graph_config
    env = envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING
    return AutoKVSizingInputs(
        caller_set_mem_fraction=caller_supplied(server_args, "mem_fraction_static"),
        env_switch=env.get() if env.is_set() else None,
        is_cuda=cfg.device == "cuda" and platform.is_cuda,
        is_datacenter_blackwell=platform.is_sm100,
        tp_size=cfg.tp_size,
        ep_size=cfg.ep_size,
        pp_size=cfg.pp_size,
        attn_dp_size=cfg.attn_dp_size,
        dcp_size=cfg.dcp_size,
        nnodes=cfg.nnodes,
        disaggregation_mode=cfg.disaggregation_mode,
        enable_unified_memory=cfg.enable_unified_memory,
        architectures=tuple(hf_config.architectures or ()),
        speculative_algorithm=SpeculativeAlgorithm.from_string(
            cfg.speculative_algorithm
        ),
        enable_kv_cache_sharding=cfg.enable_kv_cache_sharding,
        enable_memory_saver=cfg.enable_memory_saver,
        prefill_only_disable_kv_cache=cfg.prefill_only_disable_kv_cache,
        mla_enabled=use_mla_backend(server_args),
        enable_hisparse=cfg.enable_hisparse,
        enable_dsa_cache_layer_split=cfg.enable_dsa_cache_layer_split,
        kv_cache_dtype=cfg.kv_cache_dtype,
        mooncake_custom_mem_pool=envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get() is not None,
        disaggregation_transfer_backend=cfg.disaggregation_transfer_backend,
        mooncake_protocol=envs.MOONCAKE_PROTOCOL.get().lower(),
        compressed_kv_or_minimax_sparse=uses_compressed_kv_attention(hf_config)
        or is_minimax_sparse(hf_config),
        decode_graph_backend=graphs.decode.backend,
        prefill_graph_backend=graphs.prefill.backend,
        prefill_graph_max_tokens=max(graphs.prefill.bs or (0,)),
        chunked_prefill_size=cfg.chunked_prefill_size,
        max_prefill_buffer_tokens=max_prefill_buffer_tokens(server_args),
    )


def _allowlist_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    """The first validated-allowlist condition the config misses, if any."""
    if not inputs.is_datacenter_blackwell:
        return "the GPU is not a datacenter Blackwell (SM 10.x)"
    if inputs.attn_dp_size != 1:
        return "DP attention is not validated"
    if inputs.pp_size != 1:
        return "pipeline parallelism is not validated"
    if inputs.dcp_size != 1:
        return "decode context parallelism is not validated"
    if inputs.ep_size not in (1, inputs.tp_size):
        return "expert parallelism different from TP is not validated"
    if inputs.disaggregation_mode != "null":
        return "PD disaggregation is not validated"
    if inputs.nnodes != 1:
        return "multi-node serving is not validated"
    if inputs.enable_unified_memory:
        return "unified memory is not validated"
    validated = [a for a in inputs.architectures if a in VALIDATED_ARCHITECTURES]
    if not validated:
        return f"architecture {'/'.join(inputs.architectures) or '?'} is not validated"
    if inputs.speculative_algorithm not in VALIDATED_SPECULATIVE_ALGORITHMS:
        return f"speculative algorithm {inputs.speculative_algorithm} is not validated"
    return None


def _static_capability_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    """Hard limits of the pools and transports, independent of CUDA graphs."""
    if not inputs.is_cuda:
        return "post-capture sizing needs CUDA VMM"
    # Logical-page sharding always runs prefill eagerly.
    if inputs.enable_kv_cache_sharding:
        return "KV cache sharding runs prefill eagerly"
    if inputs.enable_memory_saver:
        return "the memory saver owns the KV allocation"
    if inputs.prefill_only_disable_kv_cache:
        return "the KV cache is disabled for prefill-only serving"
    if inputs.dcp_size != 1 and not inputs.enable_unified_memory:
        return "decode context parallelism needs the unified memory pool"
    # These MLA layouts still allocate their buffers eagerly.
    if (
        inputs.mla_enabled
        and not inputs.enable_unified_memory
        and (
            inputs.enable_hisparse
            or inputs.enable_dsa_cache_layer_split
            or inputs.kv_cache_dtype in ("nvfp4", "fp4_mx_block16")
        )
    ):
        return "this MLA cache layout allocates eagerly"
    # NIXL registers each unified arena as one region; post-capture VMM backing
    # can span multiple CUDA allocations.
    if (
        inputs.enable_unified_memory
        and inputs.disaggregation_mode != "null"
        and inputs.disaggregation_transfer_backend == "nixl"
    ):
        return "NIXL cannot register a unified arena backed after capture"
    if inputs.mooncake_custom_mem_pool:
        return "the Mooncake custom memory pool cannot register VMM memory"
    # Mooncake over EFA cannot register the CUDA VMM allocation.
    if (
        inputs.disaggregation_transfer_backend == "mooncake"
        and inputs.mooncake_protocol == "efa"
    ):
        return "Mooncake over EFA cannot register VMM memory"
    if inputs.compressed_kv_or_minimax_sparse:
        return "compressed-KV and MiniMax sparse pools allocate eagerly"
    return None


def _graph_coverage_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    """Post-capture sizing keeps no eager activation reserve: every decode and
    prefill shape must replay a captured graph."""
    hint = (
        _BREAKABLE_PREFILL_HINT
        if any(a in VALIDATED_ARCHITECTURES for a in inputs.architectures)
        else ""
    )
    if inputs.decode_graph_backend == Backend.DISABLED:
        return "decode CUDA graphs are disabled"
    if inputs.prefill_graph_backend == Backend.DISABLED:
        return "prefill CUDA graphs are disabled" + hint
    if inputs.chunked_prefill_size <= 0:
        return "chunked prefill is disabled"
    if inputs.max_prefill_buffer_tokens > inputs.prefill_graph_max_tokens:
        return (
            f"the largest prefill graph ({inputs.prefill_graph_max_tokens} "
            f"tokens) does not cover a {inputs.max_prefill_buffer_tokens}-token "
            "prefill"
        )
    return None


def _decide(inputs: AutoKVSizingInputs, *, check_graphs: bool) -> AutoKVSizingDecision:
    if inputs.caller_set_mem_fraction:
        return AutoKVSizingDecision(False, "--mem-fraction-static is set")
    if inputs.env_switch is False:
        return AutoKVSizingDecision(
            False, "disabled by SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0"
        )
    allowlist_miss = _allowlist_miss(inputs)
    if allowlist_miss is not None and inputs.env_switch is not True:
        return AutoKVSizingDecision(False, allowlist_miss)
    miss = _static_capability_miss(inputs)
    if miss is None and check_graphs:
        miss = _graph_coverage_miss(inputs)
    if miss is not None:
        return AutoKVSizingDecision(False, miss)
    if allowlist_miss is not None:
        return AutoKVSizingDecision(
            True,
            f"outside the validated allowlist ({allowlist_miss}), enabled by "
            "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1",
            outside_allowlist=True,
        )
    architecture = next(a for a in inputs.architectures if a in VALIDATED_ARCHITECTURES)
    return AutoKVSizingDecision(True, f"validated: {architecture}, TP{inputs.tp_size}")


def auto_kv_sizing_candidate(server_args: Any) -> AutoKVSizingDecision:
    """The decision without the CUDA graph coverage check.

    Graph defaults are chosen before the final decision (which needs them):
    a candidate config captures prefill graphs up to the chunked prefill size.
    """
    return _decide(_inputs_from(server_args), check_graphs=False)


def decide_auto_kv_sizing(server_args: Any) -> AutoKVSizingDecision:
    """Decide once, after every hook that changes the inputs has run."""
    return _decide(_inputs_from(server_args), check_graphs=True)


def record_auto_kv_sizing(server_args: Any, decision: AutoKVSizingDecision) -> None:
    """Store the launch's decision and report it once."""
    server_args._auto_kv_sizing_decision = decision
    if decision.outside_allowlist:
        logger.warning("Auto KV sizing on: %s", decision.reason)
    elif decision.active:
        logger.info("Auto KV sizing on: %s", decision.reason)
    else:
        logger.info(
            "Auto KV sizing off: %s; using the fraction-based KV sizing",
            decision.reason,
        )


def recorded_auto_kv_sizing(server_args: Any) -> AutoKVSizingDecision:
    """The decision mem_fraction_static was derived from.

    Fails loudly when the inputs no longer give the same answer: the fraction
    would then reserve memory for the wrong sizing path."""
    recorded = server_args._auto_kv_sizing_decision
    current = decide_auto_kv_sizing(server_args)
    if recorded.active != current.active:
        raise RuntimeError(
            "Auto KV sizing decision changed after mem_fraction_static was "
            f"derived from it (decided {recorded.active}: {recorded.reason}; "
            f"now {current.active}: {current.reason}); a hook after "
            "handle_mem_fraction_static changed its inputs."
        )
    return recorded
