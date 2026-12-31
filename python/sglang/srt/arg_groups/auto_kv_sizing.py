# SPDX-License-Identifier: Apache-2.0
"""Whether to size the KV cache after CUDA graph capture: a validated allowlist plus hard capability conditions."""

from __future__ import annotations

import logging
from typing import Any, Optional

import msgspec

from sglang.srt.arg_groups.model_override_base import (
    is_decode_only,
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
from sglang.srt.mem_cache.unified_cache.linker_config import requires_fabric_backend
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


class ValidatedModelParallelism(msgspec.Struct, frozen=True):
    """Parallelism dimensions validated for a model architecture beyond TP + EP in (1, TP)."""

    attn_dp: bool = False
    dcp: bool = False
    arbitrary_ep: bool = False


VALIDATED_MODELS: dict[str, ValidatedModelParallelism] = {
    # gpt-oss-120b, B300 TP1: KV +12.4%, GSM8K unchanged
    "GptOssForCausalLM": ValidatedModelParallelism(),
    # Qwen3-Next-80B, B300 TP1 (+ DP attention): KV +30.2%, GSM8K unchanged
    "Qwen3NextForCausalLM": ValidatedModelParallelism(attn_dp=True),
    # GLM-5 FP8, GB300 TP4: KV +6.6% vs the default fraction
    "GlmMoeDsaForCausalLM": ValidatedModelParallelism(),
    # K3.1-Pro + DFlash, B300 TP8 (+ DCP, DP attention, arbitrary EP): KV 2.0x vs mf 0.85
    "KimiK31ForConditionalGeneration": ValidatedModelParallelism(
        attn_dp=True, dcp=True, arbitrary_ep=True
    ),
    # DeepSeek-V3, B300 TP4, breakable prefill graphs: KV +17%
    "DeepseekV3ForCausalLM": ValidatedModelParallelism(),
    # GB300 TP4/EP4 + DFlash2: KV 1.75x vs mf 0.8
    "MuseSparkForConditionalGeneration": ValidatedModelParallelism(),
}

VALIDATED_ARCHITECTURES = frozenset(VALIDATED_MODELS)

VALIDATED_SPECULATIVE_ALGORITHMS = frozenset(
    {
        SpeculativeAlgorithm.NONE,
        SpeculativeAlgorithm.EAGLE,  # also NEXTN/MTP
        SpeculativeAlgorithm.EAGLE3,
        SpeculativeAlgorithm.DFLASH,
    }
)


class AutoKVSizingDecision(msgspec.Struct, frozen=True):
    active: bool
    reason: str
    outside_allowlist: bool = False


class AutoKVSizingInputs(msgspec.Struct, frozen=True, kw_only=True):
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
    decode_only: bool
    enable_unified_memory: bool
    architectures: tuple[str, ...]
    speculative_algorithm: Any
    enable_kv_cache_sharding: bool
    kv_canary: str
    enable_memory_saver: bool
    prefill_only_disable_kv_cache: bool
    mla_enabled: bool
    enable_hisparse: bool
    enable_dsa_cache_layer_split: bool
    kv_cache_dtype: str
    use_fabric_backend: bool
    mooncake_custom_mem_pool: bool
    disaggregation_transfer_backend: str
    mooncake_protocol: str
    compressed_kv_or_minimax_sparse: bool
    max_running_requests: Optional[int]
    decode_graph_backend: Any
    decode_graph_max_bs: int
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
        decode_only=is_decode_only(cfg),
        enable_unified_memory=cfg.enable_unified_memory,
        architectures=tuple(hf_config.architectures or ()),
        speculative_algorithm=SpeculativeAlgorithm.from_string(
            cfg.speculative_algorithm
        ),
        enable_kv_cache_sharding=cfg.enable_kv_cache_sharding,
        kv_canary=cfg.kv_canary,
        enable_memory_saver=cfg.enable_memory_saver,
        prefill_only_disable_kv_cache=cfg.prefill_only_disable_kv_cache,
        mla_enabled=use_mla_backend(server_args),
        enable_hisparse=cfg.enable_hisparse,
        enable_dsa_cache_layer_split=cfg.enable_dsa_cache_layer_split,
        kv_cache_dtype=cfg.kv_cache_dtype,
        use_fabric_backend=requires_fabric_backend(cfg),
        mooncake_custom_mem_pool=envs.SGLANG_CUSTOM_MEM_POOL.get() is not None,
        disaggregation_transfer_backend=cfg.disaggregation_transfer_backend,
        mooncake_protocol=envs.MOONCAKE_PROTOCOL.get().lower(),
        compressed_kv_or_minimax_sparse=uses_compressed_kv_attention(hf_config)
        or is_minimax_sparse(hf_config),
        max_running_requests=cfg.max_running_requests,
        decode_graph_backend=graphs.decode.backend,
        decode_graph_max_bs=graphs.decode.max_bs or 0,
        prefill_graph_backend=graphs.prefill.backend,
        prefill_graph_max_tokens=max(graphs.prefill.bs or (0,)),
        chunked_prefill_size=cfg.chunked_prefill_size,
        max_prefill_buffer_tokens=max_prefill_buffer_tokens(server_args),
    )


def _allowlist_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    if not inputs.is_datacenter_blackwell:
        return "the GPU is not a datacenter Blackwell (SM 10.x)"
    if inputs.pp_size != 1:
        return "pipeline parallelism is not validated"
    if inputs.disaggregation_mode != "null":
        return "PD disaggregation is not validated"
    if inputs.nnodes != 1:
        return "multi-node serving is not validated"
    if inputs.enable_unified_memory:
        return "unified memory is not validated"
    architecture = next(
        (a for a in inputs.architectures if a in VALIDATED_MODELS), None
    )
    if architecture is None:
        return f"architecture {'/'.join(inputs.architectures) or '?'} is not validated"
    allowed = VALIDATED_MODELS[architecture]
    if inputs.attn_dp_size != 1 and not allowed.attn_dp:
        return f"DP attention is not validated for {architecture}"
    if inputs.dcp_size != 1 and not allowed.dcp:
        return f"decode context parallelism is not validated for {architecture}"
    if inputs.ep_size not in (1, inputs.tp_size) and not allowed.arbitrary_ep:
        return (
            f"expert parallelism different from TP is not validated for {architecture}"
        )
    if inputs.speculative_algorithm not in VALIDATED_SPECULATIVE_ALGORITHMS:
        return f"speculative algorithm {inputs.speculative_algorithm} is not validated"
    return None


def _static_capability_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    if not inputs.is_cuda:
        return "post-capture sizing needs CUDA VMM"
    if inputs.use_fabric_backend:
        return "FABRIC-backed KV pools are sized at startup"
    if inputs.enable_kv_cache_sharding:
        return "KV cache sharding runs prefill eagerly"
    # Labels and workspaces share the pre-capture pool budget. Even a
    # forced probe must not run after those fixed allocations are bound.
    if inputs.kv_canary != "none":
        return "KV canary requires pre-capture sizing"
    if inputs.enable_memory_saver:
        return "the memory saver owns the KV allocation"
    if inputs.prefill_only_disable_kv_cache:
        return "the KV cache is disabled for prefill-only serving"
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
    if (
        inputs.enable_unified_memory
        and inputs.disaggregation_mode != "null"
        and inputs.disaggregation_transfer_backend == "nixl"
    ):
        return "NIXL cannot register a unified arena backed after capture"
    if inputs.mooncake_custom_mem_pool:
        return "the Mooncake custom memory pool cannot register VMM memory"
    if (
        inputs.disaggregation_transfer_backend == "mooncake"
        and inputs.mooncake_protocol == "efa"
    ):
        return "Mooncake over EFA cannot register VMM memory"
    if inputs.compressed_kv_or_minimax_sparse:
        return "compressed-KV and MiniMax sparse pools allocate eagerly"
    spec = inputs.speculative_algorithm
    if (
        inputs.disaggregation_mode != "prefill"
        and not spec.is_none()
        and (
            inputs.pp_size > 1
            or inputs.enable_unified_memory
            or (spec.is_uno() and inputs.attn_dp_size > 1)
        )
    ):
        return "the speculative step cannot be measured with PP, unified memory or UNO with DP attention"
    return None


def _graph_coverage_miss(inputs: AutoKVSizingInputs) -> Optional[str]:
    if inputs.disaggregation_mode != "prefill":
        if inputs.decode_graph_backend == Backend.DISABLED:
            return "decode CUDA graphs are disabled"
        if inputs.max_running_requests is not None and (
            inputs.max_running_requests // max(inputs.attn_dp_size, 1)
            > inputs.decode_graph_max_bs
        ):
            return "max_running_requests per rank exceeds the largest decode CUDA graph"
    # A decode server with local prefill runs prefill chunks too, so it
    # needs the same prefill-graph coverage before KV may fill free memory.
    if not inputs.decode_only:
        if inputs.prefill_graph_backend == Backend.DISABLED:
            return "prefill CUDA graphs are disabled; pass --cuda-graph-backend-prefill breakable"
        if inputs.chunked_prefill_size <= 0:
            return "chunked prefill is disabled"
        if inputs.max_prefill_buffer_tokens > inputs.prefill_graph_max_tokens:
            return (
                f"the largest prefill graph ({inputs.prefill_graph_max_tokens} tokens) "
                f"does not cover a {inputs.max_prefill_buffer_tokens}-token prefill"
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
    """The decision before CUDA graph defaults exist, which follow it."""
    return _decide(_inputs_from(server_args), check_graphs=False)


def decide_auto_kv_sizing(server_args: Any) -> AutoKVSizingDecision:
    return _decide(_inputs_from(server_args), check_graphs=True)


def record_auto_kv_sizing(server_args: Any, decision: AutoKVSizingDecision) -> None:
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
    """The recorded decision; raises if a later hook changed its inputs."""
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
