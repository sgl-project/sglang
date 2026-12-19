"""KDA under --enable-deterministic-inference: when FlashInfer's batch-invariant class serves it, and why not."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_batch_invariant import (
    KDA_BATCH_INVARIANT_CHUNK,
    FlashInferKDABatchInvariantKernel,
    kda_batch_invariant_class_missing_reason,
    kda_batch_invariant_heads_supported,
    kda_batch_invariant_unsupported_reason,
)
from sglang.srt.layers.attention.linear.selection import (
    LinearAttnFamily,
    LinearAttnLaunch,
    LinearAttnModelFacts,
    linear_attn_model_facts,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
    mamba_cache_chunk_size,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def kda_batch_invariant_unserved_feature(
    *,
    speculative_algorithm: Optional[str],
    enable_linear_replayssm: bool,
    enable_int8_mamba_checkpoint: bool,
    enable_unified_memory: bool,
    disaggregation_mode: str,
    enable_hierarchical_cache: bool,
    external_prefix_cache: bool,
    dcp_enabled: bool,
    attn_dp_enabled: bool,
    enable_mixed_chunk: bool,
    enable_two_batch_overlap: bool,
    enable_nvidia_megakernel: bool,
    enable_streaming_session: bool,
    full_prefill_cuda_graph: bool,
    cuda_graph_persistence: bool,
    radix_cache_enabled: bool,
    enable_mamba_extra_buffer: bool,
    enable_mamba_extra_buffer_lazy: bool,
    mamba_track_interval: int,
    cache_chunk_size: int,
    state_chunk_size: int,
) -> Optional[str]:
    """The feature that keeps the batch-invariant class from serving this
    configuration, or None.

    The kernel keeps a slot's state at its last 16-token boundary and the open
    chunk beside the pool, so every feature that reads, moves or rewrites a
    slot's state at another position, or without that side state, is outside it.
    """
    if speculative_algorithm is not None:
        return "speculative decoding (verify rolls the state back per draft token)"
    if enable_linear_replayssm:
        return "--enable-linear-replayssm / --enable-linear-replayssm-spec"
    if enable_int8_mamba_checkpoint:
        return "--enable-int8-mamba-checkpoint (checkpoints are quantized)"
    if enable_unified_memory:
        return "--enable-unified-memory (the state pool is a strided arena view)"
    if disaggregation_mode != "null":
        return "PD disaggregation (the hand-off transfers the state mid-chunk)"
    if enable_hierarchical_cache:
        return "--enable-hierarchical-cache (host copies drop the open chunk)"
    if external_prefix_cache:
        return (
            "--enable-lmcache / --radix-cache-backend (a state loaded into a "
            "slot comes without the open chunk)"
        )
    if dcp_enabled:
        return "decode context parallel (not validated)"
    if attn_dp_enabled:
        return "DP attention (padded rows are not validated)"
    if enable_mixed_chunk:
        return "--enable-mixed-chunk (decode tokens ride in an extend batch)"
    if enable_two_batch_overlap:
        return "--enable-two-batch-overlap"
    if enable_nvidia_megakernel:
        return "--enable-nvidia-megakernel (it runs its own KDA decode on the state)"
    if enable_streaming_session:
        return "--enable-streaming-session (a turn resumes the slot inside a chunk)"
    if full_prefill_cuda_graph:
        return "full prefill CUDA graphs (the prefill plans on the host)"
    if cuda_graph_persistence:
        return (
            "--cuda-graph-persistence (captured nodes point at FlashInfer's "
            "buffers outside the archived layout)"
        )
    if state_chunk_size <= 0 or state_chunk_size % KDA_BATCH_INVARIANT_CHUNK:
        return (
            f"a mamba chunk size of {state_chunk_size}, which must be a multiple "
            f"of {KDA_BATCH_INVARIANT_CHUNK}"
        )
    if radix_cache_enabled:
        if not enable_mamba_extra_buffer:
            return (
                "--mamba-radix-cache-strategy no_buffer, which caches a slot at "
                "any token; use extra_buffer or --disable-radix-cache"
            )
        if enable_mamba_extra_buffer_lazy:
            return "--mamba-radix-cache-strategy extra_buffer_lazy (not validated)"
        for name, value in (
            ("--mamba-track-interval", mamba_track_interval),
            ("the mamba cache chunk size", cache_chunk_size),
        ):
            if value % KDA_BATCH_INVARIANT_CHUNK:
                return f"{name}={value}, which must be a multiple of {KDA_BATCH_INVARIANT_CHUNK}"
    return None


def _kda_facts(model_config: ModelConfig) -> Optional[LinearAttnModelFacts]:
    """The facts of a KDA model that takes its kernels from the launch flags."""
    facts = linear_attn_model_facts(model_config, state_dtype_of=lambda: None)
    if facts is None or facts.family is not LinearAttnFamily.KDA:
        return None
    return facts


def kda_batch_invariant_requested(model_config: ModelConfig) -> bool:
    """Whether this launch asks for the class: deterministic inference on a KDA
    model, the linear-attention kernels left at their defaults, and FlashInfer's
    batch-invariant kernels not switched off."""
    launch = LinearAttnLaunch.from_published()
    return bool(
        launch.deterministic_inference
        and launch.backend == "triton"
        and launch.decode_backend is None
        and launch.prefill_backend is None
        and envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get()
        and _kda_facts(model_config) is not None
    )


def kda_batch_invariant_fallback_reason(
    *,
    model_config: ModelConfig,
    num_heads: int,
    head_v_dim: int,
    head_k_dim: int,
    state_dtype: torch.dtype,
    state_chunk_size: int,
    enable_unified_memory: bool,
) -> Optional[str]:
    """Why a launch that asks for the class keeps the Triton KDA kernels, or
    None when the class serves it."""
    mamba = get_exec().mamba
    launch = LinearAttnLaunch.from_published()
    memory = get_memory()
    feature = kda_batch_invariant_unserved_feature(
        speculative_algorithm=get_spec().speculative_algorithm,
        enable_linear_replayssm=mamba.enable_linear_replayssm
        or mamba.enable_linear_replayssm_spec,
        enable_int8_mamba_checkpoint=mamba.enable_int8_mamba_checkpoint,
        enable_unified_memory=enable_unified_memory,
        disaggregation_mode=get_disagg().disaggregation_mode,
        enable_hierarchical_cache=memory.enable_hierarchical_cache,
        external_prefix_cache=memory.enable_lmcache
        or memory.radix_cache_backend is not None,
        dcp_enabled=get_parallel().dcp_enabled,
        attn_dp_enabled=get_parallel().attn_dp_enabled,
        enable_mixed_chunk=get_schedule().enable_mixed_chunk,
        enable_two_batch_overlap=launch.two_batch_overlap,
        enable_nvidia_megakernel=get_exec().kernel.enable_nvidia_megakernel,
        enable_streaming_session=get_serving().enable_streaming_session,
        full_prefill_cuda_graph=launch.full_prefill_cuda_graph,
        cuda_graph_persistence=get_exec().graph.cuda_graph_persistence is not None,
        radix_cache_enabled=not memory.disable_radix_cache,
        enable_mamba_extra_buffer=mamba.enable_mamba_extra_buffer,
        enable_mamba_extra_buffer_lazy=mamba.enable_mamba_extra_buffer_lazy,
        mamba_track_interval=mamba.mamba_track_interval,
        cache_chunk_size=mamba_cache_chunk_size(),
        state_chunk_size=state_chunk_size,
    )
    if feature is not None:
        return feature
    facts = _kda_facts(model_config)
    model = kda_batch_invariant_unsupported_reason(
        # KDA models keep equal key and value head counts.
        num_k_heads=num_heads,
        num_v_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        lower_bound=None if facts is None else facts.kda_gate_lower_bound,
        state_dtype=state_dtype,
        activation_dtype=model_config.dtype,
    )
    if model is not None:
        return model
    # Probed last: it imports FlashInfer.
    missing = kda_batch_invariant_class_missing_reason()
    if missing is not None:
        return missing
    if not kda_batch_invariant_heads_supported(num_heads):
        return f"{num_heads} KDA heads per rank, which the class does not carry"
    return None


def kda_batch_invariant_serves(
    *,
    model_config: ModelConfig,
    num_heads: int,
    head_v_dim: int,
    head_k_dim: int,
    state_dtype: torch.dtype,
    state_chunk_size: int,
    enable_unified_memory: bool,
) -> bool:
    return (
        kda_batch_invariant_requested(model_config)
        and kda_batch_invariant_fallback_reason(
            model_config=model_config,
            num_heads=num_heads,
            head_v_dim=head_v_dim,
            head_k_dim=head_k_dim,
            state_dtype=state_dtype,
            state_chunk_size=state_chunk_size,
            enable_unified_memory=enable_unified_memory,
        )
        is None
    )


def create_kda_batch_invariant_kernel(
    *,
    model_config: ModelConfig,
    state_chunk_size: int,
    temporal: torch.Tensor,
    pool_layers: list[int],
    enable_unified_memory: bool,
) -> Optional[FlashInferKDABatchInvariantKernel]:
    """The class's kernel with every KDA layer's state pool registered (outside
    any CUDA-graph capture), or None when this launch keeps the Triton kernels."""
    if not kda_batch_invariant_requested(model_config):
        return None
    _, _, num_heads, head_v_dim, head_k_dim = temporal.shape
    reason = kda_batch_invariant_fallback_reason(
        model_config=model_config,
        num_heads=num_heads,
        head_v_dim=head_v_dim,
        head_k_dim=head_k_dim,
        state_dtype=temporal.dtype,
        state_chunk_size=state_chunk_size,
        enable_unified_memory=enable_unified_memory,
    )
    kernel = None
    if reason is None:
        try:
            kernel = FlashInferKDABatchInvariantKernel(
                state_chunk_size=state_chunk_size
            )
            for pool_layer in pool_layers:
                kernel.register_state_pool(temporal[pool_layer])
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            kernel, reason = None, f"this FlashInfer build or state pool ({exc})"
    if kernel is None:
        # Every rank logs its own decision: ranks must agree.
        logger.info(
            "Deterministic KDA keeps the Triton kernels (batch-invariant, but a "
            "decode step does not return its prefill bits): FlashInfer's "
            f"batch-invariant class does not serve {reason}."
        )
        return None
    logger.info(
        "Deterministic KDA: FlashInfer batch-invariant class "
        f"{kernel.fingerprint} serves prefill and decode"
    )
    return kernel
