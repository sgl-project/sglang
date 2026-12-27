from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.quantization.dsa_quant_k_cache import fp8_ds_mla_row_width
from sglang.srt.configs.model_config import (
    ModelConfig,
    dsa_layer_reads_shared_kv,
    is_deepseek_dsa,
    is_deepseek_v4,
    is_kimi_k31,
    is_q8_raw_fp8_nope_layout,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.device import is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

_is_hip = is_hip()
_is_npu = is_npu()


@dataclass
class MemoryPoolConfig:
    """Resolved memory pool config, shared between target and draft workers."""

    max_total_num_tokens: int
    max_running_requests: Optional[int] = None
    full_max_total_num_tokens: Optional[int] = None
    swa_max_total_num_tokens: Optional[int] = None
    unified_memory_pool_bytes: Optional[int] = None

    # DSV4 compressed-attention pool sizes (target only; draft workers leave at 0).
    c4_max_total_num_tokens: int = 0
    c128_max_total_num_tokens: int = 0
    c4_state_pool_size: int = 0
    c128_state_pool_size: int = 0

    mem_fraction_static: Optional[float] = None

    # Unified pool only: the profiled byte budget the buffer is sized from,
    # instead of re-summing token counts; None when a user token cap is the budget.
    unified_total_bytes: Optional[int] = None

    # The target priced a compact DFLASH draft pool per sliding-window token: the
    # draft pool holds swa_max_total_num_tokens rows indexed by the target's SWA ids.
    dflash_draft_follows_swa: bool = False
    # Live owner-token ceiling (user or PP), distinct from the arena's share.
    # None allows token KV to borrow unused state/window capacity.
    unified_full_cap_tokens: Optional[int] = None

    def __post_init__(self):
        if self.max_total_num_tokens <= 0:
            msg = "Not enough memory. Please try to increase --mem-fraction-static."
            if self.mem_fraction_static is not None:
                msg += f" Current value: mem_fraction_static={self.mem_fraction_static}"
            raise RuntimeError(msg)


def _should_elide_dsa_index_k(
    *, is_draft_worker: bool, kv_cache_dtype: torch.dtype | None = None
) -> bool:
    """Shared-topk layers get a 0-row index-K buffer; HiCache, PD and the direct linker skip them."""
    memory_config = get_memory()
    # Both PD peers use the same owners even when only decode enables offload.
    if _is_npu and (disagg := get_disagg()).disaggregation_mode != "null":
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        parallel = get_parallel()
        # Mooncake pairs each stage's packed KV, index keys and scales by global layer ID.
        if parallel.pp_size != 1 and not (
            disagg.disaggregation_mode == "prefill"
            and disagg.disaggregation_transfer_backend == "mooncake"
        ):
            return False
        if not (
            kv_cache_dtype == torch.float8_e4m3fn
            and is_npu_arch35()
            and parallel.attn_dcp_size == 1
        ):
            return False
    # The NPU HiCache host pool has no compact index-K layout.
    if _is_npu and memory_config.enable_hierarchical_cache:
        return False
    if is_draft_worker:
        return False
    # Mooncake PP lookup expects every stage to expose the same pools. A stage
    # containing only shared top-k layers would have no indexer entry.
    if (
        memory_config.enable_unified_cache_external_linker
        and get_parallel().pp_size > 1
    ):
        return False
    # Packed draft index-K expects dense target layers 0..n-1.
    return (
        not (
            memory_config.enable_hisparse
            or memory_config.enable_unified_cache_external_linker
        )
        or get_spec().speculative_algorithm is None
    )


def _should_elide_dsa_shared_kv(*, is_draft_worker: bool) -> bool:
    # HiSparse, unified-key HiCache, and the direct external linker copy every
    # latent layer, so they keep the consumers' latent buffers even where index
    # keys are elided.
    memory_config = get_memory()
    disagg = get_disagg()
    return (
        _should_elide_dsa_index_k(is_draft_worker=is_draft_worker)
        and not memory_config.enable_hisparse
        and memory_config.hicache_storage_key_scheme != "unified"
        and not memory_config.enable_unified_cache_external_linker
        and (
            disagg.disaggregation_mode == "null"
            or disagg.disaggregation_transfer_backend in ("mooncake", "nixl", "fake")
        )
    )


def selects_dsa_kv_pool(kvc: KVCacheConfigurator) -> bool:
    hf_config = kvc.model_config.hf_config
    return bool(
        kvc.use_mla_backend
        and is_deepseek_dsa(hf_config)
        and not is_deepseek_v4(hf_config)
        and not kvc.is_hybrid_swa
        and not kvc.mambaish_config
        and get_exec().kernel.attention_backend != "ascend"
    )


def dsa_shared_kv_layer_flags(kvc: KVCacheConfigurator) -> Optional[list[bool]]:
    """Return None when no local latent buffer can be elided.
    Share this allocation decision with sizing so both count the same layers."""
    from sglang.srt.layers.cp.utils import get_glm_dsa_cp_layer_shard_info

    hf_config = kvc.model_config.hf_config
    if (
        not _should_elide_dsa_shared_kv(is_draft_worker=kvc.is_draft_worker)
        or not selects_dsa_kv_pool(kvc)
        or get_glm_dsa_cp_layer_shard_info(kvc)[0] is not None
    ):
        return None
    flags = [
        dsa_layer_reads_shared_kv(hf_config, layer_id)
        for layer_id in range(kvc.layer_info.start_layer, kvc.layer_info.end_layer)
    ]
    return flags if any(flags) else None


def _draft_quant_config(draft_model_config: ModelConfig):
    """The quant config the draft model keeps once built, which its `auto` KV
    cache dtype resolves from; read before the draft loads."""
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader.loader import built_quant_config

    load_config = LoadConfig(
        download_dir=get_model().download_dir,
        model_loader_extra_config=get_model().model_loader_extra_config,
    )
    return built_quant_config(draft_model_config, load_config)


def calculate_mla_kv_cache_dim(
    *, model_config: ModelConfig, kv_cache_dtype: torch.dtype
) -> int:
    is_dsa_model = is_deepseek_dsa(model_config.hf_config)
    kv_lora_rank = model_config.kv_lora_rank
    qk_rope_head_dim = model_config.qk_rope_head_dim
    kv_cache_dim = kv_lora_rank + qk_rope_head_dim  # default mla kv cache dim

    # For non-DSA models, MLA kv cache dim is simply kv_lora_rank + qk_rope_head_dim
    if not is_dsa_model:
        return kv_cache_dim

    # TRTLLM and Prims-TS use the raw MLA KV layout. In disaggregated serving
    # only the backend for the local role determines the local pool layout; the
    # inactive role may legitimately have a different default backend.
    from sglang.srt.layers.attention.dsa_backend import uses_raw_fp8_dsa_kv_layout

    disaggregation_mode = get_disagg().disaggregation_mode
    if disaggregation_mode == "decode":
        uses_raw_fp8_kv_layout = uses_raw_fp8_dsa_kv_layout(
            get_exec().kernel.dsa_decode_backend
        )
    elif disaggregation_mode == "prefill":
        uses_raw_fp8_kv_layout = uses_raw_fp8_dsa_kv_layout(
            get_exec().kernel.dsa_prefill_backend
        )
    else:
        uses_raw_fp8_kv_layout = uses_raw_fp8_dsa_kv_layout(
            get_exec().kernel.dsa_prefill_backend
        ) or uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend)

    if uses_raw_fp8_kv_layout:
        return kv_cache_dim

    # On HIP, TileLang and AITER DSA kernels consume the raw MLA KV layout:
    # nope(512 fp8) + rope(64 fp8), without extra per-block scales.
    # Kimi-K3.1 keeps the reference scaled layout; its Triton kernels dequantize it.
    if (
        _is_hip
        and not is_kimi_k31(model_config.hf_config)
        and (
            get_exec().kernel.dsa_prefill_backend in ("tilelang", "triton", "aiter")
            or get_exec().kernel.dsa_decode_backend in ("tilelang", "triton", "aiter")
        )
    ):
        return kv_cache_dim

    # CUDA TileLang uses raw FP8 rows without per-block scales. Q8 prefill
    # shares this layout only for 512-dim NoPE latents with TileLang decode.
    if (
        get_exec().kernel.dsa_prefill_backend == "tilelang"
        and get_exec().kernel.dsa_decode_backend == "tilelang"
    ) or is_q8_raw_fp8_nope_layout(
        prefill_backend=get_exec().kernel.dsa_prefill_backend,
        decode_backend=get_exec().kernel.dsa_decode_backend,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        return kv_cache_dim

    quant_block_size = DSATokenToKVPool.quant_block_size
    # Calculate override_kv_cache_dim for FP8 storage in backends that use scaled KV layout
    # (excluding TRTLLM and HIP raw-layout kernels).
    # An int8 KV cache is only accepted for DSA on non-arch35 Ascend NPUs,
    # where it is always the packed record.
    if kv_cache_dtype in (torch.float8_e4m3fn, torch.int8):
        assert kv_lora_rank % quant_block_size == 0, (
            f"kv_lora_rank {kv_lora_rank} must be multiple of quant_block_size {quant_block_size}"
        )

        return fp8_ds_mla_row_width(kv_lora_rank, qk_rope_head_dim)

    return kv_cache_dim
