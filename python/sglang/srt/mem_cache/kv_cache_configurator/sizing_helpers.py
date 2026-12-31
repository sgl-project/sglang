from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.quantization.dsa_quant_k_cache import fp8_ds_mla_row_width
from sglang.srt.configs.glm_loop import is_glm_loop_config
from sglang.srt.configs.model_config import (
    ModelConfig,
    dsa_layer_reads_shared_kv,
    is_deepseek_dsa,
    is_deepseek_v4,
    is_kimi_k31,
    is_q8_raw_fp8_nope_layout,
    mla_attention_dcp_size,
    uses_dsa_fp8_cast_on_write,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.device import is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator.configurator import (
        KVCacheConfigurator,
    )

_is_hip = is_hip()
_is_npu = is_npu()


def should_elide_dsa_index_k(
    *,
    is_draft_worker: bool,
    kv_cache_dtype: torch.dtype | None = None,
    kv_cache_dtype_str: str | None = None,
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
            (kv_cache_dtype == torch.float8_e4m3fn or kv_cache_dtype_str == "mxfp4")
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
    ) and not (_is_npu and memory_config.enable_unified_cache_external_linker)


def should_elide_dsa_shared_kv(*, is_draft_worker: bool) -> bool:
    # HiSparse, unified-key HiCache, and the direct external linker copy every
    # latent layer, so they keep the consumers' latent buffers even where index
    # keys are elided.
    memory_config = get_memory()
    disagg = get_disagg()
    return (
        should_elide_dsa_index_k(is_draft_worker=is_draft_worker)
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
        not should_elide_dsa_shared_kv(is_draft_worker=kvc.is_draft_worker)
        or not selects_dsa_kv_pool(kvc)
        or get_glm_dsa_cp_layer_shard_info(kvc)[0] is not None
    ):
        return None
    flags = [
        dsa_layer_reads_shared_kv(hf_config, layer_id)
        for layer_id in range(kvc.layer_info.start_layer, kvc.layer_info.end_layer)
    ]
    return flags if any(flags) else None


def draft_loc_space_scale(*, hf_config, use_mla_backend: bool, dcp_size: int) -> int:
    if envs.SGLANG_GLM_LOOP_DCP.get() and is_glm_loop_config(hf_config):
        # The hybrid allocator already addresses the full global slot space.
        return 1
    execution_width = (
        mla_attention_dcp_size(hf_config, dcp_size=dcp_size, is_nextn=True)
        if use_mla_backend
        else 1
    )
    return dcp_size // execution_width


def calculate_mla_kv_cache_dim(
    *,
    model_config: ModelConfig,
    kv_cache_dtype: torch.dtype,
    kv_cache_dtype_str: str | None = None,
) -> int:
    is_dsa_model = is_deepseek_dsa(model_config.hf_config)
    kv_lora_rank = model_config.kv_lora_rank
    qk_rope_head_dim = model_config.qk_rope_head_dim
    kv_cache_dim = kv_lora_rank + qk_rope_head_dim  # default mla kv cache dim

    # For non-DSA models, MLA kv cache dim is simply kv_lora_rank + qk_rope_head_dim
    if not is_dsa_model:
        return kv_cache_dim

    if _is_npu:
        from sglang.srt.hardware_backend.npu.kv_capability import (
            dsa_kv_cache_dim_override,
        )

        dim = dsa_kv_cache_dim_override(
            kv_cache_dtype_str, kv_lora_rank, qk_rope_head_dim
        )
        if dim is not None:
            return dim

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


def kv_fp8_cast_on_write(hf_config) -> bool:
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    return uses_dsa_fp8_cast_on_write(hf_config) or is_glm_loop_config(hf_config)


def calculate_swa_mla_kv_cache_dim(
    *, model_config: ModelConfig, kv_cache_dtype: torch.dtype
) -> int:
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    row_width = model_config.swa_kv_lora_rank + model_config.swa_qk_rope_head_dim
    if not is_glm_loop_config(model_config.hf_config):
        return row_width
    full_is_packed = calculate_mla_kv_cache_dim(
        model_config=model_config, kv_cache_dtype=kv_cache_dtype
    ) != (model_config.kv_lora_rank + model_config.qk_rope_head_dim)
    if full_is_packed:
        return fp8_ds_mla_row_width(
            model_config.swa_kv_lora_rank, model_config.swa_qk_rope_head_dim
        )
    return row_width
