from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch

from sglang.kernels.ops.quantization.dsa_quant_k_cache import fp8_ds_mla_row_width
from sglang.srt.arg_groups.auto_kv_sizing import recorded_auto_kv_sizing
from sglang.srt.arg_groups.kv_cache_hook import draft_rows_refusal
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.attention_execution import attention_dcp_size
from sglang.srt.configs.deepseek_v4 import COMPRESS_RATIO_NEXTN_LAYER
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.hybrid_arch import (
    hybrid_gdn_config,
    hybrid_kda_config,
    mambaish_config,
)
from sglang.srt.configs.model_config import (
    AttentionArch,
    ModelConfig,
    dsa_layer_reads_shared_kv,
    dsa_layer_skips_topk,
    get_dsa_index_head_dim,
    get_dsa_index_kpool,
    get_dsa_index_kpool_compress,
    get_minimax_sparse_attention_config,
    get_minimax_sparse_disable_value_layer_ids,
    get_minimax_sparse_layer_ids,
    get_unlimited_ocr_v2_sparse_config,
    is_deepseek_dsa,
    is_deepseek_v4,
    is_kimi_k31,
    is_minimax_sparse,
    is_q8_raw_fp8_nope_layout,
    is_unlimited_ocr_v2,
    mla_attention_dcp_size,
    uses_compressed_kv_attention,
    uses_dsa_fp8_cast_on_write,
)
from sglang.srt.configs.model_execution import ModelRole, model_execution_config
from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_state
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    get_kv_cache_quant_method,
    resolve_kv_cache_quant,
)
from sglang.srt.mem_cache.allocation_sizing import (
    get_mamba_tracking_slots,
    get_req_to_token_row_width,
)
from sglang.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
    is_swa_req_ring,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4TokenToKVPool,
    select_dsv4_kv_layout,
)
from sglang.srt.mem_cache.draft_kv_budget import resolve_dflash_draft_cell_size
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.index_pool_ring import (
    hy4_flash_indexpool_ring_spec,
    indexpool_bytes_per_row,
    indexpool_ring_rows,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    HybridReqToTokenPool,
    KVCache,
    MHATokenToKVPool,
    MHATokenToKVPoolMXFP8,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
    MLATokenToKVPoolFP4,
    NoOpMHATokenToKVPool,
    PageMajorMHATokenToKVPool,
    ReqToTokenPool,
    UnlimitedOCRV2KVPool,
    get_minimax_sparse_index_dtype,
    spec_intermediate_bytes_per_req,
)
from sglang.srt.mem_cache.page_interleave import (
    PageShardSpec,
    get_kv_shard_group,
    get_shared_kv_shard_pool,
    make_page_shard_spec,
    page_shard_row_bytes,
)
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveDSATokenToKVPool,
    PageInterleaveKVPoolMixin,
    PageInterleaveMHATokenToKVPool,
    PageInterleaveMLATokenToKVPool,
)
from sglang.srt.mem_cache.platform_kv_cache_dtype import (
    registered_kv_cache_storage_dtype,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.linker_config import requires_fabric_backend
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.platforms import current_platform
from sglang.srt.platforms.interface import KVPoolKind, reject_out_of_tree_path
from sglang.srt.runtime_context import (
    attention_backends,
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_mm,
    get_model,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
    is_pure_pd_decode,
    mamba_cache_chunk_size,
    max_speculative_num_draft_tokens,
    pre_capture_activation_reserve_mb,
)
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_parallel import legacy_draft_attn_tp_size
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.common import get_bool_env_var
from sglang.srt.utils.device import (
    cpu_has_amx_support,
    get_available_gpu_memory,
    get_device_memory_capacity,
    is_float4_e2m1fn_x2,
    is_hip,
    is_npu,
)
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

logger = logging.getLogger(__name__)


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


_is_hip = is_hip()
# Window bands discard older slots; only these backends honor window_left.
_WINDOW_DRAFT_BACKENDS = ("trtllm_mha", "fa4")
# Block-scaled KV dtypes stay on the full band.
_PLAIN_KV_DTYPES = ("auto", "bf16", "bfloat16", "fp8_e4m3", "fp8_e5m2")


def _get_dsv4_compress_state_dtypes() -> tuple[torch.dtype, torch.dtype]:
    dtype_name = envs.SGLANG_DSV4_COMPRESS_STATE_DTYPE.get().strip().lower()
    if dtype_name in ("float32", "fp32"):
        return torch.float32, torch.float32
    if dtype_name in ("bfloat16", "bf16"):
        return torch.bfloat16, torch.bfloat16
    raise ValueError(
        "Unsupported SGLANG_DSV4_COMPRESS_STATE_DTYPE="
        f"{dtype_name!r}. Expected one of: float32, fp32, bfloat16, bf16."
    )


_is_npu = is_npu()

_KV_POOL_BASE_FOR_KIND: dict[str, type] = {
    "mha": MHATokenToKVPool,
    "mla": MLATokenToKVPool,
    "dsa": DSATokenToKVPool,
}


def replayssm_ring_memory_charge(
    per_req_bytes: int,
    *,
    request_scoped: bool,
    max_running_requests: int,
    attn_dp_size: int,
    pre_alloc_rows: int = 0,
) -> tuple[int, int]:
    """Return ``(fixed_bytes, per_slot_bytes)`` for the ReplaySSM ring.

    GDN replay is request scratch. KDA replay stays on every mamba slot unless
    host-only checkpoints are on, in which case the ring follows live requests:
    ``max(1, max_running_requests // attn_dp_size) + pre_alloc_rows + 1`` (the
    pool's padding slot). On PD decode the request-scoped ring is allocated over
    the decode pre-allocation slots too, so ``pre_alloc_rows`` charges them with
    the rest of the ring instead of leaving them out of the budget.
    """
    if request_scoped and per_req_bytes:
        slots = max(1, max_running_requests // attn_dp_size) + pre_alloc_rows + 1
        return per_req_bytes * slots, 0
    return 0, per_req_bytes


def _pd_prefill_skips_mamba_spec_state() -> bool:
    # Prefill never runs TARGET_VERIFY, so the plain hybrid req pool skips the
    # verify-only snapshots; role-switch and unified-memory pools still allocate them.
    disagg = get_disagg()
    return (
        disagg.disaggregation_mode == "prefill"
        and not disagg.enable_pd_role_switch
        and not get_memory().enable_unified_memory
        and not _is_npu
    )


def unified_fp8_for_dsv4_pool(*, is_draft_worker: bool, spec_algorithm) -> bool:
    """Per-pool fp8 layout. DSpark draft writers scatter bf16, so that pool
    stays a bf16 ring; MTP/EAGLE NextN follows the env."""
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_fp8,
    )

    return is_unified_kv_fp8() and not (is_draft_worker and spec_algorithm.is_dspark())


def mm_runtime_reservation_gb(
    *, is_multimodal: bool, mm_feature_transport: Optional[str]
) -> float:
    """Multimodal GPU memory allocated only after the KV pool is sized
    (mm embedding cache + GPU feature-transport pools); reserve it out of
    the KV budget so it doesn't have to fit in the runtime slack."""
    if not is_multimodal:
        return 0.0
    reserved_mb = 0 if is_pure_pd_decode() else envs.SGLANG_VLM_CACHE_SIZE_MB.get()
    if mm_feature_transport in ("cuda_ipc", "cuda_vmm"):
        reserved_mb += envs.SGLANG_MM_FEATURE_CACHE_MB.get()
    if reserved_mb > 0:
        logger.info(
            "Reserving %.2f GB of the KV budget for post-sizing multimodal "
            "allocations (feature-transport pools + embedding cache).",
            reserved_mb / 1024,
        )
    return reserved_mb / 1024


# base ratio of mamba pool size to max_running_requests. Under
# SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK the decode-time skip frees one resident slot
# per running request, so the base drops by 1 (overlap 5->4, lazy 4->3). no_buffer
# stays at effective 3 either way: its binding limit is the prefill->decode peak,
# which the decode-time drop does not shrink.
MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO = 3
MAMBA_CACHE_BASE_RATIO_DROP_ON_SKIP = 1
MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_BUFFER = 1

MIN_DEFAULT_MAX_RUNNING_REQUESTS = 2048


if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
        BudgetPlan,
        SparseKVHBMSizing,
    )
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components.layer_setup import (
        ModelLayerInfo,
    )
    from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
        SpecAuxHiddenStateConfig,
    )
    from sglang.srt.model_executor.pool_configurator import (
        MemoryPoolConfig,
        MemoryPoolConfigurator,
    )


def runner_state(table, allocator, *, table_owns_state: bool) -> Optional[StateStorage]:
    """The recurrent state a runner binds to its KV pool's router. A draft head
    that owns its depth keeps the private state its cloned table holds. A unified
    allocator (it hands out virtual ids) carries its plan's state, None for a
    plan without one, since its request table holds ids only. Otherwise a draft
    shares the state of the static target whose allocator it shares, and a
    static target builds its state with its table."""
    if table_owns_state:
        return table.state
    if allocator is not None and allocator.hands_out_virtual_ids:
        return allocator.state
    if allocator is not None and allocator.state is not None:
        return allocator.state
    return table.state


class KVCacheConfigResult(msgspec.Struct, frozen=True, kw_only=True):
    max_total_num_tokens: int
    max_running_requests: int
    full_max_total_num_tokens: Optional[int]
    swa_max_total_num_tokens: Optional[int]
    req_to_token_pool: ReqToTokenPool
    sampling_params_pool: SamplingParamsPool
    token_to_kv_pool: KVCache
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    memory_pool_config: MemoryPoolConfig
    loc_space_scale: int = 1
    modelslim_cache_layout: Optional[Any] = None


class _InitializedPools(msgspec.Struct, frozen=True, kw_only=True):
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool: KVCache
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    # The recurrent state the KV pool's router routes, when the model has it.
    state: Optional[StateStorage] = None


class _UnifiedSWAHeadGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Per-GPU head geometry of a hybrid-SWA host's full and SWA sub-pools.

    The byte solve prices `_full_per_token` / `_swa_per_token` from the same
    ModelConfig fields, so the priced and the allocated entry agree.
    """

    head_num: int
    head_dim: int
    v_head_dim: int
    swa_head_num: int
    swa_head_dim: int
    swa_v_head_dim: int


class _PoolSizes(msgspec.Struct, frozen=True, kw_only=True):
    max_total_num_tokens: int
    max_running_requests: int
    full_max_total_num_tokens: Optional[int]
    swa_max_total_num_tokens: Optional[int]
    c4_max_total_num_tokens: int
    c128_max_total_num_tokens: int
    c4_state_pool_size: int
    c128_state_pool_size: int
    c4_state_dtype: Optional[torch.dtype]
    c128_state_dtype: Optional[torch.dtype]
    unified_memory_pool_bytes: Optional[int] = None
    unified_total_bytes: Optional[int] = None


def host_only_mamba_checkpoint() -> bool:
    """Radix mamba checkpoints stay in the hicache host pool.

    Set ``SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT``. Off keeps the donated GPU slot.
    """
    enabled = envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.get()
    if not enabled:
        return False
    if not get_memory().enable_hierarchical_cache:
        raise ValueError(
            "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT requires "
            "--enable-hierarchical-cache: the checkpoint is stored in the "
            "host mamba pool."
        )
    if get_exec().mamba.enable_int8_mamba_checkpoint:
        raise ValueError(
            "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT is not supported together "
            "with --enable-int8-mamba-checkpoint."
        )
    return True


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


def draft_loc_space_scale(*, hf_config, use_mla_backend: bool, dcp_size: int) -> int:
    execution_width = (
        mla_attention_dcp_size(hf_config, dcp_size=dcp_size, is_nextn=True)
        if use_mla_backend
        else 1
    )
    return dcp_size // execution_width


def hybrid_swa_token_capacity(
    *,
    allocator: BaseTokenToKVPoolAllocator,
    full_capacity: Optional[int],
    swa_capacity: Optional[int],
) -> int:
    if get_memory().enable_unified_memory:
        capacity = allocator.size_full
        max_total_tokens = get_schedule().max_total_tokens
        return (
            min(capacity, max_total_tokens)
            if max_total_tokens is not None
            else capacity
        )
    return full_capacity or swa_capacity


def logical_token_capacity(
    *,
    max_total_num_tokens: int,
    is_hybrid_swa: bool,
    loc_space_scale: int = 1,
) -> int:
    """Request tokens a pool of `max_total_num_tokens` per-rank rows holds."""
    # SWA allocators never widen under DCP.
    if is_hybrid_swa:
        return max_total_num_tokens
    # Target rows widen into attn_dcp_size ids; a draft that spans the
    # widened space carries that widening in its own size (loc_space_scale).
    return max_total_num_tokens * get_parallel().attn_dcp_size // loc_space_scale


@dataclass(slots=True, kw_only=True)
class KVCacheConfigurator:
    device: str
    gpu_id: int
    # Capture draft placement at construction; the configurator outlives the scope.
    attn_dp_size: int
    pp_size: int
    pp_group: Any
    model: Any
    model_config: ModelConfig
    server_args: ServerArgs
    kv_cache_dtype: torch.dtype
    model_dtype: torch.dtype
    page_size: int
    sliding_window_size: Optional[int]
    spec_algorithm: SpeculativeAlgorithm
    is_draft_worker: bool
    post_capture_kv_active: bool
    spec_aux_config: SpecAuxHiddenStateConfig
    is_hybrid_swa: bool
    is_hybrid_swa_compress: bool
    use_mla_backend: bool
    layer_info: ModelLayerInfo
    forward_stream: Any
    req_to_token_pool: Optional[ReqToTokenPool]
    sampling_params_pool: Optional[SamplingParamsPool]
    token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator]
    memory_pool_config: Optional[MemoryPoolConfig]
    token_to_kv_pool: Optional[KVCache] = None
    draft_parallel_layout: DraftParallelLayout | None = None
    dflash_draft_cell_size_per_token: int | None = field(init=False, default=None)
    dflash_draft_loc_space_scale: int = field(init=False, default=1)
    draft_model_idx: Optional[int] = None
    # Published by the pool configurator after sizing succeeds.
    sparse_kv_budget_plan: Optional[BudgetPlan] = field(default=None, init=False)
    kv_cache_dtype_str: Optional[str] = None
    extra_mamba_cache_bytes_per_req: int = 0
    extra_mamba_cache_bytes_per_request_row: int = 0
    allocate_intermediate_ssm: bool = True
    mambaish_config: Optional[Any] = field(init=False)
    hybrid_gdn_config: Optional[Any] = field(init=False)
    hybrid_kda_config: Optional[Any] = field(init=False)
    use_fabric_backend: bool = field(init=False)
    kv_shard_rank: Optional[int] = field(init=False)
    kv_shard_size: int = field(init=False)
    kv_shard_spec: Optional[PageShardSpec] = field(init=False)
    kv_shard_group: Optional[GroupCoordinator] = field(init=False)
    draft_owns_its_depth: bool = field(init=False)
    draft_swa_full_capacity: bool = field(init=False)
    modelslim_cache_layout: Optional[Any] = field(init=False, default=None)
    _unified_plan: Any = field(init=False, default=None)
    _unified_sized: Any = field(init=False, default=None)
    # The mamba state pool is a VA reservation backed after capture, its slot
    # count split from the post-capture budget with the KV pool's.
    post_capture_mamba_active: bool = field(init=False, default=False)

    @property
    def use_combined_kv_buffer(self) -> bool:
        return (
            get_bool_env_var("SGLANG_NPU_USE_FLASH_MLA", "False")
            and self.spec_algorithm.is_dspark()
            and not self.is_draft_worker
        )

    @property
    def draft_attn_tp_size(self) -> int:
        if self.draft_parallel_layout is not None:
            return self.draft_parallel_layout.attn_tp_size
        return legacy_draft_attn_tp_size(self.spec_algorithm)

    @property
    def memory_pool_config_cls(self) -> type[MemoryPoolConfig]:
        """The class ``config_from_budget`` returns."""
        from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

        return MemoryPoolConfig

    def __post_init__(self) -> None:
        aux = self.spec_aux_config
        if (
            not self.is_draft_worker
            and self.spec_algorithm.is_dflash_family()
            and aux.draft_model_config is not None
            and aux.dflash_draft_num_layers is not None
        ):
            self.dflash_draft_cell_size_per_token = resolve_dflash_draft_cell_size(
                draft_model_config=aux.draft_model_config,
                draft_num_layers=aux.dflash_draft_num_layers,
                attn_tp_size=self.draft_attn_tp_size,
                algo_label="DFLASH" if self.spec_algorithm.is_dflash() else None,
            )
            self.dflash_draft_loc_space_scale = draft_loc_space_scale(
                hf_config=aux.draft_model_config.hf_config,
                use_mla_backend=(
                    aux.draft_model_config.attention_arch == AttentionArch.MLA
                ),
                dcp_size=get_parallel().attn_dcp_size,
            )
        self.mambaish_config = mambaish_config(self.model_config)
        self.hybrid_gdn_config = hybrid_gdn_config(self.model_config)
        self.hybrid_kda_config = hybrid_kda_config(self.model_config)
        self.use_fabric_backend = requires_fabric_backend(get_memory())
        self._resolve_kv_shard()
        self.draft_owns_its_depth = self.layer_info.draft_owns_its_depth
        self.draft_swa_full_capacity = self.draft_owns_its_depth and bool(
            self.layer_info.swa_attention_layer_ids
        )
        quant_config = getattr(self.model, "quant_config", None)
        if (
            _is_npu
            and quant_config is not None
            and quant_config.get_name() == "modelslim"
        ):
            self.modelslim_cache_layout = quant_config.get_modelslim_kv_cache_layout(
                self.model,
                use_mla_backend=self.use_mla_backend,
            )

    def logical_token_capacity(self, *, max_total_num_tokens: int) -> int:
        return logical_token_capacity(
            max_total_num_tokens=max_total_num_tokens,
            is_hybrid_swa=self.is_hybrid_swa,
            loc_space_scale=self.loc_space_scale,
        )

    def _resolve_kv_shard(self) -> None:
        """Resolve the logical-page KV sharding identity: ``(rank, size)`` of
        the shard group, or ``(None, 1)`` when sharding is off. Consumed by the
        pool builders and by the widened allocator branch."""
        self.kv_shard_spec = make_page_shard_spec(self)
        self.kv_shard_rank = None
        self.kv_shard_size = 1
        self.kv_shard_group = None
        if self.kv_shard_spec is None:
            return
        reject_out_of_tree_path(
            current_platform,
            subsystem="logical-page KV sharding (--enable-kv-cache-sharding)",
        )

        self.kv_shard_rank = self.kv_shard_spec.shard_rank
        self.kv_shard_size = self.kv_shard_spec.shard_size
        self.kv_shard_group = get_kv_shard_group(self.use_mla_backend)

    def page_shard_scratch_row_bytes(self) -> int:
        """Bytes per token row of the logical-page KV sharding scratch.

        Override when the sharded pool stores wider rows than the standard
        K/V or MLA layout (for example grouped rows or embedded scales).
        """
        return page_shard_row_bytes(self)

    def _build_fp4_quant_method(self, *, num_layers: int):
        if not is_float4_e2m1fn_x2(self.kv_cache_dtype):
            return None
        quant_name = resolve_kv_cache_quant(self.kv_cache_dtype_str)
        if quant_name is None:
            return None
        quant_method = get_kv_cache_quant_method(
            quant_name,
            num_layers=num_layers,
            device=self.device,
            page_size=self.page_size,
        )
        quant_method.configure_attention_backends_from_server_args(self.server_args)
        quant_method.load_scales_from_model(self.model)
        return quant_method

    def _build_mha_quant_method(self, *, num_layers: int):
        if current_platform.is_cpu() and self.kv_cache_dtype == torch.float8_e4m3fn:
            return get_kv_cache_quant_method("cpu_fp8_e4m3")
        return self._build_fp4_quant_method(num_layers=num_layers)

    def configure(self, *, pre_model_load_memory: int) -> KVCacheConfigResult:
        """Apply a resolved MemoryPoolConfig and initialize pools."""
        if self.use_fabric_backend:
            from sglang.srt.mem_cache.storage.supernode import fabric_kv_backend

            fabric_kv_backend.validate_fabric_launch(
                speculative_enabled=(
                    not self.spec_algorithm.is_none() or self.is_draft_worker
                ),
                kv_sharded=self.kv_shard_rank is not None,
                post_capture_active=self.post_capture_kv_active,
            )
        if current_platform.is_cpu() and self.kv_cache_dtype == torch.float8_e4m3fn:
            if self.use_mla_backend:
                raise ValueError("CPU FP8 KV cache is only supported for MHA.")
            if not cpu_has_amx_support():
                raise ValueError("CPU FP8 KV cache requires Intel AMX support.")
            configured_backends = set(attention_backends())
            if configured_backends - {"intel_amx"}:
                raise ValueError(
                    "CPU FP8 KV cache requires the intel_amx attention backend."
                )

        if self.is_draft_worker and get_memory().enable_page_major_kv_layout:
            # The draft reads rows of its own model's geometry; it runs on its
            # own backend if one is set, else on the target's.
            draft_backend = get_spec().speculative_draft_attention_backend
            reason = draft_rows_refusal(
                has_asymmetric_kv=self.model_config.has_asymmetric_kv,
                uses_mla=self.use_mla_backend,
                backends=(draft_backend,) if draft_backend else attention_backends(),
            )
            if reason is not None:
                raise ValueError(reason)

        sparse_kv_hbm_sizing = None
        if not self.spec_algorithm.is_none() and self.is_draft_worker:
            assert self.memory_pool_config is not None, (
                "Draft worker requires memory_pool_config"
            )
            config = self.memory_pool_config
        else:
            config, sparse_kv_hbm_sizing = self._resolve_memory_pool_config(
                pre_model_load_memory
            )

        sizes = self._derive_pool_sizes(config=config)

        pools = self._init_pools(
            sizes=sizes,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            token_to_kv_pool=self.token_to_kv_pool,
            sparse_kv_hbm_sizing=sparse_kv_hbm_sizing,
        )
        if self.use_fabric_backend:
            fabric_kv_backend.validate_fabric_pool(pools.token_to_kv_pool)
        state = pools.state
        if state is not None:
            # State reads go through the KV pool's router, which owns the
            # layer-wise load-back wait.
            state.bind_routes(pools.token_to_kv_pool.layer_router)
            if not self.is_draft_worker:
                # A draft worker shares the target's allocator, and with it
                # the target's state.
                pools.token_to_kv_pool_allocator.state = state

        swa_max_total_num_tokens = sizes.swa_max_total_num_tokens
        alloc = pools.token_to_kv_pool_allocator
        if not self.is_draft_worker and is_swa_req_ring(alloc):
            # Per-request SWA ring: the sizer's swa token count describes the
            # vestigial paged pool; the allocator knows the real ring total.
            swa_max_total_num_tokens = alloc.size_swa
            logger.info(
                "SWA ring: swa_max_total_num_tokens "
                f"{sizes.swa_max_total_num_tokens} -> {swa_max_total_num_tokens} "
                "(fixed per-request SWA ring capacity)."
            )

        logger.info(
            f"Memory pool end. "
            f"avail mem={get_available_gpu_memory(self.device, self.gpu_id):.2f} GB"
        )

        # One entry per request slot, before graph capture so draft graphs can
        # read its table; a draft runner is handed the target's.
        sampling_params_pool = self.sampling_params_pool
        if sampling_params_pool is None:
            sampling_params_pool = SamplingParamsPool(
                num_rows=pools.req_to_token_pool.req_to_token.shape[0],
                vocab_size=self.model_config.vocab_size,
                device=self.device,
            )

        return KVCacheConfigResult(
            max_total_num_tokens=sizes.max_total_num_tokens,
            max_running_requests=sizes.max_running_requests,
            full_max_total_num_tokens=sizes.full_max_total_num_tokens,
            swa_max_total_num_tokens=swa_max_total_num_tokens,
            req_to_token_pool=pools.req_to_token_pool,
            sampling_params_pool=sampling_params_pool,
            token_to_kv_pool=pools.token_to_kv_pool,
            token_to_kv_pool_allocator=pools.token_to_kv_pool_allocator,
            memory_pool_config=config,
            loc_space_scale=self.loc_space_scale,
            modelslim_cache_layout=self.modelslim_cache_layout,
        )

    @property
    def draft_mla_rows_are_physical(self) -> bool:
        """True when the plain MLA draft pool stores owner rows at ``loc // dcp_size``
        under DCP (MLATokenToKVPool._scatter_mla_rows), unlike an MHA draft."""
        return (
            self.is_draft_worker
            and get_parallel().attn_dcp_size > 1
            and self.use_mla_backend
            and self.mambaish_config is None
            and not self.is_hybrid_swa
            and not is_deepseek_dsa(self.model_config.hf_config)
            and not is_deepseek_v4(self.model_config.hf_config)
            and not is_float4_e2m1fn_x2(self.kv_cache_dtype)
            and not current_platform.is_out_of_tree()
            and get_exec().kernel.attention_backend != "ascend"
        )

    # Note(kpham-sgl):
    # 1. A replicated draft indexes the allocator's virtual locs raw, so its pools
    #    span and page that space; a DCP-collapsed draft and the sharded target
    #    translate and stay per-rank. A draft that executes DCP shards like the
    #    target.
    # 2. A pool must page as its allocator does, or its last page falls short.
    @property
    def loc_space_scale(self) -> int:
        if not self.is_draft_worker or self.token_to_kv_pool is not None:
            return 1
        if get_spec().speculative_dflash_draft_kv_ring and not self.use_mla_backend:
            return 1
        return draft_loc_space_scale(
            hf_config=self.model_config.hf_config,
            use_mla_backend=self.use_mla_backend,
            dcp_size=get_parallel().attn_dcp_size,
        )

    @property
    def pool_page_size(self) -> int:
        return get_schedule().page_size * self.loc_space_scale

    def _derive_pool_sizes(self, *, config: MemoryPoolConfig) -> _PoolSizes:
        max_total_num_tokens = config.max_total_num_tokens
        max_running_requests = config.max_running_requests
        full_max_total_num_tokens = None
        swa_max_total_num_tokens = None
        if self.is_hybrid_swa:
            full_max_total_num_tokens = config.full_max_total_num_tokens
            swa_max_total_num_tokens = config.swa_max_total_num_tokens

        # Only drafts that execute without DCP need the full logical token
        # domain; DCP drafts retain the target's per-rank capacity.
        loc_scale = self.loc_space_scale
        max_total_num_tokens *= loc_scale
        if full_max_total_num_tokens is not None:
            full_max_total_num_tokens *= loc_scale
        if swa_max_total_num_tokens is not None:
            swa_max_total_num_tokens *= loc_scale

        # DSV4 compressed-attention pool sizes. Draft worker reuses target's
        # full/swa sizes but does NOT own c4/c128/state pools (those live on
        # the target rank only); zero them out regardless of what config holds.
        if self.is_draft_worker:
            c4_max_total_num_tokens = 0
            c128_max_total_num_tokens = 0
            c4_state_pool_size = 0
            c128_state_pool_size = 0
        else:
            c4_max_total_num_tokens = config.c4_max_total_num_tokens
            c128_max_total_num_tokens = config.c128_max_total_num_tokens
            c4_state_pool_size = config.c4_state_pool_size
            c128_state_pool_size = config.c128_state_pool_size

        # Draft worker does not own the compression-state pools, but keep the
        # dtype attributes initialized so _init_pools can share one code path.
        c4_state_dtype: Optional[torch.dtype] = None
        c128_state_dtype: Optional[torch.dtype] = None
        if uses_compressed_kv_attention(self.model_config.hf_config):
            c4_state_dtype, c128_state_dtype = _get_dsv4_compress_state_dtypes()

        return _PoolSizes(
            max_total_num_tokens=max_total_num_tokens,
            max_running_requests=max_running_requests,
            full_max_total_num_tokens=full_max_total_num_tokens,
            swa_max_total_num_tokens=swa_max_total_num_tokens,
            # The target's byte envelope excludes the separate draft allocation.
            unified_memory_pool_bytes=(
                None if self.is_draft_worker else config.unified_memory_pool_bytes
            ),
            c4_max_total_num_tokens=c4_max_total_num_tokens,
            c128_max_total_num_tokens=c128_max_total_num_tokens,
            c4_state_pool_size=c4_state_pool_size,
            c128_state_pool_size=c128_state_pool_size,
            c4_state_dtype=c4_state_dtype,
            c128_state_dtype=c128_state_dtype,
            unified_total_bytes=config.unified_total_bytes,
        )

    def _init_pools(
        self,
        *,
        sizes: _PoolSizes,
        req_to_token_pool: Optional[ReqToTokenPool],
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator],
        token_to_kv_pool: Optional[KVCache] = None,
        sparse_kv_hbm_sizing: Optional[SparseKVHBMSizing] = None,
    ) -> _InitializedPools:
        """Initialize the memory pools."""
        if token_to_kv_pool is not None:
            assert self.is_draft_worker, (
                "Only a draft worker may borrow an existing token_to_kv_pool"
            )
            assert (
                req_to_token_pool is not None
                and token_to_kv_pool_allocator is not None
                and token_to_kv_pool is token_to_kv_pool_allocator.get_kvcache()
            ), (
                "Borrowing token_to_kv_pool requires sharing the target's "
                "req_to_token_pool and token_to_kv_pool_allocator"
            )
            return _InitializedPools(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool=token_to_kv_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                state=None,
            )

        # Unified-pool fast path: build req_to_token + token_to_kv pool + allocator
        # from one byte buffer, then return. Target worker only: a compact-window
        # DFLASH draft also passes req_to_token_pool=None. Supports hybrid Mamba
        # and hybrid SWA (not DSV4).
        if (
            get_memory().enable_unified_memory
            and req_to_token_pool is None
            and not self.is_draft_worker
        ):
            reject_out_of_tree_path(
                current_platform,
                subsystem="the unified memory pool (--enable-unified-memory)",
            )
            storage = self._init_unified_pools(sizes=sizes)
            allocator = storage.allocator
            return _InitializedPools(
                req_to_token_pool=storage.requests,
                token_to_kv_pool=allocator.get_kvcache(),
                token_to_kv_pool_allocator=allocator,
                state=allocator.state,
            )

        # The unified allocator hands out VIRTUAL token ids from the whole
        # virtual space (> max_total_num_tokens); the direct-indexed draft
        # pool must be sized by that space.
        draft_virtual_id_space: Optional[int] = None
        if self.is_draft_worker and token_to_kv_pool_allocator is not None:
            if token_to_kv_pool_allocator.hands_out_virtual_ids:
                alloc = token_to_kv_pool_allocator
                placement = self._fused_draft_from_target_buffer(alloc)
                if placement is not None:
                    from sglang.srt.mem_cache.unified_draft_pool import (
                        bind_fused_draft,
                        draft_state_layer_classes,
                    )

                    if req_to_token_pool is None:
                        req_to_token_pool = self._build_req_to_token_pool(
                            max_num_reqs=sizes.max_running_requests
                        )
                    runner = self.draft_model_idx or 0
                    # The target placed this draft from its config; the built
                    # model is the ground truth for whether it carries state.
                    state_layers = draft_state_layer_classes(self.model)
                    if state_layers and not placement.lanes_for(runner, "mamba"):
                        raise ValueError(
                            "Fused draft KV: the draft model has recurrent / "
                            f"linear-attention layers ({', '.join(state_layers)}) "
                            "that the fused placement gives no state lanes."
                        )
                    binding = bind_fused_draft(
                        placement=placement,
                        runner=runner,
                        arena=alloc.arena,
                        plan=alloc.plan,
                        owner=alloc.roles.owner,
                        target_state=alloc.state,
                        model=self.model,
                        model_config=self.model_config,
                        req_to_token_pool=req_to_token_pool,
                        page_size=self.page_size,
                    )
                    return _InitializedPools(
                        req_to_token_pool=binding.req_to_token_pool,
                        token_to_kv_pool=binding.token_to_kv_pool,
                        token_to_kv_pool_allocator=alloc,
                        state=binding.state,
                    )
                draft_virtual_id_space = alloc.draft_virtual_id_space
                assert draft_virtual_id_space >= sizes.max_total_num_tokens, (
                    "unified allocator virtual space smaller than the token "
                    f"budget: virtual_id_space={draft_virtual_id_space} < "
                    f"max_total_num_tokens={sizes.max_total_num_tokens}"
                )
                # Round UP to page alignment (paged draft backends view the
                # pool as (-1, page_size, H, D); the virtual space is not aligned).
                page = max(int(self.pool_page_size or 1), 1)
                draft_virtual_id_space = (
                    (draft_virtual_id_space + page - 1) // page * page
                )
                if self.draft_mla_rows_are_physical:
                    # A rank stores one row per dcp_size widened ids.
                    dcp_size = get_parallel().attn_dcp_size
                    widened_page = page * dcp_size
                    widened = (
                        (draft_virtual_id_space + widened_page - 1)
                        // widened_page
                        * widened_page
                    )
                    draft_pool_size = widened // dcp_size
                else:
                    draft_pool_size = draft_virtual_id_space
                size_overrides = {
                    "max_total_num_tokens": draft_pool_size,
                }
                if token_to_kv_pool_allocator.has_window_pool and self.is_hybrid_swa:
                    size_overrides["full_max_total_num_tokens"] = draft_virtual_id_space
                    if not self.draft_owns_its_depth or self.draft_swa_full_capacity:
                        size_overrides["swa_max_total_num_tokens"] = (
                            draft_virtual_id_space
                        )
                sizes = msgspec.structs.replace(sizes, **size_overrides)
            elif get_spec().speculative_dflash_draft_kv_ring:
                from sglang.srt.speculative.dflash_draft_ring import (
                    draft_kv_ring_pool_rows_from_config,
                )

                sizes = msgspec.structs.replace(
                    sizes,
                    max_total_num_tokens=draft_kv_ring_pool_rows_from_config(
                        self.model_config.hf_config,
                        req_to_token_rows=req_to_token_pool.req_to_token.shape[0],
                        page_size=max(int(self.pool_page_size or 1), 1),
                    ),
                )
            elif isinstance(token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator):
                # HiSparse's target allocator hands out logical IDs from its
                # host-expanded address space. Draft KV is direct-indexed by
                # those shared IDs, so its GPU pool must span the same space.
                draft_virtual_id_space = token_to_kv_pool_allocator.size_full
                page = max(int(self.pool_page_size or 1), 1)
                draft_virtual_id_space = (
                    (draft_virtual_id_space + page - 1) // page * page
                )
                sizes = msgspec.structs.replace(
                    sizes, max_total_num_tokens=draft_virtual_id_space
                )

        # Initialize req_to_token_pool
        draft_owns_state = False
        if req_to_token_pool is None:
            req_to_token_pool = self._build_req_to_token_pool(
                max_num_reqs=self._req_pool_rows(sizes.max_running_requests)
            )
        else:
            # Draft worker shares req_to_token_pool with the target worker.
            assert self.is_draft_worker
            # Each multi-layer EAGLE MTP head owns one transformer block at
            # layer_id=draft_model_idx and needs its own sconv/mamba cache while
            # sharing the target's request-to-token mapping.
            draft_owns_state = (
                self.draft_owns_its_depth and req_to_token_pool.holds_state_slots
            )
            if draft_owns_state:
                # speculative_num_draft_tokens=None: draft heads never run
                # TARGET_VERIFY, so their pools skip the per-step intermediate
                # (SpeculativeState) buffers only the target pool consumes.
                req_to_token_pool = req_to_token_pool.clone_with_new_mamba(
                    mamba_size=get_schedule().max_mamba_cache_size,
                    mamba_spec_state_size=sizes.max_running_requests,
                    cache_params=self.mambaish_config.mamba2_cache_params,
                    device=self.device,
                    enable_mamba_extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
                    draft_model_idx=self.draft_model_idx,
                    speculative_eagle_topk=get_spec().speculative_eagle_topk,
                )

        state = runner_state(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            table_owns_state=draft_owns_state,
        )

        # Initialize token_to_kv_pool
        is_dsa_model = is_deepseek_dsa(self.model_config.hf_config)
        is_compressed_kv_model = uses_compressed_kv_attention(
            self.model_config.hf_config
        )

        self._validate_prefill_only_disable_kv_cache_pool_family(
            is_dsa_model, is_compressed_kv_model, current_platform
        )

        token_to_kv_pool = self._build_token_to_kv_pool(
            sizes=sizes,
            is_dsa_model=is_dsa_model,
            is_compressed_kv_model=is_compressed_kv_model,
            req_to_token_pool=req_to_token_pool,
            state=state,
        )
        if self.post_capture_kv_active and not token_to_kv_pool.post_capture_active:
            # The fraction was chosen for post-capture sizing; a pool that
            # allocates its whole size now would exhaust the device before capture.
            raise ValueError(
                "Post-capture KV sizing is planned, but the "
                f"{type(token_to_kv_pool).__name__} pool allocates eagerly."
            )

        budget = self.sparse_kv_budget_plan
        if budget is not None and not self.is_draft_worker:
            budget.bind_index_k_pool(token_to_kv_pool)
            token_to_kv_pool.sparse_kv_budget_plan = budget
            if sparse_kv_hbm_sizing is not None:
                logger.info(
                    "Fused sparse KV pool allocated (per attention DP rank): "
                    "available_hbm_bytes=%d, planned_hbm_bytes=%d, remaining_hbm_bytes=%d, "
                    "bs=%d, resident_bs=%d, index_k_and_draft_bytes=%d, resident_kv_bytes=%d, "
                    "indexer_k_tokens=%d, indexer_k_physical_tokens=%d, indexer_k_hbm=%.3f GiB, "
                    "C=%d, context_len=%d, model_context_len=%d, full_context_bytes_per_request=%d",
                    sparse_kv_hbm_sizing.available_bytes,
                    sparse_kv_hbm_sizing.planned_bytes,
                    sparse_kv_hbm_sizing.available_bytes
                    - sparse_kv_hbm_sizing.planned_bytes,
                    sizes.max_running_requests,
                    budget.resident_rows - 1,
                    sparse_kv_hbm_sizing.index_k_and_draft_bytes,
                    budget.device_kv_bytes,
                    sizes.max_total_num_tokens,
                    budget.host_token_capacity,
                    token_to_kv_pool.mem_usage,
                    budget.cache_tokens,
                    budget.context_len,
                    self.model_config.context_len,
                    sparse_kv_hbm_sizing.full_context_bytes_per_request,
                )

        if self.kv_shard_rank is not None:
            # Hybrid pools stripe their inner full-attention pool.
            sharded_pool = (
                token_to_kv_pool.full_kv_pool
                if isinstance(token_to_kv_pool, HybridLinearKVPool)
                else token_to_kv_pool
            )
            if not isinstance(sharded_pool, PageInterleaveKVPoolMixin):
                raise ValueError(
                    "--enable-kv-cache-sharding does not support this model "
                    f"family (pool {type(token_to_kv_pool).__name__})."
                )

        if draft_virtual_id_space is not None:
            # The allocator's ids are widened, so compare in that same space.
            pool_logical_size = (
                token_to_kv_pool.size
                * get_parallel().attn_dcp_size
                // self.loc_space_scale
            )
            assert pool_logical_size >= draft_virtual_id_space, (
                "draft token_to_kv_pool smaller than the shared unified "
                f"allocator's virtual-id space: pool size="
                f"{pool_logical_size} < "
                f"virtual_id_space={draft_virtual_id_space}; "
                "verify-window writes at high virtual ids would go out of "
                "bounds."
            )

        token_to_kv_pool_allocator = self._build_token_to_kv_pool_allocator(
            sizes=sizes,
            token_to_kv_pool=token_to_kv_pool,
            is_compressed_kv_model=is_compressed_kv_model,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )

        # Defensive check: the explicit validation above should reject known
        # unsupported pool families before allocation. Keep this guard here so
        # future pool-selection refactors fail at boot instead of on first use.
        if (
            get_schedule().prefill_only_disable_kv_cache
            and not self.is_draft_worker
            and not isinstance(token_to_kv_pool, NoOpMHATokenToKVPool)
        ):
            raise RuntimeError(
                "--prefill-only-disable-kv-cache expected NoOpMHATokenToKVPool but the "
                f"runtime pool is {type(token_to_kv_pool).__name__}. This pool "
                "family is not yet supported by --prefill-only-disable-kv-cache. "
                "Supported configurations today: plain MHA models on CUDA (or on an "
                "out-of-tree platform declaring prefill_only_noop_kv_pool) with the FA "
                "(fa3/fa4) prefill backend, --is-embedding, --chunked-prefill-size=-1, "
                "--disable-radix-cache, no context-parallel attention, no HiSparse, "
                "and --kv-cache-dtype not in {nvfp4, fp4_mx_block16, fp4_e4m3_block16}."
            )
        return _InitializedPools(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool=token_to_kv_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            state=state,
        )

    def _fused_draft_from_target_buffer(self, alloc):
        """Bind supported draft algorithms to their declared target placement."""
        if not (
            self.spec_algorithm.is_eagle() or self.spec_algorithm.is_dflash_family()
        ):
            return None
        placement = alloc.plan.fused_draft
        if placement is None:
            raise ValueError(
                "The unified target storage plan must declare the draft payload "
                "before the draft runner binds its KV views."
            )
        from sglang.srt.mem_cache.kv.decl import StateGeometry

        # The draft's resolved dtype must match its region, which can differ
        # from the target's rows. Compare logical KV dtypes, not their storage:
        # every fp8 flavor is stored as uint8.
        for part in placement.parts.values():
            if isinstance(part.geometry, StateGeometry):
                continue
            region_kv_dtype = part.geometry.kv_cache_dtype
            if self.kv_cache_dtype != region_kv_dtype:
                raise ValueError(
                    f"Fused draft KV: the draft resolved its KV cache dtype to "
                    f"{self.kv_cache_dtype}, but its region inside the target's "
                    f"pages holds {region_kv_dtype}: the draft model keeps a "
                    "quant config other than the one its class declares through "
                    "own_quant_config. Set --speculative-draft-kv-cache-dtype "
                    "explicitly so the region is sized in the draft's KV dtype."
                )
        return placement

    def _unified_window_and_state(self) -> tuple:
        """Whether the unified plan holds a window sub-pool and a state sub-pool;
        compressed-KV models are not served by it."""
        has_state = self.mambaish_config is not None
        has_window = self.is_hybrid_swa and not uses_compressed_kv_attention(
            self.model_config.hf_config
        )
        return has_window, has_state

    def _unified_sparse_attention(self, full_layer_ids):
        """How an MLA model's full layers store sparse attention on the unified
        pool: their latent rows' format (layer-major FP8 rows with block scales)
        and the indexer keys the layers that select top-k keep beside them; None
        when its layers attend densely."""
        hf_config = self.model_config.hf_config
        if not is_deepseek_dsa(hf_config):
            return None
        from sglang.srt.mem_cache.kv.decl import (
            FP8_DS_MLA,
            FullLayerParts,
            IndexKeyGeometry,
            MLARowFormat,
        )

        if get_dsa_index_kpool(hf_config) != 1:
            raise ValueError(
                "--enable-unified-memory does not support pooled indexer keys yet; "
                "drop --enable-unified-memory for this model."
            )
        if get_parallel().attn_dcp_size > 1:
            raise ValueError(
                "--enable-unified-memory does not support sparse attention with "
                "decode context parallelism yet; drop --dcp-size or "
                "--enable-unified-memory."
            )
        row_bytes = calculate_mla_kv_cache_dim(
            model_config=self.model_config, kv_cache_dtype=self.kv_cache_dtype
        )
        if (
            self.kv_cache_dtype != torch.float8_e4m3fn
            or row_bytes
            == self.model_config.kv_lora_rank + self.model_config.qk_rope_head_dim
        ):
            raise ValueError(
                "--enable-unified-memory serves sparse attention from FP8 latent "
                "rows with block scales, which the flashmla_kv DSA backends read; "
                f"this configuration stores {row_bytes}-byte "
                f"{self.kv_cache_dtype} rows."
            )
        row_format = MLARowFormat(
            name=FP8_DS_MLA, row_bytes=row_bytes, scale_ue8m0=is_kimi_k31(hf_config)
        )
        index_keys = FullLayerParts(
            layer_ids=tuple(
                layer_id
                for layer_id in full_layer_ids
                if not dsa_layer_skips_topk(hf_config, layer_id)
            ),
            geometry=IndexKeyGeometry(
                index_head_dim=get_dsa_index_head_dim(hf_config),
                use_fp4=get_exec().kernel.enable_fp4_indexer,
            ),
        )
        return row_format, index_keys

    def _kv_layer_decls(self) -> tuple:
        """This runner's per-layer KV and state declarations for the unified pool."""
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            MLAGeometry,
            StateGeometry,
            kv_layer_decls,
        )

        has_window, has_state = self._unified_window_and_state()
        if not (has_window or has_state):
            # Fail loud, not silently fall through to the normal pools (which would
            # leave the flag a no-op). The feature replaces the HYBRID pools only.
            raise ValueError(
                "--enable-unified-memory only supports hybrid Mamba and "
                "hybrid sliding-window-attention models (DeepSeek-V4 excluded); "
                f"the current model ({self.model_config.hf_config.architectures}) "
                "is neither, so the unified memory pool cannot be built. Drop "
                "--enable-unified-memory for this model."
            )
        start, end = self.layer_info.start_layer, self.layer_info.end_layer
        if has_window:
            assert not self.use_mla_backend, (
                "the unified memory pool does not support an MLA full side with "
                "sliding-window layers yet"
            )
            # Not the HF config's full_attention_layer_ids: a hybrid-SWA model with
            # state lists ALL its layers there.
            full_layer_ids = self.layer_info.full_attention_layer_ids
        else:
            full_layer_ids = [
                i
                for i in self.mambaish_config.full_attention_layer_ids
                if start <= i < end
            ]
        full_layer_parts = ()
        if self.use_mla_backend:
            sparse = self._unified_sparse_attention(full_layer_ids)
            full_geometry = MLAGeometry(
                kv_lora_rank=self.model_config.kv_lora_rank,
                qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                kv_cache_dtype=self.kv_cache_dtype,
            )
            if sparse is not None:
                row_format, index_keys = sparse
                full_geometry = MLAGeometry(
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    kv_cache_dtype=self.kv_cache_dtype,
                    row_format=row_format,
                    layer_major=True,
                )
                full_layer_parts = (index_keys,)
        elif has_window:
            geometry = self._unified_swa_head_geometry()
            full_geometry = MHAGeometry(
                head_num=geometry.head_num,
                head_dim=geometry.head_dim,
                v_head_dim=geometry.v_head_dim,
                kv_cache_dtype=self.kv_cache_dtype,
                is_mxfp8=self.kv_cache_dtype_str == "mxfp8",
            )
        else:
            full_geometry = MHAGeometry(
                head_num=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                head_dim=self.model_config.head_dim,
                v_head_dim=self.model_config.v_head_dim,
                kv_cache_dtype=self.kv_cache_dtype,
                is_mxfp8=self.kv_cache_dtype_str == "mxfp8",
            )
        window = {}
        if has_window:
            geometry = self._unified_swa_head_geometry()
            window = dict(
                window_layer_ids=self.layer_info.swa_attention_layer_ids,
                window_geometry=MHAGeometry(
                    head_num=geometry.swa_head_num,
                    head_dim=geometry.swa_head_dim,
                    v_head_dim=geometry.swa_v_head_dim,
                    kv_cache_dtype=self.kv_cache_dtype,
                    is_mxfp8=self.kv_cache_dtype_str == "mxfp8",
                ),
                # The window the layers attend over, as the runner resolved it.
                window=self.sliding_window_size,
            )
        state = {}
        if has_state:
            from sglang.srt.mem_cache.kv.decl import (
                StateReplay,
                with_state_ple,
                with_state_replay,
            )

            cache_params = self.mambaish_config.mamba2_cache_params
            layer_ids = tuple(i for i in cache_params.layers if start <= i < end)
            geometry = StateGeometry.of(cache_params)
            mamba = get_exec().mamba
            replay_spec = mamba.enable_linear_replayssm_spec and (
                self.hybrid_gdn_config is not None or self.hybrid_kda_config is not None
            )
            if mamba.enable_linear_replayssm or replay_spec:
                geometry = with_state_replay(
                    geometry,
                    StateReplay(
                        decode=mamba.enable_linear_replayssm,
                        speculative=replay_spec,
                        is_kda=cache_params.is_kda,
                        cache_len=mamba.linear_replayssm_cache_len,
                        key_heads=cache_params.shape.num_k_heads_per_tp,
                    ),
                    layer_ids=layer_ids,
                    speculative_num_draft_tokens=(
                        None
                        if _pd_prefill_skips_mamba_spec_state()
                        else max_speculative_num_draft_tokens()
                    ),
                )
            geometry = with_state_ple(
                geometry,
                **self._get_ple_req_pool_kwargs(),
                speculative_num_draft_tokens=(
                    None
                    if _pd_prefill_skips_mamba_spec_state()
                    else max_speculative_num_draft_tokens()
                ),
            )
            state = dict(
                state_layer_ids=layer_ids,
                state_geometry=geometry,
                checkpoint_interval=mamba_cache_chunk_size(),
            )
        if has_window and has_state:
            n_local_layers = end - start
            assert (
                len(full_layer_ids) + len(self.layer_info.swa_attention_layer_ids)
                == n_local_layers
            ), (
                "the unified KV split must cover every local attention layer exactly "
                f"once: full={len(full_layer_ids)} + "
                f"swa={len(self.layer_info.swa_attention_layer_ids)} != "
                f"{n_local_layers} layers in [{start}, {end}) -- the ModelConfig "
                "full/swa split is wrong for this architecture"
            )
        return kv_layer_decls(
            full_layer_ids=full_layer_ids,
            full_geometry=full_geometry,
            full_layer_parts=full_layer_parts,
            **window,
            **state,
        )

    def _init_unified_pools(self, *, sizes: _PoolSizes) -> KVStorage:
        """Build the unified pool stack: one byte buffer shared by every sub-pool
        this runner's layers declare, with virtual ids above the allocator."""
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage

        has_window, has_state = self._unified_window_and_state()
        if self._unified_sized is None:
            raise RuntimeError("unified storage must be sized before construction")
        from sglang.srt.mem_cache.kv.decl import StateLifetime

        decode_pre_alloc_size = self._unified_pre_alloc_rows(
            has_state=StateLifetime in self._unified_plan.lifetime_types()
        )
        storage = build_kv_storage(
            self._unified_plan,
            self._unified_sized,
            ctx=UnifiedBuildContext(
                device=self.device,
                start_layer=self.layer_info.start_layer,
                end_layer=self.layer_info.end_layer,
                enable_memory_saver=get_exec().features.enable_memory_saver,
                need_sort=get_disagg().disaggregation_mode in ("decode", "prefill"),
                # A settle of pending pages whose forward recorded no event
                # waits this stream.
                forward_stream=self.forward_stream,
                post_capture_active=self.post_capture_kv_active,
                is_draft_worker=self.is_draft_worker,
                head_num=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                head_dim=self.model_config.head_dim,
                max_num_reqs=sizes.max_running_requests,
                state_cache_params=(
                    self.mambaish_config.mamba2_cache_params if has_state else None
                ),
                enable_mamba_extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
                enable_mamba_extra_buffer_lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
                speculative_num_draft_tokens=(
                    None
                    if _pd_prefill_skips_mamba_spec_state()
                    else max_speculative_num_draft_tokens()
                ),
                launches_before_result=get_schedule().launches_before_result,
                decode_pre_alloc_size=decode_pre_alloc_size,
                mamba_full_memory_ratio=get_schedule().mamba_full_memory_ratio,
            ),
        )
        return storage

    def _unified_pre_alloc_rows(self, *, has_state: bool) -> int:
        """The request table's rows a decode node hands to PREALLOCATED
        transfers on top of the running set, by the rules the static request
        pools follow."""
        disagg = get_disagg()
        if has_state:
            pre_alloc_size = (
                disagg.disaggregation_decode_extra_slots
                if disagg.disaggregation_mode == "decode"
                else 0
            )
        else:
            pre_alloc_size = self._req_pool_pre_alloc_size()
        return pre_alloc_size

    def _unified_swa_head_geometry(self) -> _UnifiedSWAHeadGeometry:
        """Head geometry of a hybrid-SWA host's full and SWA sub-pools."""
        mc = self.model_config
        attn_tp = get_parallel().attn_tp_size
        head_num = mc.get_num_kv_heads(attn_tp, get_parallel().attn_dcp_size)
        if self.is_hybrid_swa_compress:
            # NPU compress path: the SWA dims live only on the hf text config.
            return _UnifiedSWAHeadGeometry(
                head_num=head_num,
                head_dim=mc.head_dim,
                v_head_dim=mc.hf_text_config.v_head_dim,
                swa_head_num=max(
                    1, mc.hf_text_config.swa_num_key_value_heads // attn_tp
                ),
                swa_head_dim=mc.hf_text_config.swa_head_dim,
                swa_v_head_dim=mc.hf_text_config.swa_v_head_dim,
            )
        return _UnifiedSWAHeadGeometry(
            head_num=head_num,
            head_dim=mc.head_dim,
            v_head_dim=mc.v_head_dim,
            swa_head_num=mc.get_swa_num_kv_heads(attn_tp),
            swa_head_dim=mc.swa_head_dim,
            swa_v_head_dim=mc.swa_v_head_dim,
        )

    def _placement_context(self):
        """What the fused-draft placement reads of this runner's unified plan:
        the lifetimes its layers declare, which name the plan's sub-pools."""
        from sglang.srt.mem_cache.kv.decl import target_lifetimes
        from sglang.srt.mem_cache.layout.fused_draft import PlacementContext

        return PlacementContext(
            target_lifetimes=target_lifetimes(self._kv_layer_decls()),
            dcp_size=get_parallel().attn_dcp_size,
        )

    def _unified_target_windows(self) -> tuple:
        """The windows this runner's layers declare, as the plan names its
        window sub-pools by them."""
        return self._placement_context().target_windows

    @staticmethod
    def _draft_sliding_layer_window(draft_model_config):
        """The window the draft's sliding-window layers attend over, as its runner
        will resolve it once loaded; None without sliding-window layers."""
        from sglang.srt.mem_cache.layout.fused_draft import draft_swa_layer_ids

        if not draft_swa_layer_ids(draft_model_config):
            return None
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            resolve_sliding_layer_window_size,
        )
        from sglang.srt.model_loader.utils import get_model_architecture

        model_cls, _ = get_model_architecture(draft_model_config)
        return resolve_sliding_layer_window_size(model_cls, draft_model_config)

    def _all_window_dflash_miss(self, draft_model_config, *, draft_backend):
        from sglang.srt.mem_cache.layout.fused_draft import WindowMiss
        from sglang.srt.speculative.dflash_utils import get_dflash_layer_types

        mc = draft_model_config
        spec = get_spec()
        parallel = get_parallel()
        if not get_platform().is_cuda:
            return WindowMiss(reason="window placement needs CUDA")
        if not self.spec_algorithm.is_dflash():
            return WindowMiss(reason="window placement needs DFLASH")
        if not self._unified_window_and_state()[0]:
            return WindowMiss(reason="the target has no sliding-window sub-pool")
        if self.is_hybrid_swa_compress:
            return WindowMiss(
                reason="window placement does not support a compressed hybrid-SWA "
                "target"
            )
        if self.use_mla_backend or mc.attention_arch == AttentionArch.MLA:
            return WindowMiss(reason="window placement does not support MLA")
        if mc.disable_hybrid_swa_memory:
            return WindowMiss(reason="hybrid SWA memory is disabled")
        if spec.speculative_draft_window_size is not None:
            return WindowMiss(
                reason="--speculative-draft-window-size="
                f"{spec.speculative_draft_window_size} is set"
            )
        if get_model().kv_cache_dtype not in _PLAIN_KV_DTYPES:
            return WindowMiss(
                reason=f"--kv-cache-dtype={get_model().kv_cache_dtype} is not one "
                f"of {list(_PLAIN_KV_DTYPES)}"
            )
        if spec.speculative_draft_kv_cache_dtype not in (None, *_PLAIN_KV_DTYPES):
            return WindowMiss(
                reason="--speculative-draft-kv-cache-dtype="
                f"{spec.speculative_draft_kv_cache_dtype} is not one of "
                f"{list(_PLAIN_KV_DTYPES)}"
            )
        if parallel.attn_dp_enabled:
            return WindowMiss(reason="attention DP is enabled")
        if parallel.attn_cp_size != 1:
            return WindowMiss(reason=f"attention CP size is {parallel.attn_cp_size}")
        if parallel.attn_dcp_size != 1:
            return WindowMiss(reason=f"attention DCP size is {parallel.attn_dcp_size}")
        if draft_backend not in _WINDOW_DRAFT_BACKENDS:
            return WindowMiss(
                reason=f"the draft attention backend {draft_backend!r} is not one "
                f"of {list(_WINDOW_DRAFT_BACKENDS)}"
            )
        # DFlashAttention sizes K/V from the regular geometry; a window band
        # sizes its rows from the swa_* one.
        if mc.get_swa_num_kv_heads(1) != mc.get_num_kv_heads(1) or (
            mc.swa_head_dim,
            mc.swa_v_head_dim,
        ) != (mc.head_dim, mc.v_head_dim):
            return WindowMiss(
                reason="the draft's sliding-window KV geometry differs from its "
                "regular one"
            )
        layer_types = get_dflash_layer_types(mc.hf_config)
        if layer_types is None:
            return WindowMiss(
                reason="the draft declares no layer_types", fixable_by_draft=True
            )
        if not len(layer_types) == mc.num_hidden_layers > 0:
            return WindowMiss(
                reason=f"the draft declares {len(layer_types)} layer types for "
                f"{mc.num_hidden_layers} layers",
                fixable_by_draft=True,
            )
        if not all(kind == "sliding_attention" for kind in layer_types):
            return WindowMiss(
                reason="not every draft layer declares sliding_attention",
                fixable_by_draft=True,
            )
        return None

    def _draft_window_layers(self, draft_model_config, *, draft_backend) -> tuple:
        from sglang.srt.mem_cache.layout.fused_draft import (
            WindowMiss,
            draft_swa_layer_ids,
        )

        swa_ids = draft_swa_layer_ids(draft_model_config)
        if swa_ids:
            return (
                swa_ids,
                self._draft_sliding_layer_window(draft_model_config),
                None,
            )
        miss = self._all_window_dflash_miss(
            draft_model_config, draft_backend=draft_backend
        )
        if miss is not None:
            return (), None, miss
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            resolve_sliding_layer_window_size,
        )
        from sglang.srt.model_loader.utils import get_model_architecture

        model_cls, _ = get_model_architecture(draft_model_config)
        window = resolve_sliding_layer_window_size(model_cls, draft_model_config)
        # sliding_window 1 resolves to window_left 0, which no window band holds.
        if window is None or window <= 0:
            return (
                (),
                None,
                WindowMiss(
                    reason=f"the draft's sliding window resolves to {window}",
                    fixable_by_draft=True,
                ),
            )
        return tuple(range(draft_model_config.num_hidden_layers)), window, None

    def _fused_draft_decision(self):
        """Place each draft kind by lifetime and price its own row geometry.

        An empty decision means this worker has no target-owned draft storage.
        Invalid declarations are reported before the unified arena is built.
        """
        from sglang.srt.mem_cache.layout.fused_draft import (
            FusedDraftDecision,
            draft_kv_profile,
            place_fused_draft,
            window_sharing_refusal,
        )
        from sglang.srt.mem_cache.layout.token_major import store_dtype_for

        aux = self.spec_aux_config
        host_has_fusable_full_pool = (
            self.is_hybrid_swa or self.mambaish_config is not None
        )
        if not (
            get_memory().enable_unified_memory
            and host_has_fusable_full_pool
            and not self.is_draft_worker
            and (
                self.spec_algorithm.is_eagle() or self.spec_algorithm.is_dflash_family()
            )
            and aux.draft_kv_num_layers
            and aux.draft_model_config is not None
        ):
            return FusedDraftDecision()
        # The draft runner's backend, resolved as its worker will, enters the
        # worker's own KV dtype rules below. The published draft backend
        # carries model-hook declarations.
        if self.spec_algorithm.is_dflash_family():
            from sglang.srt.speculative.draft_worker_common import (
                resolve_draft_worker_attention_backend,
            )

            draft_backend = resolve_draft_worker_attention_backend(
                algo_label="DFLASH" if self.spec_algorithm.is_dflash() else None
            )
        else:
            draft_backend = get_spec().speculative_draft_attention_backend
        draft_backends = (
            (draft_backend,) if draft_backend is not None else attention_backends()
        )
        execution_by_backend = {
            backend: attention_dcp_size(
                backend=backend,
                model_config=aux.draft_model_config,
                dcp_size=get_parallel().attn_dcp_size,
                is_draft_worker=True,
                is_dspark=self.spec_algorithm.is_dspark(),
                is_hip=_is_hip,
            )
            for backend in draft_backends
        }
        if execution_by_backend.get("triton", 1) > 1:
            return FusedDraftDecision(
                declined=(
                    "Triton draft attention with DCP does not translate unified KV "
                    "read indices and write locations. Select a draft backend with "
                    "replicated execution or disable unified memory."
                )
            )
        execution_widths = set(execution_by_backend.values())
        if len(execution_widths) != 1:
            return FusedDraftDecision(
                declined="draft prefill and decode backends use different DCP widths"
            )
        window_layer_ids, window, window_miss = self._draft_window_layers(
            aux.draft_model_config, draft_backend=draft_backend
        )
        profile = draft_kv_profile(
            aux.draft_model_config,
            num_layers=int(aux.draft_kv_num_layers),
            attn_tp_size=self.draft_attn_tp_size,
            dcp_size=execution_widths.pop(),
            # A DFLASH-family draft config inherits the target's NEXTN depth
            # count; its draft is one block, replicated per runner.
            num_depths=None if self.spec_algorithm.is_eagle() else 1,
            window=window,
            window_layer_ids=window_layer_ids,
        )
        num_runners = (
            int(get_spec().speculative_num_steps)
            if self.model_config.is_multi_layer_eagle
            else 1
        )
        # The region holds the draft's KV in the dtype its runner will resolve
        # (rechecked at bind); regions have their own typed views, so it may
        # differ from the host's.
        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

        kv_cache_dtype = get_model().kv_cache_dtype
        draft_kv_cache_dtype = get_spec().speculative_draft_kv_cache_dtype
        resolves_auto = (
            draft_kv_cache_dtype if draft_kv_cache_dtype is not None else kv_cache_dtype
        ) == "auto"
        region_kv_label, region_kv_dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=kv_cache_dtype,
            quant_config=(
                _draft_quant_config(aux.draft_model_config) if resolves_auto else None
            ),
            model_dtype=aux.draft_model_config.dtype,
            is_draft_worker=True,
            is_dflash=self.spec_algorithm.is_dflash_family(),
            speculative_draft_attention_backend=draft_backend,
            speculative_draft_kv_cache_dtype=draft_kv_cache_dtype,
            model_config=aux.draft_model_config,
        )
        if region_kv_label == "mxfp8":
            # A draft region stores no block scales, and a draft view reads none.
            return FusedDraftDecision(
                declined=(
                    "the draft would store its KV cache as mxfp8, which a fused draft "
                    "region does not hold; pass --speculative-draft-kv-cache-dtype "
                    "bf16 or fp8_e4m3"
                )
            )
        ctx = self._placement_context()
        decision = place_fused_draft(
            profile=profile,
            num_runners=num_runners,
            ctx=ctx,
            store_dtype=store_dtype_for(region_kv_dtype),
            kv_dtype=region_kv_dtype,
        )

        if decision.placement is None:
            return decision
        # PD transfer of a fused draft is validated only for drafts riding in
        # the target's window sub-pools.
        refusal = (
            window_sharing_refusal(
                placement=decision.placement,
                profile=profile,
                ctx=ctx,
                window_miss=window_miss,
            )
            if get_disagg().disaggregation_mode != "null"
            else None
        )
        if refusal is not None:
            return FusedDraftDecision(
                declined=(
                    "PD disaggregation with unified memory supports a speculative "
                    "draft only when all its layers share the target's "
                    f"sliding-window sub-pools; {refusal}"
                )
            )
        draft = aux.draft_model_config
        return msgspec.structs.replace(
            decision,
            placement=msgspec.structs.replace(
                decision.placement,
                source=(draft.model_path, draft.revision),
            ),
        )

    def _replayssm_spec_model(self) -> bool:
        if not get_exec().mamba.enable_linear_replayssm_spec:
            return False
        return (
            self.hybrid_gdn_config is not None
            or self.hybrid_kda_config is not None
            or self._mamba2_replayssm_spec()
        )

    def _mamba2_replayssm_spec(self) -> bool:
        return (
            get_exec().mamba.enable_linear_replayssm_spec
            and self.mambaish_config is not None
            and self.mambaish_config.mamba2_cache_params.is_mamba2_ssd
        )

    def fused_entry_bytes(self, sub_pool_name: str) -> Optional[int]:
        """Per-token bytes of ``sub_pool_name``'s fused entry (host + draft +
        pad), from the same plan the pool is built from, so the priced and
        allocated entries agree; None when the draft does not fuse into that
        sub-pool."""
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage

        placement = self._fused_draft_decision().placement
        if placement is None:
            return None
        if sub_pool_name not in placement.parts:
            return None
        plan = plan_kv_storage(
            self._kv_layer_decls(), page_size=self.page_size, fused_draft=placement
        )
        return plan.sub_pool(sub_pool_name).spec.entry_bytes()

    def target_window_sub_pool(self) -> Optional[str]:
        """The sub-pool of the longest window the target's layers declare: the
        window the single-window sizing prices. None without a unified pool,
        whose declarations a model that cannot build one may not support."""
        if not get_memory().enable_unified_memory:
            return None
        from sglang.srt.mem_cache.kv.decl import primary_window, window_sub_pool_name

        windows = self._unified_target_windows()
        return window_sub_pool_name(primary_window(windows)) if windows else None

    def _fused_draft_for_pool_factory(self, decision):
        """The placement a pool factory is handed. It logs the decision it
        returns, so the boot log shows whether fusion engaged or why not."""
        from sglang.srt.mem_cache.layout.fused_draft import describe_draft_parts

        if decision.placement is None:
            if decision.declined is not None:
                raise ValueError(
                    f"invalid unified draft storage declaration: {decision.declined}"
                )
            return None
        placement = decision.placement
        if decision.note is not None:
            logger.info(
                "[unified-memory-pool] fused draft placement: %s", decision.note
            )
        for host in placement.hosts():
            logger.info(
                "[unified-memory-pool] %s",
                describe_draft_parts(
                    host,
                    placement.parts[host],
                    [
                        tuple(placement.lanes_for(r, host))
                        for r in range(len(placement.runners))
                    ],
                ),
            )
        return placement

    def _validate_prefill_only_disable_kv_cache_pool_family(
        self,
        is_dsa_model: bool,
        is_compressed_kv_model: bool,
        current_platform,
    ):
        if not get_schedule().prefill_only_disable_kv_cache or self.is_draft_worker:
            return

        unsupported_pool_family = None
        if is_compressed_kv_model:
            unsupported_pool_family = "DeepSeekV4TokenToKVPool"
        elif (
            current_platform.is_out_of_tree()
            and not self.mambaish_config
            and not current_platform.capabilities.prefill_only_noop_kv_pool
        ):
            unsupported_pool_family = "out-of-tree platform KV pool"
        elif (
            get_exec().kernel.attention_backend == "ascend" and not self.mambaish_config
        ):
            unsupported_pool_family = "NPU/Ascend KV pool"
        elif self.use_mla_backend and self.is_hybrid_swa:
            unsupported_pool_family = "hybrid DSA/MLA-SWA KV pool"
        elif self.use_mla_backend and is_dsa_model:
            unsupported_pool_family = "DSA/MLA KV pool"
        elif self.use_mla_backend and not self.mambaish_config:
            unsupported_pool_family = "MLA KV pool"
        elif self.is_hybrid_swa:
            unsupported_pool_family = "SWA KV pool"
        elif self.mambaish_config:
            unsupported_pool_family = "hybrid linear/Mamba KV pool"
        elif is_float4_e2m1fn_x2(self.kv_cache_dtype):
            unsupported_pool_family = "FP4 MHA KV pool"

        if unsupported_pool_family is not None:
            raise RuntimeError(
                "--prefill-only-disable-kv-cache is not supported for "
                f"{unsupported_pool_family}. Supported configurations today: plain MHA "
                "models on CUDA (or on an out-of-tree platform declaring "
                "prefill_only_noop_kv_pool) with the FA (fa3/fa4) prefill backend, "
                "--is-embedding, --chunked-prefill-size=-1, --disable-radix-cache, no "
                "context-parallel attention, no HiSparse, and --kv-cache-dtype not in "
                "{nvfp4, fp4_mx_block16, fp4_e4m3_block16}."
            )

    def _req_pool_rows(self, max_running_requests: int) -> int:
        """Request rows; v2 doc split keeps one more per request for a retained window."""
        if is_unlimited_ocr_v2(self.model_config.hf_config) and get_mm().uocr_doc_split:
            return 2 * max_running_requests
        return max_running_requests

    def _req_pool_pre_alloc_size(self) -> int:
        """Pre-alloc rows of a PD decode req pool (0 for any other pool)."""
        disagg = get_disagg()
        # A flip-capable prefill needs the decode pool shape, and the extra-slot
        # default is only computed for a decode launch.
        if disagg.enable_pd_role_switch:
            return disagg.disaggregation_decode_extra_slots or 0
        if disagg.disaggregation_mode == "decode":
            return disagg.disaggregation_decode_extra_slots
        return 0

    def _build_req_to_token_pool(self, *, max_num_reqs: int) -> ReqToTokenPool:
        req_to_token_row_width = get_req_to_token_row_width(
            self.model_config.context_len
        )

        disagg = get_disagg()
        if disagg.disaggregation_mode == "decode" or disagg.enable_pd_role_switch:
            pre_alloc_size = self._req_pool_pre_alloc_size()
            if self.mambaish_config:
                return self._build_hybrid_mamba_decode_req_pool(
                    max_num_reqs=max_num_reqs,
                    req_to_token_row_width=req_to_token_row_width,
                    pre_alloc_size=pre_alloc_size,
                )
            return self._build_decode_req_pool(
                max_num_reqs=max_num_reqs,
                req_to_token_row_width=req_to_token_row_width,
                pre_alloc_size=pre_alloc_size,
            )

        if self.mambaish_config:
            return self._build_hybrid_req_pool(
                max_num_reqs=max_num_reqs,
                req_to_token_row_width=req_to_token_row_width,
            )
        return self._build_default_req_pool(
            max_num_reqs=max_num_reqs,
            req_to_token_row_width=req_to_token_row_width,
        )

    def _get_mamba_layer_ids_for_req_pool(self) -> list:
        # Target layers on this rank only; a draft holding linear state gets its own
        # pool via clone_with_new_mamba.
        return [
            i
            for i in self.mambaish_config.mamba2_cache_params.layers
            if self.layer_info.start_layer <= i < self.layer_info.end_layer
        ]

    def _get_ple_req_pool_kwargs(self) -> dict[str, Any]:
        from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

        if not isinstance(self.mambaish_config, Qwen4ExpTextConfig):
            return {}
        short_conv_layer_ids = [
            i
            for i in self.mambaish_config.short_conv_layer_ids
            if self.layer_info.start_layer <= i < self.layer_info.end_layer
        ]
        return {
            "short_conv_layer_ids": short_conv_layer_ids,
            "short_conv_state_shape": (
                self.mambaish_config.short_conv_state_shape
                if short_conv_layer_ids
                else None
            ),
            "ngram_context_len": (
                self.mambaish_config.ngram_context_len if short_conv_layer_ids else 0
            ),
            "ngram_eos_token_id": int(self.mambaish_config.eos_token_id),
        }

    def _build_hybrid_mamba_decode_req_pool(
        self,
        *,
        max_num_reqs: int,
        req_to_token_row_width: int,
        pre_alloc_size: int,
    ) -> ReqToTokenPool:
        from sglang.srt.disaggregation.decode import (
            HybridMambaDecodeReqToTokenPool,
        )
        from sglang.srt.layers.attention.linear.utils import max_verify_batch_size

        req_to_token_pool = HybridMambaDecodeReqToTokenPool(
            size=max_num_reqs,
            row_width=req_to_token_row_width,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            cache_params=self.mambaish_config.mamba2_cache_params,
            mamba_layer_ids=self._get_mamba_layer_ids_for_req_pool(),
            speculative_num_draft_tokens=max_speculative_num_draft_tokens(),
            speculative_eagle_topk=get_spec().speculative_eagle_topk,
            enable_mamba_extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
            pre_alloc_size=pre_alloc_size,
            enable_overlap_schedule=not get_schedule().disable_overlap_schedule,
            mamba_size=get_schedule().max_mamba_cache_size,
            start_layer=self.layer_info.start_layer,
            **self._get_ple_req_pool_kwargs(),
            linear_replayssm_cache_len=get_exec().mamba.linear_replayssm_cache_len,
            mamba_envelope_layout=get_memory().enable_page_major_kv_layout,
            # Other mamba-ish models (lightning, ...) run with the flag set
            # stay byte-identical to flag-off.
            enable_linear_replayssm_spec=self._replayssm_spec_model(),
            enable_linear_lossless_verify=self._linear_lossless_verify_enabled(),
            replayssm_request_ring=(
                host_only_mamba_checkpoint() and self.hybrid_kda_config is not None
            ),
            allocate_intermediate_ssm=self.allocate_intermediate_ssm,
            max_verify_batch_size=max_verify_batch_size(max_num_reqs),
            mamba_post_capture=self.post_capture_mamba_active,
        )
        return req_to_token_pool

    def _build_decode_req_pool(
        self,
        *,
        max_num_reqs: int,
        req_to_token_row_width: int,
        pre_alloc_size: int,
    ) -> ReqToTokenPool:
        if _is_npu and is_deepseek_v4(self.model_config.hf_config):
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
                DSV4NPUDecodeReqToTokenPool as DecodeReqToTokenPool,
            )
        else:
            from sglang.srt.disaggregation.decode import DecodeReqToTokenPool

        req_to_token_pool = DecodeReqToTokenPool(
            size=max_num_reqs,
            row_width=req_to_token_row_width,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            pre_alloc_size=pre_alloc_size,
        )
        return req_to_token_pool

    def _build_hybrid_req_pool(
        self,
        *,
        max_num_reqs: int,
        req_to_token_row_width: int,
    ) -> ReqToTokenPool:
        req_to_token_pool = HybridReqToTokenPool(
            size=max_num_reqs,
            mamba_size=get_schedule().max_mamba_cache_size,
            mamba_spec_state_size=max_num_reqs,
            row_width=req_to_token_row_width,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            cache_params=self.mambaish_config.mamba2_cache_params,
            mamba_layer_ids=self._get_mamba_layer_ids_for_req_pool(),
            enable_mamba_extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
            enable_mamba_extra_buffer_lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
            **self._get_ple_req_pool_kwargs(),
            speculative_num_draft_tokens=(
                None
                if _pd_prefill_skips_mamba_spec_state()
                else max_speculative_num_draft_tokens()
            ),
            speculative_eagle_topk=get_spec().speculative_eagle_topk,
            enable_overlap_schedule=not get_schedule().disable_overlap_schedule,
            start_layer=self.layer_info.start_layer,
            enable_linear_replayssm=get_exec().mamba.enable_linear_replayssm,
            linear_replayssm_cache_len=get_exec().mamba.linear_replayssm_cache_len,
            mamba_envelope_layout=get_memory().enable_page_major_kv_layout,
            # Other mamba-ish models (lightning, ...) run with the flag set
            # stay byte-identical to flag-off.
            enable_linear_replayssm_spec=self._replayssm_spec_model(),
            enable_linear_lossless_verify=self._linear_lossless_verify_enabled(),
            replayssm_request_ring=(
                host_only_mamba_checkpoint() and self.hybrid_kda_config is not None
            ),
            allocate_intermediate_ssm=self.allocate_intermediate_ssm,
            mamba_post_capture=self.post_capture_mamba_active,
            mamba_min_slots=self._post_capture_mamba_min_slots(max_num_reqs),
        )
        return req_to_token_pool

    def _build_default_req_pool(
        self,
        *,
        max_num_reqs: int,
        req_to_token_row_width: int,
    ) -> ReqToTokenPool:
        # DSV4 on NPU needs an extended ReqToTokenPool holding per-req
        # swa/c4/c128/c{4,128}_state tables; others stay on the stock one.
        req_to_token_pool_cls = ReqToTokenPool
        if _is_npu and is_deepseek_v4(self.model_config.hf_config):
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
                DSV4NPUReqToTokenPool,
            )

            req_to_token_pool_cls = DSV4NPUReqToTokenPool

        req_to_token_pool = req_to_token_pool_cls(
            size=max_num_reqs,
            row_width=req_to_token_row_width,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
        )
        return req_to_token_pool

    def _build_token_to_kv_pool(
        self,
        *,
        sizes: _PoolSizes,
        is_dsa_model: bool,
        is_compressed_kv_model: bool,
        req_to_token_pool: ReqToTokenPool,
        state: Optional[StateStorage] = None,
    ) -> KVCache:
        # MTP drafts sharing the target's sharded allocator need the same shard
        # layout with separate KV storage. Handle them before the normal pool
        # dispatch; targets and drafts without that allocator fall through.
        mtp_pool = self._build_mtp_kv_shard_pool(
            sizes=sizes,
            is_dsa_model=is_dsa_model,
            is_compressed_kv_model=is_compressed_kv_model,
        )
        if mtp_pool is not None:
            return mtp_pool

        # Page-granularity envelope layout for the MHA-shaped (full / SWA) pools,
        # selected by swapping in the PageMajorMHATokenToKVPool subclass. The
        # default keeps upstream's per-layer layout. The Mamba state pool is routed
        # separately via `mamba_envelope_layout` on the req-to-token pool above.
        enable_page_major = self._page_major_enabled()
        mha_pool_class = self._resolve_kv_pool_class(
            kind="mha",
            default=(
                PageMajorMHATokenToKVPool if enable_page_major else MHATokenToKVPool
            ),
        )
        mla_pool_class = self._resolve_kv_pool_class(
            kind="mla", default=MLATokenToKVPool
        )
        dsa_pool_class = self._resolve_kv_pool_class(
            kind="dsa", default=DSATokenToKVPool
        )
        if (
            is_float4_e2m1fn_x2(self.kv_cache_dtype)
            or self.kv_cache_dtype_str == "mxfp8"
        ):
            reject_out_of_tree_path(
                current_platform, subsystem="the block-scaled (fp4 / mxfp8) KV pool"
            )

        if is_compressed_kv_model:
            reject_out_of_tree_path(
                current_platform, subsystem="the DeepSeek-V4 KV pool"
            )
            token_to_kv_pool = self._build_dsv4_kv_pool(
                max_running_requests=sizes.max_running_requests,
                full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                c4_max_total_num_tokens=sizes.c4_max_total_num_tokens,
                c128_max_total_num_tokens=sizes.c128_max_total_num_tokens,
                c4_state_pool_size=sizes.c4_state_pool_size,
                c128_state_pool_size=sizes.c128_state_pool_size,
                c4_state_dtype=sizes.c4_state_dtype,
                c128_state_dtype=sizes.c128_state_dtype,
                req_to_token_pool=req_to_token_pool,
            )
        elif (
            get_exec().kernel.attention_backend == "ascend" and not self.mambaish_config
        ):
            self._reject_registered_kv_cache_dtype(pool="the Ascend KV pool")
            if self.is_hybrid_swa:
                token_to_kv_pool = self._build_ascend_swa_kv_pool(
                    full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                    swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                )
            elif is_minimax_sparse(self.model_config.hf_config):
                token_to_kv_pool = self._build_ascend_minimax_sparse_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                )
            elif self.use_mla_backend:
                token_to_kv_pool = self._build_ascend_mla_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                    max_running_requests=req_to_token_pool.req_to_token.shape[0],
                    is_dsa_model=is_dsa_model,
                )
            else:
                token_to_kv_pool = self._build_ascend_mha_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                )
        elif self.use_mla_backend and self.is_hybrid_swa:
            token_to_kv_pool = self._build_hybrid_mla_swa_kv_pool(
                full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                is_dsa_model=is_dsa_model,
                mla_pool_class=mla_pool_class,
                dsa_pool_class=dsa_pool_class,
            )
        elif selects_dsa_kv_pool(self):
            token_to_kv_pool = self._build_dsa_kv_pool(
                max_total_num_tokens=sizes.max_total_num_tokens,
                max_running_requests=req_to_token_pool.req_to_token.shape[0],
                dsa_pool_class=dsa_pool_class,
            )
        elif self.use_mla_backend and not self.mambaish_config:
            assert not is_dsa_model
            if is_float4_e2m1fn_x2(self.kv_cache_dtype):
                token_to_kv_pool = self._build_mla_fp4_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                )
            else:
                token_to_kv_pool = self._build_mla_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                    mla_pool_class=mla_pool_class,
                )
        else:
            if self.is_hybrid_swa:
                token_to_kv_pool = self._build_hybrid_swa_kv_pool(
                    full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                    swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                    mha_pool_class=mha_pool_class,
                )
            elif is_minimax_sparse(self.model_config.hf_config):
                reject_out_of_tree_path(
                    current_platform, subsystem="the MiniMax sparse-index KV pool"
                )
                token_to_kv_pool = self._build_minimax_sparse_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                )
            elif is_unlimited_ocr_v2(self.model_config.hf_config):
                self._reject_registered_kv_cache_dtype(
                    pool="the Unlimited-OCR-v2 KV pool"
                )
                token_to_kv_pool = self._build_unlimited_ocr_v2_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                )
            elif self.mambaish_config:
                token_to_kv_pool = self._build_hybrid_linear_kv_pool(
                    max_total_num_tokens=sizes.max_total_num_tokens,
                    req_to_token_pool=req_to_token_pool,
                    state_pool=None if state is None else state.pool,
                    mha_pool_class=mha_pool_class,
                    mla_pool_class=mla_pool_class,
                    dsa_pool_class=dsa_pool_class,
                )
            else:
                quant_method = self._build_mha_quant_method(
                    num_layers=self.layer_info.num_effective_layers
                )
                if quant_method is not None and is_float4_e2m1fn_x2(
                    self.kv_cache_dtype
                ):
                    assert not enable_page_major, (
                        "page-major KV layout is not supported with fp4 KV cache"
                    )
                follows_target_swa = self._draft_follows_target_swa()
                token_to_kv_pool = self._build_mha_kv_pool(
                    max_total_num_tokens=(
                        self.memory_pool_config.swa_max_total_num_tokens
                        if follows_target_swa
                        else sizes.max_total_num_tokens
                    ),
                    mha_pool_class=mha_pool_class,
                    quant_method=quant_method,
                )
                if follows_target_swa:
                    token_to_kv_pool.follows_target_swa_ids = True
                    logger.info(
                        "DFLASH draft KV pool follows the target's SWA ids: "
                        "%d rows (target full pool %d rows)",
                        token_to_kv_pool.size,
                        sizes.max_total_num_tokens,
                    )
        return token_to_kv_pool

    def _draft_follows_target_swa(self) -> bool:
        """Whether this draft pool takes the target's sliding-window ids, as the
        target decided when it priced the pools."""
        return (
            self.is_draft_worker
            and self.memory_pool_config is not None
            and self.memory_pool_config.dflash_draft_follows_swa
        )

    def _build_mtp_kv_shard_pool(
        self, *, sizes: _PoolSizes, is_dsa_model: bool, is_compressed_kv_model: bool
    ) -> Optional[KVCache]:
        """Build a draft pool in its target's logical space, with its own KV.

        The shared allocator fixes owner placement; target and draft retain
        independent latent/indexer buffers, scratch and gather streams.
        """
        if not self.is_draft_worker:
            return None

        target_pool = get_shared_kv_shard_pool(self)
        if target_pool is None:
            return None

        if (
            self.spec_algorithm != SpeculativeAlgorithm.EAGLE
            or (self.model_config.num_nextn_predict_layers or 0) <= 0
            or get_spec().enable_multi_layer_eagle
        ):
            raise ValueError(
                "Shared KV sharding supports only an EAGLE MTP draft runner."
            )
        if get_parallel().attn_dcp_size > 1:
            raise ValueError("MTP KV sharding is incompatible with DCP.")
        if (
            is_compressed_kv_model
            or self.is_hybrid_swa
            or self.mambaish_config is not None
            or self.sliding_window_size is not None
            or is_minimax_sparse(self.model_config.hf_config)
            or current_platform.is_out_of_tree()
            or _is_npu
        ):
            raise ValueError("MTP KV sharding supports only MLA, DSA and MHA pools.")
        if (
            self.post_capture_kv_active
            or get_memory().enable_page_major_kv_layout
            or self.kv_cache_dtype_str == "mxfp8"
            or is_float4_e2m1fn_x2(self.kv_cache_dtype)
        ):
            raise ValueError("MTP KV sharding requires the plain per-layer KV layout.")
        if (
            self.page_size != target_pool.page_size
            or self.pool_page_size != target_pool.page_size
        ):
            raise ValueError(
                "MTP and target KV pools must use the same physical page size."
            )
        if sizes.max_total_num_tokens != target_pool.size:
            raise ValueError(
                "MTP and target sharded KV pools must have the same per-rank capacity."
            )
        target_is_mla = isinstance(target_pool, PageInterleaveMLATokenToKVPool)
        if is_dsa_model != isinstance(target_pool, PageInterleaveDSATokenToKVPool):
            raise ValueError("MTP and target must use the same DSA indexer layout.")
        if self.use_mla_backend != target_is_mla or not isinstance(
            target_pool,
            (PageInterleaveMLATokenToKVPool, PageInterleaveMHATokenToKVPool),
        ):
            raise ValueError(
                "MTP and target KV pools must use the same attention geometry."
            )
        fields = (
            ("kv_lora_rank", "qk_rope_head_dim")
            if self.use_mla_backend
            else ("head_dim", "v_head_dim")
        )
        if (
            self.kv_cache_dtype != target_pool.dtype
            or any(
                getattr(self.model_config, name) != getattr(target_pool, name)
                for name in fields
            )
            or (
                not self.use_mla_backend
                and self.model_config.get_num_kv_heads(get_parallel().attn_tp_size)
                != target_pool.head_num
            )
        ):
            raise ValueError(
                "MTP and target KV pools must use the same KV geometry and dtype."
            )

        kwargs = dict(
            size=target_pool.size,
            page_size=target_pool.page_size,
            dtype=self.kv_cache_dtype,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            shard_spec=target_pool.shard_spec,
            shard_group=target_pool.shard_group,
        )
        if is_dsa_model:
            index_head_dim = get_dsa_index_head_dim(self.model_config.hf_config)
            if (
                get_dsa_index_kpool(self.model_config.hf_config) != 1
                or get_dsa_index_kpool_compress(self.model_config.hf_config)
                or index_head_dim != target_pool.index_head_dim
                or calculate_mla_kv_cache_dim(
                    model_config=self.model_config, kv_cache_dtype=self.kv_cache_dtype
                )
                != target_pool.kv_cache_dim
            ):
                raise ValueError("MTP and target must use matching DSA cache geometry.")
            # NextN owns its indexer even when the corresponding target depth
            # shares top-k with a preceding target layer.
            return PageInterleaveDSATokenToKVPool(
                **kwargs,
                kv_lora_rank=self.model_config.kv_lora_rank,
                qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                kv_cache_dim=target_pool.kv_cache_dim,
                index_head_dim=index_head_dim,
                index_kpool=1,
                use_fp4_indexer=target_pool.use_fp4_indexer,
            )
        if self.use_mla_backend:
            return PageInterleaveMLATokenToKVPool(
                **kwargs,
                kv_lora_rank=self.model_config.kv_lora_rank,
                qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            )
        return PageInterleaveMHATokenToKVPool(
            **kwargs,
            head_num=target_pool.head_num,
            head_dim=self.model_config.head_dim,
            v_head_dim=self.model_config.v_head_dim,
        )

    def _build_dsv4_kv_pool(
        self,
        *,
        max_running_requests: int,
        full_max_total_num_tokens: int,
        swa_max_total_num_tokens: Optional[int],
        c4_max_total_num_tokens: int,
        c128_max_total_num_tokens: int,
        c4_state_pool_size: int,
        c128_state_pool_size: int,
        c4_state_dtype: Optional[torch.dtype],
        c128_state_dtype: Optional[torch.dtype],
        req_to_token_pool: ReqToTokenPool,
    ) -> KVCache:
        swa_page_size = get_schedule().page_size
        if not _is_npu:
            assert swa_page_size == 256, "In paged swa mode, page_size must be 256."

        if self.is_draft_worker:
            compression_ratios = [
                COMPRESS_RATIO_NEXTN_LAYER
            ] * self.layer_info.num_effective_layers
            kv_source_layers = []
        else:
            compression_ratios = self.model_config.compress_ratios
            kv_source_layers = list(self.model_config.hf_config.kv_source_layer_ids)

        # NPU keeps its PA_ND KV-pool subclass, while Compressor state sizing
        # follows the same fixed ring ownership as GPU. Do not replace the
        # configurator's C4-SWA/C128-request budgets with a paged allocator
        # estimate: arch22 cache_mode=2 consumes explicit flat state_locs.
        layer_shard_kwargs = {}
        if _is_npu:
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
                DSV4NPUTokenToKVPool,
            )

            pool_cls = DSV4NPUTokenToKVPool
            kv_layout_kwargs = {}
            if self.is_draft_worker:
                # Draft rows are read by the V4 sparse-attention op, so pin the
                # pool generation instead of relying on ``compression_ratios``
                # having been emptied to ``[0] * layers`` above.
                kv_layout_kwargs = {"npu_window_generation": "v4"}
            from sglang.srt.layers.cp.utils import get_dsv4_cp_layer_shard_info

            shard_rank, shard_size = get_dsv4_cp_layer_shard_info(self)
            if shard_rank is not None:
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_cache_layer_split import (
                    LayerSplitDSV4NPUTokenToKVPool,
                )

                pool_cls = LayerSplitDSV4NPUTokenToKVPool
                layer_shard_kwargs = dict(
                    layer_shard_rank=shard_rank, layer_shard_size=shard_size
                )
        else:
            pool_cls = DeepSeekV4TokenToKVPool
            kv_layout, compressed_kv_layout = select_dsv4_kv_layout()
            kv_layout_kwargs = dict(
                kv_layout=kv_layout, compressed_kv_layout=compressed_kv_layout
            )
            if self.model_config.mla_layer_ids:
                from sglang.srt.mem_cache.ernie55_memory_pool import (
                    Ernie5_5TokenToKVPool,
                )

                pool_cls = Ernie5_5TokenToKVPool
                kv_layout_kwargs.update(
                    pool_cls.stage_kwargs(
                        self.model_config.hf_config,
                        self.layer_info.start_layer,
                        self.layer_info.end_layer,
                    )
                )

        unified_fp8 = unified_fp8_for_dsv4_pool(
            is_draft_worker=self.is_draft_worker,
            spec_algorithm=self.spec_algorithm,
        )

        token_to_kv_pool = pool_cls(
            max_num_reqs=max_running_requests,
            # SWA ring is indexed by req_pool_idx; PD decode inflates req_to_token
            # past max_running_requests (pre-alloc), so size to the real capacity.
            num_req_slots=req_to_token_pool.req_to_token.shape[0],
            swa_size=swa_max_total_num_tokens,
            c4_size=c4_max_total_num_tokens,
            c128_size=c128_max_total_num_tokens,
            c4_state_pool_size=c4_state_pool_size,
            c128_state_pool_size=c128_state_pool_size,
            page_size=self.pool_page_size,
            swa_page_size=swa_page_size,
            sliding_window=self.model_config.window_size,
            dtype=self.kv_cache_dtype,
            c4_state_dtype=c4_state_dtype,
            c128_state_dtype=c128_state_dtype,
            qk_nope_head_dim=self.model_config.qk_nope_head_dim,
            qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            indexer_head_dim=self.model_config.index_head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            compression_ratios=compression_ratios,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            enable_hisparse=get_memory().enable_hisparse,
            online_mtp_max_draft_tokens=(max_speculative_num_draft_tokens() or 0),
            unified_fp8=unified_fp8,
            kv_source_layers=kv_source_layers,
            full_size=full_max_total_num_tokens,
            # Register swa_valid_from as PD request-row state on every platform;
            # a PD decode (barred from the encoder window) misses its peer's mark.
            is_draft_worker=self.is_draft_worker,
            **kv_layout_kwargs,
            **layer_shard_kwargs,
        )
        if not self.is_draft_worker:
            # Fresh rows include beam slots and PD preallocation. Reused rows
            # retain their current history; retraction has its own replay reset.
            # TODO(ch-wan): these C4 ring and request-window resets race the row's
            # previous forward; run them in the next forward, as `reset_new_rows` does.
            def reset_request_rows(rows):
                if token_to_kv_pool._unified_kv:
                    token_to_kv_pool.clear_c4_req_states(rows)
                if token_to_kv_pool.request_window_memory is not None:
                    token_to_kv_pool.request_window_memory.reset_rows(rows)

            req_to_token_pool.register_on_alloc_rows(reset_request_rows)
        return token_to_kv_pool

    def _page_major_enabled(self) -> bool:
        enable_page_major = get_memory().enable_page_major_kv_layout
        if self.is_draft_worker and get_memory().enable_unified_memory:
            # Page-major is a target-pool layout choice; the draft backend
            # reads the plain per-layer contiguous layout.
            enable_page_major = False
        return enable_page_major

    def _resolve_kv_pool_class(self, *, kind: KVPoolKind, default: type) -> type:
        pool_cls = current_platform.get_kv_pool_cls(kind=kind)
        if pool_cls is None:
            if registered_kv_cache_storage_dtype(self.kv_cache_dtype_str) is None:
                return default
            # No in-tree pool stores a registered dtype; refuse only when a builder
            # constructs this kind, so kinds a layout never builds are unaffected.
            return _platform_kv_pool_required(
                base=default,
                message=(
                    f"--kv-cache-dtype {self.kv_cache_dtype_str} needs a platform KV "
                    f"pool of kind {kind!r} for this model, but "
                    f"{type(current_platform).__name__}.get_kv_pool_cls(kind={kind!r}) "
                    "returns None. Choose another --kv-cache-dtype."
                ),
            )
        base = _KV_POOL_BASE_FOR_KIND[kind]
        if not (isinstance(pool_cls, type) and issubclass(pool_cls, base)):
            raise TypeError(
                f"{type(current_platform).__name__}.get_kv_pool_cls(kind={kind!r}) "
                f"returned {pool_cls!r}; expected a subclass of {base.__name__}"
            )
        return pool_cls

    def _reject_registered_kv_cache_dtype(self, *, pool: str) -> None:
        if registered_kv_cache_storage_dtype(self.kv_cache_dtype_str) is not None:
            raise ValueError(
                f"--kv-cache-dtype {self.kv_cache_dtype_str} cannot use {pool}: it "
                "is built in-tree, not through the platform's get_kv_pool_cls, and "
                "no in-tree pool stores a platform-registered KV cache dtype. "
                "Choose another --kv-cache-dtype."
            )

    def _kv_cache_dtype_skip_layers_swa_dtype(self) -> Optional[torch.dtype]:
        """SWA sub-pool dtype under --kv-cache-dtype-skip-layers, else None."""
        from sglang.srt.mem_cache.kv_cache_dtype import (
            kv_cache_dtype_skip_layers_swa_dtype,
        )

        return kv_cache_dtype_skip_layers_swa_dtype(
            kv_cache_dtype=self.kv_cache_dtype,
            model_dtype=self.model_dtype,
            is_draft_worker=self.is_draft_worker,
        )

    def _reject_kv_cache_dtype_skip_layers(self, *, pool: str) -> None:
        if self._kv_cache_dtype_skip_layers_swa_dtype() is not None:
            raise NotImplementedError(
                f"--kv-cache-dtype-skip-layers does not support {pool}."
            )

    def _build_ascend_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
    ) -> KVCache:
        self._reject_kv_cache_dtype_skip_layers(pool="the Ascend KV pool")
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKVPool,
        )

        kwargs = {}
        if self.is_hybrid_swa_compress:
            kwargs = {
                "swa_head_num": max(
                    1,
                    self.model_config.hf_text_config.swa_num_key_value_heads
                    // get_parallel().attn_tp_size,
                ),
                "swa_head_dim": self.model_config.swa_head_dim,
                "swa_v_head_dim": self.model_config.swa_v_head_dim,
                "v_head_dim": self.model_config.v_head_dim,
            }
        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=swa_max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=self.layer_info.swa_attention_layer_ids,
            full_attention_layer_ids=self.layer_info.full_attention_layer_ids,
            device=self.device,
            token_to_kv_pool_class=NPUMHATokenToKVPool,
            **kwargs,
        )
        return token_to_kv_pool

    def _build_ascend_minimax_sparse_kv_pool(
        self, *, max_total_num_tokens: int
    ) -> KVCache:
        _hf_config = self.model_config.hf_config
        sparse_cfg = get_minimax_sparse_attention_config(_hf_config)
        dense_layer_ids, sparse_layer_ids = get_minimax_sparse_layer_ids(sparse_cfg)
        disable_value_sparse_layer_ids = get_minimax_sparse_disable_value_layer_ids(
            sparse_cfg
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMiniMaxSparseKVPool,
        )

        token_to_kv_pool = NPUMiniMaxSparseKVPool(
            size=max_total_num_tokens,
            page_size=get_schedule().page_size,
            dtype=self.kv_cache_dtype,
            index_dtype=self.model_dtype,
            head_num=self.model_config.get_num_kv_heads(get_parallel().attn_tp_size),
            head_dim=self.model_config.head_dim,
            idx_head_dim=sparse_cfg["sparse_index_dim"],
            dense_layer_ids=dense_layer_ids,
            sparse_layer_ids=sparse_layer_ids,
            disable_value_sparse_layer_ids=disable_value_sparse_layer_ids,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
        )
        return token_to_kv_pool

    def _build_ascend_mla_kv_pool(
        self,
        *,
        max_total_num_tokens: int,
        max_running_requests: int,
        is_dsa_model: bool,
    ) -> KVCache:
        from sglang.srt.hardware_backend.npu.kv_capability import (
            resolve_npu_kv_capability,
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMLATokenToKVPool,
        )
        from sglang.srt.mem_cache.kv_cache_dtype import resolve_indexer_quant_mode

        # NPU mirror of the GPU DSA cache layer split: under prefill CP, swap
        # in an owned-layers-only pool with owner-broadcast reads.
        dsa_cp_layer_shard_rank, dsa_cp_layer_shard_size = None, 1
        if is_dsa_model and not self.is_draft_worker:
            from sglang.srt.layers.cp.utils import get_glm_dsa_cp_layer_shard_info

            dsa_cp_layer_shard_rank, dsa_cp_layer_shard_size = (
                get_glm_dsa_cp_layer_shard_info(self)
            )

        # Indexer uses the allocator-global slot space on DCP target workers.
        dcp_size = get_parallel().attn_dcp_size
        if self.is_draft_worker:
            index_size = max_total_num_tokens
        else:
            index_size = max_total_num_tokens * dcp_size
        # Shared layers never access the indexer; pool sizing uses the same gate
        # so the saved indexer memory can be used for additional KV tokens.
        use_compact_indexer_layout = is_dsa_model and _should_elide_dsa_index_k(
            is_draft_worker=self.is_draft_worker, kv_cache_dtype=self.kv_cache_dtype
        )
        indexer_layer_ids = None
        if use_compact_indexer_layout:
            indexer_layer_ids = tuple(
                layer_id
                for layer_id in range(
                    self.layer_info.start_layer,
                    self.layer_info.end_layer,
                )
                if not dsa_layer_skips_topk(self.model_config.hf_config, layer_id)
            )
        # Only the DSA layout has a packed record; dense MLA and ModelSlim KV
        # pools keep their own layouts.
        kv_capability = (
            resolve_npu_kv_capability(self.kv_cache_dtype) if is_dsa_model else None
        )
        dsa_pool_kwargs = {}
        if is_dsa_model and get_dsa_index_kpool(self.model_config.hf_config) > 1:
            hf_config = self.model_config.hf_config
            dsa_pool_kwargs = {
                "index_kpool": get_dsa_index_kpool(hf_config),
                "index_kpool_compress": get_dsa_index_kpool_compress(hf_config),
                "tail_extra_slots": (max_speculative_num_draft_tokens() or 0),
                "max_running_requests": max_running_requests,
                "skip_topk_layers": (
                    None
                    if self.is_draft_worker
                    else [
                        dsa_layer_skips_topk(hf_config, layer_id)
                        for layer_id in range(
                            self.layer_info.start_layer, self.layer_info.end_layer
                        )
                    ]
                ),
            }
        if kv_capability is not None and not kv_capability.supported:
            requested = self.kv_cache_dtype_str or self.server_args.kv_cache_dtype
            raise ValueError(
                f"--kv-cache-dtype {requested} is not supported: "
                f"{kv_capability.unsupported_reason}"
            )
        main_kv_packed = kv_capability is not None and kv_capability.main_kv_packed
        if main_kv_packed and envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.get():
            from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
                get_sparse_kv_offload_mode,
            )

            sparse_kv_offload_mode = get_sparse_kv_offload_mode(
                model_config=self.model_config,
                use_mla_backend=self.use_mla_backend,
                is_draft_worker=self.is_draft_worker,
            )
            # Fused PD prefill and draft workers keep full FP8 KV (mode None).
            # Legacy offload requires separate unquantized KV buffers.
            if (
                self.kv_cache_dtype != torch.float8_e4m3fn
                or sparse_kv_offload_mode == "legacy"
            ):
                requested = self.kv_cache_dtype_str or self.server_args.kv_cache_dtype
                raise ValueError(
                    f"--kv-cache-dtype {requested} stores the DSA MLA KV as a "
                    "packed quantized record. SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD "
                    "supports only the arch35 fp8_e4m3 KV record with fused "
                    "LIM/Copy-SFA; disable sparse KV offload or use "
                    "--kv-cache-dtype bf16."
                )
        if (
            main_kv_packed
            and self.kv_cache_dtype == torch.int8
            and dcp_size > 1
            and not self.is_draft_worker
        ):
            # DCP sparse attention reads the packed record through
            # kv_quant_sparse_flash_attention, which is wired for fp8_e4m3 on
            # arch35 only; the INT8 record has no DCP read path yet.
            raise ValueError(
                "--kv-cache-dtype int8 is not supported with --dcp-size > 1. "
                "Disable DCP or use --kv-cache-dtype bf16."
            )
        if (
            main_kv_packed
            and self.kv_cache_dtype == torch.int8
            and dsa_cp_layer_shard_rank is not None
        ):
            # The layer-split pool uses FP32 indexer scales for packed KV;
            # the INT8 indexer requires FP16 scales.
            raise ValueError(
                "--kv-cache-dtype int8 is not supported with "
                "--enable-dsa-cache-layer-split. Disable the layer split or use "
                "--kv-cache-dtype bf16."
            )
        pool_cls = NPUMLATokenToKVPool
        pool_kwargs = {}
        if dsa_cp_layer_shard_rank is not None:
            from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
                LayerSplitNPUMLATokenToKVPool,
            )

            pool_cls = LayerSplitNPUMLATokenToKVPool
            pool_kwargs["layer_shard_rank"] = dsa_cp_layer_shard_rank
            pool_kwargs["layer_shard_size"] = dsa_cp_layer_shard_size
        token_to_kv_pool = pool_cls(
            max_total_num_tokens,
            page_size=get_schedule().page_size,
            dtype=self.kv_cache_dtype,
            kv_lora_rank=self.model_config.kv_lora_rank,
            qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            index_head_dim=(self.model_config.index_head_dim if is_dsa_model else None),
            index_size=index_size,
            indexer_layer_ids=indexer_layer_ids,
            kv_cache_dim=(
                calculate_mla_kv_cache_dim(
                    model_config=self.model_config, kv_cache_dtype=self.kv_cache_dtype
                )
                if main_kv_packed
                else None
            ),
            kv_capability=kv_capability,
            is_draft_worker=self.is_draft_worker,
            indexer_quant_mode=resolve_indexer_quant_mode(
                self.server_args.indexer_kv_cache_dtype,
                self.kv_cache_dtype,
                kpool_compressed=get_dsa_index_kpool(self.model_config.hf_config) > 1
                and get_dsa_index_kpool_compress(self.model_config.hf_config),
            ),
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            use_combined_kv_buffer=self.use_combined_kv_buffer,
            modelslim_cache_layout=self.modelslim_cache_layout,
            **dsa_pool_kwargs,
            **pool_kwargs,
        )
        return token_to_kv_pool

    def _build_ascend_mha_kv_pool(self, *, max_total_num_tokens: int) -> KVCache:
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKVPool,
        )

        token_to_kv_pool = NPUMHATokenToKVPool(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            modelslim_cache_layout=self.modelslim_cache_layout,
        )
        return token_to_kv_pool

    def _build_dsa_kv_pool(
        self,
        *,
        max_total_num_tokens: int,
        max_running_requests: int,
        dsa_pool_class: type,
    ) -> KVCache:
        from sglang.srt.layers.cp.utils import get_glm_dsa_cp_layer_shard_info

        (
            dsa_cp_layer_shard_rank,
            dsa_cp_layer_shard_size,
        ) = get_glm_dsa_cp_layer_shard_info(self)
        pool_kwargs = {}
        if self.kv_shard_rank is not None:
            if dsa_cp_layer_shard_rank is not None or get_memory().enable_hisparse:
                raise ValueError(
                    "DSA KV sharding cannot combine with layer split or HiSparse."
                )
            PoolCls = PageInterleaveDSATokenToKVPool
            pool_kwargs["shard_spec"] = self.kv_shard_spec
            pool_kwargs["shard_group"] = self.kv_shard_group
        elif get_memory().enable_hisparse and not self.is_draft_worker:
            reject_out_of_tree_path(
                current_platform, subsystem="the HiSparse DSA KV pool"
            )
            PoolCls = HiSparseDSATokenToKVPool
            from sglang.srt.mem_cache.sparsity import parse_hisparse_config

            pool_kwargs["host_to_device_ratio"] = (
                parse_hisparse_config().host_to_device_ratio
            )
        elif dsa_cp_layer_shard_rank is not None:
            reject_out_of_tree_path(
                current_platform, subsystem="the CP layer-split DSA KV pool"
            )
            # DSA cache layer split: shard KV/indexer layers across CP ranks.
            from sglang.srt.mem_cache.dsa_cache_layer_split import (
                LayerSplitDSATokenToKVPool,
            )

            PoolCls = LayerSplitDSATokenToKVPool
            pool_kwargs["layer_shard_rank"] = dsa_cp_layer_shard_rank
            pool_kwargs["layer_shard_size"] = dsa_cp_layer_shard_size
        else:
            PoolCls = dsa_pool_class
        if self.use_fabric_backend:
            pool_kwargs["use_fabric_backend"] = True
        if self.loc_space_scale > 1:
            pool_kwargs["dcp_replicated"] = True
        if _should_elide_dsa_index_k(is_draft_worker=self.is_draft_worker):
            pool_kwargs["skip_topk_layers"] = [
                dsa_layer_skips_topk(self.model_config.hf_config, layer_id)
                for layer_id in range(
                    self.layer_info.start_layer, self.layer_info.end_layer
                )
            ]
        skip_kv_layers = dsa_shared_kv_layer_flags(self)
        if skip_kv_layers is not None:
            pool_kwargs["skip_kv_layers"] = skip_kv_layers
        if self.post_capture_kv_active:
            if PoolCls is not dsa_pool_class:
                raise ValueError(
                    f"Post-capture KV sizing does not support {PoolCls.__name__}."
                )
            pool_kwargs["post_capture_active"] = True
        indexpool_layer_ids, indexpool_mrope = hy4_flash_indexpool_ring_spec(self)
        if indexpool_layer_ids:
            pool_kwargs["indexpool_layer_ids"] = indexpool_layer_ids
            pool_kwargs["indexpool_mrope"] = indexpool_mrope
        token_to_kv_pool = PoolCls(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            kv_lora_rank=self.model_config.kv_lora_rank,
            qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            kv_cache_dim=calculate_mla_kv_cache_dim(
                model_config=self.model_config,
                kv_cache_dtype=self.kv_cache_dtype,
            ),
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            index_head_dim=get_dsa_index_head_dim(self.model_config.hf_config),
            index_kpool=get_dsa_index_kpool(self.model_config.hf_config),
            index_kpool_compress=get_dsa_index_kpool_compress(
                self.model_config.hf_config
            ),
            tail_extra_slots=(max_speculative_num_draft_tokens() or 0),
            max_running_requests=max_running_requests,
            kv_scale_ue8m0=is_kimi_k31(self.model_config.hf_config),
            fp8_cast_on_write=uses_dsa_fp8_cast_on_write(self.model_config.hf_config),
            use_fp4_indexer=get_exec().kernel.enable_fp4_indexer,
            **pool_kwargs,
        )
        return token_to_kv_pool

    def _build_hybrid_mla_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: int,
        swa_max_total_num_tokens: int,
        is_dsa_model: bool,
        mla_pool_class: type,
        dsa_pool_class: type,
    ) -> KVCache:
        """Build a hybrid MLA pool with independent full/SWA cache geometries.

        Full-attention layers may use either MLA or DSA storage, while sliding
        layers use MLA storage. The returned ``SWAKVPool`` exposes the common
        MLA and optional DSA-index interfaces independent of model type.
        """
        full_pool_class = dsa_pool_class if is_dsa_model else mla_pool_class
        common = {
            "page_size": get_schedule().page_size,
            "device": self.device,
            "enable_memory_saver": get_exec().features.enable_memory_saver,
        }
        full_pool_kwargs = {
            **common,
            "kv_lora_rank": self.model_config.kv_lora_rank,
            "qk_rope_head_dim": self.model_config.qk_rope_head_dim,
        }
        if is_dsa_model:
            full_pool_kwargs.update(
                index_head_dim=get_dsa_index_head_dim(self.model_config.hf_config),
                kv_cache_dim=calculate_mla_kv_cache_dim(
                    model_config=self.model_config,
                    kv_cache_dtype=self.kv_cache_dtype,
                ),
                use_fp4_indexer=get_exec().kernel.enable_fp4_indexer,
            )

        self._reject_kv_cache_dtype_skip_layers(pool="MLA sliding-window KV pools")
        return SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=swa_max_total_num_tokens,
            page_size=get_schedule().page_size,
            dtype=self.kv_cache_dtype,
            head_num=0,
            head_dim=0,
            swa_attention_layer_ids=self.layer_info.swa_attention_layer_ids,
            full_attention_layer_ids=self.layer_info.full_attention_layer_ids,
            device=self.device,
            full_kv_pool_class=full_pool_class,
            swa_kv_pool_class=mla_pool_class,
            full_kv_pool_kwargs=full_pool_kwargs,
            swa_kv_pool_kwargs={
                **common,
                "kv_lora_rank": self.model_config.swa_kv_lora_rank,
                "qk_rope_head_dim": self.model_config.swa_qk_rope_head_dim,
            },
        )

    def _build_mla_fp4_kv_pool(self, *, max_total_num_tokens: int) -> KVCache:
        token_to_kv_pool = MLATokenToKVPoolFP4(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            kv_lora_rank=self.model_config.kv_lora_rank,
            qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
        )
        return token_to_kv_pool

    def _build_mla_kv_pool(
        self, *, max_total_num_tokens: int, mla_pool_class: type
    ) -> KVCache:
        mla_pool_kwargs = {}
        if self.kv_shard_rank is not None:
            # The striped pool subclasses the plain MLA pool; a vendor pool
            # class would otherwise be silently replaced.
            assert mla_pool_class is MLATokenToKVPool, (
                "--enable-kv-cache-sharding is incompatible with "
                f"the {mla_pool_class.__name__} pool"
            )
            mla_pool_class = PageInterleaveMLATokenToKVPool
            mla_pool_kwargs["shard_spec"] = self.kv_shard_spec
            mla_pool_kwargs["shard_group"] = self.kv_shard_group
        if self.post_capture_kv_active:
            if mla_pool_class is not MLATokenToKVPool:
                raise ValueError(
                    "Post-capture KV sizing does not support "
                    f"{mla_pool_class.__name__}."
                )
            mla_pool_kwargs["post_capture_active"] = True
        if (
            _is_hip
            and self.is_draft_worker
            and self.spec_algorithm.is_dflash()
            and envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION.get()
        ):
            # Only draft keys may saturate on FP8 writes.
            mla_pool_kwargs["rocm_fp8_cast_on_write"] = True
        token_to_kv_pool = mla_pool_class(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            kv_lora_rank=self.model_config.kv_lora_rank,
            qk_rope_head_dim=self.model_config.qk_rope_head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            **mla_pool_kwargs,
        )
        return token_to_kv_pool

    def _build_hybrid_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
        mha_pool_class: type,
        hybrid_pool_class: Optional[type] = None,
    ) -> KVCache:
        """``hybrid_pool_class`` replaces ``SWAKVPool``, e.g. with a subclass
        that picks its own full and SWA sub-pool classes."""
        kwargs = {}
        if self.is_hybrid_swa_compress:
            kwargs = {
                "swa_head_num": max(
                    1,
                    self.model_config.hf_text_config.swa_num_key_value_heads
                    // get_parallel().attn_tp_size,
                ),
                "swa_head_dim": self.model_config.swa_head_dim,
                "swa_v_head_dim": self.model_config.swa_v_head_dim,
                "v_head_dim": self.model_config.v_head_dim,
            }
        swa_pool_class = (
            MHATokenToKVPoolMXFP8
            if self.kv_cache_dtype_str == "mxfp8"
            else mha_pool_class
        )
        # --kv-cache-dtype-skip-layers: the sliding-window sub-pool keeps the
        # model dtype while the full-attention sub-pool stores FP8.
        swa_dtype = self._kv_cache_dtype_skip_layers_swa_dtype()
        if swa_dtype is not None and (
            self.is_hybrid_swa_compress or self.kv_cache_dtype != torch.float8_e4m3fn
        ):
            raise NotImplementedError(
                "--kv-cache-dtype-skip-layers needs an FP8 E4M3 KV cache and "
                "sliding-window layers with the full layers' head geometry."
            )
        if swa_dtype is not None:
            # Passed only when set, so a custom hybrid_pool_class needs to
            # accept it only when it supports the flag.
            kwargs["swa_dtype"] = swa_dtype
        swa_attention_layer_ids = self.layer_info.swa_attention_layer_ids
        full_attention_layer_ids = self.layer_info.full_attention_layer_ids
        # The draft SWA ring must cover the target allocator's full token capacity.
        size_swa = (
            full_max_total_num_tokens
            if self.draft_swa_full_capacity
            else swa_max_total_num_tokens
        )
        token_to_kv_pool = (hybrid_pool_class or SWAKVPool)(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
        return token_to_kv_pool

    def _build_minimax_sparse_kv_pool(self, *, max_total_num_tokens: int) -> KVCache:
        from sglang.srt.configs.model_config import (
            uses_minimax_m3_packed_nvfp4_kv,
        )
        from sglang.srt.server_args import m3_fp8_attn_gemm_enabled

        _hf_config = self.model_config.hf_config
        sparse_cfg = get_minimax_sparse_attention_config(_hf_config)
        dense_layer_ids, sparse_layer_ids = get_minimax_sparse_layer_ids(sparse_cfg)
        disable_value_sparse_layer_ids = get_minimax_sparse_disable_value_layer_ids(
            sparse_cfg
        )
        enable_hisparse = get_memory().enable_hisparse
        hisparse_kwargs = {}
        if enable_hisparse:
            from sglang.srt.mem_cache.sparsity import parse_hisparse_config

            hisparse_kwargs["host_to_device_ratio"] = (
                parse_hisparse_config().host_to_device_ratio
            )
        pool_cls = MiniMaxSparseKVPool
        if uses_minimax_m3_packed_nvfp4_kv(
            self.model_config.quantization,
            speculative_algorithm=get_spec().speculative_algorithm,
        ):
            from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool

            pool_cls = MiniMaxM3Nvfp4KVPool
        token_to_kv_pool = pool_cls(
            size=max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            index_dtype=get_minimax_sparse_index_dtype(
                fp8_attn_gemm=m3_fp8_attn_gemm_enabled(
                    resolving_view(self.server_args)
                ),
                kv_cache_dtype=self.kv_cache_dtype,
                model_dtype=self.model_dtype,
            ),
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            idx_head_dim=sparse_cfg["sparse_index_dim"],
            dense_layer_ids=dense_layer_ids,
            sparse_layer_ids=sparse_layer_ids,
            disable_value_sparse_layer_ids=disable_value_sparse_layer_ids,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            enable_hisparse=enable_hisparse,
            **hisparse_kwargs,
        )
        return token_to_kv_pool

    def _build_unlimited_ocr_v2_kv_pool(self, *, max_total_num_tokens: int) -> KVCache:
        """Build main K/V plus single-head index K for DASH routing."""
        sparse_cfg = get_unlimited_ocr_v2_sparse_config(self.model_config.hf_config)
        num_layers = int(self.model_config.num_hidden_layers)
        sparse_layer_ids = list(range(num_layers))
        return UnlimitedOCRV2KVPool(
            size=max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            index_dtype=self.model_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            idx_head_dim=int(sparse_cfg["sparse_index_dim"]),
            dense_layer_ids=[],
            sparse_layer_ids=sparse_layer_ids,
            disable_value_sparse_layer_ids=sparse_layer_ids,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
        )

    def _build_hybrid_linear_kv_pool(
        self,
        *,
        max_total_num_tokens: int,
        req_to_token_pool: ReqToTokenPool,
        state_pool,
        mha_pool_class: type,
        mla_pool_class: type,
        dsa_pool_class: type,
    ) -> KVCache:
        full_attention_layer_ids = (
            [0]
            if self.is_draft_worker
            else [
                i
                for i in self.mambaish_config.full_attention_layer_ids
                if self.layer_info.start_layer <= i < self.layer_info.end_layer
            ]
        )
        extra_args = {}
        if self.use_mla_backend:
            extra_args = {
                "kv_lora_rank": self.model_config.kv_lora_rank,
                "qk_rope_head_dim": self.model_config.qk_rope_head_dim,
            }
            if _is_npu:
                extra_args["use_combined_kv_buffer"] = self.use_combined_kv_buffer
            if is_deepseek_dsa(self.model_config.hf_config):
                dsa_index_kpool = get_dsa_index_kpool(self.model_config.hf_config)
                extra_args.update(
                    use_dsa=True,
                    use_fp4_indexer=get_exec().kernel.enable_fp4_indexer,
                    index_head_dim=get_dsa_index_head_dim(self.model_config.hf_config),
                    kv_cache_dim=calculate_mla_kv_cache_dim(
                        model_config=self.model_config,
                        kv_cache_dtype=self.kv_cache_dtype,
                    ),
                    index_kpool=dsa_index_kpool,
                    index_kpool_compress=get_dsa_index_kpool_compress(
                        self.model_config.hf_config
                    ),
                    kv_scale_ue8m0=is_kimi_k31(self.model_config.hf_config),
                    fp8_cast_on_write=uses_dsa_fp8_cast_on_write(
                        self.model_config.hf_config
                    ),
                    skip_topk_layers=(
                        None
                        if self.is_draft_worker
                        else [
                            dsa_layer_skips_topk(self.model_config.hf_config, layer_id)
                            for layer_id in full_attention_layer_ids
                        ]
                    ),
                )
                if dsa_index_kpool > 1:
                    extra_args.update(
                        tail_extra_slots=(max_speculative_num_draft_tokens() or 0),
                        max_running_requests=(req_to_token_pool.req_to_token.shape[0]),
                    )
        quant_method = self._build_mha_quant_method(
            num_layers=len(full_attention_layer_ids)
        )
        full_pool_class = self._hybrid_full_attention_pool_class(
            mha_pool_class=mha_pool_class,
            mla_pool_class=mla_pool_class,
            dsa_pool_class=dsa_pool_class,
        )
        if (
            extra_args.get("use_dsa")
            and not self.is_draft_worker
            and get_memory().enable_hisparse
        ):
            reject_out_of_tree_path(
                current_platform, subsystem="the HiSparse DSA KV pool"
            )
            from sglang.srt.mem_cache.sparsity import parse_hisparse_config

            full_pool_class = HiSparseDSATokenToKVPool
            extra_args["host_to_device_ratio"] = (
                parse_hisparse_config().host_to_device_ratio
            )
        from sglang.srt.layers.attention.qsa.config import (
            parse_qsa_profile,
        )
        from sglang.srt.mem_cache.qsa_kv_pool import (
            QSATokenToKVPool,
            resolve_qsa_indexer_dtype,
        )

        qsa_profile = parse_qsa_profile(self.model_config.hf_config)
        if self.kv_shard_rank is not None:
            # Only the compressed-QSA backend reads full-attention K/V through
            # the shard scratch (Qwen4-Exp under CP-TP group sharing).
            if qsa_profile is None:
                raise ValueError(
                    "--enable-kv-cache-sharding supports hybrid linear-attention "
                    "models only with compressed QSA (Qwen4-Exp)."
                )
            # The striped pool replaces the full-attention pool class below, so
            # reject what it cannot carry rather than silently dropping it
            # (same rules as _build_mha_kv_pool).
            if full_pool_class is not MHATokenToKVPool:
                raise ValueError(
                    "--enable-kv-cache-sharding is incompatible with the "
                    f"{full_pool_class.__name__} pool for the full-attention layers."
                )
            if quant_method is not None:
                raise ValueError(
                    "--enable-kv-cache-sharding does not support specialized KV-cache "
                    "quantization methods (e.g. FP4); ordinary CUDA FP8 is supported."
                )
            full_pool_class = partial(
                PageInterleaveMHATokenToKVPool,
                shard_spec=self.kv_shard_spec,
                shard_group=self.kv_shard_group,
            )
        qsa_indexer_dtype = get_model().qsa_indexer_dtype
        if qsa_indexer_dtype != "auto" and qsa_profile is None:
            raise ValueError(
                f"--qsa-indexer-dtype {qsa_indexer_dtype} needs a model with a "
                "compressed QSA indexer (Qwen4-Exp); this model has none"
            )
        from sglang.srt.configs.nemotron_shortcut import (
            sdsa_index_head_dim,
            uses_sparse_mqa,
        )

        if uses_sparse_mqa(self.model_config.hf_config):
            return self._build_sparse_mqa_kv_pool(
                size=max_total_num_tokens,
                full_attention_layer_ids=full_attention_layer_ids,
                state_pool=state_pool,
                quant_method=quant_method,
            )
        sdsa_head_dim = sdsa_index_head_dim(self.model_config.hf_config)
        if sdsa_head_dim is not None:
            from sglang.srt.mem_cache.sdsa_kv_pool import SdsaTokenToKVPool

            pool_class = SdsaTokenToKVPool
            extra_args["sdsa_index_head_dim"] = sdsa_head_dim
        elif qsa_profile is None:
            pool_class = HybridLinearKVPool
            extra_args["use_mla"] = self.use_mla_backend
            if not self.use_mla_backend:
                extra_args["v_head_dim"] = self.model_config.v_head_dim
        else:
            pool_class = QSATokenToKVPool
            extra_args.update(
                qsa_index_kv_heads=qsa_profile.kv_heads,
                qsa_index_head_dim=qsa_profile.head_dim,
                qsa_compress_ratio=qsa_profile.compress_ratio,
                qsa_token_topk=qsa_profile.budget,
                num_request_slots=req_to_token_pool.req_to_token.shape[0],
                qsa_indexer_dtype=resolve_qsa_indexer_dtype(qsa_indexer_dtype),
                qsa_max_rows_per_request=max_speculative_num_draft_tokens() or 1,
            )
        if self.modelslim_cache_layout is not None:
            full_pool_class = partial(
                full_pool_class,
                modelslim_cache_layout=self.modelslim_cache_layout,
                is_draft_worker=self.is_draft_worker,
            )
        token_to_kv_pool = pool_class(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=state_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **extra_args,
        )
        return token_to_kv_pool

    def _build_sparse_mqa_kv_pool(
        self, *, size: int, full_attention_layer_ids, state_pool, quant_method
    ) -> KVCache:
        from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

        if quant_method is not None or self.modelslim_cache_layout is not None:
            raise ValueError(
                "Sparse MQA attention stores bf16 or fp8_e4m3 rows only; "
                f"--kv-cache-dtype {self.kv_cache_dtype_str} is not supported."
            )
        return SparseMqaTokenToKVPool(
            size=size,
            dtype=self.kv_cache_dtype,
            page_size=self.pool_page_size,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=state_pool,
            index_head_dim=self.model_config.hf_text_config.index_head_dim,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            post_capture_active=self.post_capture_kv_active,
        )

    def _dflash_draft_kv_ring_bytes(self) -> int:
        # Only the last PP stage builds the draft.
        if (
            self.is_draft_worker
            or not get_spec().speculative_dflash_draft_kv_ring
            or (self.pp_size > 1 and not self.pp_group.is_last_rank)
        ):
            return 0
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_pool_rows_from_config,
        )

        max_num_reqs = max(1, get_schedule().max_running_requests // self.attn_dp_size)
        draft_is_mla = (
            self.spec_aux_config.draft_model_config.attention_arch == AttentionArch.MLA
        )
        page_size = (
            get_schedule().page_size * self.dflash_draft_loc_space_scale
            if draft_is_mla
            else get_schedule().page_size
        )
        rows = draft_kv_ring_pool_rows_from_config(
            self.spec_aux_config.draft_model_config.hf_config,
            # Request rows, PD pre-alloc rows and the padding row.
            req_to_token_rows=(
                self._req_pool_rows(max_num_reqs) + self._req_pool_pre_alloc_size() + 1
            ),
            page_size=page_size,
        )
        # The pool adds one padding page.
        ring_bytes = (rows + page_size) * int(self.dflash_draft_cell_size_per_token)
        logger.info(
            "Draft KV ring: %d rows, %.2f GB charged to the KV budget.",
            rows,
            ring_bytes / (1 << 30),
        )
        return ring_bytes

    def _hyv4_dfly_buffer_bytes(self) -> int:
        if self.is_draft_worker or not self.spec_algorithm.is_dfly():
            return 0
        from sglang.srt.configs.hy_v4 import HYV4VLConfig
        from sglang.srt.configs.hy_v4_dfly import resolve_hyv4_dfly_spec
        from sglang.srt.speculative.dfly_utils import vl_dfly_buffer_bytes
        from sglang.srt.speculative.dfly_validation import dfly_targets_hy4_flash

        hf_config = self.model_config.hf_config
        if dfly_targets_hy4_flash(hf_config.architectures):
            return 0
        text_config = (
            hf_config.text_config if isinstance(hf_config, HYV4VLConfig) else hf_config
        )
        max_num_reqs = max(1, get_schedule().max_running_requests // self.attn_dp_size)
        num_request_rows = (
            self._req_pool_rows(max_num_reqs) + self._req_pool_pre_alloc_size() + 1
        )
        nbytes = vl_dfly_buffer_bytes(
            spec=resolve_hyv4_dfly_spec(
                text_config,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            ),
            hidden_size=text_config.hidden_size,
            hidden_dtype=self.model_dtype,
            num_request_rows=num_request_rows,
        )
        logger.info(
            "DFLY request state and verify buffers: %d request rows, %.2f GB "
            "charged to the KV budget.",
            num_request_rows,
            nbytes / (1 << 30),
        )
        return nbytes

    def _hy4_flash_indexpool_ring_bytes(self) -> int:
        layer_ids, has_mrope = hy4_flash_indexpool_ring_spec(self)
        if not layer_ids:
            return 0
        configured = get_schedule().max_running_requests
        max_num_reqs = (
            4096 if configured is None else max(1, configured // self.attn_dp_size)
        )
        # Match req_to_token.shape[0], including its padding row at index zero.
        req_to_token_rows = (
            self._req_pool_rows(max_num_reqs) + self._req_pool_pre_alloc_size() + 1
        )
        return indexpool_ring_rows(req_to_token_rows) * indexpool_bytes_per_row(
            len(layer_ids),
            get_dsa_index_head_dim(self.model_config.hf_config),
            has_mrope,
        )

    def _hybrid_full_attention_pool_class(
        self, *, mha_pool_class: type, mla_pool_class: type, dsa_pool_class: type
    ) -> type:
        if self.use_mla_backend and is_deepseek_dsa(self.model_config.hf_config):
            if (
                _is_npu
                and get_parallel().enable_dsa_cache_layer_split
                and not self.is_draft_worker
            ):
                from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
                    LayerSplitNPUDSATokenToKVPool,
                )

                return partial(
                    LayerSplitNPUDSATokenToKVPool,
                    layer_shard_rank=get_parallel().attn_cp_rank,
                    layer_shard_size=get_parallel().attn_cp_size,
                )
            if _is_npu and get_dsa_index_kpool(self.model_config.hf_config) > 1:
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUMLATokenToKVPool,
                )

                return NPUMLATokenToKVPool
            if _is_npu:
                # The in-tree DSA leaf stores fp8+scale index keys in a uint8
                # facade sized for 64-token pages; the Ascend indexer kernels
                # need the NPU DSA buffer layout instead.
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUDSATokenToKVPool,
                )

                # Both peers need the same KV layout even when Prefill uses DCP=1.
                if not self.is_draft_worker and is_kimi_k31(
                    self.model_config.hf_config
                ):
                    return partial(NPUDSATokenToKVPool, enable_index_k_sharding=True)
                return NPUDSATokenToKVPool
            return dsa_pool_class
        if _is_npu:
            self._reject_registered_kv_cache_dtype(pool="the NPU KV pool")
            if self.use_mla_backend:
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUMLATokenToKVPool,
                )

                return NPUMLATokenToKVPool
            assert not is_float4_e2m1fn_x2(self.kv_cache_dtype), (
                "FP4 is not supported on NPU yet."
            )
            from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                NPUMHATokenToKVPool,
            )

            return NPUMHATokenToKVPool
        if self.use_mla_backend:
            return mla_pool_class
        # MXFP8 KV cache needs the block-scaled pool (data + UE8M0 scale
        # buffers) for the full-attention layers, same as the SWA branch.
        if self.kv_cache_dtype_str == "mxfp8":
            return MHATokenToKVPoolMXFP8
        return mha_pool_class

    def _build_mha_kv_pool(
        self, *, max_total_num_tokens: int, mha_pool_class: type, quant_method=None
    ) -> KVCache:
        if self.kv_cache_dtype_str == "mxfp8":
            pool_cls = MHATokenToKVPoolMXFP8
        else:
            pool_cls = (
                NoOpMHATokenToKVPool
                if get_schedule().prefill_only_disable_kv_cache
                else mha_pool_class
            )
        pool_kwargs = {}
        if quant_method is not None:
            pool_kwargs["quant_method"] = quant_method
        else:
            pool_kwargs["post_capture_active"] = self.post_capture_kv_active
        if self.use_fabric_backend:
            if pool_cls is not MHATokenToKVPool:
                raise ValueError(
                    "FABRIC KV pool requires the built-in "
                    f"MHATokenToKVPool, got {pool_cls.__name__}"
                )
            pool_kwargs["use_fabric_backend"] = True
        if self.kv_shard_rank is not None:
            # The striped pool subclasses the plain per-layer MHA pool; the
            # mxfp8 / NoOp / page-major variants have incompatible buffer
            # layouts. Specialized quantization methods need packed-data and
            # scale-aware sharded writes/gathers; ordinary CUDA FP8 uses the
            # plain pool and has no specialized quant_method.
            assert pool_cls is MHATokenToKVPool, (
                "--enable-kv-cache-sharding is incompatible with "
                f"the {pool_cls.__name__} pool"
            )
            assert quant_method is None, (
                "--enable-kv-cache-sharding does not support specialized KV-cache "
                "quantization methods (e.g. FP4); ordinary CUDA FP8 is supported."
            )
            pool_cls = PageInterleaveMHATokenToKVPool
            pool_kwargs["shard_spec"] = self.kv_shard_spec
            pool_kwargs["shard_group"] = self.kv_shard_group
        token_to_kv_pool = pool_cls(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            v_head_dim=self.model_config.v_head_dim,
            layer_num=self.layer_info.num_effective_layers,
            device=self.device,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            start_layer=self.layer_info.start_layer,
            end_layer=self.layer_info.end_layer,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            **pool_kwargs,
        )
        return token_to_kv_pool

    def _build_token_to_kv_pool_allocator(
        self,
        *,
        sizes: _PoolSizes,
        token_to_kv_pool: KVCache,
        is_compressed_kv_model: bool,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator],
    ) -> BaseTokenToKVPoolAllocator:
        # Initialize token_to_kv_pool_allocator
        need_sort = get_disagg().disaggregation_mode in ("decode", "prefill")
        if token_to_kv_pool_allocator is None:
            if _is_npu and (
                get_exec().kernel.attention_backend == "ascend"
                or is_compressed_kv_model
                or self.hybrid_gdn_config is not None
            ):
                # Encoder replay uses request-window SWA storage. A zero-size SWA
                # allocator would report no capacity and block every prefill.
                effective_hybrid_swa = self.is_hybrid_swa and not (
                    isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
                    and not token_to_kv_pool.needs_paged_swa_allocator
                )
                if effective_hybrid_swa:
                    # DSV4 on NPU: SWA allocator subclass that also drives the
                    # c4/c128 allocators, producing a DSV4OutCacheLoc per alloc.
                    # V4.1 (compress_ratios 1/2) is excluded: its compressed
                    # slots are the pure function full_loc // ratio, so it needs
                    # neither a c128 sidecar allocator nor the DSV4OutCacheLoc
                    # bundle.
                    ratios = getattr(self.model_config, "compress_ratios", None) or ()
                    has_low_ratio = any(ratio in (1, 2) for ratio in ratios)
                    if is_compressed_kv_model and not has_low_ratio:
                        from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
                            DSV4NPUTokenToKVPoolAllocator,
                        )

                        swa_allocator_cls = DSV4NPUTokenToKVPoolAllocator
                    else:
                        swa_allocator_cls = SWATokenToKVPoolAllocator
                    token_to_kv_pool_allocator = swa_allocator_cls(
                        sizes.full_max_total_num_tokens,
                        sizes.swa_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                    )
                else:
                    from sglang.srt.hardware_backend.npu.allocator_npu import (
                        NPUPagedTokenToKVPoolAllocator,
                    )

                    # Widened on both axes like the CUDA branch below: the
                    # allocator issues virtual locs over the whole sequence.
                    token_to_kv_pool_allocator = NPUPagedTokenToKVPoolAllocator(
                        # DCP allocation is in the global virtual loc space.
                        # The target attention path localizes these locs when
                        # building rank-local metadata; draft/indexer paths
                        # consume the allocator locs directly.
                        sizes.max_total_num_tokens * get_parallel().attn_dcp_size,
                        page_size=get_schedule().page_size
                        * get_parallel().attn_dcp_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                    )
            else:
                if (
                    isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
                    and not token_to_kv_pool.needs_paged_swa_allocator
                ):
                    token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
                        sizes.full_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                    )
                elif self.is_hybrid_swa and sizes.full_max_total_num_tokens == 0:
                    token_to_kv_pool_allocator = PureSWATokenToKVPoolAllocator(
                        sizes.swa_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                    )
                elif self.is_hybrid_swa:
                    token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                        sizes.full_max_total_num_tokens,
                        sizes.swa_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                        req_to_token_pool=req_to_token_pool,
                    )
                else:
                    if get_memory().enable_hisparse:
                        from sglang.srt.mem_cache.sparsity import (
                            parse_hisparse_config,
                        )

                        hisparse_cfg = parse_hisparse_config()
                        token_to_kv_pool_allocator = HiSparseTokenToKVPoolAllocator(
                            sizes.max_total_num_tokens,
                            page_size=get_schedule().page_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                            host_to_device_ratio=hisparse_cfg.host_to_device_ratio,
                        )
                    elif self.kv_shard_size > 1:
                        # Logical-page sharding: index space widened xN over
                        # the stock 1x pool; the allocator page stays physical.
                        token_to_kv_pool_allocator = PageInterleavePoolAllocator(
                            sizes.max_total_num_tokens,
                            physical_page_size=self.page_size,
                            shard_size=self.kv_shard_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                            shard_spec=self.kv_shard_spec,
                        )
                    elif (
                        get_schedule().page_size == 1 and not get_parallel().dcp_enabled
                    ):
                        token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                            sizes.max_total_num_tokens,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                        )
                    else:
                        paged_allocator_cls = (
                            current_platform.get_paged_allocator_cls()
                            or PagedTokenToKVPoolAllocator
                        )
                        token_to_kv_pool_allocator = paged_allocator_cls(
                            sizes.max_total_num_tokens * get_parallel().attn_dcp_size,
                            page_size=get_schedule().page_size
                            * get_parallel().attn_dcp_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                        )

            if get_memory().enable_hisparse and is_compressed_kv_model:
                assert self.is_hybrid_swa, "DeepSeek V4 HiSparse requires SWA mode."
                token_to_kv_pool_allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(
                    token_to_kv_pool_allocator
                )

            # DSV4-NPU: wire allocator back-ref into req_to_token_pool so its
            # free(req) can release c4/c128 pool pages alongside the slot.
            if hasattr(req_to_token_pool, "register_dsv4_allocator"):
                req_to_token_pool.register_dsv4_allocator(token_to_kv_pool_allocator)

        else:
            assert self.is_draft_worker
            if self.is_hybrid_swa and (
                not isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
                or token_to_kv_pool.needs_paged_swa_allocator
            ):
                if isinstance(
                    token_to_kv_pool_allocator,
                    DeepSeekV4HiSparseTokenToKVPoolAllocator,
                ):
                    swa_allocator = token_to_kv_pool_allocator.logical_attn_allocator
                else:
                    swa_allocator = token_to_kv_pool_allocator
                assert swa_allocator.has_window_pool
                uses_unified_virtual_ids = swa_allocator.hands_out_virtual_ids
                has_draft_swa_layers = (
                    not self.draft_owns_its_depth or self.draft_swa_full_capacity
                )
                if self.draft_swa_full_capacity or (
                    uses_unified_virtual_ids and has_draft_swa_layers
                ):
                    # The draft pool owns independent KV but consumes the target
                    # allocator's virtual ids directly. Size its SWA side for that
                    # whole space and use an identity mapping. The trailing -1
                    # sentinel keeps a -1 last_loc mapped to -1.
                    n = sizes.full_max_total_num_tokens + self.page_size
                    identity_mapping = torch.arange(
                        n + 1, dtype=torch.int64, device=self.device
                    )
                    identity_mapping[-1] = -1
                    token_to_kv_pool.register_mapping(identity_mapping)
                    token_to_kv_pool.swa_uses_full_indices = True
                elif not uses_unified_virtual_ids:
                    token_to_kv_pool.register_mapping(
                        swa_allocator.full_to_swa_index_mapping
                    )
        return token_to_kv_pool_allocator

    def _profile_available_bytes(self, pre_model_load_memory: int) -> int:
        # KV pool budget = currently-free GPU memory minus the non-static runtime
        # slack (pre_model_load_memory * (1 - mem_fraction_static)). Whatever is
        # already resident (model weights, etc.) is thus charged against it.
        # Weight-loading temporaries can still be referenced at this point, and
        # empty_cache() (which get_available_gpu_memory already calls) cannot
        # reclaim referenced blocks. Without collecting first, the KV budget is
        # measured against an understated free-memory figure and the pool can be
        # sized orders of magnitude too small while GPU memory sits idle.
        gc.collect()
        solo_join = get_exec().moe.is_ep_offset_joiner  # No WORLD peers to poll.
        if _is_npu and not (self.is_draft_worker or solo_join):
            from sglang.srt.hardware_backend.npu.moe.mega_moe import (
                prepare_arch35_workspace,
            )

            # A resident provider buffer is included in the free-memory probe.
            prepare_arch35_workspace(self.model, self.device)
        available_gpu_memory = get_available_gpu_memory(
            self.device,
            self.gpu_id,
            distributed=not solo_join and get_parallel().launch_world_size > 1,
            cpu_group=get_parallel().world_group.cpu_group,
        )

        slack_gb = pre_model_load_memory * (1 - get_schedule().mem_fraction_static)
        if (
            self.device == "npu"
            and not self.is_draft_worker
            and get_parallel().dcp_enabled
            and self.kv_cache_dtype in (torch.bfloat16, torch.float16)
            and is_deepseek_dsa(self.model_config.hf_config)
        ):
            from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
                runtime_gather_reserve_bytes,
            )

            context_tokens = self.model_config.context_len
            if (max_total_tokens := get_schedule().max_total_tokens) is not None:
                context_tokens = min(
                    context_tokens,
                    self.logical_token_capacity(max_total_num_tokens=max_total_tokens),
                )
            gather_bytes = runtime_gather_reserve_bytes(
                self.model,
                max(
                    get_schedule().chunked_prefill_size or 0,
                    get_schedule().max_prefill_tokens or 0,
                ),
                context_tokens=context_tokens,
                kv_element_size=self.kv_cache_dtype.itemsize,
                page_size=get_schedule().page_size,
            )
            slack_gb += gather_bytes / (1 << 30)
            logger.info(
                "NPU DCP runtime gather reserve: %.3f GiB", gather_bytes / (1 << 30)
            )
        # Every prefill batch fits a captured bucket when batches are capped at the
        # request slots; the exemption also needs an explicit Mamba size: a larger
        # rest_memory would otherwise auto-size a bigger physical Mamba pool below.
        prefill_max_requests = get_schedule().prefill_max_requests
        request_slots = get_exec().graph.cuda_graph_config.prefill.full_prefill_max_req
        capped_full_prefill_role = (
            get_disagg().disaggregation_mode == "prefill"
            and get_exec().graph.cuda_graph_config.prefill.backend == Backend.FULL
            and get_schedule().max_mamba_cache_size is not None
            and prefill_max_requests is not None
            and request_slots is not None
            and prefill_max_requests <= request_slots
        )
        self.post_capture_mamba_active = self._mamba_sized_after_capture()
        mamba_slack_raise_gb = 0.0
        if (
            self.mambaish_config is not None
            and self.post_capture_kv_active
            and not self.post_capture_mamba_active
            and not capped_full_prefill_role
        ):
            # Mamba state is a fixed pre-capture allocation, so it can't ride the ~0 post-capture slack.
            raised_slack_gb = max(
                slack_gb,
                pre_capture_activation_reserve_mb(
                    get_device_memory_capacity(self.device)
                )
                / 1024,
            )
            mamba_slack_raise_gb = raised_slack_gb - slack_gb
            slack_gb = raised_slack_gb
        mm_reservation_gb = mm_runtime_reservation_gb(
            is_multimodal=self.model_config.is_multimodal,
            mm_feature_transport=get_mm().mm_feature_transport,
        )
        rest_memory = available_gpu_memory - slack_gb - mm_reservation_gb
        if self.mambaish_config is not None and not get_memory().enable_unified_memory:
            rest_memory = self._handle_max_mamba_cache(rest_memory)
            # The KV pool is backed after capture; keep the slack in its bound.
            rest_memory += mamba_slack_raise_gb
        draft_kv_ring_gb = self._dflash_draft_kv_ring_bytes() / (1 << 30)
        hyv4_dfly_buffer_gb = self._hyv4_dfly_buffer_bytes() / (1 << 30)
        hy4_flash_indexpool_gb = self._hy4_flash_indexpool_ring_bytes() / (1 << 30)
        rest_memory -= draft_kv_ring_gb + hyv4_dfly_buffer_gb + hy4_flash_indexpool_gb

        # Loaded weights (target + draft) can exceed the static budget
        if rest_memory <= 0:
            # The multimodal reservation, draft KV ring, and DFLY buffers come
            # out of the budget at any fraction, so the fraction has to leave
            # room for them as well as for the weights.
            reserved_gb = (
                mm_reservation_gb
                + draft_kv_ring_gb
                + hyv4_dfly_buffer_gb
                + hy4_flash_indexpool_gb
            )
            minimum_mem_fraction_static = (
                1 - (available_gpu_memory - reserved_gb) / pre_model_load_memory
            )
            suggested_mem_fraction_static = (
                math.ceil(minimum_mem_fraction_static * 1000) / 1000
            )
            raise ValueError(
                f"Loaded weights leave no GPU memory for the KV cache under "
                f"--mem-fraction-static={get_schedule().mem_fraction_static}. "
                f"Raise --mem-fraction-static above "
                f"{suggested_mem_fraction_static:.3f} "
                f"(minimum viable = 1 - (available - reserved)/pre = "
                f"{minimum_mem_fraction_static:.4f}, with {reserved_gb:.2f} GB "
                f"reserved for multimodal allocations, the draft KV ring, and "
                f"DFLY buffers). "
                f"If using speculative decoding, draft weights are now counted."
            )

        return int(rest_memory * (1 << 30))  # return in bytes

    def _mamba_sized_after_capture(self) -> bool:
        """Whether the mamba state pool is sized after capture together with the
        KV pool: under post-capture KV sizing, when no explicit or request-derived
        slot count fixes it before capture."""
        return (
            self.mambaish_config is not None
            and self.post_capture_kv_active
            and not self.is_draft_worker
            and not get_memory().enable_unified_memory
            and get_schedule().max_mamba_cache_size is None
            and not (
                (
                    get_memory().disable_radix_cache
                    or get_exec().mamba.decode_state_free_radix
                )
                and get_schedule().max_running_requests is not None
            )
        )

    def _post_capture_mamba_min_slots(self, max_num_reqs: int) -> int:
        """The fewest state slots post-capture sizing may give the pool: those of
        an explicit --max-running-requests, else one request's. A derived request
        limit is capped by the slots the split leaves, as before capture."""
        requests = (
            max(1, max_num_reqs)
            if get_schedule()._max_running_requests_explicitly_set
            else 1
        )
        return requests * self._calculate_mamba_ratio()

    def _calculate_mamba_ratio(self) -> int:
        if get_memory().disable_radix_cache or get_exec().mamba.decode_state_free_radix:
            return 1

        # Host-only checkpoints keep the live slot plus the ping-pong slots
        # the extra-buffer kernel writes. They do not keep a donate slot.
        if host_only_mamba_checkpoint():
            if not get_exec().mamba.enable_mamba_extra_buffer:
                return 1
            return 1 + get_mamba_tracking_slots(
                extra_buffer=True,
                overlap=get_schedule().launches_before_result,
                lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
            )

        skip_decode_lock = envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
        base = MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO - (
            MAMBA_CACHE_BASE_RATIO_DROP_ON_SKIP if skip_decode_lock else 0
        )

        additional_ratio = 0
        if get_exec().mamba.enable_mamba_extra_buffer:
            additional_ratio = get_mamba_tracking_slots(
                extra_buffer=True,
                overlap=get_schedule().launches_before_result,
                lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
            )
        elif skip_decode_lock:
            # no_buffer under skip: add the base drop back so effective stays 3,
            # the prefill->decode peak needs ~3 slots/req and this leaf-only mode
            # has no ping-pong to absorb it.
            additional_ratio = MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_BUFFER

        return base + additional_ratio

    def _apply_token_constraints(self, token_capacity: int) -> int:
        """Apply external constraints to token capacity: user cap, PP sync.

        Page alignment is handled by the configurator, not here.
        If constraints change the value, the configurator re-runs and re-aligns.
        """
        user_limit = get_schedule().max_total_tokens

        # Apply user-specified upper bound
        if user_limit is not None:
            if user_limit > token_capacity:
                logger.warning(
                    f"max_total_tokens={user_limit} is larger than the profiled value "
                    f"{token_capacity}. Use the profiled value instead."
                )
            token_capacity = min(token_capacity, user_limit)

        # Sync across PP ranks (each may have different layer counts)
        if get_parallel().pp_size > 1:
            tensor = torch.tensor(token_capacity, dtype=torch.int64)
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=get_parallel().world_group.cpu_group,
            )
            token_capacity = tensor.item()

        return token_capacity

    def _post_capture_decode_graph_max_bs(self) -> Optional[int]:
        """Largest captured decode batch when post-capture sizing relies on it.

        Post-capture sizing keeps no eager activation headroom, so an unset
        running limit must not exceed the captured decode batch sizes."""
        if not self.post_capture_kv_active:
            return None
        if get_disagg().disaggregation_mode == "prefill":
            return None
        decode_config = get_exec().graph.cuda_graph_config.decode
        if decode_config.backend == Backend.DISABLED or not decode_config.max_bs:
            return None
        return int(decode_config.max_bs)

    def resolve_max_num_reqs(self, token_capacity: int, *, _warn: bool = True) -> int:
        """Compute max concurrent requests (per dp worker) from the finalized
        token capacity."""
        if get_memory().enable_unified_memory and self._unified_sized is not None:
            return min(self._unified_sized.max_running_requests, token_capacity // 2)
        # Estimate pool size (used as upper bound when user specifies max_running_requests)
        estimated = int(token_capacity / self.model_config.context_len * 512)
        estimated = max(min(estimated, 4096), MIN_DEFAULT_MAX_RUNNING_REQUESTS)

        max_num_reqs = get_schedule().max_running_requests
        if max_num_reqs is not None:
            requested_per_worker = max(1, max_num_reqs // self.attn_dp_size)
            max_num_reqs = min(requested_per_worker, token_capacity // 2)
        else:
            requested_per_worker = None
            max_num_reqs = min(estimated, token_capacity // 2)
            decode_graph_max_bs = self._post_capture_decode_graph_max_bs()
            if decode_graph_max_bs is not None and decode_graph_max_bs < max_num_reqs:
                if _warn:
                    logger.info(
                        "Post-capture KV sizing: capping max_running_requests %d -> %d "
                        "(decode CUDA graph max_bs)",
                        max_num_reqs,
                        decode_graph_max_bs,
                    )
                max_num_reqs = decode_graph_max_bs

        capped_by_mamba = False
        if self.mambaish_config is not None:
            ratio = self._calculate_mamba_ratio()
            mamba_cap = get_schedule().max_mamba_cache_size // ratio
            if mamba_cap < max_num_reqs:
                capped_by_mamba = True
                if _warn:
                    logger.warning(
                        "max_running_requests is capped to %d by the mamba state "
                        "cache (max_mamba_cache_size=%d, %d state slots per "
                        "request). To raise it: increase --mamba-full-memory-ratio "
                        "or --max-mamba-cache-size, or halve the state size with "
                        "--mamba-ssm-dtype bfloat16.",
                        mamba_cap,
                        get_schedule().max_mamba_cache_size,
                        ratio,
                    )
            max_num_reqs = min(max_num_reqs, mamba_cap)

            if max_num_reqs <= 0:
                raise RuntimeError(
                    f"Hybrid (mamba/linear-attention) state cache is too small to serve "
                    f"any requests. max_mamba_cache_size={get_schedule().max_mamba_cache_size}, "
                    f"mamba_ratio={ratio}, resulting max_num_reqs={max_num_reqs}. "
                    f"Try: (1) reduce --max-running-requests, "
                    f"(2) increase --mem-fraction-static, or "
                    f"(3) use GPUs with more memory."
                )
        if (
            _warn
            and requested_per_worker is not None
            and max_num_reqs < requested_per_worker
            and not capped_by_mamba
        ):
            logger.warning(
                "max_running_requests was reduced from the requested %d to %d "
                "(per dp worker) due to the available KV cache capacity.",
                requested_per_worker,
                max_num_reqs,
            )
        return max_num_reqs

    def _req_to_token_pool_bytes_for_reqs(
        self, max_num_reqs: int
    ) -> tuple[int, int, int]:
        """Return ``(bytes, rows, row_width)`` for ``max_num_reqs`` live requests."""
        rows = (
            self._req_pool_rows(max_num_reqs)
            + (self._req_pool_pre_alloc_size() or 0)
            + 1
        )
        row_width = get_req_to_token_row_width(self.model_config.context_len)
        return rows * row_width * 4, rows, row_width  # torch.int32

    def _reserve_req_to_token_budget(
        self, available_bytes: int, *, configurator: MemoryPoolConfigurator
    ) -> tuple[int, int, int, int, Optional[int]]:
        """Return ``(kv_budget_bytes, req_pool_bytes, rows, row_width, cap_tokens)``.

        ``_init_pools`` allocates ``req_to_token`` before the KV pools out of
        the same free GPU memory that ``available_bytes`` was profiled against,
        yet ``rows * row_width * int32`` is not part of any per-token
        ``cell_size``. At a 1M context the default 2048-row floor costs ~8 GiB,
        so sizing KV pools against the undeducted budget overcommits by that
        amount and eats into activation / CUDA-graph headroom.

        Because token capacity ``T(b)`` and ``resolve_max_num_reqs(T)`` are
        monotone non-decreasing in the KV budget ``b``, ``b + req_bytes(T(b))``
        is strictly increasing in ``b``. Fast path: deduct once from the
        undeducted provisional estimate and verify ``req_bytes`` is unchanged.
        When the tighter budget lowers ``max_num_reqs`` or the provisional table
        exceeds ``available_bytes``, bisect locally over ``b`` to size tokens
        and final request rows jointly before declaring the budget exhausted.
        """
        page_size = get_schedule().page_size
        row_width = get_req_to_token_row_width(self.model_config.context_len)
        provisional = configurator.calculate_pool_sizes(available_bytes, page_size)
        initial_provisional_tokens = self._apply_token_constraints(
            provisional.max_total_num_tokens
        )
        provisional_tokens = initial_provisional_tokens
        if provisional_tokens < 2:
            return available_bytes, 0, 0, row_width, None

        def _req_table_size(token_capacity: int) -> tuple[int, int, int]:
            max_reqs = KVCacheConfigurator.resolve_max_num_reqs(
                self, token_capacity, _warn=False
            )
            if max_reqs <= 0:
                return 0, 0, 0
            req_bytes, rows, _ = self._req_to_token_pool_bytes_for_reqs(max_reqs)
            return req_bytes, rows, max_reqs

        def _local_tokens(budget_bytes: int) -> int:
            try:
                tokens = configurator.calculate_pool_sizes(
                    budget_bytes, page_size
                ).max_total_num_tokens
            except (RuntimeError, ValueError):
                return 0
            return min(tokens, provisional_tokens)

        req_0, rows_0, max_reqs_0 = _req_table_size(provisional_tokens)
        if req_0 <= 0 or max_reqs_0 <= 0:
            return available_bytes, 0, 0, row_width, None

        # A stage with zero KV bytes per token (e.g. a PP stage with no
        # attention layers) keeps the same token count even at a 0-byte KV
        # probe, so shrinking its KV budget cannot shrink req_to_token. Bisect
        # over page-aligned token capacities using _req_table_size so all
        # resolve_max_num_reqs scaling rules (default context-based estimate,
        # explicit max_running_requests, pre-alloc rows, etc.) are honored.
        stage_token_cap = provisional_tokens
        if req_0 > available_bytes and _local_tokens(0) >= provisional_tokens:
            lo_pages = (2 + page_size - 1) // page_size
            hi_pages = provisional_tokens // page_size
            best_tokens = 0
            while lo_pages <= hi_pages:
                mid_pages = (lo_pages + hi_pages) // 2
                cand_tokens = mid_pages * page_size
                cand_req_bytes, _, cand_max_reqs = _req_table_size(cand_tokens)
                if cand_max_reqs > 0 and cand_req_bytes <= available_bytes:
                    best_tokens = cand_tokens
                    lo_pages = mid_pages + 1
                else:
                    hi_pages = mid_pages - 1
            stage_token_cap = best_tokens

        if get_parallel().pp_size > 1:
            tensor = torch.tensor(stage_token_cap, dtype=torch.int64)
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=get_parallel().world_group.cpu_group,
            )
            shared_token_cap = tensor.item()
        else:
            shared_token_cap = stage_token_cap

        if shared_token_cap < 2:
            min_req_bytes, min_rows, _ = self._req_to_token_pool_bytes_for_reqs(1)
            raise ValueError(
                f"The req_to_token pool requires at least "
                f"{min_req_bytes / (1 << 30):.2f} GB "
                f"({min_rows} rows x {row_width} cols x 4 B), leaving no GPU "
                f"memory for a usable KV cache within the available "
                f"{available_bytes / (1 << 30):.2f} GB budget under "
                f"--mem-fraction-static={get_schedule().mem_fraction_static}. "
                f"Raise --mem-fraction-static, reduce --max-running-requests, "
                f"or lower --context-length."
            )

        cap_tokens: Optional[int] = None
        if shared_token_cap < initial_provisional_tokens:
            provisional_tokens = shared_token_cap
            cap_tokens = shared_token_cap
            req_0, rows_0, max_reqs_0 = _req_table_size(provisional_tokens)
            if req_0 <= 0 or max_reqs_0 <= 0:
                return available_bytes, 0, 0, row_width, cap_tokens

        best: Optional[tuple[int, int, int]] = None
        min_failing: Optional[tuple[int, int]] = None
        lo = 0
        hi = available_bytes

        if req_0 <= available_bytes:
            kv_budget = available_bytes - req_0
            tokens_1 = _local_tokens(kv_budget)
            if tokens_1 >= 2:
                req_1, rows_1, max_reqs_1 = _req_table_size(tokens_1)
                if max_reqs_1 > 0:
                    if req_1 == req_0:
                        return kv_budget, req_0, rows_0, row_width, cap_tokens
                    best = (kv_budget, req_1, rows_1)
                    lo = kv_budget + 1
                    hi = available_bytes - req_1

        # Coupled search: the predicate (tokens >= 2 and max_reqs > 0 and
        # mid + req_bytes > available_bytes) is monotone False..False,
        # True..True even when the configurator enforces a fixed lower floor.
        while lo <= hi:
            mid = (lo + hi) // 2
            tokens = _local_tokens(mid)
            if tokens < 2:
                lo = mid + 1
                continue
            req_bytes, rows, max_reqs = _req_table_size(tokens)
            if max_reqs <= 0:
                lo = mid + 1
                continue
            if mid + req_bytes <= available_bytes:
                best = (mid, req_bytes, rows)
                lo = mid + 1
            else:
                min_failing = (req_bytes, rows)
                hi = mid - 1

        if best is None:
            fail_req_bytes, fail_rows = (
                min_failing if min_failing is not None else (req_0, rows_0)
            )
            raise ValueError(
                f"The req_to_token pool requires at least "
                f"{fail_req_bytes / (1 << 30):.2f} GB "
                f"({fail_rows} rows x {row_width} cols x 4 B), leaving no GPU "
                f"memory for a usable KV cache within the available "
                f"{available_bytes / (1 << 30):.2f} GB budget under "
                f"--mem-fraction-static={get_schedule().mem_fraction_static}. "
                f"Raise --mem-fraction-static, reduce --max-running-requests, "
                f"or lower --context-length."
            )
        kv_budget_bytes, req_pool_bytes, req_rows = best
        return kv_budget_bytes, req_pool_bytes, req_rows, row_width, cap_tokens

    def _cap_max_num_reqs_to_budget(
        self,
        max_num_reqs: int,
        available_bytes: int,
        *,
        placeholder_bytes: int = 0,
    ) -> int:
        """Bound ``max_num_reqs`` by the physical table budget for no-op KV pools.

        With ``--prefill-only-disable-kv-cache``, ``NoOpMHATokenToKVPool`` keeps
        ``max_total_num_tokens`` purely as a logical admission limit and only
        allocates a single placeholder page across its layers, while
        ``req_to_token`` is physically allocated on GPU. Reserve the
        placeholder bytes and bound the table against ``available_bytes``
        directly so the logical KV pool keeps its full admission limit.
        """
        if max_num_reqs <= 0 or available_bytes <= 0:
            return max_num_reqs
        req_pool_bytes, req_rows, row_width = self._req_to_token_pool_bytes_for_reqs(
            max_num_reqs
        )
        if row_width <= 0:
            return max_num_reqs
        table_budget_bytes = max(available_bytes - max(placeholder_bytes, 0), 0)
        rows_per_req = self._req_pool_rows(1)
        pre_alloc_rows = self._req_pool_pre_alloc_size() or 0
        max_total_rows = table_budget_bytes // (row_width * 4)
        max_live_reqs = (max_total_rows - pre_alloc_rows - 1) // rows_per_req
        if get_parallel().pp_size > 1:
            tensor = torch.tensor(max_live_reqs, dtype=torch.int64)
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=get_parallel().world_group.cpu_group,
            )
            max_live_reqs = tensor.item()

        if max_live_reqs <= 0:
            min_req_bytes, min_rows, _ = self._req_to_token_pool_bytes_for_reqs(1)
            raise ValueError(
                f"The req_to_token pool requires at least "
                f"{min_req_bytes / (1 << 30):.2f} GB "
                f"({min_rows} rows x {row_width} cols x 4 B), which exceeds "
                f"the available {table_budget_bytes / (1 << 30):.2f} GB budget "
                f"under --mem-fraction-static="
                f"{get_schedule().mem_fraction_static}. Raise "
                f"--mem-fraction-static, reduce --max-running-requests, "
                f"or lower --context-length."
            )
        if max_live_reqs < max_num_reqs:
            capped_bytes, capped_rows, _ = self._req_to_token_pool_bytes_for_reqs(
                max_live_reqs
            )
            logger.warning(
                "max_running_requests was reduced from %d to %d (per dp worker) "
                "so the physical req_to_token pool (%.2f GB, %d rows x %d cols) "
                "fits within the available %.2f GB budget (requested table "
                "required %.2f GB for %d rows).",
                max_num_reqs,
                max_live_reqs,
                capped_bytes / (1 << 30),
                capped_rows,
                row_width,
                table_budget_bytes / (1 << 30),
                req_pool_bytes / (1 << 30),
                req_rows,
            )
            return max_live_reqs
        return max_num_reqs

    def _resolve_memory_pool_config(
        self, pre_model_load_memory: int
    ) -> tuple[MemoryPoolConfig, Optional[SparseKVHBMSizing]]:
        """Resolve the pool configuration and the fused sparse allocation budget."""
        from sglang.srt.model_executor.pool_configurator import (
            DefaultPoolConfigurator,
            create_memory_pool_configurator,
        )

        # Foundry LOAD reuses the pool config SAVE resolved;
        # the free-memory profile the pool sizes come from differs between the two.
        replayed = get_foundry_adapter().replay_saved_memory_pool_config()
        if replayed is not None:
            return replayed, None
        available_bytes = self._profile_available_bytes(pre_model_load_memory)
        if get_memory().enable_unified_memory and not self.is_draft_worker:
            # Unified sizing (`size_plan`) already prices request_table in its
            # fixed terms; do not deduct it a second time here.
            config = self.config_from_budget(available_bytes)
            config.mem_fraction_static = get_schedule().mem_fraction_static
            get_foundry_adapter().record_memory_pool_config(config)
            return config, None

        configurator = create_memory_pool_configurator(self)
        fused_sparse_kv = getattr(configurator, "_fused_sparse_kv", False)
        noop_kv_pool = (
            bool(getattr(get_schedule(), "prefill_only_disable_kv_cache", False))
            and not self.is_draft_worker
        )
        kv_budget_bytes = available_bytes
        cap_tokens: Optional[int] = None
        if self.req_to_token_pool is None and not noop_kv_pool and not fused_sparse_kv:
            kv_budget_bytes, req_pool_bytes, req_rows, row_width, cap_tokens = (
                self._reserve_req_to_token_budget(
                    available_bytes, configurator=configurator
                )
            )
            if req_pool_bytes > 0:
                logger.info(
                    "Reserving %.2f GB of the KV cache budget for the "
                    "req_to_token pool (%d rows x %d cols).",
                    req_pool_bytes / (1 << 30),
                    req_rows,
                    row_width,
                )

        config = (
            self.config_from_budget(kv_budget_bytes, cap_tokens=cap_tokens)
            if cap_tokens is not None
            else self.config_from_budget(kv_budget_bytes)
        )
        config.max_running_requests = self.resolve_max_num_reqs(
            config.max_total_num_tokens
        )
        if noop_kv_pool and self.req_to_token_pool is None and not fused_sparse_kv:
            placeholder_bytes = (
                getattr(configurator, "_cell_size", 0) * get_schedule().page_size
            )
            config.max_running_requests = self._cap_max_num_reqs_to_budget(
                config.max_running_requests,
                available_bytes,
                placeholder_bytes=placeholder_bytes,
            )
        budget = self.sparse_kv_budget_plan
        if budget is not None:
            prealloc_rows = self._req_pool_pre_alloc_size() or 0
            config.max_running_requests = min(
                config.max_running_requests, budget.request_rows - prealloc_rows - 1
            )
        config = configurator.finalize_with_max_running_requests(config)
        sparse_kv_hbm_sizing = None
        if isinstance(configurator, DefaultPoolConfigurator):
            sparse_kv_hbm_sizing = configurator.get_sparse_kv_hbm_sizing(
                kv_budget_bytes, config.max_total_num_tokens
            )
        config.mem_fraction_static = get_schedule().mem_fraction_static
        # Foundry SAVE records the resolved config for LOAD.
        get_foundry_adapter().record_memory_pool_config(config)
        return config, sparse_kv_hbm_sizing

    def config_from_budget(
        self, budget_bytes: int, *, cap_tokens: Optional[int] = None
    ) -> MemoryPoolConfig:
        """Turn a KV byte budget into a pool config via the configurator, re-applying
        the external token constraints (user cap, page alignment, PP sync) and the
        optional ``cap_tokens`` clamp."""
        if get_memory().enable_unified_memory and not self.is_draft_worker:
            return self._unified_config_from_budget(budget_bytes, cap_tokens=cap_tokens)
        # Local import avoids a pool_configurator import cycle.
        from sglang.srt.model_executor.pool_configurator import (
            create_memory_pool_configurator,
        )

        configurator = create_memory_pool_configurator(self)
        config = configurator.calculate_pool_sizes(
            budget_bytes, get_schedule().page_size
        )
        if get_memory().enable_unified_memory:
            # Floor-align to 4096 B: the factories `.view()` the whole uint8
            # buffer as the KV/state dtype, so the total must be a dtype-size
            # multiple and a profiled budget is not. Flooring never overcommits.
            config.unified_total_bytes = budget_bytes - (budget_bytes % 4096)
        max_tokens = self._apply_token_constraints(config.max_total_num_tokens)
        if cap_tokens is not None:
            max_tokens = min(max_tokens, cap_tokens)
        # calculate_pool_sizes_from_max_tokens takes a token count, not a byte
        # budget; it cannot re-subtract the fixed pools, so capacity must not rise.
        assert max_tokens <= config.max_total_num_tokens, (
            f"token constraints must not raise capacity: {max_tokens} > "
            f"{config.max_total_num_tokens}"
        )
        if max_tokens != config.max_total_num_tokens:
            # Re-derive the capped budget: SWA carries unified_memory_pool_bytes;
            # Mamba factories fall back to token-count sizing without unified_total_bytes.
            config = configurator.calculate_pool_sizes_from_max_tokens(
                max_tokens, get_schedule().page_size
            )
        return config

    def _linear_lossless_verify_enabled(self) -> bool:
        """Whether GDN target-verify keeps (u, k, g) tuples instead of snapshots.

        The tuple replay is bit-identical to the snapshot verify, so it is used
        wherever it is supported: a GDN hybrid model verifying a linear draft
        chain with the Triton verify kernel on CUDA or ROCm. Everything else
        (tree verify, KDA, ReplaySSM, unified memory, ragged verify, FlashInfer
        verify, the AMD monokernel, other platforms) keeps the full-state
        snapshots.
        """
        if self.hybrid_gdn_config is None or self.spec_algorithm.is_none():
            return False
        if not (get_platform().is_cuda or get_platform().is_hip):
            return False
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        mamba = get_exec().mamba
        return (
            get_spec().speculative_eagle_topk == 1
            and not mamba.enable_linear_replayssm
            and not mamba.enable_linear_replayssm_spec
            # Triton writes tuples only when explicitly chosen; a substituted
            # verify keeps the snapshots.
            and (
                backends := model_execution_config(
                    ModelRole.TARGET
                ).linear_attn_backends
            ).verify.is_triton()
            and not backends.verify_substituted
            and not get_memory().enable_unified_memory
            # The verify reshapes the batch to a fixed draft width.
            and read_ragged_verify_mode() is RaggedVerifyMode.STATIC
            # sgl-amd-mono's GDN verify writes per-step snapshots into
            # intermediate_ssm, which the tuple verify does not allocate.
            and not get_exec().kernel.enable_amd_monokernel
        )

    def _spec_intermediate_bytes(
        self, n_slots: int, stage_per_req: int, pp_layer_scale: float
    ) -> int:
        """Target-verify scratch to reserve for ``n_slots`` request slots.

        The snapshot verify keeps a full (conv + SSM) snapshot per draft token,
        charged as ``stage_per_req * D`` (the priced state entry, including a
        fused draft's widening). The lossless tuple verify keeps only (u, k, g)
        per draft token, ~K x less; charging it the snapshot cost would park the
        difference as idle memory instead of KV cache, so ask memory_pool, which
        owns the allocation, for the real size.
        """
        if not self._linear_lossless_verify_enabled():
            # Charge the same adaptive-aware maximum draft width the pool
            # builders use, so the budget stays exact when a published draft
            # width exceeds the initial --speculative-num-draft-tokens.
            return (
                stage_per_req
                * n_slots
                * (
                    max_speculative_num_draft_tokens()
                    or get_spec().speculative_num_draft_tokens
                )
            )
        per_req = spec_intermediate_bytes_per_req(
            self.mambaish_config.mamba2_cache_params,
            # Same draft count the pool is built with (adaptive-aware maximum).
            max_speculative_num_draft_tokens()
            or get_spec().speculative_num_draft_tokens,
            speculative_eagle_topk=get_spec().speculative_eagle_topk,
            enable_linear_lossless_verify=True,
        )
        return int(per_req * pp_layer_scale) * n_slots

    def _unified_config_from_budget(self, budget_bytes, *, cap_tokens=None):
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy
        from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

        schedule = get_schedule()
        has_window, has_state = self._unified_window_and_state()
        if self._unified_plan is None:
            placement = self._fused_draft_for_pool_factory(self._fused_draft_decision())
            if (
                placement is None
                and not self.is_draft_worker
                and self.spec_aux_config.draft_kv_num_layers
            ):
                raise ValueError(
                    "Unified KV sizing requires the draft payload in the storage "
                    "plan; a separate private draft pool is not budgeted."
                )
            self._unified_plan = plan_kv_storage(
                self._kv_layer_decls(),
                page_size=self.page_size,
                fused_draft=placement,
                speculative_num_draft_tokens=(
                    None
                    if _pd_prefill_skips_mamba_spec_state()
                    else max_speculative_num_draft_tokens()
                ),
            )
        from sglang.srt.mem_cache.kv.decl import StateLifetime, WindowLifetime

        has_state = StateLifetime in self._unified_plan.lifetime_types()
        has_window = WindowLifetime in self._unified_plan.lifetime_types()
        pre_alloc = self._unified_pre_alloc_rows(has_state=has_state)
        ratio = schedule.mamba_full_memory_ratio
        requested = schedule.max_running_requests
        inp = KVSizingInputs(
            budget_bytes=budget_bytes,
            context_len=self.model_config.context_len,
            req_to_token_row_width=get_req_to_token_row_width(
                self.model_config.context_len
            ),
            pre_alloc_rows=pre_alloc,
            max_running_requests=(
                None if requested is None else max(1, requested // self.attn_dp_size)
            ),
            max_total_tokens=schedule.max_total_tokens,
            state_slots=(
                None
                if schedule.max_mamba_cache_size is None
                else schedule.max_mamba_cache_size // self.attn_dp_size
            ),
            state_share=ratio / (1 + ratio),
            state_strategy=StateSlotStrategy(
                radix_cache=not get_memory().disable_radix_cache,
                decode_only=get_disagg().disaggregation_mode == "decode",
                extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
                overlap=schedule.launches_before_result,
                lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
                skip_decode_lock=envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get(),
            ),
            radix_cache=not get_memory().disable_radix_cache,
            window_ratio=schedule.swa_full_tokens_ratio,
            floor_window=self.model_config.sliding_window_size if has_window else None,
        )
        frozen = self._unified_sized if cap_tokens is not None else None
        if frozen is not None:
            # Fixed allocations are already resident when free memory is measured.
            inp = msgspec.structs.replace(
                inp, budget_bytes=budget_bytes + frozen.fixed_bytes
            )
        if schedule.max_total_tokens is not None:
            # The user's token limit sizes the pool, as it does for separate
            # pools: the arena is what the solve would take for that many FULL
            # tokens, and FULL may still grow into the whole arena.
            inp = msgspec.structs.replace(
                inp,
                budget_bytes=self._unified_budget_for_full_tokens(
                    inp, schedule.max_total_tokens, frozen
                ),
            )
        sized = size_plan(self._unified_plan, inp, frozen=frozen)
        full = self._apply_token_constraints(sized.full_tokens)
        if cap_tokens is not None:
            full = min(full, cap_tokens)
        running = min(sized.max_running_requests, full // 2)
        if get_parallel().pp_size > 1:
            requests = torch.tensor(running, dtype=torch.int64)
            torch.distributed.all_reduce(
                requests,
                op=torch.distributed.ReduceOp.MIN,
                group=get_parallel().world_group.cpu_group,
            )
            running = requests.item()
        if full != sized.full_tokens or running != sized.max_running_requests:
            sized = size_plan(
                self._unified_plan,
                msgspec.structs.replace(
                    inp, max_total_tokens=full, running_cap=running
                ),
                frozen=frozen,
            )
        self._unified_sized = sized
        return MemoryPoolConfig(
            max_total_num_tokens=sized.full_tokens,
            max_running_requests=sized.max_running_requests,
            full_max_total_num_tokens=sized.full_tokens,
            swa_max_total_num_tokens=sized.window_tokens if has_window else None,
            unified_memory_pool_bytes=sized.total_bytes,
            unified_total_bytes=sized.total_bytes,
            unified_full_cap_tokens=sized.full_cap_tokens,
        )

    def _unified_budget_for_full_tokens(self, inp, full_tokens, frozen):
        """The smallest byte budget (within the measured one) whose solve
        gives at least ``full_tokens`` FULL tokens: the arena a token limit
        asks for, with windows and state sized by the same rules."""
        from sglang.srt.mem_cache.kv.sizing import size_plan

        uncapped = msgspec.structs.replace(inp, max_total_tokens=None)

        def full_at(budget):
            try:
                sized = size_plan(
                    self._unified_plan,
                    msgspec.structs.replace(uncapped, budget_bytes=budget),
                    frozen=frozen,
                )
            except RuntimeError:
                return 0
            return sized.full_tokens

        if full_at(inp.budget_bytes) <= full_tokens:
            return inp.budget_bytes
        alignment = inp.alignment
        low, high = 1, inp.budget_bytes // alignment
        while low < high:
            mid = (low + high) // 2
            if full_at(mid * alignment) >= full_tokens:
                high = mid
            else:
                low = mid + 1
        return low * alignment

    def _handle_max_mamba_cache(self, total_rest_memory):
        config = self.mambaish_config
        assert config is not None

        # mamba_cache_per_req covers every mamba layer, but under PP a rank only
        # allocates its own [start_layer, end_layer) slice. Charge the largest
        # per-stage share so every rank derives the same pool without a collective.
        all_mamba_layers = config.mamba2_cache_params.layers
        if self.pp_size > 1 and all_mamba_layers:
            max_stage_mamba_layers = max(
                sum(1 for i in all_mamba_layers if start <= i < end)
                for start, end in (
                    get_pp_indices(
                        self.model_config.num_hidden_layers,
                        rank,
                        self.pp_size,
                    )
                    for rank in range(self.pp_size)
                )
            )
        else:
            max_stage_mamba_layers = len(all_mamba_layers)
        pp_layer_scale = max_stage_mamba_layers / max(len(all_mamba_layers), 1)
        # A fused draft state block widens every state slot: price the entry
        # the unified factory carves out (host + draft + pad), not the host's.
        fused_state_entry = self.fused_entry_bytes("mamba")
        per_req = (
            config.mamba2_cache_params.mamba_cache_per_req
            if fused_state_entry is None
            else fused_state_entry
        )
        stage_per_req = int(per_req * pp_layer_scale)

        has_spec_dec = not self.spec_algorithm.is_none()
        # ReplaySSM drops the per-step intermediate_ssm scratch, so its mamba budget
        # no longer reserves the (1 + D/ratio) intermediate factor -- the whole
        # budget goes to persistent slots (K sized like non-spec), which is how the
        # freed ~9GB turns into higher max_running.
        # The ring is not part of mamba_cache_per_req. GDN replay is fixed-size
        # request scratch. KDA replay stays on each mamba slot unless host-only
        # checkpoints are on, in which case it follows live requests too.
        replayssm_active = self._replayssm_spec_model()
        mamba2_replay = self._mamba2_replayssm_spec()
        if replayssm_active:
            if mamba2_replay:
                from sglang.kernels.ops.mamba.mamba2_replayssm_spec import (
                    mamba2_replayssm_ring_len,
                )

                record_len = mamba2_replayssm_ring_len(
                    max_speculative_num_draft_tokens()
                )
            else:
                record_len = get_exec().mamba.linear_replayssm_cache_len
            replayssm_ring_per_req = (
                config.mamba2_cache_params.replayssm_ring_bytes_per_req(
                    record_len=record_len
                )
            )
        else:
            replayssm_ring_per_req = 0
        replayssm_ring_per_req = int(replayssm_ring_per_req * pp_layer_scale)
        request_scoped = (
            replayssm_active
            and not mamba2_replay
            and (self.hybrid_kda_config is None or host_only_mamba_checkpoint())
        )
        disagg = get_disagg()
        is_pd_decode = (
            disagg.disaggregation_mode == "decode" or disagg.enable_pd_role_switch
        )
        # Same accessor the req-pool builders use (0 outside PD decode /
        # role-switch); keeps this budget and the pools on one definition.
        decode_pre_alloc_size = self._req_pool_pre_alloc_size()
        # Since upstream #44015 the decode pool sizes the speculative scratch
        # from the verify batch alone: HybridMambaDecodeReqToTokenPool widens
        # mamba_spec_state_size by pre_alloc_size only for the linear
        # ReplaySSM-spec rings or PP-spec stable rows, with the same
        # conjunction the req-pool builder passes. Mirror that condition here
        # so the budget only charges intermediate rows the pools actually
        # allocate, and only rows charged here can be freed into extra slots
        # in the joint solve below.
        spec_pre_alloc_rows = (
            decode_pre_alloc_size
            if (
                get_exec().mamba.enable_linear_replayssm_spec
                and (
                    self.hybrid_gdn_config is not None
                    or self.hybrid_kda_config is not None
                )
                or pp_spec_stable_rows_enabled()
            )
            else 0
        )
        replayssm_fixed_bytes, replayssm_ring_per_slot = replayssm_ring_memory_charge(
            replayssm_ring_per_req,
            request_scoped=request_scoped,
            max_running_requests=get_schedule().max_running_requests,
            attn_dp_size=self.attn_dp_size,
            pre_alloc_rows=decode_pre_alloc_size,
        )
        extra_per_slot = replayssm_ring_per_slot + int(
            self.extra_mamba_cache_bytes_per_req * pp_layer_scale
        )
        fixed_state_bytes = replayssm_fixed_bytes
        if self.extra_mamba_cache_bytes_per_request_row:
            # live requests, the padding row and a PD decode's pre-allocated rows
            request_rows = (
                max(1, get_schedule().max_running_requests // self.attn_dp_size)
                + 1
                + self._req_pool_pre_alloc_size()
            )
            fixed_state_bytes += request_rows * int(
                self.extra_mamba_cache_bytes_per_request_row * pp_layer_scale
            )
        reserves_spec_state = (
            has_spec_dec
            and not replayssm_active
            and not _pd_prefill_skips_mamba_spec_state()
            and self.allocate_intermediate_ssm
        )
        if has_spec_dec:
            assert get_spec().speculative_num_draft_tokens is not None
            assert get_schedule().max_running_requests is not None

        # A PD decode (or a role-switch launch that builds the decode pool shape)
        # sizes the mamba pools from the decode-side demand, not from K alone:
        # HybridMambaDecodeReqToTokenPool raises the main pool to
        # (num_reqs + pre_alloc) * slots_per_req unconditionally, where num_reqs
        # is the request count later capped by resolve_max_num_reqs (min of the
        # per-worker max_running_requests and K // ratio). Charge the same
        # numbers here; otherwise the KV pool is sized against a budget the
        # pools later exceed and the server dies with a CUDA OOM while building
        # them. Since #44015 the pool only widens the intermediate scratch by
        # the pre-allocation rows under its own guard (spec_pre_alloc_rows
        # above), so the branches below charge those rows exactly when the
        # pools allocate them.
        # (disagg / is_pd_decode / decode_pre_alloc_size are computed above,
        # where the ReplaySSM ring charge needs the pre-allocation rows.)
        if is_pd_decode:
            from sglang.srt.mem_cache.allocation_sizing import (
                get_mamba_tracking_slots,
            )

            decode_slots_per_req = 1 + get_mamba_tracking_slots(
                extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
                overlap=not get_schedule().disable_overlap_schedule,
                lazy=False,
            )
        else:
            decode_slots_per_req = 1

        if get_schedule().max_mamba_cache_size is not None:
            # Use explicitly set max_mamba_cache_size
            get_context().override(
                "mamba_pool.per_dp_shard",
                max_mamba_cache_size=get_schedule().max_mamba_cache_size
                // self.attn_dp_size,
            )
            # Reserve intermediate memory based on capped max_num_reqs (+1: the
            # pool's padding slot, see memory_pool.py). Skipped under replayssm
            # and on PD prefill (no intermediate_ssm allocated).
            if reserves_spec_state:
                ratio = self._calculate_mamba_ratio()
                capped_reqs = min(
                    max(1, get_schedule().max_running_requests // self.attn_dp_size),
                    get_schedule().max_mamba_cache_size // ratio,
                )
                intermediate_size = self._spec_intermediate_bytes(
                    capped_reqs + spec_pre_alloc_rows + 1,
                    stage_per_req,
                    pp_layer_scale,
                )
                total_rest_memory = total_rest_memory - (intermediate_size / (1 << 30))
        elif (
            get_memory().disable_radix_cache or get_exec().mamba.decode_state_free_radix
        ) and get_schedule().max_running_requests is not None:
            get_context().override(
                "mamba_pool.from_max_running_requests",
                max_mamba_cache_size=max(
                    1, get_schedule().max_running_requests // self.attn_dp_size
                ),
            )
            # Reserve intermediate memory based on capped max_num_reqs (+1: the
            # pool's padding slot). Skipped under replayssm and on PD prefill.
            if reserves_spec_state:
                intermediate_size = self._spec_intermediate_bytes(
                    get_schedule().max_mamba_cache_size + spec_pre_alloc_rows + 1,
                    stage_per_req,
                    pp_layer_scale,
                )
                total_rest_memory = total_rest_memory - (intermediate_size / (1 << 30))
        elif self.post_capture_mamba_active:
            # Sized with the KV pool after capture (post_capture_kv_resize): reserve VA
            # for as many slots as the whole budget could hold and back none now.
            per_slot = stage_per_req + extra_per_slot
            reserved_slots = max(
                1,
                int((total_rest_memory * (1 << 30) - fixed_state_bytes) // per_slot)
                - 1,
            )
            get_context().override(
                "mamba_pool.post_capture_reservation",
                max_mamba_cache_size=reserved_slots,
            )
            if reserves_spec_state:
                max_reqs = max(
                    1, get_schedule().max_running_requests // self.attn_dp_size
                )
                intermediate_size = self._spec_intermediate_bytes(
                    max_reqs + spec_pre_alloc_rows + 1, stage_per_req, pp_layer_scale
                )
                total_rest_memory = total_rest_memory - (intermediate_size / (1 << 30))
            logger.info(
                "Post-capture state sizing: mamba state pool reserves %d slots "
                "(%.2f MB each); the slot count is set after capture",
                reserved_slots,
                per_slot / (1 << 20),
            )
            return total_rest_memory - fixed_state_bytes / (1 << 30)
        else:
            # Use ratio-based calculation to auto-fit available memory
            assert stage_per_req > 0
            per_req = stage_per_req

            # Solve jointly for max_mamba_cache_size (K), including the pool's
            # +1 padding slot on both buffers (see memory_pool.py).
            mamba_budget = (
                total_rest_memory
                * get_schedule().mamba_full_memory_ratio
                / (1 + get_schedule().mamba_full_memory_ratio)
            )
            mamba_budget_bytes = mamba_budget * (1 << 30)

            if reserves_spec_state:
                ratio = self._calculate_mamba_ratio()
                D = max_speculative_num_draft_tokens()
                max_reqs = max(
                    1, get_schedule().max_running_requests // self.attn_dp_size
                )
                # Joint solve: main_state + intermediate = mamba_budget.
                # When the pool guard above is on, price the pre-allocation
                # scratch rows into the budget first (at the snapshot cost the
                # freed block below gives back); it is zero whenever the pools
                # do not allocate those rows, so the common PD decode solve
                # is unchanged.
                budget_for_solve = (
                    mamba_budget_bytes - spec_pre_alloc_rows * per_req * D
                )
                max_mamba_cache_size = int(
                    (budget_for_solve - per_req * (1 + D) - extra_per_slot)
                    // (per_req * (1 + D / ratio) + extra_per_slot)
                )
                if self._linear_lossless_verify_enabled():
                    # The solve prices each running request's verify scratch as
                    # D full-state snapshots; the tuple verify needs far less.
                    # Spend the difference on slots while they still cap the
                    # running requests (ratio slots each, up to max_reqs) and
                    # leave the rest to the KV cache, so neither shrinks.
                    capped_reqs = min(max_reqs, max_mamba_cache_size // ratio)
                    tuple_row = self._spec_intermediate_bytes(
                        1, per_req, pp_layer_scale
                    )
                    # Only rows the solve priced above can free budget: the
                    # guarded pre-allocation rows count here exactly when the
                    # pools allocate (and the budget now carries) them.
                    freed = (capped_reqs + spec_pre_alloc_rows + 1) * (
                        per_req * D - tuple_row
                    )
                    extra_reqs = min(
                        max_reqs - capped_reqs,
                        freed // (ratio * (per_req + extra_per_slot) + tuple_row),
                    )
                    max_mamba_cache_size = max(
                        max_mamba_cache_size, ratio * (capped_reqs + extra_reqs)
                    )
                get_context().override(
                    "mamba_pool.memory_budget_spec",
                    max_mamba_cache_size=max_mamba_cache_size,
                )
                # Intermediate memory is included in mamba_budget, subtract it
                # so the return value only has main_state subtracted from total
                capped_reqs = min(
                    max_reqs, get_schedule().max_mamba_cache_size // ratio
                )
                intermediate_size = self._spec_intermediate_bytes(
                    capped_reqs + spec_pre_alloc_rows + 1,
                    per_req,
                    pp_layer_scale,
                )
                total_rest_memory = total_rest_memory - (intermediate_size / (1 << 30))
            else:
                per_slot = per_req + extra_per_slot
                get_context().override(
                    "mamba_pool.memory_budget",
                    max_mamba_cache_size=int(
                        (mamba_budget_bytes - fixed_state_bytes - per_slot) // per_slot
                    ),
                )

        # Validate: max_mamba_cache_size must be positive after memory allocation.
        # A non-positive value means GPU memory is insufficient for the requested
        # configuration. Fail fast with actionable advice instead of silently
        # producing garbled output at runtime.
        if get_schedule().max_mamba_cache_size <= 0:
            raise RuntimeError(
                f"Not enough GPU memory for hybrid (mamba/linear-attention) state cache. "
                f"Computed max_mamba_cache_size={get_schedule().max_mamba_cache_size} "
                f"(total_rest_memory={total_rest_memory:.2f} GB, "
                f"mamba_cache_per_req={stage_per_req / (1 << 20):.2f} MB). "
                f"Try: (1) reduce --max-running-requests, "
                f"(2) increase --mem-fraction-static, "
                f"(3) reduce --speculative-num-draft-tokens, or "
                f"(4) use GPUs with more memory."
            )

        # +1 accounts for each pool's padding slot. On PD decode the pool
        # builder raises the main pool to (num_reqs + pre_alloc) * slots_per_req
        # (HybridMambaDecodeReqToTokenPool); bound num_reqs by the same caps
        # resolve_max_num_reqs applies (per-worker max_running_requests and
        # K // ratio) so the charge covers the raise without treating K itself
        # as the request count, which would overcharge whenever num_reqs < K.
        main_slots = get_schedule().max_mamba_cache_size
        if is_pd_decode:
            decode_req_bound = main_slots // self._calculate_mamba_ratio()
            if get_schedule().max_running_requests is not None:
                decode_req_bound = min(
                    decode_req_bound,
                    max(1, get_schedule().max_running_requests // self.attn_dp_size),
                )
            main_slots = max(
                main_slots,
                (max(1, decode_req_bound) + decode_pre_alloc_size)
                * decode_slots_per_req,
            )
        mamba_state_memory = (
            (main_slots + 1) * (stage_per_req + extra_per_slot) + fixed_state_bytes
        ) / (1 << 30)
        return total_rest_memory - mamba_state_memory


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


def _platform_kv_pool_required(*, base: type, message: str) -> type:
    # Still a subclass of the in-tree default, as the resolver promises a pool
    # class of that kind; constructing it raises before anything is allocated.
    class PlatformKVPoolRequired(base):
        def __init__(self, *args, **kwargs):
            raise ValueError(message)

    return PlatformKVPoolRequired


def is_post_capture_kv_active(
    *,
    server_args: ServerArgs,
    is_draft_worker: bool,
    spec_algorithm: SpeculativeAlgorithm,
    token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator],
) -> bool:
    if is_draft_worker:
        # A dflash-family draft pool is indexed by the target's token ids, so it
        # follows the target pool's post-capture backing. A draft KV ring is a
        # fixed pool indexed by request slot instead.
        return (
            spec_algorithm.is_dflash_family()
            and not get_spec().speculative_dflash_draft_kv_ring
            and token_to_kv_pool_allocator.get_kvcache().post_capture_active
        )
    return recorded_auto_kv_sizing(server_args).active and current_platform.is_cuda()


def build_kv_cache_configurator(
    model_runner: ModelRunner,
    *,
    memory_pool_config: Optional[MemoryPoolConfig] = None,
    draft_parallel_layout: DraftParallelLayout | None = None,
) -> KVCacheConfigurator:
    if current_platform.is_npu() and not model_runner.is_draft_worker:
        from sglang.srt.hardware_backend.npu.moe.mega_moe import (
            configure_arch35_prefill_capacity,
        )

        configure_arch35_prefill_capacity(
            model_runner.model,
            model_type=model_runner.model_config.hf_text_config.model_type,
            eager_prefill=(
                model_runner.server_args.disable_prefill_cuda_graph
                and model_runner.spec_algorithm.is_none()
                and not model_runner.server_args.enable_two_batch_overlap
                and not get_exec().moe.is_ep_offset_joiner
            ),
        )

    own_state = megakernel_state(model_runner.model)
    resolved_pool_config = (
        memory_pool_config
        if memory_pool_config is not None
        else model_runner.memory_pool_config
    )
    # The replica count that shares this KV budget is the deployment's, not
    # the one a draft scope reports; the pool is allocated outside any scope,
    # so the PP width comes from the runner's own group.
    return KVCacheConfigurator(
        device=model_runner.device,
        gpu_id=model_runner.gpu_id,
        attn_dp_size=get_parallel().attn_dp_size,
        pp_size=model_runner.pp_group.world_size,
        pp_group=model_runner.pp_group,
        model=model_runner.model,
        model_config=model_runner.model_config,
        server_args=model_runner.server_args,
        kv_cache_dtype=model_runner.kv_cache_dtype,
        kv_cache_dtype_str=model_runner.kv_cache_dtype_str,
        model_dtype=model_runner.dtype,
        page_size=model_runner.page_size,
        sliding_window_size=model_runner.sliding_window_size,
        spec_algorithm=model_runner.spec_algorithm,
        is_draft_worker=model_runner.is_draft_worker,
        post_capture_kv_active=is_post_capture_kv_active(
            server_args=model_runner.server_args,
            is_draft_worker=model_runner.is_draft_worker,
            spec_algorithm=model_runner.spec_algorithm,
            token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        ),
        spec_aux_config=model_runner.spec_aux_config,
        draft_parallel_layout=draft_parallel_layout,
        is_hybrid_swa=model_runner.is_hybrid_swa,
        is_hybrid_swa_compress=model_runner.is_hybrid_swa_compress,
        use_mla_backend=model_runner.use_mla_backend,
        layer_info=model_runner.layer_info,
        forward_stream=model_runner.forward_stream,
        req_to_token_pool=model_runner.req_to_token_pool,
        sampling_params_pool=model_runner.sampling_params_pool,
        token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        token_to_kv_pool=model_runner.token_to_kv_pool,
        memory_pool_config=resolved_pool_config,
        draft_model_idx=model_runner.draft_model_idx,
        extra_mamba_cache_bytes_per_req=(
            0 if own_state is None else own_state.state_bytes_per_slot
        ),
        extra_mamba_cache_bytes_per_request_row=(
            0 if own_state is None else own_state.state_bytes_per_request_row
        ),
        allocate_intermediate_ssm=own_state is None or own_state.keeps_draft_ssm,
    )


def allocate_runner_memory_pool(
    model_runner: ModelRunner,
    memory_pool_config: Optional[MemoryPoolConfig] = None,
    *,
    draft_parallel_layout: DraftParallelLayout | None = None,
    configurator: Optional[KVCacheConfigurator] = None,
) -> KVCacheConfigResult:
    if configurator is None:
        configurator = build_kv_cache_configurator(
            model_runner,
            memory_pool_config=memory_pool_config,
            draft_parallel_layout=draft_parallel_layout,
        )
    else:
        assert memory_pool_config is None and draft_parallel_layout is None, (
            "Pass memory_pool_config and draft_parallel_layout to build_kv_cache_configurator"
        )
    expert_slots = None
    if get_exec().moe.enable_paged_experts and (
        get_exec().moe.paged_experts_num_resident in (None, "auto")
    ):
        # --paged-experts-num-resident auto: the KV cache first, then the expert slots.
        from sglang.srt.layers.moe.paged_experts.sizing import ExpertSlotSizing

        expert_slots = ExpertSlotSizing.for_model(
            model_runner.model, configurator, model_runner.pre_model_load_memory
        )
    result = configurator.configure(
        pre_model_load_memory=model_runner.pre_model_load_memory
    )
    if expert_slots is not None:
        expert_slots.size(result.max_total_num_tokens)
    return result


def allocate_target_memory_pool(
    *, tp_worker: BaseTpWorker, draft_worker=None
) -> Optional[KVCacheConfigurator]:
    runner = tp_worker.model_runner
    post_capture_configurator: Optional[KVCacheConfigurator] = None
    pools_ready = (
        runner.req_to_token_pool is not None
        and runner.token_to_kv_pool_allocator is not None
        and (
            runner.memory_pool_config is not None or runner.token_to_kv_pool is not None
        )
    )
    if not pools_ready:
        preloaded_weights_bytes = tp_worker.preloaded_weights_bytes
        if draft_worker is not None:
            preloaded_weights_bytes += draft_worker.preloaded_weights_bytes
        runner.account_preloaded_weights(preloaded_weights_bytes)
        configurator = build_kv_cache_configurator(
            runner,
            draft_parallel_layout=(
                draft_worker.draft_parallel_layout if draft_worker is not None else None
            ),
        )
        runner.bind_memory_pool(
            allocate_runner_memory_pool(runner, configurator=configurator)
        )
        if configurator.post_capture_kv_active:
            post_capture_configurator = configurator
    tp_worker.assert_memory_pool_capacity()
    return post_capture_configurator
