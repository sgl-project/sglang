from __future__ import annotations

import logging
import weakref
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import msgspec
import torch

from sglang.srt.layers.attention.graph_variants import STRIDEKV_REUSE
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
    get_is_capture_mode,
)
from sglang.srt.utils import get_device_module, is_hip, is_xpu, round_up
from sglang.srt.utils.device import is_pin_memory_available

if is_xpu():
    from sgl_kernel import (
        load_cache_to_device_buffer_dsv4_mla,
        load_cache_to_device_buffer_mla,
    )

    def copy_cache_planned_mla(*args, **kwargs):
        raise RuntimeError(
            "HiSparse shared-index prefetch is unsupported on XPU: "
            "copy_cache_planned_mla has no AOT sgl_kernel implementation."
        )

    def load_blocks_to_device_buffer_mha(*args, **kwargs):
        raise RuntimeError(
            "MiniMax M3 HiSparse block swap-in is unsupported on XPU: "
            "load_blocks_to_device_buffer_mha has no AOT sgl_kernel implementation."
        )

else:
    from sglang.kernels.ops.kvcache.hisparse import (
        HiSparseSpecState,
        copy_cache_planned_mla,
        load_blocks_to_device_buffer_mha,
        load_cache_to_device_buffer_dsv4_mla,
        load_cache_to_device_buffer_mla,
        load_cache_to_device_buffer_spec_mla,
        SPEC_SWAP_MAX_OCCURRENCES,
        SPEC_SWAP_MAX_STEPS,
    )
    from sglang.kernels.ops.kvcache.hisparse_slot_mapping import (
        gather_stridekv_reuse_locs,
        update_stridekv_reuse_tail_slots,
    )

from sglang.srt.configs.model_config import (
    dsa_layer_skips_topk,
    dsa_shared_kv_providers,
    is_deepseek_dsa,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KVCache,
    MiniMaxSparseKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.pool_host.mha import HiSparseMHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.kernels.ops.kvcache.hisparse import HiSparseSpecState
    from sglang.srt.managers.schedule_batch import ScheduleBatch

device_module = get_device_module()

_is_hip = is_hip()
_is_xpu = is_xpu()

logger = logging.getLogger(__name__)


class HiSparseAct(NamedTuple):
    start_event: device_module.Event
    finish_event: device_module.Event
    req: Req


class HiSparseTokenStats(NamedTuple):
    device_tokens: int
    device_token_usage: float
    host_tokens: int
    host_token_usage: float


_STRIDEKV_PLAN_RING_SIZE = 4


class StrideKVStepPlan(msgspec.Struct, frozen=True):
    """Per-step immutable StrideKV control metadata carried from scheduler to forward."""

    plan_id: int
    ring_slot: int
    raw_bs: int
    is_pure_reuse: bool
    has_warm_rows: bool
    retrieve_mask_cpu: torch.Tensor
    window_offset_cpu: torch.Tensor
    req_pool_indices_gpu: torch.Tensor
    seq_lens_gpu: torch.Tensor
    write_phys_locs_gpu: torch.Tensor


class StrideKVStats(msgspec.Struct):
    """Lightweight CPU-only diagnostic counters for StrideKV periodic reuse."""

    total_decode_steps: int = 0
    retrieve_steps: int = 0
    pure_reuse_steps: int = 0
    active_retrieve_rows: int = 0
    warm_reuse_rows: int = 0
    cold_start_snap_rows: int = 0
    eviction_invalidations: int = 0
    swap_in_layer_launches: int = 0
    reuse_gather_layer_launches: int = 0


def resolve_shared_index_layers(
    *,
    hf_text_config,
) -> Optional[List[bool]]:
    """Per-layer "reuses the previous layer's top-k index" pattern, or None.

    Mirrors DeepseekV2AttentionMLA's skip_topk derivation (index_topk_pattern /
    index_topk_freq / cli_factor); None when the model has no sharing or the
    prefetch conflicts with shared KV layers or pipeline parallelism.
    """
    if not is_deepseek_dsa(hf_text_config):
        return None
    num_layers = hf_text_config.num_hidden_layers
    cli_factor = getattr(hf_text_config, "cli_factor", 1) or 1
    if cli_factor > 1:
        pattern = [i % cli_factor != 0 for i in range(num_layers)]
    else:
        pattern = [dsa_layer_skips_topk(hf_text_config, i) for i in range(num_layers)]
    if not any(pattern):
        return None
    # Shared-KV readers swap in under their provider's layer id, which must then
    # neither consume nor anchor a prefetch plan built from another layer's top-k.
    if any(
        pattern[provider] or (provider + 1 < num_layers and pattern[provider + 1])
        for provider in dsa_shared_kv_providers(hf_text_config)
    ):
        logger.warning(
            "HiSparse shared-index prefetch is unsupported when a shared-KV "
            "provider layer belongs to a shared-index group; falling back to "
            "synchronous swap-in."
        )
        return None
    # Speculative decoding is supported by the HiSparse multi-step swap path;
    # only pipeline parallelism still prevents the shared-index prefetch plan.
    if get_parallel().pp_size != 1:
        logger.warning(
            "HiSparse shared-index prefetch is unsupported under pipeline "
            "parallelism; falling back to synchronous swap-in."
        )
        return None
    return pattern


def _resolve_pool_layer_index(
    *,
    kvcache: KVCache,
    device_pool: KVCache,
    callers_pass_model_layer_ids: bool,
) -> Optional[Dict[int, int]]:
    # A hybrid pool keeps only its full-attention layers, in a dense full pool.
    if isinstance(kvcache, HybridLinearKVPool):
        return kvcache.full_attention_layer_id_mapping
    # A pipeline-parallel stage keeps only its own layers.
    if callers_pass_model_layer_ids and device_pool.start_layer > 0:
        return {
            device_pool.start_layer + layer_index: layer_index
            for layer_index in range(device_pool.layer_num)
        }
    return None


def _build_prefetch_groups(
    is_shared_index_layer: List[bool],
) -> Tuple[Dict[int, List[int]], List[int]]:
    """Group consecutive shared-index (skip) layers under their anchor layer.

    Returns (groups, slot): anchor layer_id -> ordered skip layers, and each
    skip layer's position in its group (indexes the per-slot prefetch events).
    """
    groups: Dict[int, List[int]] = {}
    slot = [0] * len(is_shared_index_layer)
    anchor = None
    for i, is_shared in enumerate(is_shared_index_layer):
        if not is_shared:
            anchor = i  # compute layer; anchors the skip layers after it
            continue
        assert anchor is not None, (
            f"shared-index (skip) layer {i} has no preceding compute layer; "
            "the model's index-topk pattern is invalid"
        )
        group = groups.setdefault(anchor, [])
        slot[i] = len(group)
        group.append(i)
    return groups, slot


class HiSparseSpecSwapManager:
    """Own HiSparse speculative-swap state and request lifecycle."""

    HASH_MULTIPLIER = 2654435761
    MIN_SCRATCH_CAPACITY = 1024
    NUM_METADATA_VALUES_PER_OCCURRENCE = 5
    NUM_COUNTERS_PER_REQUEST = 4

    def __init__(
        self,
        coordinator: HiSparseCoordinator,
        *,
        num_draft_tokens: int,
    ) -> None:
        self._coordinator = weakref.proxy(coordinator)
        self.enabled = num_draft_tokens > 0
        self.num_draft_tokens = num_draft_tokens
        self.scratch_capacity = 0
        self._scratch_reqs: set[int] = set()

        layer_num = coordinator.mem_pool_device.layer_num
        max_num_req_slots = coordinator.req_to_token_pool.req_to_token.shape[0]
        self.req_to_scratch = torch.empty(
            (layer_num, max_num_req_slots, 0),
            dtype=torch.int32,
            device=coordinator.device,
        )
        self.states: tuple[HiSparseSpecState, ...] = ()
        self.top_k_device_locs: Optional[torch.Tensor] = None
        if not self.enabled:
            return

        if _is_xpu:
            raise ValueError("HiSparse speculative swap is unsupported on XPU.")
        if coordinator.is_dsv4_hisparse:
            raise ValueError("HiSparse spec swap currently supports DSA caches only.")
        if not 2 <= num_draft_tokens <= SPEC_SWAP_MAX_STEPS or coordinator.top_k < 1024:
            raise ValueError(
                f"HiSparse spec swap requires 2-{SPEC_SWAP_MAX_STEPS} draft tokens "
                "and top_k >= 1024."
            )
        workspace_capacity = num_draft_tokens * coordinator.top_k
        if workspace_capacity > SPEC_SWAP_MAX_OCCURRENCES:
            raise ValueError(
                "HiSparse spec swap supports at most "
                f"{SPEC_SWAP_MAX_OCCURRENCES} occurrences."
            )
        if max_num_req_slots > coordinator.device_buffer_size:
            raise ValueError(
                "HiSparse spec request capacity must not exceed device_buffer_size."
            )

        scratch_capacity = min(
            workspace_capacity,
            max(
                self.MIN_SCRATCH_CAPACITY,
                workspace_capacity - coordinator.device_buffer_size,
            ),
        )
        # KPool tails widen the selection, but scratch must span whole KV pages.
        self.scratch_capacity = round_up(scratch_capacity, coordinator.page_size)
        hash_size = 1 << max(1, (2 * coordinator.device_buffer_size - 1).bit_length())
        self._cache_index = torch.full(
            (layer_num, max_num_req_slots, 2, hash_size),
            -1,
            dtype=torch.int64,
            device=coordinator.device,
        )
        self._cache_policy = torch.zeros(
            (layer_num, max_num_req_slots + 1, coordinator.device_buffer_size),
            dtype=torch.int32,
            device=coordinator.device,
        )
        metadata_width = max(
            self.NUM_COUNTERS_PER_REQUEST * max_num_req_slots,
            self.NUM_METADATA_VALUES_PER_OCCURRENCE * workspace_capacity,
        )
        self._scratch_state = torch.full(
            # The kernel reads pairs of int32 values as 64-bit hash entries.
            (max_num_req_slots + 1, round_up(metadata_width, 2)),
            -1,
            dtype=torch.int32,
            device=coordinator.device,
        )
        self._scratch_state[0].zero_()
        self.req_to_scratch = torch.zeros(
            (layer_num, max_num_req_slots, self.scratch_capacity),
            dtype=torch.int32,
            device=coordinator.device,
        )
        self.states = tuple(
            HiSparseSpecState(
                cache_index=self._cache_index[layer_id],
                cache_policy=self._cache_policy[layer_id],
                scratch_locs=self.req_to_scratch[layer_id],
                scratch_state=self._scratch_state,
            )
            for layer_id in range(layer_num)
        )

        tokens = torch.arange(
            coordinator.device_buffer_size,
            dtype=torch.int64,
            device=coordinator.device,
        )
        self._hash_slots = ((tokens * self.HASH_MULTIPLIER) & (hash_size - 1)).to(
            torch.long
        )
        self._hash_entries = (tokens << 32) | tokens
        self.top_k_device_locs = torch.full(
            (max_num_req_slots, num_draft_tokens, coordinator.top_k),
            -1,
            dtype=torch.int32,
            device=coordinator.device,
        )

    @property
    def miss_plan_capacity(self) -> int:
        return self._coordinator.top_k * max(1, self.num_draft_tokens)

    def invalidate_cache(self, req_pool_idx: int) -> None:
        if self.enabled:
            self._cache_index[:, req_pool_idx].fill_(-1)

    def reset(self, req_pool_idx: int) -> None:
        if not self.enabled:
            return
        self._cache_index[:, req_pool_idx].fill_(-1)
        self._cache_index[:, req_pool_idx, 0, self._hash_slots] = (
            self._hash_entries.view(1, -1)
        )
        self._cache_policy[:, 0, req_pool_idx].zero_()
        self._cache_policy[:, req_pool_idx + 1].zero_()
        max_num_req_slots = self.req_to_scratch.shape[1]
        self._scratch_state[
            0,
            req_pool_idx : self.NUM_COUNTERS_PER_REQUEST
            * max_num_req_slots : max_num_req_slots,
        ] = 0
        self._scratch_state[req_pool_idx + 1].fill_(-1)

    def allocate_scratch(self, req_pool_idx: int) -> None:
        """Reserve one request's graph-stable swap workspace at admission."""
        if not self.enabled or req_pool_idx in self._scratch_reqs:
            return
        allocator = self._coordinator.token_to_kv_pool_allocator
        scratch_locs = allocator.hisparse_attn_allocator.alloc(self.scratch_capacity)
        if scratch_locs is None:
            raise RuntimeError(
                "HiSparse spec failed to allocate "
                f"{self.scratch_capacity} scratch slots."
            )
        # Physical slots are shared by all KV layers, but every full-index
        # layer rotates those IDs between persistent cache and scratch
        # independently. Keep per-layer location views so one layer cannot
        # overwrite the next layer's ownership state.
        self.req_to_scratch[:, req_pool_idx].copy_(scratch_locs.to(torch.int32))
        self._scratch_reqs.add(req_pool_idx)

    def free_unrotated_scratch(self, req_pool_idx: int) -> None:
        """Free scratch before any swap kernel has changed its ownership."""
        if not self.enabled or req_pool_idx not in self._scratch_reqs:
            return
        self._coordinator.token_to_kv_pool_allocator.free_hisparse_indices(
            self.req_to_scratch[0, req_pool_idx].clone()
        )
        self.clear_scratch(req_pool_idx)

    def clear_scratch(self, req_pool_idx: int) -> None:
        if not self.enabled or req_pool_idx not in self._scratch_reqs:
            return
        self.req_to_scratch[:, req_pool_idx].zero_()
        self._scratch_reqs.remove(req_pool_idx)

    def extend_owned_locs(
        self, req_pool_idx: int, owned_locs: torch.Tensor
    ) -> torch.Tensor:
        if not self.enabled or req_pool_idx not in self._scratch_reqs:
            return owned_locs
        return torch.cat([owned_locs, self.req_to_scratch[:, req_pool_idx].reshape(-1)])

    def prepare_verify(self, batch: ScheduleBatch) -> None:
        """Bind target-verify KV writes to the side buffer's extra page."""
        coordinator = self._coordinator
        req_pool_indices = batch.req_pool_indices
        verify_cache_locs = batch.out_cache_loc
        start_positions = batch.seq_lens

        if not self.enabled:
            raise RuntimeError("HiSparse spec is not initialized.")
        if self.num_draft_tokens > coordinator.page_size - 1:
            raise ValueError(
                f"HiSparse spec needs {self.num_draft_tokens} verify slots, but the "
                f"extra page has only {coordinator.page_size - 1} usable slots."
            )
        expected_slots = req_pool_indices.numel() * self.num_draft_tokens
        if verify_cache_locs.numel() != expected_slots:
            raise ValueError(
                f"HiSparse verify slot mismatch: expected {expected_slots}, "
                f"got {verify_cache_locs.numel()}."
            )

        # CPU-side logical reservations cover verify even when overlap lags seq_lens.
        for req in batch.reqs:
            req_pool_idx = req.kv.req_pool_idx
            allocated_len = int(
                coordinator.req_to_host_pool_allocated_len[req_pool_idx]
            )
            if req.kv.kv_allocated_len > allocated_len:
                coordinator.mem_pool_host.alloc_paged_token_slots(
                    coordinator.req_to_host_pool,
                    coordinator.req_to_host_pool_allocated_len,
                    req_pool_idx,
                    allocated_len,
                    req.kv.kv_allocated_len - allocated_len,
                )

        extra_start = coordinator.device_buffer_size + 1
        row_indices = torch.repeat_interleave(req_pool_indices, self.num_draft_tokens)
        offsets = (
            torch.arange(
                expected_slots, dtype=torch.int64, device=req_pool_indices.device
            )
            % self.num_draft_tokens
        )
        token_positions = (
            torch.repeat_interleave(
                start_positions.to(torch.int64), self.num_draft_tokens
            )
            + offsets
        )
        columns = extra_start + offsets
        device_locs = coordinator.req_to_device_buffer[row_indices, columns]
        coordinator.req_device_buffer_tokens[:, row_indices, columns] = (
            token_positions.to(torch.int32).unsqueeze(0)
        )
        coordinator.req_device_buffer_token_locs[:, row_indices, columns] = (
            device_locs.to(torch.int32).unsqueeze(0)
        )
        coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping[
            verify_cache_locs
        ] = device_locs

    def _backup_device_locs_to_host(
        self, host_locs: torch.Tensor, device_locs: torch.Tensor
    ) -> None:
        if host_locs.numel() == 0:
            return
        coordinator = self._coordinator
        coordinator.wait_for_pending_backup()
        schedule_stream = device_module.current_stream()
        device_locs = device_locs.contiguous()
        with device_module.stream(coordinator.decode_backup_stream):
            coordinator.decode_backup_stream.wait_stream(schedule_stream)
            if coordinator.decode_producer_stream is not None:
                coordinator.decode_backup_stream.wait_stream(
                    coordinator.decode_producer_stream
                )
            coordinator.mem_pool_host.backup_from_device_all_layer(
                coordinator.mem_pool_device,
                host_locs,
                device_locs,
                io_backend="kernel",
            )
            if host_locs.is_cuda:
                host_locs.record_stream(coordinator.decode_backup_stream)
            if device_locs.is_cuda:
                device_locs.record_stream(coordinator.decode_backup_stream)
            coordinator._backup_done_event.record()
        coordinator._has_pending_backup = True
        coordinator.wait_for_pending_backup()

    def commit_accept_tokens(
        self, batch: ScheduleBatch, accept_indices: torch.Tensor
    ) -> None:
        """Persist accepted target-verify KV in host and the persistent buffer."""
        if batch.forward_mode.is_idle():
            return
        coordinator = self._coordinator
        req_pool_indices = batch.req_pool_indices[:, None]
        verify_cache_locs = batch.out_cache_loc

        if verify_cache_locs.numel() == 0:
            return
        batch_size = req_pool_indices.numel()
        if batch_size == 0 or verify_cache_locs.numel() % batch_size != 0:
            raise ValueError("HiSparse verify cache locations are not request-aligned.")

        valid = accept_indices >= 0
        counts = valid.sum(dim=1)
        steps = torch.arange(accept_indices.shape[1], device=accept_indices.device)
        positions = batch.seq_lens[:, None].to(torch.int64) + steps
        mapping = (
            coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        )
        # Keep a fixed width: boolean indexing and GPU-sized repeat_interleave sync.
        verify_width = verify_cache_locs.numel() // batch_size
        row_offsets = (
            torch.arange(batch_size, device=accept_indices.device)[:, None]
            * verify_width
        )
        source_offsets = torch.where(valid, accept_indices, row_offsets + steps)
        source_device_locs = mapping[verify_cache_locs[source_offsets]].clone()
        canonical_locs = coordinator.req_to_token_pool.req_to_token[
            req_pool_indices, positions
        ]

        # Keep hot tokens and each request's newest token in persistent slots.
        cache_mask = valid & (
            (positions < coordinator.device_buffer_size)
            | (steps == counts[:, None] - 1)
        )
        cache_positions = torch.where(
            cache_mask,
            positions.clamp(max=coordinator.device_buffer_size),
            coordinator.device_buffer_size + 1 + steps,
        )
        cache_locs = coordinator.req_to_device_buffer[req_pool_indices, cache_positions]
        destination_locs = torch.where(cache_mask, cache_locs, source_device_locs)
        coordinator.mem_pool_device.transfer_values_on_device(
            dst_indices=destination_locs.flatten(),
            src_indices=source_device_locs.flatten(),
        )

        # Rejected padding goes to this request's reserved, not-yet-visible host slots.
        host_locs = coordinator.req_to_host_pool[req_pool_indices, positions]
        self._backup_device_locs_to_host(
            host_locs.flatten(), destination_locs.flatten()
        )

        # Scalar indexed assignment performs a blocking CPU-to-CUDA copy.
        mapping.index_fill_(0, verify_cache_locs, 0)
        mapping[canonical_locs] = torch.where(cache_mask, cache_locs, 0)
        coordinator.req_device_buffer_tokens[:, req_pool_indices, cache_positions] = (
            torch.where(
                cache_mask,
                positions.to(torch.int32),
                coordinator.req_device_buffer_tokens[
                    :, req_pool_indices, cache_positions
                ],
            )
        )
        coordinator.req_device_buffer_token_locs[
            :, req_pool_indices, cache_positions
        ] = torch.where(
            cache_mask,
            cache_locs.to(torch.int32),
            coordinator.req_device_buffer_token_locs[
                :, req_pool_indices, cache_positions
            ],
        )
        for req in batch.reqs:
            coordinator._skip_first_backup[req.kv.req_pool_idx] = True

    def swap_in(
        self,
        req_pool_indices: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
        **plan,
    ) -> torch.Tensor:
        if not self.enabled:
            raise RuntimeError("HiSparse spec swap is not initialized.")
        num_reqs = req_pool_indices.size(0)
        num_steps, num_top_k = top_k_result.shape[1:]
        if num_steps != self.num_draft_tokens:
            raise ValueError(
                f"HiSparse spec step mismatch: expected {self.num_draft_tokens}, "
                f"got {num_steps}."
            )
        assert self.top_k_device_locs is not None
        top_k_indices = self.top_k_device_locs[:num_reqs, :num_steps, :num_top_k]
        coordinator = self._coordinator
        load_cache_to_device_buffer_spec_mla(
            top_k_tokens=top_k_result,
            device_buffer_tokens=coordinator.req_device_buffer_tokens[layer_id],
            host_cache_locs=coordinator.req_to_host_pool,
            device_buffer_locs=coordinator.req_device_buffer_token_locs[layer_id],
            host_cache=coordinator.mem_pool_host.kv_buffer[layer_id],
            device_buffer=coordinator.mem_pool_device.kv_buffer[layer_id],
            top_k_device_locs=top_k_indices,
            req_pool_indices=req_pool_indices,
            seq_lens=compressed_seq_lens,
            state=self.states[layer_id],
            num_real_reqs=coordinator.num_real_reqs,
            **plan,
        )
        return top_k_indices

    def output_locs(self, top_k_result: torch.Tensor, num_reqs: int) -> torch.Tensor:
        if not self.enabled or self.top_k_device_locs is None:
            raise RuntimeError("HiSparse spec swap is not initialized.")
        return self.top_k_device_locs[
            :num_reqs, : top_k_result.shape[1], : top_k_result.shape[2]
        ]


class HiSparseCoordinator:
    # Class-level defaults keep legacy __new__ unit-test stubs safe when
    # __init__ is bypassed (zero overhead on normal instances).
    retrieve_stride: int = 1
    enable_stridekv: bool = False

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: Union[
            HiSparseTokenToKVPoolAllocator,
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        ],
        top_k: int,
        device_buffer_size: int,
        device: str,
        tp_group,
        host_to_device_ratio: int = 2,
        swap_in_block_size: int = 960,
        shared_index_layers: Optional[List[bool]] = None,
        num_draft_tokens: int = 0,
        retrieve_stride: int = 1,
    ):
        if (
            not isinstance(retrieve_stride, int)
            or isinstance(retrieve_stride, bool)
            or retrieve_stride < 1
        ):
            raise ValueError(
                f"retrieve_stride must be an integer >= 1, got {retrieve_stride!r}"
            )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.top_k = top_k
        self.device_buffer_size = device_buffer_size
        self.device = device
        self.swap_in_block_size = swap_in_block_size
        self.retrieve_stride: int = retrieve_stride
        self.enable_stridekv: bool = retrieve_stride > 1
        self.stridekv_stats = StrideKVStats()
        # Timing probe: skip the host->device KV bytes to measure the "IO is
        # free" floor. Produces garbage output; benchmarking only.
        self.skip_io = envs.SGLANG_DEBUG_HISPARSE_SKIP_IO.get()
        if _is_xpu and self.skip_io:
            raise ValueError(
                "SGLANG_DEBUG_HISPARSE_SKIP_IO is unsupported on XPU: the AOT swap-in "
                "ops do not accept skip_io, so timings would silently include the KV "
                "copy."
            )
        self.compress_ratio = self.token_to_kv_pool_allocator.compress_ratio

        kvcache = self.token_to_kv_pool_allocator.get_kvcache()
        self.is_dsv4_hisparse = isinstance(
            self.token_to_kv_pool_allocator, DeepSeekV4HiSparseTokenToKVPoolAllocator
        )
        self.is_m3_hisparse = isinstance(kvcache, MiniMaxSparseKVPool)
        self.mem_pool_device = self.token_to_kv_pool_allocator.get_hisparse_kvcache()
        if self.is_dsv4_hisparse:
            page_size = self.mem_pool_device.page_size
            num_host_pages = (
                self.token_to_kv_pool_allocator.size_full // self.compress_ratio
                + page_size
                - 1
            ) // page_size
            self.mem_pool_host = DeepSeekV4PagedHostPool(
                pool_name="dsv4_hisparse_c4",
                device_buffers=self.mem_pool_device.kv_buffer,
                item_bytes=self.mem_pool_device.bytes_per_page_padded,
                num_host_pages=num_host_pages,
                slot_page_size=page_size,
                layout="layer_first",
            )
            self.item_size_bytes = (
                self.mem_pool_device.kv_cache_total_dim
                * self.mem_pool_device.store_dtype.itemsize
            )
        else:
            assert isinstance(
                self.token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator
            )
            if self.is_m3_hisparse:
                assert self.mem_pool_device.head_num == 1, (
                    "MiniMax M3 HiSparse requires one KV head per TP rank, "
                    f"got {self.mem_pool_device.head_num}. Increase the "
                    "tensor-parallel size."
                )
                self.mem_pool_host = HiSparseMHATokenToKVPoolHost(
                    buffer_info=self.mem_pool_device.get_device_pool_infos()[
                        0
                    ].buffer_info,
                    device_capacity_tokens=self.mem_pool_device.size
                    if self.mem_pool_device.host_capacity_tokens is None
                    else self.mem_pool_device.host_capacity_tokens,
                    start_layer=self.mem_pool_device.start_layer,
                    end_layer=self.mem_pool_device.end_layer,
                    host_to_device_ratio=host_to_device_ratio,
                    page_size=self.mem_pool_device.page_size,
                )
                self.item_size_bytes = self.mem_pool_device.bytes_per_token_k
            else:
                tail_slots = self.mem_pool_device.index_kpool - 1
                if tail_slots and _is_xpu:
                    raise ValueError(
                        "HiSparse KPool tail columns are not supported on XPU yet."
                    )
                self.top_k += tail_slots
                if self.device_buffer_size < self.top_k:
                    raise ValueError(
                        "HiSparse device_buffer_size must cover top-k and tail columns."
                    )
                self.mem_pool_host = MLATokenToKVPoolHost(
                    buffer_info=self.mem_pool_device.get_device_pool_infos()[
                        0
                    ].buffer_info,
                    device_capacity_tokens=self.mem_pool_device.size
                    if self.mem_pool_device.host_capacity_tokens is None
                    else self.mem_pool_device.host_capacity_tokens,
                    start_layer=self.mem_pool_device.start_layer,
                    end_layer=self.mem_pool_device.end_layer,
                    target_layer_num=self.mem_pool_device.layer_num,
                    host_to_device_ratio=host_to_device_ratio,
                    host_size=0,
                    page_size=self.mem_pool_device.page_size,
                    layout="layer_first",
                    override_kv_cache_dim=self.mem_pool_device.kv_cache_dim,
                )
                self.item_size_bytes = self.mem_pool_host.token_stride_size
        self.page_size = self.mem_pool_device.page_size
        # Model layer id -> layer index of the device and host buffers; None when
        # the attention callers already pass buffer layer indices.
        self._pool_layer_index = _resolve_pool_layer_index(
            kvcache=kvcache,
            device_pool=self.mem_pool_device,
            callers_pass_model_layer_ids=not (
                self.is_dsv4_hisparse or self.is_m3_hisparse
            ),
        )

        self._m3_sparse_layer_id_mapping: Optional[Dict[int, int]] = (
            dict(kvcache.sparse_layer_id_mapping) if self.is_m3_hisparse else None
        )
        max_num_req_slots = req_to_token_pool.req_to_token.shape[0]
        req_to_token_row_width = req_to_token_pool.row_width
        max_compressed_context_len = (
            req_to_token_row_width + self.compress_ratio - 1
        ) // self.compress_ratio

        # Reserve extra page-aligned tail slots for newly generated tokens.
        # When StrideKV is enabled (S > 1), reserve at least S tail slots
        # [B .. B + S - 1] so tokens generated within a stride window never
        # overwrite each other before the next retrieve step.
        if self.enable_stridekv:
            extra_tail_slots = round_up(
                max(self.mem_pool_device.page_size, self.retrieve_stride),
                self.mem_pool_device.page_size,
            )
            self.padded_buffer_size = self.device_buffer_size + extra_tail_slots
        else:
            self.padded_buffer_size = (
                self.device_buffer_size + self.mem_pool_device.page_size
            )

        self.req_to_device_buffer = torch.zeros(
            (max_num_req_slots, self.padded_buffer_size),
            dtype=torch.int64,
            device=device,
        )
        self.req_device_buffer_size = torch.zeros(
            max_num_req_slots, dtype=torch.int64, device="cpu"
        )
        self.req_to_host_pool = torch.full(
            (max_num_req_slots, max_compressed_context_len + self.page_size),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.req_to_host_pool_allocated_len = torch.zeros(
            max_num_req_slots, dtype=torch.int64, device="cpu"
        )

        self.write_staging_stream = device_module.Stream()
        self.decode_backup_stream = device_module.Stream()
        self.ack_staging_queue = IndexedReqList(
            ListKind.HISPARSE_STAGING, req_of=lambda x: x.req
        )
        self.decode_producer_stream = None
        self._backup_done_event = device_module.Event()
        self._has_pending_backup = False

        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)

        # initialize data structures for swap-in kernel
        layer_num = self.mem_pool_device.layer_num
        self.req_device_buffer_tokens = torch.full(
            (layer_num, max_num_req_slots, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.req_device_buffer_token_locs = torch.full(
            (layer_num, max_num_req_slots, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._lru_init = torch.arange(
            self.device_buffer_size, dtype=torch.int16, device=device
        )
        self.lru_slots = (
            self._lru_init.view(1, 1, -1)
            .repeat(layer_num, max_num_req_slots, 1)
            .contiguous()
        )
        self.spec_swap = HiSparseSpecSwapManager(
            self,
            num_draft_tokens=num_draft_tokens,
        )
        if isinstance(self.token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator):
            self.token_to_kv_pool_allocator.configure_spec_scratch(
                self.spec_swap.scratch_capacity,
                device_buffer_size=self.padded_buffer_size,
            )
        self._device_buffer_arange_i32 = torch.arange(
            self.device_buffer_size, dtype=torch.int32, device=device
        )

        # Pre-allocated output buffer for swap-in (CUDA-graph safe). MiniMax
        # selects blocks, so its flattened token-slot output can occupy any
        # prefix up to the full device working-set size.
        if self.is_m3_hisparse:
            self.effective_swap_width = self.device_buffer_size
        elif self.enable_stridekv:
            self.effective_swap_width = self.top_k + (self.retrieve_stride - 1)
        else:
            self.effective_swap_width = self.top_k
        self.top_k_device_locs_buffer = torch.full(
            (max_num_req_slots, self.effective_swap_width),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.raw_indices_buffer = torch.full(
            (max_num_req_slots, self.top_k), -1, dtype=torch.int32, device=device
        )
        # Scalar tensor: number of real (non-padded) requests in the batch.
        # Updated before each graph replay so padded blocks early-return.
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)

        # CPU flag: True means "skip backup on the next decode step" because
        # staging already backed up all prefill tokens.  Cleared after one step.
        self._skip_first_backup = [False] * max_num_req_slots

        self._init_shared_index_prefetch(
            shared_index_layers=shared_index_layers,
            layer_num=layer_num,
            max_num_req_slots=max_num_req_slots,
        )
        self._init_stridekv_state(
            layer_num=layer_num,
            max_num_req_slots=max_num_req_slots,
        )

    def _init_stridekv_state(
        self,
        *,
        layer_num: int,
        max_num_req_slots: int,
    ) -> None:
        """Initialize StrideKV periodic-reuse state; zero allocations when disabled."""
        self.global_decode_step: int = 0
        self._next_plan_id: int = 0
        self._last_staged_plan_id: int = -1
        self._active_step_plan: Optional[StrideKVStepPlan] = None
        self.m3_sparse_block_size: int = 0
        self.m3_max_topk_blocks: int = 0
        self.req_cached_device_locs: Optional[torch.Tensor] = None
        self.req_cached_topk_blocks: Optional[torch.Tensor] = None
        self.m3_decode_topk_reuse_buf: Optional[torch.Tensor] = None
        self.retrieve_row_mask_gpu: Optional[torch.Tensor] = None
        self.stride_window_offset_gpu: Optional[torch.Tensor] = None
        self.req_cache_valid: Optional[torch.Tensor] = None
        self.req_stride_offset: Optional[torch.Tensor] = None
        self.req_last_written_buf_slot: Optional[torch.Tensor] = None
        self.phys_page_owner: Optional[torch.Tensor] = None
        self._plan_mask_ring: Optional[torch.Tensor] = None
        self._plan_offset_ring: Optional[torch.Tensor] = None
        self._plan_write_slot_ring: Optional[torch.Tensor] = None
        self._plan_slot_events: List = []
        self._plan_slot_event_recorded: List[bool] = []
        if not self.enable_stridekv:
            return
        if _is_xpu:
            raise ValueError(
                "HiSparse StrideKV (retrieve_stride > 1) is unsupported on XPU."
            )

        self.req_cache_valid = torch.zeros(
            max_num_req_slots, dtype=torch.bool, device="cpu"
        )
        self.req_stride_offset = torch.zeros(
            max_num_req_slots, dtype=torch.int32, device="cpu"
        )
        self.req_last_written_buf_slot = torch.full(
            (max_num_req_slots,), -1, dtype=torch.int32, device="cpu"
        )
        hisparse_page_size = self.token_to_kv_pool_allocator.hisparse_page_size
        num_hisparse_pages = (
            self.token_to_kv_pool_allocator._size_hisparse // hisparse_page_size
        ) + 2
        self.phys_page_owner = torch.full(
            (num_hisparse_pages,), -1, dtype=torch.int32, device="cpu"
        )
        self.token_to_kv_pool_allocator.register_eviction_listener(
            self.invalidate_evicted_slots
        )

        pin = is_pin_memory_available(self.device)
        self._plan_mask_ring = torch.zeros(
            (_STRIDEKV_PLAN_RING_SIZE, max_num_req_slots),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )
        self._plan_offset_ring = torch.zeros(
            (_STRIDEKV_PLAN_RING_SIZE, max_num_req_slots),
            dtype=torch.int32,
            device="cpu",
            pin_memory=pin,
        )
        self._plan_write_slot_ring = torch.zeros(
            (_STRIDEKV_PLAN_RING_SIZE, max_num_req_slots),
            dtype=torch.int64,
            device="cpu",
            pin_memory=pin,
        )
        self._plan_slot_events = [
            device_module.Event() for _ in range(_STRIDEKV_PLAN_RING_SIZE)
        ]
        self._plan_slot_event_recorded = [False] * _STRIDEKV_PLAN_RING_SIZE

        self.retrieve_row_mask_gpu = torch.ones(
            max_num_req_slots, dtype=torch.uint8, device=self.device
        )
        self.stride_window_offset_gpu = torch.zeros(
            max_num_req_slots, dtype=torch.int32, device=self.device
        )
        if not self.is_m3_hisparse:
            self.req_cached_device_locs = torch.full(
                (layer_num, max_num_req_slots, self.effective_swap_width),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            footprint = self.stridekv_gpu_memory_bytes()
            logger.info(
                "HiSparse StrideKV initialized: retrieve_stride=%d, "
                "sparse_layers=%d, max_req_slots=%d, cached_width=%d, "
                "gpu_footprint_bytes=%d (%.2f MiB)",
                self.retrieve_stride,
                layer_num,
                max_num_req_slots,
                self.effective_swap_width,
                footprint,
                footprint / (1024.0 * 1024.0),
            )

    def configure_m3_stridekv(
        self,
        *,
        sparse_block_size: int,
        max_topk_blocks: int,
    ) -> None:
        """Allocate MiniMax-M3 StrideKV persistent caches tightly over sparse layers only."""
        if not self.enable_stridekv:
            return
        assert self.is_m3_hisparse
        if (
            self.req_cached_device_locs is not None
            and self.m3_sparse_block_size == sparse_block_size
            and self.m3_max_topk_blocks == max_topk_blocks
        ):
            return
        num_selected_tokens = max_topk_blocks * sparse_block_size
        assert num_selected_tokens <= self.device_buffer_size, (
            f"MiniMax M3 StrideKV selected {num_selected_tokens} tokens, "
            f"exceeding device_buffer_size={self.device_buffer_size}."
        )
        layer_num = self.mem_pool_device.layer_num
        max_num_req_slots = self.req_to_token_pool.req_to_token.shape[0]
        self.m3_sparse_block_size = sparse_block_size
        self.m3_max_topk_blocks = max_topk_blocks
        self.req_cached_device_locs = torch.full(
            (layer_num, max_num_req_slots, num_selected_tokens),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.req_cached_topk_blocks = torch.full(
            (layer_num, max_num_req_slots, max_topk_blocks),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.m3_decode_topk_reuse_buf = torch.full(
            (1, max_num_req_slots, max_topk_blocks),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        footprint = self.stridekv_gpu_memory_bytes()
        logger.info(
            "HiSparse StrideKV initialized (MiniMax-M3): retrieve_stride=%d, "
            "sparse_layers=%d, max_req_slots=%d, max_topk_blocks=%d, "
            "cached_width=%d, gpu_footprint_bytes=%d (%.2f MiB)",
            self.retrieve_stride,
            layer_num,
            max_num_req_slots,
            max_topk_blocks,
            num_selected_tokens,
            footprint,
            footprint / (1024.0 * 1024.0),
        )

    def stridekv_gpu_memory_bytes(self) -> int:
        """Exact GPU memory bytes allocated strictly for StrideKV (0 when disabled)."""
        if not self.enable_stridekv:
            return 0
        total = 0
        for t in (
            self.retrieve_row_mask_gpu,
            self.stride_window_offset_gpu,
            self.req_cached_device_locs,
            self.req_cached_topk_blocks,
            self.m3_decode_topk_reuse_buf,
        ):
            if t is not None:
                total += t.nbytes
        return total

    def reset_stridekv_stats(self) -> None:
        self.stridekv_stats = StrideKVStats()

    def _resolve_m3_host_layer(self, layer_id: int) -> int:
        if (
            self._m3_sparse_layer_id_mapping is not None
            and layer_id in self._m3_sparse_layer_id_mapping
        ):
            return self._m3_sparse_layer_id_mapping[layer_id]
        return layer_id - self.mem_pool_device.start_layer

    def _reset_stridekv_req_state(
        self, req_pool_idx: int, *, clear_gpu_cache: bool = True
    ) -> None:
        if not self.enable_stridekv:
            return
        self.req_cache_valid[req_pool_idx] = False
        self.req_stride_offset[req_pool_idx] = 0
        self.req_last_written_buf_slot[req_pool_idx] = -1
        if clear_gpu_cache:
            if self.req_cached_device_locs is not None:
                self.req_cached_device_locs[:, req_pool_idx, :].fill_(-1)
            if self.req_cached_topk_blocks is not None:
                self.req_cached_topk_blocks[:, req_pool_idx, :].fill_(-1)

    def _register_stridekv_phys_pages(
        self, req_pool_idx: int, buffer_indices: torch.Tensor
    ) -> None:
        if not self.enable_stridekv or buffer_indices.numel() == 0:
            return
        hisparse_page_size = self.token_to_kv_pool_allocator.hisparse_page_size
        pages = (
            buffer_indices.detach().to(device="cpu", dtype=torch.int64)
            // hisparse_page_size
        )
        valid_pages = pages[(pages > 0) & (pages < self.phys_page_owner.numel())]
        if valid_pages.numel() > 0:
            self.phys_page_owner[valid_pages] = req_pool_idx

    def _clear_stridekv_req_owner_and_state(self, req_pool_idx: int) -> None:
        if not self.enable_stridekv:
            return
        self.phys_page_owner[self.phys_page_owner == req_pool_idx] = -1
        self._reset_stridekv_req_state(req_pool_idx, clear_gpu_cache=True)

    def invalidate_evicted_slots(self, phys_indices: torch.Tensor) -> None:
        """Invalidate StrideKV reuse state for any request whose physical hot page is freed."""
        if not self.enable_stridekv or phys_indices.numel() == 0:
            return
        hisparse_page_size = self.token_to_kv_pool_allocator.hisparse_page_size
        pages = (
            phys_indices.detach().to(device="cpu", dtype=torch.int64)
            // hisparse_page_size
        )
        valid_pages = pages[(pages > 0) & (pages < self.phys_page_owner.numel())]
        if valid_pages.numel() == 0:
            return
        owners = self.phys_page_owner[valid_pages]
        active_owners = torch.unique(owners[owners >= 0])
        for owner in active_owners.tolist():
            if self.req_cache_valid[owner]:
                self.req_cache_valid[owner] = False
                self.stridekv_stats.eviction_invalidations += 1
        self.phys_page_owner[valid_pages] = -1

    def evict_hot_buffer_slots(
        self, req_pool_idx: int, slots: Optional[torch.Tensor] = None
    ) -> None:
        """Invalidate a request's StrideKV reuse state and mark evicted hot-buffer slots empty."""
        if slots is None:
            self.req_device_buffer_tokens[
                :, req_pool_idx, : self.device_buffer_size
            ] = -1
        else:
            self.req_device_buffer_tokens[:, req_pool_idx, slots] = -1
        if self.enable_stridekv:
            if self.req_cache_valid[req_pool_idx]:
                self.stridekv_stats.eviction_invalidations += 1
            self.req_cache_valid[req_pool_idx] = False

    def is_current_step_pure_reuse(self, forward_batch=None) -> bool:
        """Whether the current decode forward skips Top-K and host->device swap-in."""
        if not self.enable_stridekv:
            return False
        if get_is_capture_mode():
            return get_capture_attention_variant() == STRIDEKV_REUSE
        plan = (
            getattr(forward_batch, "stridekv_step_plan", None)
            if forward_batch is not None
            else self._active_step_plan
        )
        return bool(plan is not None and plan.is_pure_reuse)

    def stage_stridekv_step_plan(self, plan: StrideKVStepPlan) -> None:
        """Stage a StrideKVStepPlan onto GPU buffers on the active forward stream."""
        if not self.enable_stridekv:
            return
        if self._last_staged_plan_id == plan.plan_id:
            return
        self._last_staged_plan_id = plan.plan_id
        self._active_step_plan = plan

        raw_bs = plan.raw_bs
        if raw_bs == 0:
            return
        stream = device_module.current_stream()
        self.retrieve_row_mask_gpu[:raw_bs].copy_(
            plan.retrieve_mask_cpu, non_blocking=True
        )
        self.stride_window_offset_gpu[:raw_bs].copy_(
            plan.window_offset_cpu, non_blocking=True
        )
        self._plan_slot_events[plan.ring_slot].record(stream)
        self._plan_slot_event_recorded[plan.ring_slot] = True

        if plan.has_warm_rows and self.req_cached_device_locs is not None:
            if plan.write_phys_locs_gpu.is_cuda:
                plan.write_phys_locs_gpu.record_stream(stream)
            if plan.req_pool_indices_gpu.is_cuda:
                plan.req_pool_indices_gpu.record_stream(stream)
            if plan.seq_lens_gpu.is_cuda:
                plan.seq_lens_gpu.record_stream(stream)
            if self.is_m3_hisparse:
                update_stridekv_reuse_tail_slots(
                    self.req_cached_device_locs,
                    plan.req_pool_indices_gpu,
                    self.retrieve_row_mask_gpu[:raw_bs],
                    plan.write_phys_locs_gpu,
                    seq_lens=plan.seq_lens_gpu,
                    req_cached_topk_blocks=self.req_cached_topk_blocks,
                    sparse_block_size=self.m3_sparse_block_size,
                )
            else:
                update_stridekv_reuse_tail_slots(
                    self.req_cached_device_locs,
                    plan.req_pool_indices_gpu,
                    self.retrieve_row_mask_gpu[:raw_bs],
                    plan.write_phys_locs_gpu,
                    stride_window_offset=self.stride_window_offset_gpu[:raw_bs],
                    base_top_k=self.top_k,
                )

    def prepare_decode_forward(
        self, forward_batch, *, replays_graph: bool = False
    ) -> None:
        """Prepare HiSparse device state on forward_stream ahead of a decode forward."""
        self.wait_for_pending_backup()
        self.num_real_reqs.fill_(forward_batch.batch_size)
        plan = None
        if self.enable_stridekv:
            plan = getattr(forward_batch, "stridekv_step_plan", None)
            if plan is not None:
                self.stage_stridekv_step_plan(plan)
        if replays_graph and forward_batch.batch_size > 0:
            if self.enable_stridekv and plan is not None and plan.is_pure_reuse:
                self.stridekv_stats.reuse_gather_layer_launches += (
                    self.mem_pool_device.layer_num
                )
            else:
                num_swap_layers = (
                    sum(1 for x in self._is_shared_index_layer if not x)
                    if self.enable_prefetch
                    else self.mem_pool_device.layer_num
                )
                self.stridekv_stats.swap_in_layer_launches += num_swap_layers

    def _init_shared_index_prefetch(
        self,
        shared_index_layers: Optional[List[bool]],
        layer_num: int,
        max_num_req_slots: int,
    ) -> None:
        """Set up the plan-then-IO prefetch for shared-index (IndexShare) models:
        the anchor's kernel records its miss plan and skip layers replay it on
        `prefetch_stream`, overlapping their IO with the intervening compute."""
        if shared_index_layers is not None and len(shared_index_layers) != layer_num:
            # Attention-layer count differs from num_hidden_layers (e.g. Longcat
            # doubles it): pattern would be misindexed, fall back to synchronous.
            logger.warning(
                "HiSparse shared-index prefetch disabled: pattern length %d != "
                "KV pool layer_num %d; using synchronous swap-in.",
                len(shared_index_layers),
                layer_num,
            )
            shared_index_layers = None
        if shared_index_layers is not None and _is_xpu:
            logger.warning(
                "HiSparse shared-index prefetch disabled on XPU: "
                "copy_cache_planned_mla is unavailable; using synchronous swap-in."
            )
            shared_index_layers = None
        self._is_shared_index_layer = list(shared_index_layers or [False] * layer_num)
        self.enable_prefetch = any(self._is_shared_index_layer)
        self._prefetch_groups, self._prefetch_slot = _build_prefetch_groups(
            self._is_shared_index_layer
        )
        self._prefetch_anchor_of_layer = list(range(layer_num))
        for anchor, skip_layers in self._prefetch_groups.items():
            for skip_layer in skip_layers:
                self._prefetch_anchor_of_layer[skip_layer] = anchor
        if not self.enable_prefetch:
            return

        # Small fixed grid for the copy-only kernel: low SM footprint so the
        # copies overlap compute with little contention.
        self._prefetch_copy_blocks = 4
        max_group_size = max(len(g) for g in self._prefetch_groups.values())
        self.prefetch_stream = device_module.Stream()
        self._prefetch_events = [device_module.Event() for _ in range(max_group_size)]
        # Plan recorded by the current anchor, replayed by its skip layers. One
        # buffer set suffices: the last skip layer's event wait orders the next
        # anchor's writes after this group's copies.
        miss_plan_capacity = self.spec_swap.miss_plan_capacity
        self._miss_src = torch.zeros(
            (max_num_req_slots, miss_plan_capacity),
            dtype=torch.int64,
            device=self.device,
        )
        self._miss_dst = torch.zeros(
            (max_num_req_slots, miss_plan_capacity),
            dtype=torch.int32,
            device=self.device,
        )
        self._miss_count = torch.zeros(
            (max_num_req_slots,), dtype=torch.int32, device=self.device
        )
        logger.info(
            "HiSparse: shared-index prefetch (plan-then-IO) enabled; %d anchor "
            "group(s), %d skip layer(s) of %d total.",
            len(self._prefetch_groups),
            sum(self._is_shared_index_layer),
            layer_num,
        )

    def set_decode_producer_stream(self, stream) -> None:
        self.decode_producer_stream = stream

    def allocate_spec_scratch(self, req_pool_indices: List[int]) -> None:
        for req_pool_idx in req_pool_indices:
            self.spec_swap.allocate_scratch(req_pool_idx)

    def _log_stridekv_stats(self, tag: str) -> None:
        s = self.stridekv_stats
        logger.info(
            "HiSparse StrideKV stats (%s): stride=%d, total_steps=%d, "
            "retrieve_steps=%d, pure_reuse_steps=%d, "
            "active_retrieve_rows=%d, warm_reuse_rows=%d, "
            "cold_start_snap_rows=%d, eviction_invalidations=%d, "
            "swap_in_layer_launches=%d, reuse_gather_layer_launches=%d",
            tag,
            self.retrieve_stride,
            s.total_decode_steps,
            s.retrieve_steps,
            s.pure_reuse_steps,
            s.active_retrieve_rows,
            s.warm_reuse_rows,
            s.cold_start_snap_rows,
            s.eviction_invalidations,
            s.swap_in_layer_launches,
            s.reuse_gather_layer_launches,
        )

    def destroy(self) -> None:
        if self.enable_stridekv and self.stridekv_stats.total_decode_steps > 0:
            self._log_stridekv_stats("shutdown")
        # Drain in-flight transfers so the buffer is idle, then unregister it.
        # See HostKVCache.destroy for why the explicit unregister matters.
        self.write_staging_stream.synchronize()
        self.decode_backup_stream.synchronize()
        if self.enable_prefetch:
            # Skip-layer copies read the pinned host pool on the prefetch stream.
            self.prefetch_stream.synchronize()
        self.mem_pool_host.destroy()

    def get_token_stats(self) -> HiSparseTokenStats:
        device_allocator = self.token_to_kv_pool_allocator.hisparse_attn_allocator
        device_capacity = device_allocator.size
        device_tokens = device_capacity - device_allocator.available_size()
        host_capacity = self.mem_pool_host.size
        host_tokens = host_capacity - self.mem_pool_host.available_size()
        return HiSparseTokenStats(
            device_tokens=device_tokens,
            device_token_usage=(
                device_tokens / device_capacity if device_capacity > 0 else 0.0
            ),
            host_tokens=host_tokens,
            host_token_usage=(
                host_tokens / host_capacity if host_capacity > 0 else 0.0
            ),
        )

    def admit_request_into_staging(self, req: Req) -> None:
        """Start the host copy of a prefilled request and move it into staging."""
        req.hisparse_staging = True

        full_kv_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : req.extend_end
        ].to(dtype=torch.int64, copy=True)
        device_indices = (
            self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                full_kv_indices
            )
        )

        prefill_len = len(device_indices)
        host_indices = self.mem_pool_host.alloc_paged_token_slots(
            self.req_to_host_pool,
            self.req_to_host_pool_allocated_len,
            req.kv.req_pool_idx,
            0,
            prefill_len,
        )

        start_event = device_module.Event()
        finish_event = device_module.Event()
        start_event.record()
        with device_module.stream(self.write_staging_stream):
            start_event.wait(self.write_staging_stream)
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device,
                host_indices,
                device_indices,
                io_backend="kernel",
            )
            finish_event.record()
            if host_indices.is_cuda:
                host_indices.record_stream(self.write_staging_stream)
            if device_indices.is_cuda:
                device_indices.record_stream(self.write_staging_stream)

        move([HiSparseAct(start_event, finish_event, req)], self.ack_staging_queue)

    def admit_request_direct(self, req: Req) -> None:
        """Direct-to-host path: KV data already resides in host pool via RDMA.

        Skips staging DMA entirely. Only allocates a small device buffer
        (4KB) for decode-time swap-in, then marks the request as ready.
        Host indices were already written to req_to_host_pool.

        Metadata fixups after alloc_device_buffer():
        - alloc_device_buffer() sets device_buffer_tokens = [0, 1, ..., buf_size-1],
          which tells the swap-in kernel that those tokens are cached in the device
          buffer.  In the staging path this is correct (prefill filled the buffer),
          but here the buffer is empty.
        """
        self.alloc_device_buffer(req)

        host_len = self.host_token_len(req.kv.kv_allocated_len)
        if host_len <= self.device_buffer_size:
            # Short sequences (seq_len <= device_buffer_size): the kernel fast path
            # returns device_buffer_locs directly without any host loading, so we
            # must preload all tokens from host pool into the device buffer
            # TODO(hzh0425): Optimize this.
            self._preload_to_device_buffer(req)
        else:
            # Long sequence: reset device_buffer_tokens to -1 so the kernel
            # sees all slots as empty -> every top-k lookup is a miss -> host load.
            self.req_device_buffer_tokens[
                :, req.kv.req_pool_idx, : self.device_buffer_size
            ] = -1
            self.spec_swap.invalidate_cache(req.kv.req_pool_idx)

        req.hisparse_staging = False
        self._skip_first_backup[req.kv.req_pool_idx] = True
        logger.debug("HiSparse: admitting request %s directly", req.rid)

    def host_token_len(self, kv_allocated_len: int) -> int:
        if self.is_dsv4_hisparse:
            return kv_allocated_len // self.compress_ratio
        return kv_allocated_len

    def _preload_to_device_buffer(self, req: Req) -> None:
        """Preload all tokens from host pool into the device buffer."""
        n = self.host_token_len(req.kv.kv_allocated_len)
        host_indices = self.req_to_host_pool[req.kv.req_pool_idx, :n]
        device_locs = self.req_to_device_buffer[req.kv.req_pool_idx, :n]

        layer_ids = (
            range(self.mem_pool_device.start_layer, self.mem_pool_device.end_layer)
            if self.is_m3_hisparse
            else range(self.mem_pool_device.layer_num)
        )
        for layer_id in layer_ids:
            self.mem_pool_host.load_to_device_per_layer(
                self.mem_pool_device,
                host_indices,
                device_locs,
                layer_id,
                io_backend="kernel",
            )

    def alloc_device_buffer(self, req: Req) -> None:
        if self.is_dsv4_hisparse:
            allocated_len = req.extend_end
            alloc_size = self.padded_buffer_size
        else:
            allocated_len = req.kv.kv_allocated_len
            page_size = self.mem_pool_device.page_size
            # Allocate only enough for current tokens (page-aligned).
            # When prefill already fills device_buffer_size, include the reserved page.
            alloc_size = min(
                ((allocated_len + page_size - 1) // page_size) * page_size,
                self.device_buffer_size,
            )
            # Spec verify needs the complete, graph-stable buffer even for short prompts.
            if self.spec_swap.enabled or alloc_size == self.device_buffer_size:
                alloc_size = self.padded_buffer_size

        compressed_logical_indices = (
            self.mem_pool_device.translate_loc_from_full_to_compressed(
                self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :allocated_len]
            )
        )
        compressed_len = len(compressed_logical_indices)

        buffer_indices = self.token_to_kv_pool_allocator.alloc_device_buffer(
            compressed_logical_indices, alloc_size
        )
        if buffer_indices is None:
            logger.error(
                "HiSparse: alloc_device_buffer failed for req %s "
                "(compressed_len=%d, alloc_size=%d)",
                req.rid,
                compressed_len,
                alloc_size,
            )
            raise RuntimeError("HiSparse alloc_device_buffer returned None")

        buffer_indices = buffer_indices.to(torch.int32)
        self.req_to_device_buffer[req.kv.req_pool_idx, :alloc_size] = buffer_indices
        self.req_device_buffer_size[req.kv.req_pool_idx] = alloc_size

        self.req_device_buffer_tokens[
            :, req.kv.req_pool_idx, : self.device_buffer_size
        ] = self._device_buffer_arange_i32
        self.req_device_buffer_token_locs[:, req.kv.req_pool_idx, :alloc_size] = (
            buffer_indices[:alloc_size]
        )
        self.spec_swap.allocate_scratch(req.kv.req_pool_idx)
        self.spec_swap.reset(req.kv.req_pool_idx)
        if self.enable_stridekv:
            self._reset_stridekv_req_state(req.kv.req_pool_idx, clear_gpu_cache=True)
            self._register_stridekv_phys_pages(req.kv.req_pool_idx, buffer_indices)

    def _grow_device_buffers(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Grow device buffers for requests whose sequence length exceeds current capacity."""
        current_caps = self.req_device_buffer_size[req_pool_indices_cpu]
        short_reqs_cpu = seq_lens_cpu <= self.device_buffer_size
        needs_grow_cpu = short_reqs_cpu & (seq_lens_cpu > current_caps)

        if torch.any(needs_grow_cpu):
            page_size = self.mem_pool_device.page_size
            grow_indices = torch.where(needs_grow_cpu)[0]

            # Compute all grow sizes on CPU, then do a single bulk allocation
            req_idxs = []
            old_caps = []
            new_caps = []
            grow_sizes = []
            total_grow = 0
            for i in grow_indices.tolist():
                req_idx = int(req_pool_indices_cpu[i])
                current_cap = int(current_caps[i])
                seq_len = int(seq_lens_cpu[i])

                new_cap = min(
                    ((seq_len + page_size - 1) // page_size) * page_size,
                    self.device_buffer_size,
                )
                if new_cap == self.device_buffer_size:
                    new_cap = self.padded_buffer_size
                grow_size = new_cap - current_cap
                if grow_size <= 0:
                    continue
                req_idxs.append(req_idx)
                old_caps.append(current_cap)
                new_caps.append(new_cap)
                grow_sizes.append(grow_size)
                total_grow += grow_size

            if total_grow > 0:
                all_new_indices = (
                    self.token_to_kv_pool_allocator.hisparse_attn_allocator.alloc(
                        total_grow
                    )
                )
                if all_new_indices is None:
                    logger.error(
                        "HiSparse: _grow_device_buffers bulk alloc failed "
                        "(total_grow=%d)",
                        total_grow,
                    )
                    raise RuntimeError(
                        f"HiSparse _grow_device_buffers failed (total_grow={total_grow})"
                    )

                offset = 0
                for req_idx, current_cap, new_cap, grow_size in zip(
                    req_idxs, old_caps, new_caps, grow_sizes
                ):
                    chunk = all_new_indices[offset : offset + grow_size]
                    offset += grow_size
                    self.req_to_device_buffer[req_idx, current_cap:new_cap] = chunk
                    self.req_device_buffer_token_locs[
                        :, req_idx, current_cap:new_cap
                    ] = chunk
                    self.req_device_buffer_size[req_idx] = new_cap
                    if self.enable_stridekv:
                        self._register_stridekv_phys_pages(req_idx, chunk)

        reserved_positions = (seq_lens - 1).clamp(max=self.device_buffer_size)
        return self.req_to_device_buffer[req_pool_indices, reserved_positions]

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {ListKind.HISPARSE_STAGING: self.ack_staging_queue}

    def move_ready_reqs(self, dst: ReqList) -> List[Req]:
        """Move the staged requests whose host copy has landed into `dst`, and
        return them."""
        ready_reqs: List[Req] = []
        if len(self.ack_staging_queue) == 0:
            return ready_reqs

        staged = list(self.ack_staging_queue.items())
        finish_count = 0
        for _, finish_event, _ in staged:
            if not finish_event.query():
                break
            finish_count += 1
        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
        if self.tp_world_size > 1:
            # synchronize TP workers to make sure the same update to scheduler
            torch.distributed.all_reduce(
                queue_size,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_group,
            )
        finish_count = int(queue_size.item())
        move([req for _, _, req in staged[:finish_count]], dst)
        for _, _, req in staged[:finish_count]:
            # prepare device buffer and update req
            self.alloc_device_buffer(req)
            self._skip_first_backup[req.kv.req_pool_idx] = True
            req.hisparse_staging = False
            ready_reqs.append(req)
        return ready_reqs

    def prepare_spec_verify(self, batch: ScheduleBatch) -> None:
        self.spec_swap.prepare_verify(batch)

    def commit_spec_accept_tokens(
        self, batch: ScheduleBatch, accept_indices: torch.Tensor
    ) -> None:
        self.spec_swap.commit_accept_tokens(batch, accept_indices)

    def commit_spec_accept_lens(
        self, batch: ScheduleBatch, commit_lens: torch.Tensor
    ) -> None:
        """Commit a chain verify that accepted the first ``commit_lens`` slots of
        each request's uniform verify window."""
        num_slots = self.spec_swap.num_draft_tokens
        steps = torch.arange(num_slots, device=commit_lens.device)
        window_starts = (
            torch.arange(commit_lens.numel(), device=commit_lens.device)[:, None]
            * num_slots
        )
        accept_indices = torch.where(
            steps < commit_lens[:, None], window_starts + steps, -1
        )
        self.spec_swap.commit_accept_tokens(batch, accept_indices)

    def map_last_loc_to_buffer(
        self,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> Optional[StrideKVStepPlan]:
        self._eager_backup_previous_token(
            seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
        )

        if not self.enable_stridekv:
            if not self.is_dsv4_hisparse:
                # Grow device buffers if needed and resolve the latest-token slot.
                reserved_buffer_loc = self._grow_device_buffers(
                    seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
                )
                self.req_device_buffer_token_locs[
                    :, req_pool_indices, self.device_buffer_size
                ] = reserved_buffer_loc.to(torch.int32)

                compressed_locs = (
                    self.token_to_kv_pool_allocator.get_last_loc_compressed(
                        out_cache_loc
                    )
                )
                # Page-size-one allocation creates a temporary slot before remapping
                # the new token into the request's reserved device-buffer slot.
                if _is_hip or self.mem_pool_device.page_size == 1:
                    previous_locs = (
                        self.mem_pool_device._translate_loc_to_hisparse_device(
                            compressed_locs
                        )
                    )
                    stale_locs = previous_locs[
                        (previous_locs > 0) & (previous_locs != reserved_buffer_loc)
                    ]
                    if stale_locs.numel() > 0:
                        self.token_to_kv_pool_allocator.free_hisparse_indices(
                            stale_locs
                        )

                self.mem_pool_device.full_to_hisparse_device_index_mapping[
                    compressed_locs
                ] = reserved_buffer_loc
                return None

            active_reqs = seq_lens % self.compress_ratio == 0
            if not torch.any(active_reqs):
                return None

            active_seq_lens = seq_lens[active_reqs]
            active_out_cache_loc = out_cache_loc[active_reqs]
            active_req_pool_indices = req_pool_indices[active_reqs]

            compressed_seq_lens = active_seq_lens // self.compress_ratio
            reserved_positions = (compressed_seq_lens - 1).clamp(
                max=self.device_buffer_size
            )
            reserved_buffer_loc = self.req_to_device_buffer[
                active_req_pool_indices, reserved_positions
            ]

            self.req_device_buffer_token_locs[
                :, active_req_pool_indices, self.device_buffer_size
            ] = reserved_buffer_loc.to(torch.int32)

            compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
                active_out_cache_loc
            )
            self.mem_pool_device.full_to_hisparse_device_index_mapping[
                compressed_locs
            ] = reserved_buffer_loc
            return None

        # StrideKV path (retrieve_stride > 1): global clock + stride-window tail
        # slots [B .. B + S - 1] + per-step immutable pinned-ring plan.
        raw_bs = len(seq_lens_cpu)
        if not self.is_dsv4_hisparse:
            self._grow_device_buffers(
                seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
            )

        is_global_retrieve = (self.global_decode_step % self.retrieve_stride) == 0
        self.global_decode_step += 1

        plan_id = self._next_plan_id
        self._next_plan_id += 1
        ring_slot = plan_id % _STRIDEKV_PLAN_RING_SIZE
        if self._plan_slot_event_recorded[ring_slot]:
            self._plan_slot_events[ring_slot].synchronize()
            self._plan_slot_event_recorded[ring_slot] = False

        mask_row = self._plan_mask_ring[ring_slot]
        offset_row = self._plan_offset_ring[ring_slot]
        write_slot_row = self._plan_write_slot_ring[ring_slot]

        num_retrieve = 0
        for b in range(raw_bs):
            rid = int(req_pool_indices_cpu[b])
            seq_len = int(seq_lens_cpu[b])
            compressed_seq_len = seq_len // self.compress_ratio
            was_cold = not bool(self.req_cache_valid[rid])
            crossed_hot_boundary = compressed_seq_len == self.device_buffer_size + 1
            crossed_m3_block = (
                self.is_m3_hisparse
                and self.m3_sparse_block_size > 0
                and ((seq_len - 1) % self.m3_sparse_block_size == 0)
            )
            need_retrieve = (
                is_global_retrieve
                or was_cold
                or crossed_hot_boundary
                or crossed_m3_block
            )
            if need_retrieve:
                w = 0
                self.req_stride_offset[rid] = 0
                self.req_cache_valid[rid] = True
                num_retrieve += 1
                if (not is_global_retrieve) and was_cold:
                    self.stridekv_stats.cold_start_snap_rows += 1
            else:
                w = int(self.req_stride_offset[rid]) + 1
                self.req_stride_offset[rid] = w

            mask_row[b] = 1 if need_retrieve else 0
            offset_row[b] = w
            if compressed_seq_len <= self.device_buffer_size:
                write_slot = max(0, compressed_seq_len - 1)
            else:
                write_slot = self.device_buffer_size + w
            write_slot_row[b] = write_slot
            if (not self.is_dsv4_hisparse) or (seq_len % self.compress_ratio == 0):
                self.req_last_written_buf_slot[rid] = write_slot

        write_slots_gpu = write_slot_row[:raw_bs].to(self.device, non_blocking=True)
        reserved_buffer_loc = self.req_to_device_buffer[
            req_pool_indices, write_slots_gpu
        ]

        if not self.is_dsv4_hisparse:
            compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
                out_cache_loc
            )
            if _is_hip or self.mem_pool_device.page_size == 1:
                previous_locs = self.mem_pool_device._translate_loc_to_hisparse_device(
                    compressed_locs
                )
                stale_locs = previous_locs[
                    (previous_locs > 0) & (previous_locs != reserved_buffer_loc)
                ]
                if stale_locs.numel() > 0:
                    self.token_to_kv_pool_allocator.free_hisparse_indices(stale_locs)
            self.mem_pool_device.full_to_hisparse_device_index_mapping[
                compressed_locs
            ] = reserved_buffer_loc
        else:
            active_reqs = seq_lens % self.compress_ratio == 0
            if torch.any(active_reqs):
                active_out_cache_loc = out_cache_loc[active_reqs]
                active_reserved = reserved_buffer_loc[active_reqs]
                compressed_locs = (
                    self.token_to_kv_pool_allocator.get_last_loc_compressed(
                        active_out_cache_loc
                    )
                )
                self.mem_pool_device.full_to_hisparse_device_index_mapping[
                    compressed_locs
                ] = active_reserved

        num_warm = raw_bs - num_retrieve
        is_pure_reuse = raw_bs > 0 and num_retrieve == 0
        self.stridekv_stats.total_decode_steps += 1
        if is_pure_reuse:
            self.stridekv_stats.pure_reuse_steps += 1
        else:
            self.stridekv_stats.retrieve_steps += 1
        self.stridekv_stats.active_retrieve_rows += num_retrieve
        self.stridekv_stats.warm_reuse_rows += num_warm
        if self.stridekv_stats.total_decode_steps % 32 == 0:
            self._log_stridekv_stats("periodic")

        plan = StrideKVStepPlan(
            plan_id=plan_id,
            ring_slot=ring_slot,
            raw_bs=raw_bs,
            is_pure_reuse=is_pure_reuse,
            has_warm_rows=num_warm > 0,
            retrieve_mask_cpu=mask_row[:raw_bs],
            window_offset_cpu=offset_row[:raw_bs],
            req_pool_indices_gpu=req_pool_indices,
            seq_lens_gpu=seq_lens,
            write_phys_locs_gpu=reserved_buffer_loc.to(torch.int32),
        )
        self._active_step_plan = plan
        # Standalone unit tests without an overlap forward_stream stage immediately.
        if self.decode_producer_stream is None:
            self.stage_stridekv_step_plan(plan)
        return plan

    def _eager_backup_previous_token(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> None:
        """Back up the previous compressed token to host memory.

        Each newly produced compressed token (one per `compress_ratio` decode
        steps) must be backed up to host so the swap-in kernel can later
        recover it.

        Two cases are skipped:
        - The first decode step right after staging: all prefill tokens were
          already backed up during staging, so there is nothing new to save.
        - Steps where `(seq_len - 1) % compress_ratio != 0`: no new compressed
          token was produced this step.
        """
        # Build the list of batch positions that need a host backup.
        # Skip the first decode step after staging (prefill already backed up),
        # and skip non-aligned steps that did not produce a new compressed token.
        backup_indices = []
        for i in range(len(seq_lens_cpu)):
            req_idx = int(req_pool_indices_cpu[i])
            if self._skip_first_backup[req_idx]:
                self._skip_first_backup[req_idx] = False
                continue
            if (int(seq_lens_cpu[i]) - 1) % self.compress_ratio == 0:
                backup_indices.append(i)

        if not backup_indices:
            return

        # Use a pinned, non-blocking H2D copy to avoid synchronizing the host
        # with pending work on the schedule stream.
        backup_indices_gpu = torch.tensor(
            backup_indices, dtype=torch.int64, device="cpu", pin_memory=True
        ).to(self.device, non_blocking=True)
        backup_req_indices = req_pool_indices[backup_indices_gpu]

        # The previous compressed token's position and its device buffer slot:
        #  compressed_pos = (seq_len - 1) // compress_ratio - 1
        #  - short: slot = compressed_pos          (within the regular buffer)
        #  - long:  slot = device_buffer_size      (or B + prev_w under StrideKV)
        prev_seq_lens = seq_lens[backup_indices_gpu] - 1
        compressed_prev_seq_lens = prev_seq_lens // self.compress_ratio
        actual_compressed_pos = compressed_prev_seq_lens - 1

        if self.enable_stridekv:
            prev_slots = []
            for i in backup_indices:
                req_idx = int(req_pool_indices_cpu[i])
                recorded_slot = int(self.req_last_written_buf_slot[req_idx])
                if recorded_slot >= 0:
                    prev_slots.append(recorded_slot)
                else:
                    fallback_pos = (int(seq_lens_cpu[i]) - 1) // self.compress_ratio - 1
                    prev_slots.append(min(fallback_pos, self.device_buffer_size))
            buffer_slot = torch.tensor(
                prev_slots,
                dtype=torch.int64,
                device="cpu",
                pin_memory=is_pin_memory_available(self.device),
            ).to(self.device, non_blocking=True)
        else:
            buffer_slot = actual_compressed_pos.clamp(max=self.device_buffer_size)

        device_locs = self.req_to_device_buffer[backup_req_indices, buffer_slot]

        host_locs_list = []
        for i in backup_indices:
            req_idx = int(req_pool_indices_cpu[i])
            start_pos = (int(seq_lens_cpu[i]) - 1) // self.compress_ratio - 1
            host_locs = self.mem_pool_host.alloc_paged_token_slots(
                self.req_to_host_pool,
                self.req_to_host_pool_allocated_len,
                req_idx,
                start_pos,
                1,
            )
            host_locs_list.append(host_locs)
        host_locs = torch.cat(host_locs_list)

        self.wait_for_pending_backup()
        schedule_stream = device_module.current_stream()
        with device_module.stream(self.decode_backup_stream):
            self.decode_backup_stream.wait_stream(schedule_stream)
            if self.decode_producer_stream is not None:
                self.decode_backup_stream.wait_stream(self.decode_producer_stream)
            if self.is_dsv4_hisparse:
                # One scattered token per request: a multiple of the page size
                # must not be mistaken for whole pages.
                self.mem_pool_host.backup_tokens_from_device_all_layer(
                    host_locs, device_locs
                )
            else:
                self.mem_pool_host.backup_from_device_all_layer(
                    self.mem_pool_device,
                    host_locs,
                    device_locs,
                    io_backend="kernel",
                )
            self._backup_done_event.record()
            if host_locs.is_cuda:
                host_locs.record_stream(self.decode_backup_stream)
            if backup_req_indices.is_cuda:
                backup_req_indices.record_stream(self.decode_backup_stream)
            if actual_compressed_pos.is_cuda:
                actual_compressed_pos.record_stream(self.decode_backup_stream)
            if device_locs.is_cuda:
                device_locs.record_stream(self.decode_backup_stream)
        self._has_pending_backup = True

    def wait_for_pending_backup(self) -> None:
        if not self._has_pending_backup:
            return
        self._backup_done_event.wait(device_module.current_stream())
        self._has_pending_backup = False

    def _release_staging(self, req: Req) -> None:
        """Free a staged request's host + device resources."""
        # Wait for any in-flight staging DMA to complete before freeing
        self.write_staging_stream.synchronize()

        prefill_len = req.extend_end
        allocated_locs = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :prefill_len
        ]
        self.token_to_kv_pool_allocator.free_hisparse(allocated_locs)

        # Free host memory that was allocated during admit_request_into_staging
        host_indices = self.mem_pool_host.allocated_host_indices(
            self.req_to_host_pool,
            req.kv.req_pool_idx,
            self.req_to_host_pool_allocated_len[req.kv.req_pool_idx],
        )
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)
        self.req_to_host_pool[req.kv.req_pool_idx, :] = -1
        self.req_to_host_pool_allocated_len[req.kv.req_pool_idx] = 0
        self._skip_first_backup[req.kv.req_pool_idx] = False
        self.spec_swap.free_unrotated_scratch(req.kv.req_pool_idx)
        self._clear_stridekv_req_owner_and_state(req.kv.req_pool_idx)
        req.hisparse_staging = False

    def release_request(self, req: Req):
        """Free what a request holds here, whether finished, aborted or retracted."""
        if req.hisparse_staging:
            self._release_staging(req)
            return

        # release resources only after the execution of a potential overlapped batch
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        self.wait_for_pending_backup()

        # Use kv_allocated_len (not seqlen): under speculative decoding the
        # allocator can over-allocate beyond the committed seqlen, and those
        # extra slots may carry stale mapping entries pointing at buffer slots
        # we just freed via free_hisparse_indices(all_hi). If left set, the
        # subsequent release_kv_cache -> allocator.free -> free_hisparse path
        # re-frees them (double-free into the page allocator's free list).
        allocated_len = req.kv.kv_allocated_len
        req_pool_idx = req.kv.req_pool_idx
        allocated_locs = self.req_to_token_pool.req_to_token[
            req_pool_idx, :allocated_len
        ]

        # Clear StrideKV ownership before freeing pages so normal request
        # release does not count as a mid-stride eviction invalidation.
        self._clear_stridekv_req_owner_and_state(req_pool_idx)

        # The spec commit kernel rotates physical locations between each
        # layer's persistent cache and scratch.  Their current union is the
        # request's allocation ownership; the original side-buffer row is no
        # longer authoritative after the first rotation.
        current_cap = int(self.req_device_buffer_size[req_pool_idx])
        if current_cap > 0:
            owned_locs = self.req_device_buffer_token_locs[
                :, req_pool_idx, :current_cap
            ].reshape(-1)
            owned_locs = self.spec_swap.extend_owned_locs(req_pool_idx, owned_locs)
            all_hi = torch.unique(owned_locs[owned_locs > 0])
            if all_hi.numel() > 0:
                self.token_to_kv_pool_allocator.free_hisparse_indices(all_hi)

            compressed_locs = (
                self.mem_pool_device.translate_loc_from_full_to_compressed(
                    allocated_locs
                )
            )
            self.mem_pool_device.full_to_hisparse_device_index_mapping[
                compressed_locs
            ] = 0
        else:
            # The request can finish or be aborted during prefill, before a
            # device side buffer exists.  Its ordinary prefill mapping is still
            # owned by release_kv_cache; only release our separate workspace.
            self.spec_swap.free_unrotated_scratch(req_pool_idx)

        host_indices = self.mem_pool_host.allocated_host_indices(
            self.req_to_host_pool,
            req.kv.req_pool_idx,
            self.req_to_host_pool_allocated_len[req.kv.req_pool_idx],
        )
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)

        # clear req info
        self.req_device_buffer_tokens[:, req.kv.req_pool_idx, :] = -1
        self.req_device_buffer_token_locs[:, req.kv.req_pool_idx, :] = -1
        self.req_to_device_buffer[req.kv.req_pool_idx, :] = 0
        self.req_device_buffer_size[req.kv.req_pool_idx] = 0
        self.req_to_host_pool[req.kv.req_pool_idx, :] = -1
        self.req_to_host_pool_allocated_len[req.kv.req_pool_idx] = 0
        self.lru_slots[:, req.kv.req_pool_idx, :].copy_(self._lru_init)
        self.spec_swap.clear_scratch(req_pool_idx)
        self._skip_first_backup[req.kv.req_pool_idx] = False

    def _run_swap_in_kernel(
        self,
        req_pool_indices: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
        record_plan: bool = False,
    ) -> torch.Tensor:
        """Run the full plan+IO swap-in kernel for one layer; return its slot table.

        record_plan (set on the anchor of a shared-index group) also records the
        miss plan into self._miss_{src,dst,count} for the skip layers to replay.
        """
        num_reqs = req_pool_indices.size(0)
        plan = (
            dict(
                miss_src=self._miss_src[:num_reqs],
                miss_dst=self._miss_dst[:num_reqs],
                miss_count=self._miss_count[:num_reqs],
            )
            if record_plan
            else {}
        )

        if top_k_result.ndim == 3:
            return self.spec_swap.swap_in(
                req_pool_indices,
                compressed_seq_lens,
                top_k_result,
                layer_id,
                **plan,
            )
        if top_k_result.ndim != 2:
            raise ValueError("HiSparse top-k must be two- or three-dimensional.")

        top_k_indices = self.top_k_device_locs_buffer[
            :num_reqs, : self.effective_swap_width
        ]
        swap_in_fn = (
            load_cache_to_device_buffer_dsv4_mla
            if self.is_dsv4_hisparse
            else load_cache_to_device_buffer_mla
        )
        skip_io_kwargs = {} if _is_xpu else dict(skip_io=self.skip_io)
        stridekv_kwargs = (
            dict(
                retrieve_row_mask=self.retrieve_row_mask_gpu[:num_reqs],
                cached_device_locs=self.req_cached_device_locs[layer_id],
                stride_window_offset=self.stride_window_offset_gpu[:num_reqs],
            )
            if self.enable_stridekv
            else {}
        )
        if not get_is_capture_mode():
            self.stridekv_stats.swap_in_layer_launches += 1
        swap_in_fn(
            top_k_tokens=top_k_result,
            device_buffer_tokens=self.req_device_buffer_tokens[layer_id],
            host_cache_locs=self.req_to_host_pool,
            device_buffer_locs=self.req_device_buffer_token_locs[layer_id],
            host_cache=self.mem_pool_host.kv_buffer[layer_id],
            device_buffer=self.mem_pool_device.kv_buffer[layer_id],
            top_k_device_locs=top_k_indices,
            req_pool_indices=req_pool_indices,
            seq_lens=compressed_seq_lens,
            lru_slots=self.lru_slots[layer_id],
            item_size_bytes=self.item_size_bytes,
            num_top_k=self.top_k,
            hot_buffer_size=self.device_buffer_size,
            page_size=1,
            block_size=self.swap_in_block_size,
            num_real_reqs=self.num_real_reqs,
            **skip_io_kwargs,
            **stridekv_kwargs,
            **plan,
        )
        return top_k_indices

    def gather_reuse_topk_blocks(
        self,
        req_pool_indices: torch.Tensor,
        layer_id: int,
        num_topk_blocks: int,
    ) -> torch.Tensor:
        """Gather cached MiniMax-M3 top-k block IDs for a pure reuse decode step."""
        assert self.is_m3_hisparse and self.enable_stridekv
        assert self.req_cached_topk_blocks is not None
        assert self.m3_decode_topk_reuse_buf is not None
        num_reqs = req_pool_indices.size(0)
        host_layer = self._resolve_m3_host_layer(layer_id)
        out_2d = self.m3_decode_topk_reuse_buf[0, :num_reqs, :num_topk_blocks]
        gather_stridekv_reuse_locs(
            self.req_cached_topk_blocks[host_layer],
            req_pool_indices,
            out_2d,
            self.num_real_reqs,
        )
        return self.m3_decode_topk_reuse_buf[:, :num_reqs, :num_topk_blocks]

    def gather_reuse_selected_blocks(
        self,
        req_pool_indices: torch.Tensor,
        layer_id: int,
        num_selected_tokens: int,
    ) -> torch.Tensor:
        """Gather cached MiniMax-M3 physical device slots for a pure reuse decode step."""
        assert self.is_m3_hisparse and self.enable_stridekv
        assert self.req_cached_device_locs is not None
        num_reqs = req_pool_indices.size(0)
        host_layer = self._resolve_m3_host_layer(layer_id)
        out = self.top_k_device_locs_buffer[:num_reqs, :num_selected_tokens]
        if not get_is_capture_mode():
            self.stridekv_stats.reuse_gather_layer_launches += 1
        gather_stridekv_reuse_locs(
            self.req_cached_device_locs[host_layer],
            req_pool_indices,
            out,
            self.num_real_reqs,
        )
        return out

    def swap_in_selected_blocks(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k_blocks: torch.Tensor,
        layer_id: int,
        sparse_block_size: int,
    ) -> torch.Tensor:
        assert self.is_m3_hisparse
        num_reqs = req_pool_indices.size(0)
        num_selected_tokens = top_k_blocks.size(1) * sparse_block_size
        assert num_selected_tokens <= self.device_buffer_size, (
            f"MiniMax M3 selected {num_selected_tokens} tokens, but the "
            f"HiSparse device buffer holds only {self.device_buffer_size}."
        )
        top_k_indices = self.top_k_device_locs_buffer[:num_reqs, :num_selected_tokens]
        host_layer = self._resolve_m3_host_layer(layer_id)
        if self.enable_stridekv:
            if self.req_cached_device_locs is None:
                self.configure_m3_stridekv(
                    sparse_block_size=sparse_block_size,
                    max_topk_blocks=top_k_blocks.size(1),
                )
            if self.is_current_step_pure_reuse():
                return self.gather_reuse_selected_blocks(
                    req_pool_indices=req_pool_indices,
                    layer_id=layer_id,
                    num_selected_tokens=num_selected_tokens,
                )
            stridekv_kwargs = dict(
                retrieve_row_mask=self.retrieve_row_mask_gpu[:num_reqs],
                cached_device_locs=self.req_cached_device_locs[host_layer],
                cached_topk_blocks=self.req_cached_topk_blocks[host_layer],
                stride_window_offset=self.stride_window_offset_gpu[:num_reqs],
            )
        else:
            stridekv_kwargs = {}
        if not get_is_capture_mode():
            self.stridekv_stats.swap_in_layer_launches += 1
        load_blocks_to_device_buffer_mha(
            top_k_blocks=top_k_blocks,
            device_buffer_tokens=self.req_device_buffer_tokens[host_layer],
            host_cache_locs=self.req_to_host_pool,
            device_buffer_locs=self.req_device_buffer_token_locs[host_layer],
            host_cache_k=self.mem_pool_host.k_buffer[host_layer],
            host_cache_v=self.mem_pool_host.v_buffer[host_layer],
            device_buffer_k=self.mem_pool_device.layer_router.read(layer_id).key(),
            device_buffer_v=self.mem_pool_device.layer_router.read(layer_id).value(),
            top_k_device_locs=top_k_indices,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            lru_slots=self.lru_slots[host_layer],
            item_size_bytes=self.item_size_bytes,
            hot_buffer_size=self.device_buffer_size,
            sparse_block_size=sparse_block_size,
            page_size=1,
            block_size=self.swap_in_block_size,
            num_real_reqs=self.num_real_reqs,
            skip_io=self.skip_io,
            **stridekv_kwargs,
        )
        return top_k_indices

    def _run_copy_only_kernel(self, num_reqs: int, skip_layer: int) -> None:
        """Replay the anchor's recorded miss plan into a skip layer's buffers
        (IO-only; the anchor's slot table stays valid -- lockstep layout)."""
        copy_cache_planned_mla(
            miss_src=self._miss_src[:num_reqs],
            miss_dst=self._miss_dst[:num_reqs],
            miss_count=self._miss_count[:num_reqs],
            num_real_reqs=self.num_real_reqs,
            host_cache=self.mem_pool_host.kv_buffer[skip_layer],
            device_buffer=self.mem_pool_device.kv_buffer[skip_layer],
            item_size_bytes=self.item_size_bytes,
            num_blocks=self._prefetch_copy_blocks,
            is_dsv4_layout=self.is_dsv4_hisparse,
            skip_io=self.skip_io,
        )

    def swap_in_selected_pages(
        self,
        req_pool_indices: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Swap selected top-k tokens into device memory and return their indices.

        With prefetch enabled, anchors swap in synchronously (recording the miss
        plan) and prefetch their skip layers' copies; skip layers just wait.
        """
        if self._pool_layer_index is not None:
            layer_id = self._pool_layer_index[layer_id]
        num_reqs = req_pool_indices.size(0)
        if self.enable_stridekv and self.is_current_step_pure_reuse():
            cache_layer = (
                self._prefetch_anchor_of_layer[layer_id]
                if self.enable_prefetch
                else layer_id
            )
            out = self.top_k_device_locs_buffer[:num_reqs, : self.effective_swap_width]
            if not get_is_capture_mode():
                self.stridekv_stats.reuse_gather_layer_launches += 1
            if not (self.enable_prefetch and self._is_shared_index_layer[layer_id]):
                gather_stridekv_reuse_locs(
                    self.req_cached_device_locs[cache_layer],
                    req_pool_indices,
                    out,
                    self.num_real_reqs,
                )
            return out

        if not self.enable_prefetch:
            return self._run_swap_in_kernel(
                req_pool_indices,
                compressed_seq_lens,
                top_k_result,
                layer_id,
            )

        if self._is_shared_index_layer[layer_id]:
            # Skip layer: wait for its prefetched copy; the anchor's slot table
            # applies (shared index + lockstep buffers).
            slot = self._prefetch_slot[layer_id]
            self._prefetch_events[slot].wait(device_module.current_stream())
            if top_k_result.ndim == 3:
                return self.spec_swap.output_locs(top_k_result, num_reqs)
            return self.top_k_device_locs_buffer[:num_reqs, : self.effective_swap_width]

        # Anchor: swap in synchronously (recording the plan), then prefetch the
        # skip layers' copies on the side stream.
        group = self._prefetch_groups.get(layer_id)
        anchor_locs = self._run_swap_in_kernel(
            req_pool_indices,
            compressed_seq_lens,
            top_k_result,
            layer_id,
            record_plan=group is not None,
        )
        if group:
            # Fork: the prefetch stream must observe the anchor's plan (produced
            # on the current stream) before replaying it.
            self.prefetch_stream.wait_stream(device_module.current_stream())
            with device_module.stream(self.prefetch_stream):
                for skip_layer in group:
                    self._run_copy_only_kernel(num_reqs, skip_layer)
                    self._prefetch_events[self._prefetch_slot[skip_layer]].record(
                        self.prefetch_stream
                    )
        return anchor_locs
