from __future__ import annotations

import logging
import os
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

import torch

from sglang.srt.utils import get_device_module, is_hip, is_xpu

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

import msgspec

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
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseHiCacheBuffer
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KVCache,
    MiniMaxSparseKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.pool_host.mha import HiSparseMHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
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


def resolve_shared_index_layers(
    *,
    hf_text_config,
) -> Optional[List[bool]]:
    """Per-layer "reuses the previous layer's top-k index" pattern, or None.

    Mirrors DeepseekV2AttentionMLA's skip_topk derivation (index_topk_pattern /
    index_topk_freq / cli_factor); None when the model has no sharing or the
    prefetch cannot run (pipeline parallelism or the kill-switch).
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
    if envs.SGLANG_DISABLE_HISPARSE_PREFETCH.get():
        logger.info(
            "HiSparse shared-index prefetch disabled via "
            "SGLANG_DISABLE_HISPARSE_PREFETCH; using synchronous swap-in."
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

        self.scratch_capacity = min(
            workspace_capacity,
            max(
                self.MIN_SCRATCH_CAPACITY,
                workspace_capacity - coordinator.device_buffer_size,
            ),
        )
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
            (max_num_req_slots + 1, metadata_width),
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
        force_skip_io: bool = False,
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
            skip_io=(coordinator.skip_io or force_skip_io),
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
    ):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.top_k = top_k
        self.device_buffer_size = device_buffer_size
        self.device = device
        self.swap_in_block_size = swap_in_block_size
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

        max_num_req_slots = req_to_token_pool.req_to_token.shape[0]
        req_to_token_row_width = req_to_token_pool.row_width
        max_compressed_context_len = (
            req_to_token_row_width + self.compress_ratio - 1
        ) // self.compress_ratio

        # to have an extra page for new tokens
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
        swap_output_width = (
            self.device_buffer_size if self.is_m3_hisparse else self.top_k
        )
        self.top_k_device_locs_buffer = torch.full(
            (max_num_req_slots, swap_output_width),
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

        self._rdma_0sm = None
        self._rdma_0sm_mode_cfg = os.environ.get("SGLANG_HISPARSE_0SM_MODE", "").strip()
        self._anchor_hit_locs = None
        self._anchor_hit_lens = None
        self._anchor_hit_lens_safe = None
        self._anchor_miss_locs = None
        self._anchor_miss_lens = None
        self._anchor_miss_lens_safe = None
        self._skip_os_slot = {}
        self._skip_os_anchor = {}
        _max_grp_sz = (
            max((len(g) for g in self._prefetch_groups.values()), default=0)
            if self.enable_prefetch
            else 0
        )
        _want_0sm = (
            self._rdma_0sm_mode_cfg
            in (
                "v11_sync",
                "v11_online_softmax",
                "v11_direct_staging",
                "sync",
                "online_softmax",
                "direct_staging",
            )
            and self.item_size_bytes == 656
            and not self.is_dsv4_hisparse
            and not self.is_m3_hisparse
            and not self.skip_io
            and getattr(self.mem_pool_host, "kv_buffer", None) is not None
            and (_max_grp_sz + 1) <= 4
            and max_num_req_slots <= 1024
        )
        if not self.enable_prefetch and not _want_0sm:
            return

        if self.enable_prefetch:
            # Small fixed grid for the copy-only kernel: low SM footprint so the
            # copies overlap compute with little contention.
            self._prefetch_copy_blocks = 4
            max_group_size = max(len(g) for g in self._prefetch_groups.values())
            self.prefetch_stream = device_module.Stream()
            self._prefetch_events = [device_module.Event() for _ in range(max_group_size)]
        # Plan recorded by the current anchor, replayed by its skip layers (and
        # consumed by the 0-SM GDR engine on both anchor and non-shared-index layers).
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
        if self.enable_prefetch:
            logger.info(
                "HiSparse: shared-index prefetch (plan-then-IO) enabled; %d anchor "
                "group(s), %d skip layer(s) of %d total.",
                len(self._prefetch_groups),
                sum(self._is_shared_index_layer),
                layer_num,
            )
        if _want_0sm:
            from sglang.srt.managers.hisparse_0sm_gdr.loader import (
                load_hisparse_rdma_0sm_v11,
                resolve_rdma_nic_and_cpu,
            )

            _v11_mod = load_hisparse_rdma_0sm_v11()
            _dev_id = torch.cuda.current_device()
            _rdma_threads = int(os.environ.get("SGLANG_HISPARSE_RDMA_THREADS", "4"))
            _nic_name, _base_cpu = resolve_rdma_nic_and_cpu(_dev_id, _rdma_threads)
            _rdma_qps = int(os.environ.get("SGLANG_HISPARSE_RDMA_QPS", "17"))
            _eng = _v11_mod.HiSparseRdma0SMV11Engine(
                _dev_id, _nic_name, _rdma_qps, _base_cpu
            )
            for _lid in range(layer_num):
                _h = self.mem_pool_host.kv_buffer[_lid]
                _d = self.mem_pool_device.kv_buffer[_lid]
                assert _h.stride(0) * _h.element_size() == 656
                assert _d.stride(0) * _d.element_size() == 656
                _eng.register_layer(
                    _lid,
                    _h.data_ptr(),
                    _h.numel() * _h.element_size(),
                    _d.data_ptr(),
                    _d.numel() * _d.element_size(),
                )
            self._rdma_0sm = _eng
            if self._rdma_0sm_mode_cfg in (
                "v11_online_softmax",
                "v11_direct_staging",
                "online_softmax",
                "direct_staging",
            ):
                _spec_steps = max(4, int(getattr(self.spec_swap, "num_steps", 1) or 1))
                _max_rows = max_num_req_slots * _spec_steps
                self._anchor_hit_locs = torch.empty(
                    (_max_rows, self.top_k), dtype=torch.int32, device=self.device
                )
                self._anchor_hit_lens = torch.zeros(
                    (_max_rows,), dtype=torch.int32, device=self.device
                )
                self._anchor_hit_lens_safe = torch.ones(
                    (_max_rows,), dtype=torch.int32, device=self.device
                )
                self._anchor_miss_locs = torch.empty(
                    (_max_rows, self.top_k), dtype=torch.int32, device=self.device
                )
                self._anchor_miss_lens = torch.zeros(
                    (_max_rows,), dtype=torch.int32, device=self.device
                )
                self._anchor_miss_lens_safe = torch.ones(
                    (_max_rows,), dtype=torch.int32, device=self.device
                )
                self._skip_os_max_k = int(
                    os.environ.get("SGLANG_HISPARSE_SKIP_ONLINE_SOFTMAX_MAX_K", "1")
                )
                for _anchor_lid, _grp in self._prefetch_groups.items():
                    for _k_idx, _slid in enumerate(_grp):
                        if _k_idx < self._skip_os_max_k:
                            self._skip_os_slot[_slid] = 1 + _k_idx
                            self._skip_os_anchor[_slid] = _anchor_lid
            logger.info(
                "[HiSparse 0-SM GDR v11] Initialized mode=%s dev=%d nic=%s cpu=%d qps=%d layers=%d",
                self._rdma_0sm_mode_cfg,
                _dev_id,
                _nic_name,
                _base_cpu,
                _rdma_qps,
                layer_num,
            )

    def set_decode_producer_stream(self, stream) -> None:
        self.decode_producer_stream = stream

    def allocate_spec_scratch(self, req_pool_indices: List[int]) -> None:
        for req_pool_idx in req_pool_indices:
            self.spec_swap.allocate_scratch(req_pool_idx)

    def destroy(self) -> None:
        # Drain in-flight transfers so the buffer is idle, then unregister it.
        # See HostKVCache.destroy for why the explicit unregister matters.
        self.write_staging_stream.synchronize()
        self.decode_backup_stream.synchronize()
        if self.enable_prefetch:
            # Skip-layer copies read the pinned host pool on the prefetch stream.
            self.prefetch_stream.synchronize()
        if getattr(self, "_rdma_0sm", None) is not None:
            try:
                self._rdma_0sm.shutdown()
            except Exception:
                pass
            self._rdma_0sm = None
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
    ) -> None:
        self._eager_backup_previous_token(
            seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
        )

        if not self.is_dsv4_hisparse:
            # Grow device buffers if needed and resolve the latest-token slot.
            reserved_buffer_loc = self._grow_device_buffers(
                seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
            )
            self.req_device_buffer_token_locs[
                :, req_pool_indices, self.device_buffer_size
            ] = reserved_buffer_loc.to(torch.int32)

            compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
                out_cache_loc
            )
            # Page-size-one allocation creates a temporary slot before remapping
            # the new token into the request's reserved device-buffer slot.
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
            return

        active_reqs = seq_lens % self.compress_ratio == 0
        if not torch.any(active_reqs):
            return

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
        self.mem_pool_device.full_to_hisparse_device_index_mapping[compressed_locs] = (
            reserved_buffer_loc
        )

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
        #  - long:  slot = device_buffer_size      (the reserved slot)
        prev_seq_lens = seq_lens[backup_indices_gpu] - 1
        compressed_prev_seq_lens = prev_seq_lens // self.compress_ratio
        actual_compressed_pos = compressed_prev_seq_lens - 1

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
        force_skip_io: bool = False,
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
                force_skip_io=force_skip_io,
                **plan,
            )
        if top_k_result.ndim != 2:
            raise ValueError("HiSparse top-k must be two- or three-dimensional.")

        top_k_indices = self.top_k_device_locs_buffer[:num_reqs, : self.top_k]
        swap_in_fn = (
            load_cache_to_device_buffer_dsv4_mla
            if self.is_dsv4_hisparse
            else load_cache_to_device_buffer_mla
        )
        skip_io_kwargs = {} if _is_xpu else dict(skip_io=(self.skip_io or force_skip_io))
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
            **plan,
        )
        return top_k_indices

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
        host_layer = layer_id - self.mem_pool_device.start_layer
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
            skip_io=(self.skip_io or force_skip_io),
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
        self.join_deferred_scatter()
        if self._pool_layer_index is not None:
            layer_id = self._pool_layer_index[layer_id]
        if not self.enable_prefetch:
            rdma_eng = getattr(self, "_rdma_0sm", None)
            if (
                rdma_eng is not None
                and getattr(self, "_rdma_0sm_mode_cfg", "")
                in (
                    "v11_sync",
                    "v11_online_softmax",
                    "v11_direct_staging",
                    "sync",
                    "online_softmax",
                    "direct_staging",
                )
                and top_k_result.ndim in (2, 3)
            ):
                num_reqs = req_pool_indices.size(0)
                anchor_locs = self._run_swap_in_kernel(
                    req_pool_indices,
                    compressed_seq_lens,
                    top_k_result,
                    layer_id,
                    record_plan=True,
                    force_skip_io=True,
                )
                rdma_eng.skip_group_enqueue_0sm(
                    self._miss_src[:num_reqs],
                    self._miss_dst[:num_reqs],
                    self._miss_count[:num_reqs],
                    self.num_real_reqs,
                    [layer_id],
                )
                rdma_eng.skip_layer_wait_and_scatter_0sm(0, layer_id, True)
                return anchor_locs
            return self._run_swap_in_kernel(
                req_pool_indices,
                compressed_seq_lens,
                top_k_result,
                layer_id,
            )

        num_reqs = req_pool_indices.size(0)
        if self._is_shared_index_layer[layer_id]:
            # Skip layer: wait for its prefetched copy; the anchor's slot table
            # applies (shared index + lockstep buffers).
            slot = self._prefetch_slot[layer_id]
            self._prefetch_events[slot].wait(device_module.current_stream())
            if top_k_result.ndim == 3:
                return self.spec_swap.output_locs(top_k_result, num_reqs)
            return self.top_k_device_locs_buffer[:num_reqs, : self.top_k]

        group = self._prefetch_groups.get(layer_id)
        rdma_eng = getattr(self, "_rdma_0sm", None)
        rdma_cfg = getattr(self, "_rdma_0sm_mode_cfg", "")
        if (
            rdma_eng is not None
            and rdma_cfg
            in (
                "v11_sync",
                "v11_online_softmax",
                "v11_direct_staging",
                "sync",
                "online_softmax",
                "direct_staging",
            )
            and top_k_result.ndim in (2, 3)
        ):
            # Pure 0-SM GDR for ALL layers (Anchor + Skip group)!
            anchor_locs = self._run_swap_in_kernel(
                req_pool_indices,
                compressed_seq_lens,
                top_k_result,
                layer_id,
                record_plan=True,
                force_skip_io=True,
            )
            all_layers = [layer_id] + (list(group) if group else [])
            cur_stream = device_module.current_stream()
            rdma_eng.skip_group_enqueue_0sm(
                self._miss_src[:num_reqs],
                self._miss_dst[:num_reqs],
                self._miss_count[:num_reqs],
                self.num_real_reqs,
                all_layers,
            )
            if group:
                self.prefetch_stream.wait_stream(cur_stream)
                with device_module.stream(self.prefetch_stream):
                    for k, skip_layer in enumerate(group):
                        rdma_eng.skip_layer_wait_and_scatter_0sm(1 + k, skip_layer, False)
                        self._prefetch_events[self._prefetch_slot[skip_layer]].record(
                            self.prefetch_stream
                        )
            rdma_eng.skip_layer_wait_and_scatter_0sm(0, layer_id, True)
            return anchor_locs

        anchor_locs = self._run_swap_in_kernel(
            req_pool_indices,
            compressed_seq_lens,
            top_k_result,
            layer_id,
            record_plan=group is not None,
        )
        if group:
            self.prefetch_stream.wait_stream(device_module.current_stream())
            with device_module.stream(self.prefetch_stream):
                for skip_layer in group:
                    self._run_copy_only_kernel(num_reqs, skip_layer)
                    self._prefetch_events[self._prefetch_slot[skip_layer]].record(
                        self.prefetch_stream
                    )
        return anchor_locs

    def _map_layer_id(self, layer_id: int) -> int:
        if self._pool_layer_index is not None:
            return self._pool_layer_index[layer_id]
        return layer_id

    def should_use_anchor_online_softmax(self, layer_id: int, top_k_result: torch.Tensor) -> bool:
        if getattr(self, "_rdma_0sm", None) is None:
            return False
        if getattr(self, "_rdma_0sm_mode_cfg", "") not in (
            "v11_online_softmax",
            "v11_direct_staging",
            "online_softmax",
            "direct_staging",
        ):
            return False
        if top_k_result is None or top_k_result.ndim not in (2, 3):
            return False
        num_rows = top_k_result.shape[0] * (top_k_result.shape[1] if top_k_result.ndim == 3 else 1)
        if self._anchor_hit_locs is None or num_rows > self._anchor_hit_locs.shape[0]:
            return False
        layer_id = self._map_layer_id(layer_id)
        if self.enable_prefetch and self._is_shared_index_layer[layer_id]:
            return False
        if top_k_result.shape[0] < int(os.environ.get("SGLANG_HISPARSE_ONLINE_SOFTMAX_MIN_REQS", "16")):
            return False
        return True

    def is_anchor_direct_staging(self) -> bool:
        return getattr(self, "_rdma_0sm_mode_cfg", "") in (
            "v11_direct_staging",
            "direct_staging",
        )

    def get_anchor_stage_kv_tensor(self) -> torch.Tensor:
        return self._rdma_0sm.get_stage_tensor(0)

    def get_stage_kv_tensor(self, slot_idx: int) -> torch.Tensor:
        return self._rdma_0sm.get_stage_tensor(slot_idx)

    def should_use_skip_online_softmax(self, layer_id: int, top_k_result: torch.Tensor) -> bool:
        if getattr(self, "_rdma_0sm", None) is None:
            return False
        if not self.is_anchor_direct_staging():
            return False
        if top_k_result is None or top_k_result.ndim not in (2, 3):
            return False
        layer_id = self._map_layer_id(layer_id)
        if not (self.enable_prefetch and self._is_shared_index_layer[layer_id]):
            return False
        if layer_id not in getattr(self, "_skip_os_slot", {}):
            return False
        if top_k_result.shape[0] < int(os.environ.get("SGLANG_HISPARSE_ONLINE_SOFTMAX_MIN_REQS", "16")):
            return False
        return True

    def get_skip_os_slot(self, layer_id: int) -> int:
        return self._skip_os_slot[self._map_layer_id(layer_id)]

    def get_skip_os_anchor(self, layer_id: int) -> int:
        return self._skip_os_anchor[self._map_layer_id(layer_id)]

    def wait_slot_only(self, slot_idx: int) -> None:
        self._rdma_0sm.wait_slot_only_0sm(slot_idx)

    def deferred_slot_scatter(self, slot_idx: int, layer_id: int) -> None:
        layer_id = self._map_layer_id(layer_id)
        if layer_id >= len(self._is_shared_index_layer) - 1:
            self._rdma_0sm.scatter_slot_only(slot_idx, layer_id, False)
        else:
            self._rdma_0sm.scatter_slot_deferred_async(slot_idx, layer_id)

    def begin_anchor_online_softmax(
        self,
        req_pool_indices: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
    ):
        self.join_deferred_scatter()
        layer_id = self._map_layer_id(layer_id)
        num_reqs = req_pool_indices.size(0)
        num_steps = top_k_result.shape[1] if top_k_result.ndim == 3 else 1
        num_rows = num_reqs * num_steps
        group = self._prefetch_groups.get(layer_id) if self.enable_prefetch else None
        anchor_locs = self._run_swap_in_kernel(
            req_pool_indices,
            compressed_seq_lens,
            top_k_result,
            layer_id,
            record_plan=True,
            force_skip_io=True,
        )
        anchor_locs_2d = anchor_locs.view(num_rows, self.top_k)
        hit_locs = self._anchor_hit_locs[:num_rows]
        hit_lens = self._anchor_hit_lens[:num_rows]
        hit_lens_safe = self._anchor_hit_lens_safe[:num_rows]
        miss_locs = self._anchor_miss_locs[:num_rows]
        miss_lens = self._anchor_miss_lens[:num_rows]
        miss_lens_safe = self._anchor_miss_lens_safe[:num_rows]
        all_layers = [layer_id] + (list(group) if group else [])
        cur_stream = device_module.current_stream()
        direct_st = self.is_anchor_direct_staging()
        self._rdma_0sm.anchor_split_enqueue_0sm(
            self._miss_src[:num_reqs],
            self._miss_dst[:num_reqs],
            self._miss_count[:num_reqs],
            self.num_real_reqs,
            anchor_locs_2d,
            hit_locs,
            hit_lens,
            miss_locs,
            miss_lens,
            all_layers,
            direct_st,
            num_steps,
            hit_lens_safe,
            miss_lens_safe,
        )
        if group:
            _skip_os_map = getattr(self, "_skip_os_slot", {}) if direct_st else {}
            _non_os_skips = [(k, sl) for k, sl in enumerate(group) if sl not in _skip_os_map]
            if _non_os_skips:
                self.prefetch_stream.wait_stream(cur_stream)
                with device_module.stream(self.prefetch_stream):
                    for k, skip_layer in _non_os_skips:
                        self._rdma_0sm.skip_layer_wait_and_scatter_0sm(1 + k, skip_layer, False)
                        self._prefetch_events[self._prefetch_slot[skip_layer]].record(
                            self.prefetch_stream
                        )
        return hit_locs, hit_lens, hit_lens_safe, miss_locs, miss_lens, miss_lens_safe

    def finish_anchor_wait_and_scatter(self, layer_id: int) -> None:
        layer_id = self._map_layer_id(layer_id)
        if self.is_anchor_direct_staging():
            self._rdma_0sm.wait_slot_only_0sm(0)
        else:
            self._rdma_0sm.skip_layer_wait_and_scatter_0sm(0, layer_id, True)

    def join_deferred_scatter(self) -> None:
        rdma_eng = getattr(self, "_rdma_0sm", None)
        if rdma_eng is not None and self.is_anchor_direct_staging():
            rdma_eng.join_deferred_scatter()

    def deferred_anchor_scatter(self, layer_id: int) -> None:
        layer_id = self._map_layer_id(layer_id)
        if self.is_anchor_direct_staging():
            if layer_id >= len(self._is_shared_index_layer) - 1:
                self._rdma_0sm.scatter_slot_only(0, layer_id, True)
            else:
                self._rdma_0sm.scatter_slot_deferred_async(0, layer_id)

    def merge_anchor_online_softmax(
        self,
        o_hit: torch.Tensor,
        lse_hit: torch.Tensor,
        o_miss: torch.Tensor,
        lse_miss: torch.Tensor,
        o_out: torch.Tensor,
        hit_lens: torch.Tensor,
        miss_lens: torch.Tensor,
    ) -> None:
        self._rdma_0sm.online_softmax_lse_merge(
            o_hit, lse_hit, o_miss, lse_miss, o_out, hit_lens, miss_lens
        )


class _RequestState(msgspec.Struct, kw_only=True):
    prefix_len: int
    temp: torch.Tensor
    nodes: list
    host_locks: dict = {}


class _PrefillReservation(msgspec.Struct, frozen=True):
    temp: Optional[torch.Tensor]
    key: Optional[RadixKey]


class HiSparseHiCacheBackend:
    def __init__(self, *, cache: HiSparseHiCacheBuffer, allocator):
        self.cache = cache
        self.allocator = allocator
        self.tree_cache = None
        self.forward_stream = None
        self.requests: dict[int, _RequestState] = {}
        self.pending: dict[str, _PrefillReservation] = {}
        # Union of pending prefixes, and the part outside the active radix paths.
        self._pending_prefix_tokens = 0
        self._unclaimed_pending_tokens: int | None = 0
        self._admit_count = 0

    def attach_tree(self, tree_cache) -> None:
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

        if not isinstance(tree_cache.tree_core, UnifiedTreeCore):
            raise ValueError(
                "HiSparse HiCache backend requires the Python unified tree core"
            )
        self.tree_cache = tree_cache
        host_pool = tree_cache.host_pool_group.get_pool(PoolName.KV)
        self.cache.attach_host_pool(host_pool)
        tree_cache.hisparse_hicache_backend = self
        tree_cache.tree_core.hisparse_hicache_backend = self

    def _wait_for_forward(self) -> None:
        if self.forward_stream is not None:
            torch.cuda.current_stream().wait_stream(self.forward_stream)

    def _prefix_nodes(self, req) -> list:
        node = self.tree_cache.tree_core.node_by_id(req.last_node)
        nodes = []
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        return nodes

    def temp_tokens_required(self, req, *, max_new_tokens: int) -> int:
        if req.rid in self.pending:
            return 0
        prefix_len = len(req.full_untruncated_fill_ids)
        if prefix_len < self.cache.reserved_buffer_tokens or (
            prefix_len
            + self.cache.reserved_buffer_tokens
            + max_new_tokens
            + self.cache.page_size
            >= self.cache.pool.size
        ):
            return 0
        return self.cache.reserved_buffer_tokens

    def fits_gpu_resident(self, req, *, max_new_tokens: int) -> bool:
        return (
            len(req.full_untruncated_fill_ids) + max_new_tokens + self.cache.page_size
            <= self.cache.pool.size
        )

    def _claimed_spans(self, key: RadixKey, claimed):
        if not claimed:
            return
        for node, _, length in self.tree_cache.tree_core._walk_span(key, len(key)):
            if node.id not in claimed:
                break
            yield node.id, length

    def _pending_match(self, key: RadixKey) -> int:
        reused = 0
        for reservation in self.pending.values():
            other = reservation.key
            if other is None or (other.extra_key, other.cache_salt) != (
                key.extra_key,
                key.cache_salt,
            ):
                continue
            reused = max(reused, key.match(other, page_size=self.cache.page_size))
            if reused == len(key):
                break
        return reused

    def _pending_tokens_outside_active(self, claimed) -> int:
        if not claimed:
            return self._pending_prefix_tokens
        if self._unclaimed_pending_tokens is None:
            # Multiple pending keys can cover different lengths of one active node.
            covered = {}
            for reservation in self.pending.values():
                if reservation.key is not None:
                    for node_id, length in self._claimed_spans(
                        reservation.key, claimed
                    ):
                        covered[node_id] = max(covered.get(node_id, 0), length)
            self._unclaimed_pending_tokens = self._pending_prefix_tokens - sum(
                covered.values()
            )
        return self._unclaimed_pending_tokens

    def _pop_prefill(self, rid: str) -> Optional[_PrefillReservation]:
        reservation = self.pending.pop(rid, None)
        if reservation is not None and reservation.key is not None:
            key = reservation.key
            # Only the suffix unshared with all remaining reservations disappears.
            self._pending_prefix_tokens -= len(key) - self._pending_match(key)
            self._unclaimed_pending_tokens = None
        return reservation

    def reserve_prefill(
        self, req, *, max_new_tokens: int, allow_resident=False, force_resident=False
    ) -> bool:
        if req.rid in self.pending:
            return True
        needed = self.temp_tokens_required(req, max_new_tokens=max_new_tokens)
        if force_resident or not needed:
            self.pending[req.rid] = _PrefillReservation(None, None)
            return True
        prefix_len = (
            len(req.full_untruncated_fill_ids)
            // self.cache.page_size
            * self.cache.page_size
        )
        key = RadixKey(
            req.full_untruncated_fill_ids,
            req.extra_key,
            limit=prefix_len,
            cache_salt=req.cache_salt,
        )
        claimed = {
            node.id: len(node.key)
            for state in self.requests.values()
            for node in state.nodes
        }
        pending_tokens = self._pending_tokens_outside_active(claimed)
        pending_match = self._pending_match(key)
        active_match = sum(length for _, length in self._claimed_spans(key, claimed))
        new_tokens = len(key) - max(active_match, pending_match)
        # Keep room for decode growth and fragmentation while allowing each
        # active prefix one home across the device and host tiers.
        capacity = self.cache.host_pool.size + int(self.cache.pool.size * 0.95)
        used = sum(claimed.values()) + pending_tokens + self.reserved_temp_tokens()
        from sglang.srt.mem_cache.common import evict_from_tree_cache

        if new_tokens + needed <= capacity - used:
            evict_from_tree_cache(self.tree_cache, needed)
            temp = self.allocator.alloc(needed)
            if temp is not None:
                self.pending[req.rid] = _PrefillReservation(temp, key)
                self._pending_prefix_tokens += len(key) - pending_match
                self._unclaimed_pending_tokens = pending_tokens + new_tokens
                return True
        if allow_resident and self.fits_gpu_resident(
            req, max_new_tokens=max_new_tokens
        ):
            self.pending[req.rid] = _PrefillReservation(None, None)
            return True
        return False

    def release_prefill(self, rid: str) -> None:
        reservation = self._pop_prefill(rid)
        if reservation is not None and reservation.temp is not None:
            self.allocator.free(reservation.temp)

    def admit_request(self, req) -> bool:
        req_id = req.kv.req_pool_idx
        if req_id in self.requests:
            raise RuntimeError("HiSparse HiCache backend request admitted twice")
        prefix_len = req.kv.cache_protected_len
        reservation = self._pop_prefill(req.rid)
        if reservation is not None and reservation.temp is None:
            return False
        if prefix_len < self.cache.reserved_buffer_tokens:
            if reservation is not None:
                self.allocator.free(reservation.temp)
            return False
        if prefix_len % self.cache.page_size:
            raise RuntimeError(
                "HiSparse HiCache backend tree prefix is not page-aligned"
            )
        self._wait_for_forward()
        temp = (
            reservation.temp
            if reservation is not None
            else self.allocator.alloc(self.cache.reserved_buffer_tokens)
        )
        if temp is None:
            logger.debug(
                "HiSparse HiCache backend keeps request %s resident: no swap slots",
                req.rid,
            )
            return False
        self.cache.assign_temp_locations(req_id, temp)
        self.cache.protected_lens[req_id] = prefix_len
        self.requests[req_id] = _RequestState(
            prefix_len=prefix_len, temp=temp, nodes=self._prefix_nodes(req)
        )
        self._unclaimed_pending_tokens = None
        req.hisparse_hicache_active = True
        self.tree_cache.unlock(req.lock)
        req.lock = None
        self._admit_count += 1
        if self._admit_count == 1 or self._admit_count % 64 == 0:
            logger.info(
                "HiSparse HiCache backend: admitted request #%d (%d prefix tokens, %d active)",
                self._admit_count,
                prefix_len,
                len(self.requests),
            )
        return True

    def node_is_active(self, node) -> bool:
        return any(
            any(prefix_node.id == node.id for prefix_node in state.nodes)
            for state in self.requests.values()
        )

    def on_node_split(self, *, new_parent, child) -> None:
        for state in self.requests.values():
            if any(node.id == child.id for node in state.nodes):
                state.nodes.append(new_parent)
        # FullComponent moves the receipt boundary on split, so existing host
        # receipts already cover both fragments and need no new acquisition.

    def on_node_evicted(self, node) -> None:
        if not self.requests:
            return
        component = node.component_data[ComponentType.FULL]
        if component.value is None:
            return
        affected = [
            (req_id, state)
            for req_id, state in self.requests.items()
            if any(prefix_node.id == node.id for prefix_node in state.nodes)
        ]
        if not affected:
            return
        if component.host_value is None:
            raise RuntimeError(
                "HiSparse HiCache backend cannot discard an active prefix without backup"
            )
        self._wait_for_forward()
        device_rows = component.value.to(device=self.cache.device, dtype=torch.long)
        host_rows = component.host_value.to(device=self.cache.device, dtype=torch.long)
        for _, state in affected:
            if node.id not in state.host_locks:
                state.host_locks[node.id] = self.tree_cache.inc_host_lock_ref(
                    node.id
                ).to_dec_params()
        self.cache.preserve_index(device_rows, host_rows)
        start = 0
        parent = node.parent
        while parent is not None:
            start += len(parent.key)
            parent = parent.parent
        end = start + len(node.key)
        assert all(end <= state.prefix_len for _, state in affected)
        req_ids = torch.tensor(
            [req_id for req_id, _ in affected],
            dtype=torch.long,
            device=self.cache.device,
        )
        locations = (req_ids, slice(start, end))
        device_map = self.cache.req_to_token[locations]
        demote = device_map == device_rows
        # Rows already mapped to host may have outlived a later load-back.
        self.cache.host_locs[locations] = torch.where(
            demote, host_rows, self.cache.host_locs[locations]
        )
        self.cache.req_to_token[locations] = device_map.masked_fill(demote, -1)

    def request_finished(self, req) -> None:
        self.release_prefill(req.rid)
        state = self.requests.pop(req.kv.req_pool_idx, None)
        if state is None:
            return
        self._unclaimed_pending_tokens = None
        self._wait_for_forward()
        for node_id, receipt in state.host_locks.items():
            self.tree_cache.dec_host_lock_ref(node_id, receipt)
        self.cache.release(req.kv.req_pool_idx)
        self.allocator.free(state.temp)
        req.hisparse_hicache_active = False

    def reserved_temp_tokens(self) -> int:
        return (
            len(self.requests) + sum(p.temp is not None for p in self.pending.values())
        ) * self.cache.reserved_buffer_tokens

    def reset(self) -> None:
        if self.requests or self.pending:
            raise RuntimeError(
                "HiSparse HiCache backend cache reset requires all requests to finish"
            )

    def destroy(self) -> None:
        self._wait_for_forward()
        self.cache.host_bindings.zero_()
        torch.cuda.current_stream().synchronize()


def build_hisparse_hicache_buffer(
    *, req_to_token_pool, token_to_kv_pool, model_config, device
):
    from sglang.srt.configs.model_config import get_dsa_index_kpool
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.mem_cache.sparsity.factory import (
        parse_hisparse_hicache_config,
    )

    if (
        not isinstance(token_to_kv_pool, DSATokenToKVPool)
        or get_dsa_index_kpool(model_config.hf_text_config) != 1
    ):
        raise ValueError("HiSparse HiCache backend requires an unpooled DSA KV pool")
    config = parse_hisparse_hicache_config(
        model_top_k=model_config.hf_text_config.index_topk
    )
    return HiSparseHiCacheBuffer(
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool=token_to_kv_pool,
        top_k=config.top_k,
        buffer_tokens=config.buffer_tokens,
        block_size=config.block_size,
        device=device,
    )
