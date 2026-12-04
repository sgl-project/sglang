from __future__ import annotations

import json
import logging
import threading
import time
from typing import TYPE_CHECKING, Dict, Optional
from weakref import WeakKeyDictionary as WeakKeyDict

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    build_kv_host_pool,
    build_unified_host_stack,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import (
    get_memory,
    get_schedule,
    get_serving,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )

logger = logging.getLogger(__name__)


class OffloadedState(msgspec.Struct):
    """Decode-side offload progress for one request, keyed by Req in the manager."""

    # Decode-incremental length already submitted for D2H offload.
    inc_len: int = 0
    # Tail of the page hash chain, extended as each offloaded chunk is backed up.
    last_hash: Optional[str] = None


class DecodeKVCacheOffloadManager:
    """Manage decode-side KV cache offloading lifecycle and operations."""

    is_eagle: bool = False

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tp_group: torch.distributed.ProcessGroup,
        tree_cache: BasePrefixCache,
        request_retirer: RequestRetirer,
    ) -> None:
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = get_schedule().page_size
        self.request_counter = 0
        self.tree_cache = tree_cache
        self.request_retirer = request_retirer
        env_stride = envs.SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE.get()
        if env_stride is None or env_stride <= 0:
            self.offload_stride = self.page_size
        else:
            self.offload_stride = max(
                self.page_size, (env_stride // self.page_size) * self.page_size
            )
        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)
        # Match prefill's EAGLE bigram storage keys (decode offload rejects Mamba).
        self.is_eagle = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_eagle()

        hicache_storage_backend_extra_config = {}
        if get_memory().hicache_storage_backend_extra_config:
            try:
                hicache_storage_backend_extra_config = json.loads(
                    get_memory().hicache_storage_backend_extra_config
                )
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid hicache storage backend extra config JSON: {e}"
                )

        self.kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        router = self.kv_cache.layer_router
        # A unified pool's window sub-pool: its pages are bound per virtual page.
        self._unified_window = (
            self.token_to_kv_pool_allocator.hands_out_virtual_ids
            and router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        )
        if self._unified_window:
            params = CacheInitParams(
                disable=False,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=self.page_size,
                tp_cache_group=tp_group,
            )
            stack = build_unified_host_stack(
                storage=self.token_to_kv_pool_allocator.storage,
                params=params,
                cache=None,
                load_cache_event=threading.Event(),
                storage_backend=get_memory().hicache_storage_backend,
                model_name=get_serving().served_model_name,
                storage_backend_extra_config=hicache_storage_backend_extra_config,
            )
            self.decode_host_mem_pool = stack.host_pool_group
            self.cache_controller = stack.cache_controller
        else:
            if not isinstance(self.kv_cache, (MHATokenToKVPool, MLATokenToKVPool)):
                raise ValueError("Unsupported KV cache type for decode offload")
            self.decode_host_mem_pool = build_kv_host_pool(
                kv_pool=self.kv_cache,
                page_size=self.page_size,
            )
            self.cache_controller = HiCacheController(
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                mem_pool_host=self.decode_host_mem_pool,
                page_size=self.page_size,
                tp_group=tp_group,
                io_backend=get_memory().hicache_io_backend,
                load_cache_event=threading.Event(),
                storage_backend=get_memory().hicache_storage_backend,
                model_name=get_serving().served_model_name,
                storage_backend_extra_config=hicache_storage_backend_extra_config,
            )

        self.ongoing_offload = {}
        self.ongoing_backup = {}
        # Keyed by Req identity (rids can be reused while a D2H copy is still
        # in flight); weak keys so a dropped Req is never pinned here.
        self.offloaded_state: WeakKeyDict[Req, OffloadedState] = WeakKeyDict()
        self.offload_inflight: WeakKeyDict[Req, int] = WeakKeyDict()
        # Finished requests whose release waits for their offloads in flight.
        self.offloading_reqs = IndexedReqList(ListKind.PD_OFFLOADING)
        logger.info("Enable offload kv cache for decode side")

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {ListKind.PD_OFFLOADING: self.offloading_reqs}

    def release_host_resources(self) -> None:
        self.decode_host_mem_pool.destroy()

    def _mark_offload_started(self, req: Req):
        self.offload_inflight[req] = self.offload_inflight.get(req, 0) + 1

    def _mark_offload_finished(self, req: Req):
        count = self.offload_inflight.get(req, 0)
        if count <= 1:
            self.offload_inflight.pop(req, None)
        else:
            self.offload_inflight[req] = count - 1

    def _has_inflight_offload(self, req: Req):
        return self.offload_inflight.get(req, 0) > 0

    def _prefill_offloaded_len(self, req: Req) -> int:
        # Page-aligned prompt length; the prefill instance offloaded this part.
        # Under EAGLE bigram keys, N prompt tokens produce N - 1 bigram entries.
        prompt_key_len = max(0, len(req.origin_input_ids) - int(self.is_eagle))
        return prompt_key_len // self.page_size * self.page_size

    @staticmethod
    def _slice_token_span(
        origin_input_ids,
        output_ids,
        start: int,
        end: int,
    ) -> list[int]:
        """Extract tokens[start:end] across origin_input_ids + output_ids without
        copying the full prompt."""
        n_in = len(origin_input_ids)
        if start >= n_in:
            return list(output_ids[start - n_in : end - n_in])
        if end <= n_in:
            return list(origin_input_ids[start:end])
        return list(origin_input_ids[start:]) + list(output_ids[: end - n_in])

    def _resolve_offload_transfers(
        self, virtual_indices: torch.Tensor
    ) -> tuple[torch.Tensor, list[PoolTransfer]]:
        full_indices = virtual_indices
        if not self._unified_window:
            return full_indices, []

        window = self.kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
        swa_indices = self.token_to_kv_pool_allocator.id_spaces()[window].ids(
            virtual_indices
        )
        # Page-aligned chunks have whole-page bindings; zero denotes the sink page.
        # Window rows go by the owner's ids; the copy translates them.
        live_indices = virtual_indices[swa_indices > 0].to(torch.int64)
        if live_indices.numel() == 0:
            return full_indices, []
        return full_indices, [
            PoolTransfer(
                name=PoolName.SWA,
                device_indices=live_indices,
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]

    def offload_kv_cache(self, req, *, flush: bool = True) -> bool:
        """Offload incremental KV cache for decode side."""

        if self.cache_controller is None or self.decode_host_mem_pool is None:
            return False

        finished_len = getattr(req, "finished_len", None)
        output_ids = (
            req.output_ids[:finished_len]
            if isinstance(finished_len, int)
            else req.output_ids
        )
        if req.kv.req_pool_idx == -1 or len(output_ids) == 0:
            return False

        token_indices = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        if token_indices.dim() == 0 or token_indices.numel() == 0:
            return False

        # Check stride readiness in O(1) before slicing tokens or hashing the prompt.
        # output_ids[-1] has no KV yet; under EAGLE it serves as the bigram lookahead.
        prefill_offloaded_len = self._prefill_offloaded_len(req)
        state = self.offloaded_state.get(req)
        inc_len = state.inc_len if state is not None else 0
        valid_seq_len = len(req.origin_input_ids) + len(output_ids) - 1
        if req.finished() and get_serving().strip_thinking_cache:
            owned_kv_len_fn = getattr(req, "owned_kv_len", None)
            if callable(owned_kv_len_fn):
                owned_len = owned_kv_len_fn()
                if isinstance(owned_len, int):
                    valid_seq_len = min(valid_seq_len, owned_len)
        incremental_total = valid_seq_len - prefill_offloaded_len
        incremental_new = incremental_total - inc_len
        align = self.page_size if req.finished() else self.offload_stride
        incremental_aligned_len = incremental_new // align * align

        if incremental_aligned_len <= 0:
            return False

        # Avoid per-step GPU->int64 casts and log storms when host memory is full.
        available_fn = getattr(self.decode_host_mem_pool, "available_size", None)
        if callable(available_fn):
            avail = available_fn()
            if isinstance(avail, int) and avail < incremental_aligned_len:
                logger.debug(
                    f"Deferring decode offload for request {req.rid}: "
                    f"need {incremental_aligned_len} host tokens, {avail} available"
                )
                return False

        lookahead = int(self.is_eagle)
        if state is None:
            prefill_hashes = (
                self._compute_prefix_hash(
                    req, req.origin_input_ids[: prefill_offloaded_len + lookahead]
                )
                if prefill_offloaded_len > 0
                else []
            )
            last_prefill_hash = prefill_hashes[-1] if prefill_hashes else None
            state = OffloadedState(last_hash=last_prefill_hash)
            self.offloaded_state[req] = state

        # Extract only the newly available chunk without copying the full prompt.
        start = prefill_offloaded_len + state.inc_len
        end = start + incremental_aligned_len
        incremental_tokens = self._slice_token_span(
            req.origin_input_ids, output_ids, start, end + lookahead
        )
        incremental_indices = token_indices[start:end].to(torch.int64)
        device_indices, pool_transfers = self._resolve_offload_transfers(
            incremental_indices
        )

        # Prefill-aligned GPU slots are freed at request finish in
        # _release_finished_req, NOT here. The decoding request
        # continues to attend to those slots via req_to_token; freeing
        # them mid-decode races with concurrent admission, which can
        # reuse the slots and produce cross-pollinated KV reads.

        # Asynchronously offload incremental KV cache from device to host
        self.request_counter += 1
        ack_id = self.request_counter
        host_indices = self.cache_controller.write(
            device_indices=device_indices,
            node_id=ack_id,
            extra_pools=pool_transfers,
            **({} if flush else {"flush": False}),
        )
        if host_indices is None:
            logger.error(f"Not enough host memory for request {req.rid}")
            return False

        self._mark_offload_started(req)
        self.ongoing_offload[ack_id] = (
            req,
            host_indices,
            incremental_tokens,
            time.time(),
            pool_transfers,
        )
        state.inc_len += incremental_aligned_len
        return True

    def flush_offloads(self) -> None:
        """Submit queued decode offloads from this step together as one D2H batch."""
        if self.cache_controller is not None:
            self.cache_controller.start_writing()

    def check_offload_progress(self, *, blocking: bool = False):
        """Check the progress of offload from device to host and backup from host to storage."""
        cc = self.cache_controller

        if blocking:
            n_write_local = len(cc.ack_write_queue)
        else:
            n_write_local = 0
            for ack in cc.ack_write_queue:
                query = getattr(ack.finish_event, "query", None)
                if query is not None and not query():
                    break
                n_write_local += 1
        n_backup_local = cc.ack_backup_queue.qsize()

        if self.tp_world_size == 1:
            if n_write_local == 0 and n_backup_local == 0:
                return
            n_write, n_backup = n_write_local, n_backup_local
        else:
            qsizes = torch.tensor(
                [n_write_local, n_backup_local],
                dtype=torch.int,
            )
            torch.distributed.all_reduce(
                qsizes, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
            )
            n_write, n_backup = map(int, qsizes.tolist())

        self._check_offload_progress(n_write)
        self._check_backup_progress(n_backup)

    def drain_before_retraction(self):
        """Drain offloads, then refuse retraction on every rank if any rank still tracks a D2H copy."""
        self.flush_offloads()
        self.check_offload_progress(blocking=True)
        cc = self.cache_controller
        # Retraction frees the device KV these copies read. Storage backups read only
        # host memory, so they do not count.
        pending = torch.tensor(
            [bool(cc.ack_write_queue or self.ongoing_offload or self.offload_inflight)],
            dtype=torch.int,
        )
        if self.tp_world_size > 1:
            torch.distributed.all_reduce(
                pending, op=torch.distributed.ReduceOp.MAX, group=self.tp_group
            )
        if pending.item():
            raise RuntimeError(
                "Decode KV offload copies are still pending on some rank; "
                f"refusing to retract (local: {len(cc.ack_write_queue)} acks, "
                f"{len(self.ongoing_offload)} copies, "
                f"{len(self.offload_inflight)} requests)."
            )

    def _check_offload_progress(self, finish_count):
        """Check the progress of offload from device to host."""
        while finish_count > 0:
            ack = self.cache_controller.ack_write_queue.pop(0)
            ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                (
                    req,
                    host_indices,
                    incremental_tokens,
                    start_time,
                    pool_transfers,
                ) = self.ongoing_offload.pop(ack_id)

                self._mark_offload_finished(req)
                prior_hash = (
                    self.offloaded_state[req].last_hash
                    if req in self.offloaded_state
                    else None
                )
                last_hash = self._trigger_backup(
                    req,
                    host_indices,
                    incremental_tokens,
                    start_time,
                    prior_hash,
                    pool_transfers,
                )
                if req in self.offloaded_state:
                    self.offloaded_state[req].last_hash = last_hash

                if req in self.offloading_reqs and not self._has_inflight_offload(req):
                    self._release_finished_req(req)
            finish_count -= 1

    def _release_finished_req(self, req: Req):
        # Only at finish: a mid-decode free races with admission over live slots.
        # No checkpoint: the offloaded host copy keeps this KV, not the tree.
        self.request_retirer.release(req, checkpoint=False)
        self.offloaded_state.pop(req, None)

    def _check_backup_progress(self, finish_count):
        """Check the progress of backup from host to storage."""
        for _ in range(finish_count):
            storage_operation = self.cache_controller.ack_backup_queue.get()
            ack_id = storage_operation.id
            req_id, host_indices, start_time, pool_transfers = self.ongoing_backup.pop(
                ack_id
            )

            # Release host memory
            for transfer in pool_transfers:
                self.decode_host_mem_pool.get_pool(transfer.name).free(
                    transfer.host_indices
                )
            self.decode_host_mem_pool.free(host_indices)

            logger.debug(
                f"Finished backup request {req_id}, free host memory, len:{len(host_indices)}, cost time:{time.time() - start_time:.2f} seconds."
            )

    def _trigger_backup(
        self,
        req,
        host_indices,
        incremental_tokens,
        start_time,
        prior_hash,
        pool_transfers=(),
    ):
        """Trigger async backup from host to storage."""
        page_hashes = self._compute_prefix_hash(req, incremental_tokens, prior_hash)
        for transfer in pool_transfers:
            page_count = transfer.device_indices.numel() // self.page_size
            transfer.keys = page_hashes[-page_count:]
        ack_id = self.cache_controller.write_storage(
            host_indices,
            incremental_tokens,
            hash_value=page_hashes,
            **({"extra_pools": pool_transfers} if pool_transfers else {}),
        )
        self.ongoing_backup[ack_id] = (
            req.rid,
            host_indices,
            start_time,
            pool_transfers,
        )
        return page_hashes[-1] if len(page_hashes) > 0 else prior_hash

    def _compute_prefix_hash(self, req: Req, tokens, prior_hash=None):
        """Match prefill storage hashes."""
        key = RadixKey(
            tokens,
            req.extra_key,
            is_bigram=self.is_eagle,
            cache_salt=req.cache_salt,
        )
        return get_storage_hash_str(key, prior_hash, page_size=self.page_size)

    def finalize_release_on_finish(self, req: Req):
        if self._has_inflight_offload(req):
            move([req], self.offloading_reqs)
            return
        self._release_finished_req(req)
