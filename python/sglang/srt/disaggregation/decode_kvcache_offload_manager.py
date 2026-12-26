from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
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
from sglang.srt.mem_cache.hicache_auto_size import auto_size_hicache
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _build_cache_controller,
    build_host_pool_group,
    build_kv_host_pool,
    build_unified_host_stack,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.storage import KVStorage
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.utils import storage_namespace_seed
from sglang.srt.runtime_context import (
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
)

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

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tp_group: torch.distributed.ProcessGroup,
        tree_cache: BasePrefixCache,
        request_retirer: RequestRetirer,
        mtp_draft_device_pools: tuple = (),
    ) -> None:
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = (
            self.token_to_kv_pool_allocator.page_size
            if get_parallel().dcp_enabled
            else get_schedule().page_size
        )
        self.request_counter = 0
        self._deferred_offloads: Optional[list[tuple[Req, int]]] = None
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
        storage = getattr(self.token_to_kv_pool_allocator, "storage", None)
        is_unified_storage = isinstance(storage, KVStorage)
        # A unified pool's window sub-pool: its pages are bound per virtual page.
        self._unified_window = (
            self.token_to_kv_pool_allocator.hands_out_virtual_ids
            and router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        )
        self._sidecars: tuple[SidecarPoolSpec, ...] = ()
        if (
            is_unified_storage and any(s.holds_state for s in storage.sub_pools())
        ) or getattr(self.req_to_token_pool, "holds_state_slots", False) is True:
            raise ValueError("Unsupported KV cache type for decode offload")
        if not (is_unified_storage or self._unified_window) and not isinstance(
            self.kv_cache, (MHATokenToKVPool, MLATokenToKVPool)
        ):
            raise ValueError("Unsupported KV cache type for decode offload")

        params = CacheInitParams(
            disable=False,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            page_size=self.page_size,
            tp_cache_group=tp_group,
            mtp_draft_device_pools=mtp_draft_device_pools,
        )
        enable_storage_metrics = get_observability().enable_metrics
        # Sample host memory behind the shared world barrier before any rank
        # pins pages so multi-rank DPA/TP decode engines neither race preflight
        # nor over-commit container RAM when --hicache-size is left unset.
        with auto_size_hicache(params, None, enabled=True):
            if is_unified_storage or self._unified_window:
                stack = build_unified_host_stack(
                    storage=storage,
                    params=params,
                    cache=None,
                    load_cache_event=threading.Event(),
                    storage_backend=get_memory().hicache_storage_backend,
                    model_name=get_serving().served_model_name,
                    storage_backend_extra_config=hicache_storage_backend_extra_config,
                    enable_storage_metrics=enable_storage_metrics,
                )
                self.decode_host_mem_pool = stack.host_pool_group
                self.cache_controller = stack.cache_controller
                self._sidecars = tuple(getattr(stack, "sidecars", ()))
            else:
                config = prepare_host_pool_config(
                    root=self.kv_cache,
                    full_layer_mapping={i: i for i in range(self.kv_cache.layer_num)},
                    transfer_layer_id_max=self.kv_cache.layer_num,
                    transfer_page_size=self.page_size,
                    packed_draft_device_pools=mtp_draft_device_pools,
                )
                if config.sidecars or config.packed_draft_device_pools:
                    self.decode_host_mem_pool = build_host_pool_group(config=config)
                    self.cache_controller = _build_cache_controller(
                        params=params,
                        host_pool_group=self.decode_host_mem_pool,
                        transfer_layer_id_max=self.kv_cache.layer_num,
                        load_cache_event=threading.Event(),
                        storage_backend=get_memory().hicache_storage_backend,
                        prefetch_threshold=256,
                        model_name=get_serving().served_model_name,
                        storage_backend_extra_config=hicache_storage_backend_extra_config,
                        enable_storage_metrics=enable_storage_metrics,
                    )
                    self._sidecars = tuple(c.sidecar_spec() for c in config.sidecars)
                else:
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
                        enable_storage_metrics=enable_storage_metrics,
                    )

        self.ongoing_offload = {}
        self.ongoing_backup = {}
        self.backup_failed_pages = 0
        # Keyed by Req identity (rids can be reused while a D2H copy is still
        # in flight); weak keys so a dropped Req is never pinned here.
        self.offloaded_state: WeakKeyDict[Req, OffloadedState] = WeakKeyDict()
        self.offload_inflight: WeakKeyDict[Req, int] = WeakKeyDict()
        # Finished requests whose release waits for their offloads in flight.
        self.offloading_reqs = IndexedReqList(ListKind.PD_OFFLOADING)
        logger.info("Enable offload kv cache for decode side")

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {ListKind.PD_OFFLOADING: self.offloading_reqs}

    def has_pending_work(self) -> bool:
        """Whether any D2H offload or L3 storage backup work is still pending."""
        cc = getattr(self, "cache_controller", None)
        return bool(
            self.ongoing_offload
            or self.ongoing_backup
            or (
                cc is not None
                and (
                    bool(getattr(cc, "write_queue", ()))
                    or bool(getattr(cc, "ack_write_queue", ()))
                    or (
                        getattr(cc, "ack_backup_queue", None) is not None
                        and cc.ack_backup_queue.qsize() > 0
                    )
                )
            )
        )

    def release_host_resources(self) -> None:
        if getattr(self, "cache_controller", None) is not None:
            detach = getattr(self.cache_controller, "detach_storage_backend", None)
            if callable(detach):
                detach()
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
        return len(req.origin_input_ids) // self.page_size * self.page_size

    def _resolve_offload_transfers(
        self, virtual_indices: torch.Tensor
    ) -> tuple[torch.Tensor, list[PoolTransfer]]:
        full_indices = virtual_indices
        transfers: list[PoolTransfer] = [
            PoolTransfer(
                name=spec.pool_name,
                hit_policy=spec.hit_policy,
                indices_from_pool=spec.indices_from_pool,
            )
            for spec in getattr(self, "_sidecars", ())
        ]
        if not self._unified_window:
            return full_indices, transfers

        window = self.kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
        swa_indices = self.token_to_kv_pool_allocator.id_spaces()[window].ids(
            virtual_indices
        )
        # Page-aligned chunks have whole-page bindings; zero denotes the sink page.
        # Window rows go by the owner's ids; the copy translates them.
        live_indices = virtual_indices[swa_indices > 0].to(torch.int64)
        if live_indices.numel() > 0:
            storage = getattr(self.token_to_kv_pool_allocator, "storage", None)
            host_pool_fn = getattr(storage, "host_pool", None)
            window_pool_name = (
                host_pool_fn(window) if callable(host_pool_fn) else PoolName.SWA
            )
            transfers.append(
                PoolTransfer(
                    name=window_pool_name,
                    device_indices=live_indices,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            )
        return full_indices, transfers

    def offload_incremental(self, req: Req) -> None:
        if self._deferred_offloads is None:
            self.offload_kv_cache(req)
        else:
            self._deferred_offloads.append((req, len(req.output_ids)))

    @contextmanager
    def defer_incremental_offloads(self, running_reqs: ReqList):
        """Defer incremental writes until retraction has selected survivors."""
        assert self._deferred_offloads is None
        self._deferred_offloads = pending = []
        try:
            yield
        finally:
            self._deferred_offloads = None

        for req, output_len in pending:
            if req in running_reqs:
                assert len(req.output_ids) == output_len
                self.offload_kv_cache(req)

    def offload_kv_cache(self, req) -> bool:
        """Offload incremental KV cache for decode side."""

        if self.cache_controller is None or self.decode_host_mem_pool is None:
            return False

        if req.kv.req_pool_idx == -1 or len(req.output_ids) == 0:
            return False

        token_indices = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        if token_indices.dim() == 0 or token_indices.numel() == 0:
            return False

        # Prefill side offloads page-aligned origin_input_ids, decode side offloads the incremental part
        all_tokens = req.origin_input_ids + req.output_ids[:-1]
        prefill_offloaded_len = self._prefill_offloaded_len(req)
        state = self.offloaded_state.get(req)
        if state is None:
            prefill_hashes = self._compute_prefix_hash(
                req, req.origin_input_ids[:prefill_offloaded_len]
            )
            last_prefill_hash = (
                prefill_hashes[-1] if prefill_offloaded_len > 0 else None
            )
            state = OffloadedState(last_hash=last_prefill_hash)
            self.offloaded_state[req] = state
        incremental_total = len(all_tokens) - prefill_offloaded_len
        incremental_new = incremental_total - state.inc_len
        incremental_aligned_len = (
            incremental_new // self.offload_stride * self.offload_stride
        )

        if incremental_aligned_len == 0:
            return False

        # Extract incremental tokens and indices for the newly available chunk
        start = prefill_offloaded_len + state.inc_len
        end = start + incremental_aligned_len
        incremental_tokens = all_tokens[start:end]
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

    def check_offload_progress(self):
        """Check the progress of offload from device to host and backup from host to storage."""
        cc = self.cache_controller

        qsizes = torch.tensor(
            [
                len(cc.ack_write_queue),
                cc.ack_backup_queue.qsize(),
            ],
            dtype=torch.int,
        )
        if self.tp_world_size > 1:
            torch.distributed.all_reduce(
                qsizes, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
            )

        n_write, n_backup = map(int, qsizes.tolist())
        self._check_offload_progress(n_write)
        self._check_backup_progress(n_backup)

    def drain_before_retraction(self):
        """Drain offloads, then refuse retraction on every rank if any rank still tracks a D2H copy."""
        self.check_offload_progress()
        self.require_no_pending_offload()

    def require_no_pending_offload(self):
        """Refuse retraction on every rank if any device copy is pending."""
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

            expected_tokens = len(host_indices) if host_indices is not None else 0
            completed_tokens = getattr(
                storage_operation, "completed_tokens", expected_tokens
            )
            if completed_tokens < expected_tokens:
                failed_pages = (expected_tokens - completed_tokens) // self.page_size
                self.backup_failed_pages = (
                    getattr(self, "backup_failed_pages", 0) + failed_pages
                )
                logger.warning(
                    "Decode KV offload backup incomplete for req %s: "
                    "completed_tokens=%d < expected_tokens=%d (failed_pages=%d)",
                    req_id,
                    completed_tokens,
                    expected_tokens,
                    failed_pages,
                )

            # Release host memory (KV-derived sidecars share the anchor's host slots)
            for transfer in pool_transfers:
                if (
                    transfer.indices_from_pool is None
                    and transfer.host_indices is not None
                ):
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
            if transfer.indices_from_pool == PoolName.KV:
                transfer.keys = page_hashes
            elif transfer.device_indices is not None:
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

    def _compute_prefix_hash(self, req: Req, tokens, prior_hash=""):
        """Match prefill storage hashes."""
        page_hashes = []
        last_hash = prior_hash or storage_namespace_seed(req.extra_key, req.cache_salt)
        for offset in range(0, len(tokens), self.page_size):
            page_tokens = tokens[offset : offset + self.page_size]
            last_hash = self.cache_controller.get_hash_str(page_tokens, last_hash)
            page_hashes.append(last_hash)
        return page_hashes

    def finalize_release_on_finish(self, req: Req):
        if self._has_inflight_offload(req):
            move([req], self.offloading_reqs)
            return
        self._release_finished_req(req)
