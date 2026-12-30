import time
from queue import Empty, Queue
from typing import Optional

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.parallel import (
    is_pp_rank_zero,
    iter_folded_parallel_layouts,
)
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager

_STORAGE_WORKER_METHODS = (
    "prefetch_thread_func",
    "prefetch_io_aux_func",
    "prefetch_sync_thread_func",
    "backup_thread_func",
)


def _park_storage_worker(self, *args, **kwargs) -> None:
    # Keep started storage workers parked until shutdown so SGLang's worker
    # liveness check passes while scheduler hooks run transfers deterministically.
    self.storage_stop_event.wait()


def _ensure_handoff_prefetch_buffer(controller) -> None:
    # Older SGLang releases created prefetch_buffer inside the parked IO worker;
    # initialize it whenever prefetch_hit_queue is active and prefetch_buffer is unset.
    if (
        getattr(controller, "prefetch_hit_queue", None) is not None
        and getattr(controller, "prefetch_buffer", None) is None
    ):
        controller.prefetch_buffer = Queue()


def _reset_sim_prefetch_state(controller) -> None:
    controller.sim_prefetch_buffer = Queue()
    controller.chunked_prefetch_operation = None
    controller.sim_last_prefetch_wall_ts = None
    controller.sim_last_prefetch_offline_clock = None


def _drain_stop_sentinels(controller) -> None:
    for name in (
        "prefetch_queue",
        "backup_queue",
        "prefetch_buffer",
        "prefetch_sync_queue",
    ):
        q = getattr(controller, name, None)
        if q is not None and hasattr(q, "mutex") and hasattr(q, "queue"):
            with q.mutex:
                q.queue = type(q.queue)(item for item in q.queue if item is not None)


def _record_req_storage_stat(operator, field_name: str, value: int) -> None:
    if not is_pp_rank_zero():
        return
    rid = getattr(operator, "request_id", None)
    if rid and rid != "__storage_hit_query__":
        setattr(request_stats_manager.get_req_stats(rid), field_name, value)


def _uses_multi_rank_prefetch_sync(controller, operation) -> bool:
    return (
        controller is not None
        and not getattr(operation, "is_pp_broadcast", False)
        and getattr(controller, "ack_prefetch_queue", None) is not None
        and getattr(controller, "prefetch_hit_queue", None) is not None
        and bool(getattr(controller, "prefetch_completion_sync_groups", None))
    )


def resolve_multi_rank_prefetch_tokens(controller, operation) -> Optional[int]:
    if not _uses_multi_rank_prefetch_sync(controller, operation):
        return None
    page_size = controller.page_size
    chunked = controller.chunked_prefetch_operation
    if chunked is not None and chunked["operation"] is operation:
        return int(chunked["progress_tokens"]) // page_size * page_size
    for ack in list(controller.ack_prefetch_queue.queue):
        if ack is not None and ack.operation is operation:
            return int(ack.completed_tokens or 0) // page_size * page_size
    for q in (controller.sim_prefetch_buffer, controller.prefetch_buffer):
        if q is not None and operation in list(q.queue):
            return 0
    return int(operation.completed_tokens) // page_size * page_size


def _operation_bytes_per_token(controller, operation, storage_hit_count: int) -> float:
    host_pool = controller.mem_pool_host
    bytes_per_token = float(getattr(host_pool, "size_per_token", 0) or 0)
    pool_transfers = getattr(operation, "pool_transfers", None)
    entry_map = getattr(host_pool, "entry_map", None)
    if not pool_transfers or not entry_map or storage_hit_count <= 0:
        return bytes_per_token
    from sglang.srt.mem_cache.hicache_storage import PoolName

    extra_bytes = 0.0
    for transfer in pool_transfers:
        if (
            transfer.name == PoolName.KV
            or transfer.indices_from_pool == PoolName.KV
            or transfer.host_indices is None
            or len(transfer.host_indices) == 0
        ):
            continue
        entry = entry_map.get(transfer.name)
        if entry is None:
            continue
        side_pool = entry.host_pool
        unit_bytes = getattr(side_pool, "size_per_token", None)
        if not unit_bytes and hasattr(side_pool, "get_size_per_token"):
            unit_bytes = side_pool.get_size_per_token()
        if unit_bytes:
            extra_bytes += float(len(transfer.host_indices)) * float(unit_bytes)
    return bytes_per_token + extra_bytes / float(storage_hit_count)


def _intra_stage_hits_sync_groups(controller) -> list:
    raw = getattr(controller, "prefetch_hits_sync_groups", None)
    pp_group = getattr(controller, "pp_group", None)
    if raw is not None and pp_group is None:
        return raw
    cached = getattr(controller, "_sim_intra_hits_sync_cache", None)
    if cached is not None and cached[0] is raw and cached[1] is pp_group:
        return cached[2]
    groups = list(raw or ())
    if groups and pp_group is not None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            pg = getattr(pp_group, "cpu_group", pp_group)
            if pg is not None and dist.get_world_size(pg) > 1:
                pp_ranks = tuple(dist.get_process_group_ranks(pg))
                groups = [
                    g
                    for g in groups
                    if tuple(dist.get_process_group_ranks(g)) != pp_ranks
                ]
    controller._sim_intra_hits_sync_cache = (raw, pp_group, groups)
    return groups


def _wrap_storage_hit_query(original_fn):
    def wrapped_storage_hit_query(self, operator):
        result = original_fn(self, operator)
        _record_req_storage_stat(operator, "recv_storage_hit_len", result[1])
        return result

    return wrapped_storage_hit_query


def _complete_sidecar_prefetch(
    controller,
    operation,
    completed_tokens: Optional[int] = None,
    *,
    mutate_operation: bool = True,
) -> Optional[dict[str, int]]:
    pool_transfers = getattr(operation, "pool_transfers", None)
    if not pool_transfers:
        return None
    from sglang.srt.mem_cache.hicache_storage import PoolName, count_pool_hits

    tokens = (
        operation.completed_tokens if completed_tokens is None else completed_tokens
    )
    kv_completed_pages = int(tokens) // controller.page_size
    transfers_nonkv = [t for t in pool_transfers if t.indices_from_pool != PoolName.KV]
    full_kv = kv_completed_pages == len(operation.hash_value)
    pool_hits: Optional[dict[str, int]] = {} if full_kv else None
    if transfers_nonkv and full_kv:
        sidecar_hashes = operation.sidecar_hash_values or operation.hash_value
        sidecar_hit_pages = (
            operation.sidecar_hit_pages
            if operation.sidecar_hash_values is not None
            else kv_completed_pages
        )
        controller._sync_trailing_keys(
            transfers_nonkv, sidecar_hashes, sidecar_hit_pages
        )
        controller._resolve_sidecar_nonkv_derived_pool_transfers(operation)
        results = controller.storage_backend.batch_get_v2(transfers_nonkv)
        pool_hits = count_pool_hits(results)
        if mutate_operation:
            operation.pool_storage_result.update_extra_pool_hit_pages(pool_hits)
    if mutate_operation and full_kv:
        operation.pool_transfers_done = True
    return pool_hits


def _release_untransferred_prefetch(controller, operation, start_token: int) -> None:
    extra_pools = (
        getattr(operation, "pool_transfers", None)
        if not getattr(operation, "pool_transfers_done", True)
        else None
    )
    if extra_pools:
        controller.append_host_mem_release(
            operation.host_indices[start_token:], extra_pools
        )
    else:
        controller.append_host_mem_release(operation.host_indices[start_token:])


def _publish_prefetch_completion(
    controller,
    operation,
    completed_tokens: int,
    pool_hits: Optional[dict[str, int]] = None,
) -> None:
    if getattr(operation, "is_pp_broadcast", False):
        lock = getattr(controller, "pp_prefetch_state_lock", None)
        states = getattr(controller, "pp_prefetch_states", None)
        if lock is not None and states is not None:
            with lock:
                state = states.get(operation.request_id)
                if state is not None:
                    operation.hash_value = operation.hash_value[
                        : completed_tokens // controller.page_size
                    ]
                    operation.completed_tokens = completed_tokens
                    operation.storage_hit_count = completed_tokens
                    state.ready_event.set()
                    if state.release_requested:
                        controller._free_pp_prefetch_state(state)
                        states.pop(operation.request_id, None)
        return

    ack_queue = getattr(controller, "ack_prefetch_queue", None)
    hit_queue = getattr(controller, "prefetch_hit_queue", None)
    multi_rank_sync = bool(getattr(controller, "prefetch_completion_sync_groups", None))
    if ack_queue is not None and hit_queue is not None:
        from sglang.srt.managers.cache_controller import PrefetchAck

        if not multi_rank_sync:
            if not operation._terminated_flag:
                operation.mark_terminate()
            _release_untransferred_prefetch(controller, operation, completed_tokens)
            operation.ack_releases_incomplete_host_indices = False
        ack_queue.put(
            PrefetchAck(
                rid=operation.request_id,
                operation=operation,
                completed_tokens=completed_tokens,
                pool_hits=pool_hits,
                completed_req=True,
            )
        )
        return

    if not operation._terminated_flag:
        operation.mark_terminate()
    _release_untransferred_prefetch(controller, operation, completed_tokens)


class C_HiCacheController(BaseHook):
    HOOK_CLASS_NAME = "HiCacheController"
    HOOK_MODULE_NAME = "sglang.srt.managers.cache_controller"
    REQUIRED = False

    DISK_READ_BANDWIDTH_BYTES: Optional[float] = None
    DISK_WRITE_BANDWIDTH_BYTES: Optional[float] = None

    @staticmethod
    def calc_prefetch_pages(
        required_pages: int, page_size_byte: float, max_dur: float, bandwidth: float
    ) -> tuple[float, float]:
        if page_size_byte <= 0:
            return required_pages, 0.0
        _prefetch_dur = required_pages * page_size_byte / bandwidth
        if _prefetch_dur > max_dur:
            _completed_pages = max(max_dur * bandwidth / page_size_byte, 1)
            return _completed_pages, max_dur
        else:
            return required_pages, _prefetch_dur

    @classmethod
    def hook(cls, target):

        original_terminate_prefetch = target.terminate_prefetch
        original_storage_hit_query = target._storage_hit_query
        original_init = target.__init__
        original_reset = getattr(target, "reset", None)
        original_stop_storage_threads = getattr(target, "_stop_storage_threads", None)
        original_start_storage_threads = getattr(target, "_start_storage_threads", None)
        original_append_host_mem_release = target.append_host_mem_release
        original_start_loading = getattr(target, "start_loading", None)
        original_generate_storage_config = getattr(
            target, "_generate_storage_config", None
        )
        original_get_attn_cp_rank_and_size = getattr(
            target, "get_attn_cp_rank_and_size", None
        )

        def wrapped_init(self, *args, **kwargs):
            _reset_sim_prefetch_state(self)
            result = original_init(self, *args, **kwargs)
            _ensure_handoff_prefetch_buffer(self)
            return result

        def wrapped_reset(self, *args, **kwargs):
            result = original_reset(self, *args, **kwargs)
            _reset_sim_prefetch_state(self)
            return result

        def wrapped_stop_storage_threads(self, *args, **kwargs):
            result = original_stop_storage_threads(self, *args, **kwargs)
            _drain_stop_sentinels(self)
            _reset_sim_prefetch_state(self)
            return result

        def wrapped_start_storage_threads(self, *args, **kwargs):
            result = original_start_storage_threads(self, *args, **kwargs)
            _ensure_handoff_prefetch_buffer(self)
            return result

        def wrapped_append_host_mem_release(self, host_indices, *args, **kwargs):
            # A terminated prefetch may not have allocated host memory yet.
            if host_indices is None and not args and not kwargs:
                return
            return original_append_host_mem_release(self, host_indices, *args, **kwargs)

        def handle_backup_operation(self):
            if not self.enable_storage:
                return
            while True:
                try:
                    operation = self.backup_queue.get(block=False)
                    if operation is None:
                        continue

                    if not self.backup_skip or getattr(
                        operation, "pool_transfers", None
                    ):
                        self._page_backup_or_log(operation)
                    self.ack_backup_queue.put(operation)

                except Empty:
                    return

        def _has_inflight_prefetch(self) -> bool:
            hit_queue = getattr(self, "prefetch_hit_queue", None)
            prefetch_buf = getattr(self, "prefetch_buffer", None)
            return (
                not self.prefetch_queue.empty()
                or self.chunked_prefetch_operation is not None
                or (hit_queue is not None and not hit_queue.empty())
                or (prefetch_buf is not None and not prefetch_buf.empty())
                or not self.sim_prefetch_buffer.empty()
            )

        def handle_prefetch_operation(self):
            if not self.enable_storage:
                return
            if not _has_inflight_prefetch(self):
                self.sim_last_prefetch_wall_ts = None
                self.sim_last_prefetch_offline_clock = None
                return

            disk_read_bw = (
                C_HiCacheController.DISK_READ_BANDWIDTH_BYTES
                if C_HiCacheController.DISK_READ_BANDWIDTH_BYTES is not None
                else ConfigManager.get_platform_config().disk_read_bandwidth
            )
            if disk_read_bw is None or disk_read_bw <= 0:
                raise ValueError(
                    "platform.disk_read_bandwidth_gb must be set to a positive number "
                    "when HiCache L3 storage is enabled"
                )

            if not is_pp_rank_zero():
                # PP0 paces both wall-clock and virtual-clock prefetches and
                # gates multi-stage readiness / ACK drains.
                remain_dur = float("inf")
            elif Envs.simulation_mode() == "BLOCKING":
                now_wall = time.monotonic()
                prev_wall = self.sim_last_prefetch_wall_ts
                remain_dur = (
                    0.0 if prev_wall is None else max(0.0, now_wall - prev_wall)
                )
                self.sim_last_prefetch_wall_ts = now_wall
            else:
                now_clock = StateManager.get_global_clock()
                prev_clock = self.sim_last_prefetch_offline_clock
                remain_dur = (
                    0.0
                    if prev_clock is None or now_clock < prev_clock
                    else now_clock - prev_clock
                )
                self.sim_last_prefetch_offline_clock = now_clock

            # Process all operations in the prefetch_queue: place those meeting
            # the prefetch criteria into the sim_prefetch_buffer, and release the
            # remaining operations along with any excess memory they have allocated.
            while not self.prefetch_queue.empty():
                try:
                    operation = self.prefetch_queue.get(block=False)
                    if operation is None:
                        continue

                    if getattr(self, "prefetch_hit_queue", None) is not None:
                        if operation._terminated_flag:
                            hash_value, storage_hit_count = [], 0
                        else:
                            hash_value, storage_hit_count = self._storage_hit_query(
                                operation
                            )
                        sync_fn = getattr(self, "_sync_prefetch_hit_query", None)
                        if sync_fn is not None:
                            saved_groups = getattr(
                                self, "prefetch_hits_sync_groups", None
                            )
                            self.prefetch_hits_sync_groups = (
                                _intra_stage_hits_sync_groups(self)
                            )
                            try:
                                storage_hit_count = sync_fn(
                                    operation, storage_hit_count
                                )
                            finally:
                                self.prefetch_hits_sync_groups = saved_groups
                        operation.hash_value = hash_value[
                            : (storage_hit_count // self.page_size)
                        ]
                        operation.storage_hit_count = storage_hit_count
                        self.prefetch_hit_queue.put(operation)
                        continue

                    # Ignore terminated operation
                    if operation._terminated_flag:
                        if hasattr(self, "prefetch_revoke_queue"):
                            self.prefetch_revoke_queue.put(operation.request_id)
                        else:
                            self.append_host_mem_release(operation.host_indices)
                        continue

                    hash_value, storage_hit_count = self._storage_hit_query(operation)
                    # not to prefetch if not enough benefits
                    if (
                        self.prefetch_threshold is not None
                        and storage_hit_count < self.prefetch_threshold
                    ):
                        if hasattr(self, "prefetch_revoke_queue"):
                            self.prefetch_revoke_queue.put(operation.request_id)
                            continue
                        operation.mark_terminate()
                        self.append_host_mem_release(operation.host_indices)
                        continue
                    else:
                        operation.hash_value = hash_value[
                            : (storage_hit_count // self.page_size)
                        ]
                        storage_hit_count = (
                            storage_hit_count // self.page_size * self.page_size
                        )
                        # free the pre-allocated memory for pages that are not hit
                        self.append_host_mem_release(
                            operation.host_indices[storage_hit_count:]
                        )
                        operation.host_indices = operation.host_indices[
                            :storage_hit_count
                        ]
                        self.sim_prefetch_buffer.put(operation)
                except Empty:
                    break

            # Feed operations whose host pages were allocated by the scheduler
            # into the virtual-time transfer loop.
            prefetch_buf = getattr(self, "prefetch_buffer", None)
            if prefetch_buf is not None:
                while not prefetch_buf.empty():
                    try:
                        operation = prefetch_buf.get(block=False)
                        if operation is not None:
                            self.sim_prefetch_buffer.put(operation)
                    except Empty:
                        break

            def _retire_terminated_head() -> bool:
                if self.chunked_prefetch_operation is not None:
                    op = self.chunked_prefetch_operation["operation"]
                    if not op._terminated_flag:
                        return False
                    multi_sync = _uses_multi_rank_prefetch_sync(self, op)
                    done_tokens = (
                        int(
                            self.chunked_prefetch_operation["progress_tokens"]
                            if multi_sync
                            else op.completed_tokens
                        )
                        // self.page_size
                        * self.page_size
                    )
                    self.chunked_prefetch_operation = None
                    _publish_prefetch_completion(self, op, done_tokens)
                    return True
                if (
                    not self.sim_prefetch_buffer.empty()
                    and self.sim_prefetch_buffer.queue[0] is not None
                    and self.sim_prefetch_buffer.queue[0]._terminated_flag
                ):
                    op = self.sim_prefetch_buffer.get(block=False)
                    multi_sync = _uses_multi_rank_prefetch_sync(self, op)
                    done_tokens = (
                        0
                        if multi_sync
                        else int(op.completed_tokens) // self.page_size * self.page_size
                    )
                    _publish_prefetch_completion(self, op, done_tokens)
                    return True
                return False

            while _retire_terminated_head():
                pass

            # Advance in-flight chunked and queued prefetch transfers against remain_dur.
            while remain_dur > 0:
                if _retire_terminated_head():
                    continue
                if self.chunked_prefetch_operation is not None:
                    operation = self.chunked_prefetch_operation["operation"]
                    storage_hit_count = self.chunked_prefetch_operation[
                        "storage_hit_count"
                    ]
                    progress_tokens = self.chunked_prefetch_operation["progress_tokens"]
                else:
                    try:
                        operation = self.sim_prefetch_buffer.get(block=False)
                    except Empty:
                        break
                    if operation is None:
                        break
                    storage_hit_count = len(operation.host_indices) or int(
                        getattr(operation, "storage_hit_count", 0) or 0
                    )
                    progress_tokens = 0.0

                multi_rank_sync = _uses_multi_rank_prefetch_sync(self, operation)
                delta_tokens, prefetch_dur = C_HiCacheController.calc_prefetch_pages(
                    storage_hit_count - progress_tokens,
                    _operation_bytes_per_token(self, operation, storage_hit_count),
                    remain_dur,
                    disk_read_bw,
                )
                if progress_tokens + delta_tokens < storage_hit_count:
                    progress_tokens += delta_tokens
                    if not multi_rank_sync:
                        operation.completed_tokens = (
                            int(progress_tokens) // self.page_size * self.page_size
                        )
                    self.chunked_prefetch_operation = {
                        "operation": operation,
                        "storage_hit_count": storage_hit_count,
                        "progress_tokens": progress_tokens,
                    }
                    remain_dur = 0
                else:
                    completed_tokens = int(
                        storage_hit_count // self.page_size * self.page_size
                    )
                    if (
                        getattr(operation, "assume_stored", False)
                        and completed_tokens > 0
                    ):
                        target_hashes = operation.hash_value[
                            : completed_tokens // self.page_size
                        ]
                        if hasattr(self.storage_backend, "batch_exists_v2"):
                            hit_pages = self.storage_backend.batch_exists_v2(
                                target_hashes,
                                getattr(operation, "pool_transfers", None),
                            ).kv_hit_pages
                        elif hasattr(self.storage_backend, "batch_exists"):
                            hit_pages = self.storage_backend.batch_exists(target_hashes)
                        else:
                            hit_pages = len(target_hashes)
                        completed_tokens = min(
                            completed_tokens, max(0, int(hit_pages)) * self.page_size
                        )
                    if not multi_rank_sync:
                        operation.completed_tokens = completed_tokens
                    pool_hits = _complete_sidecar_prefetch(
                        self,
                        operation,
                        completed_tokens,
                        mutate_operation=not multi_rank_sync,
                    )
                    _record_req_storage_stat(
                        operation, "final_storage_hit_len", completed_tokens
                    )
                    self.chunked_prefetch_operation = None
                    _publish_prefetch_completion(
                        self, operation, completed_tokens, pool_hits
                    )
                    remain_dur -= prefetch_dur

            if not _has_inflight_prefetch(self):
                self.sim_last_prefetch_wall_ts = None
                self.sim_last_prefetch_offline_clock = None

        def override_generic_page_set(
            self, hash_values, host_indices, extra_info=None
        ) -> bool:
            return self.storage_backend.batch_set(
                hash_values, [None] * len(hash_values), extra_info
            )

        def wrapped_terminate_prefetch(self, operator):
            result = original_terminate_prefetch(self, operator)
            # This value may be a float if prefetch progress is interrupted mid-transfer.
            result = (int(result[0]), result[1])
            _record_req_storage_stat(operator, "final_storage_hit_len", result[0])
            return result

        wrapped_storage_hit_query = _wrap_storage_hit_query(original_storage_hit_query)

        def wrapped_get_attn_cp_rank_and_size(self) -> tuple[int, int]:
            sched_cfg = ConfigManager.get_scheduler_config()
            server_args = None if sched_cfg is None else sched_cfg.server_info
            if getattr(server_args, "_simulator_parallel", None) is not None:
                from sglang.srt.runtime_context import get_parallel

                parallel = get_parallel()
                return int(parallel.attn_cp_rank), int(parallel.attn_cp_size)
            return original_get_attn_cp_rank_and_size(self)

        def wrapped_generate_storage_config(
            self,
            model_name=None,
            storage_backend_extra_config=None,
            **kwargs,
        ):
            sched_cfg = ConfigManager.get_scheduler_config()
            server_args = None if sched_cfg is None else sched_cfg.server_info
            if server_args is None:
                return original_generate_storage_config(
                    self, model_name, storage_backend_extra_config, **kwargs
                )
            lane_configs = []
            for layout_ctx in iter_folded_parallel_layouts(server_args):
                extra_copy = (
                    dict(storage_backend_extra_config)
                    if storage_backend_extra_config is not None
                    else None
                )
                with layout_ctx:
                    lane_configs.append(
                        original_generate_storage_config(
                            self, model_name, extra_copy, **kwargs
                        )
                    )
            primary = lane_configs[0]
            if len(lane_configs) > 1:
                primary._sim_folded_configs = tuple(lane_configs)
            return primary

        target.sim_last_prefetch_wall_ts = None
        target.sim_last_prefetch_offline_clock = None
        target.chunked_prefetch_operation = None
        target.__init__ = wrapped_init
        if original_reset is not None:
            target.reset = wrapped_reset
        if original_stop_storage_threads is not None:
            target._stop_storage_threads = wrapped_stop_storage_threads
        if original_start_storage_threads is not None:
            target._start_storage_threads = wrapped_start_storage_threads
        for method_name in _STORAGE_WORKER_METHODS:
            setattr(target, method_name, _park_storage_worker)
        target.handle_backup_operation = handle_backup_operation
        target.handle_prefetch_operation = handle_prefetch_operation
        target.append_host_mem_release = wrapped_append_host_mem_release
        target._generic_page_set = override_generic_page_set
        target.terminate_prefetch = wrapped_terminate_prefetch
        target.storage_hit_query = wrapped_storage_hit_query
        if hasattr(target, "_storage_hit_query"):
            target._storage_hit_query = wrapped_storage_hit_query
        if original_get_attn_cp_rank_and_size is not None:
            target.get_attn_cp_rank_and_size = wrapped_get_attn_cp_rank_and_size
        if original_generate_storage_config is not None:
            target._generate_storage_config = wrapped_generate_storage_config
        if original_start_loading is not None:

            def wrapped_start_loading(self, *args, **kwargs):
                result = original_start_loading(self, *args, **kwargs)
                if (
                    result != -1
                    and getattr(self, "load_fence_stream", None) is not None
                ):
                    StateManager.mark_hicache_l2_load_fenced()
                return result

            target.start_loading = wrapped_start_loading


class C_HybridCacheController(BaseHook):
    """Adapt UnifiedRadixCache's controller without duplicating legacy logic."""

    HOOK_CLASS_NAME = "HybridCacheController"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        # HybridCacheController inherits the deterministic thread replacements and
        # handle_* methods installed on HiCacheController. Its own initialization
        # creates Unified's control queues after the base initializer returns.
        original_init = target.__init__
        original_is_pp_prefetch_ready = getattr(target, "is_pp_prefetch_ready", None)
        original_take_ready_pp_prefetch = getattr(
            target, "take_ready_pp_prefetch", None
        )

        def _pp_ticket_dispatched(controller, state) -> bool:
            if state is None:
                return False
            if state.consumed or state.ready_event.is_set():
                return True
            op = state.operation
            chunked = controller.chunked_prefetch_operation
            return (
                (chunked is not None and chunked["operation"] is op)
                or (
                    controller.prefetch_buffer is not None
                    and op in list(controller.prefetch_buffer.queue)
                )
                or op in list(controller.sim_prefetch_buffer.queue)
            )

        def wrapped_init(self, *args, **kwargs):
            result = original_init(self, *args, **kwargs)
            _ensure_handoff_prefetch_buffer(self)
            return result

        target.__init__ = wrapped_init
        if original_is_pp_prefetch_ready is not None:

            def wrapped_is_pp_prefetch_ready(self, rid, *args, **kwargs):
                thread = getattr(self, "pp_prefetch_command_thread", None)
                if thread is not None and thread.is_alive():
                    wait_start = time.time()
                    slept = False
                    deadline = time.monotonic() + 5.0
                    try:
                        while time.monotonic() < deadline and thread.is_alive():
                            with self.pp_prefetch_state_lock:
                                decision = self.pp_prefetch_decisions.get(rid)
                                state = self.pp_prefetch_states.get(rid)
                            if (
                                decision is not None and decision.name != "TICKETED"
                            ) or _pp_ticket_dispatched(self, state):
                                break
                            slept = True
                            time.sleep(0.0005)
                    finally:
                        if (
                            slept
                            and Envs.simulation_mode() == "OFFLINE"
                            and is_pp_rank_zero()
                        ):
                            StateManager.record_prediction_time(
                                time.time() - wait_start
                            )
                self.handle_prefetch_operation()
                return original_is_pp_prefetch_ready(self, rid, *args, **kwargs)

            target.is_pp_prefetch_ready = wrapped_is_pp_prefetch_ready
        if original_take_ready_pp_prefetch is not None:

            def wrapped_take_ready_pp_prefetch(self, rid, *args, **kwargs):
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    self.handle_prefetch_operation()
                    with self.pp_prefetch_state_lock:
                        state = self.pp_prefetch_states.get(rid)
                    if state is not None and (
                        state.consumed or state.ready_event.is_set()
                    ):
                        break
                    time.sleep(0.0005)
                return original_take_ready_pp_prefetch(self, rid, *args, **kwargs)

            target.take_ready_pp_prefetch = wrapped_take_ready_pp_prefetch
        target._storage_hit_query = _wrap_storage_hit_query(target._storage_hit_query)
        for method_name in _STORAGE_WORKER_METHODS:
            setattr(target, method_name, _park_storage_worker)
