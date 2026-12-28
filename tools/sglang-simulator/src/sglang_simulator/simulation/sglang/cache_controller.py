import time
from queue import Empty, Queue
from typing import Optional

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.parallel import iter_folded_parallel_layouts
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
    # The real IO worker normally creates prefetch_buffer; initialize it here
    # because the simulator parks background storage workers.
    if hasattr(controller, "prefetch_hit_queue") and not hasattr(
        controller, "prefetch_buffer"
    ):
        controller.prefetch_buffer = Queue()


def _wrap_storage_hit_query(original_fn):
    def wrapped_storage_hit_query(self, operator):
        result = original_fn(self, operator)
        req_stats = request_stats_manager.get_req_stats(operator.request_id)
        req_stats.recv_storage_hit_len = result[1]
        return result

    return wrapped_storage_hit_query


def _complete_sidecar_prefetch(controller, operation) -> None:
    if not operation.pool_transfers:
        return
    from sglang.srt.mem_cache.hicache_storage import PoolName, count_pool_hits

    kv_completed_pages = int(operation.completed_tokens) // controller.page_size
    transfers_nonkv = [
        t for t in operation.pool_transfers if t.indices_from_pool != PoolName.KV
    ]
    if transfers_nonkv and kv_completed_pages == len(operation.hash_value):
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
        operation.pool_storage_result.update_extra_pool_hit_pages(
            count_pool_hits(results)
        )
    operation.pool_transfers_done = True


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


class C_HiCacheController(BaseHook):
    HOOK_CLASS_NAME = "HiCacheController"
    HOOK_MODULE_NAME = "sglang.srt.managers.cache_controller"
    REQUIRED = False

    DISK_READ_BANDWIDTH_BYTES: Optional[float] = None
    DISK_WRITE_BANDWIDTH_BYTES: Optional[float] = None

    @staticmethod
    def calc_prefetch_pages(
        required_pages: int, page_size_byte: int, max_dur: float, bandwidth: float
    ) -> tuple[float, float]:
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
        original_append_host_mem_release = target.append_host_mem_release
        original_start_loading = getattr(target, "start_loading", None)
        original_generate_storage_config = getattr(
            target, "_generate_storage_config", None
        )
        original_get_attn_cp_rank_and_size = getattr(
            target, "get_attn_cp_rank_and_size", None
        )

        def wrapped_init(self, *args, **kwargs):
            self.sim_prefetch_buffer = Queue()
            self.sim_last_prefetch_wall_ts = None
            result = original_init(self, *args, **kwargs)
            _ensure_handoff_prefetch_buffer(self)
            return result

        def wrapped_reset(self, *args, **kwargs):
            result = original_reset(self, *args, **kwargs)
            self.sim_prefetch_buffer = Queue()
            self.chunked_prefetch_operation = None
            self.sim_last_prefetch_wall_ts = None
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
                        return

                    if not self.backup_skip or operation.pool_transfers:
                        self._page_backup_or_log(operation)
                    self.ack_backup_queue.put(operation)

                except Empty:
                    return

        def _has_inflight_prefetch(self) -> bool:
            return (
                not self.prefetch_queue.empty()
                or self.chunked_prefetch_operation is not None
                or (
                    self.prefetch_hit_queue is not None
                    and not self.prefetch_hit_queue.empty()
                )
                or (
                    self.prefetch_buffer is not None
                    and not self.prefetch_buffer.empty()
                )
                or not self.sim_prefetch_buffer.empty()
            )

        def handle_prefetch_operation(self):
            if not self.enable_storage:
                return

            disk_read_bw = (
                C_HiCacheController.DISK_READ_BANDWIDTH_BYTES
                if C_HiCacheController.DISK_READ_BANDWIDTH_BYTES is not None
                else ConfigManager.get_platform_config().disk_read_bandwidth
            )

            blocking_mode = Envs.simulation_mode() == "BLOCKING"
            if blocking_mode:
                if not _has_inflight_prefetch(self):
                    self.sim_last_prefetch_wall_ts = None
                    return
                now_wall = time.monotonic()
                prev_wall = self.sim_last_prefetch_wall_ts
                remain_dur = (
                    0.0 if prev_wall is None else max(0.0, now_wall - prev_wall)
                )
                self.sim_last_prefetch_wall_ts = now_wall
            else:
                # TODO: Overlap schedule
                remain_dur = StateManager.get_current_inference_dur()

            # Process all operations in the prefetch_queue: place those meeting
            # the prefetch criteria into the sim_prefetch_buffer, and release the
            # remaining operations along with any excess memory they have allocated.
            while not self.prefetch_queue.empty():
                try:
                    operation = self.prefetch_queue.get(block=False)
                    if operation is None:
                        break

                    if getattr(self, "prefetch_hit_queue", None) is not None:
                        if operation._terminated_flag:
                            hash_value, storage_hit_count = [], 0
                        else:
                            hash_value, storage_hit_count = self._storage_hit_query(
                                operation
                            )
                        if getattr(self, "prefetch_hits_sync_groups", None):
                            storage_hit_count = self._sync_prefetch_hit_query(
                                operation, storage_hit_count
                            )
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

            # handle operation which not yet fully prefetched
            chunked_prefetch_operation = self.chunked_prefetch_operation
            if chunked_prefetch_operation is not None and remain_dur > 0:
                operation = chunked_prefetch_operation["operation"]
                if operation._terminated_flag:
                    self.chunked_prefetch_operation = None
                    _release_untransferred_prefetch(
                        self,
                        operation,
                        int(operation.completed_tokens)
                        // self.page_size
                        * self.page_size,
                    )
                else:
                    storage_hit_count = chunked_prefetch_operation["storage_hit_count"]
                    progress_tokens = chunked_prefetch_operation["progress_tokens"]
                    delta_tokens, prefetch_dur = (
                        C_HiCacheController.calc_prefetch_pages(
                            (storage_hit_count - progress_tokens),
                            self.mem_pool_host.size_per_token,
                            remain_dur,
                            disk_read_bw,
                        )
                    )
                    if progress_tokens + delta_tokens < storage_hit_count:
                        progress_tokens += delta_tokens
                        chunked_prefetch_operation["progress_tokens"] = progress_tokens
                        operation.completed_tokens = (
                            int(progress_tokens) // self.page_size * self.page_size
                        )
                        remain_dur = 0
                    else:
                        operation.completed_tokens = int(
                            storage_hit_count // self.page_size * self.page_size
                        )
                        _complete_sidecar_prefetch(self, operation)
                        operation.mark_terminate()
                        remain_dur -= prefetch_dur
                        self.chunked_prefetch_operation = None
                        # Release host memory after current operation is finished
                        self.append_host_mem_release(
                            operation.host_indices[operation.completed_tokens :]
                        )

            # Feed operations whose host pages were allocated by the scheduler
            # into the virtual-time transfer loop.
            if self.prefetch_buffer is not None:
                while not self.prefetch_buffer.empty():
                    try:
                        operation = self.prefetch_buffer.get(block=False)
                        if operation is not None:
                            self.sim_prefetch_buffer.put(operation)
                    except Empty:
                        break

            # handle operation in sim_prefetch_buffer
            while remain_dur > 0:
                try:
                    operation = self.sim_prefetch_buffer.get(block=False)
                    if operation is None:
                        break

                    # Ignore terminated operation
                    if operation._terminated_flag:
                        _release_untransferred_prefetch(
                            self,
                            operation,
                            int(operation.completed_tokens)
                            // self.page_size
                            * self.page_size,
                        )
                        continue

                    storage_hit_count = len(operation.host_indices)
                    completed_tokens, prefetch_dur = (
                        C_HiCacheController.calc_prefetch_pages(
                            storage_hit_count,
                            self.mem_pool_host.size_per_token,
                            remain_dur,
                            disk_read_bw,
                        )
                    )
                    if completed_tokens < storage_hit_count:
                        # Continue to prefetch data next time.
                        operation.completed_tokens = (
                            int(completed_tokens) // self.page_size * self.page_size
                        )
                        self.chunked_prefetch_operation = {
                            "operation": operation,
                            "storage_hit_count": storage_hit_count,
                            "progress_tokens": completed_tokens,
                        }
                        remain_dur = 0
                    else:
                        operation.completed_tokens = int(
                            storage_hit_count // self.page_size * self.page_size
                        )
                        _complete_sidecar_prefetch(self, operation)
                        operation.mark_terminate()
                        remain_dur -= prefetch_dur

                except Empty:
                    break

            if blocking_mode and not _has_inflight_prefetch(self):
                self.sim_last_prefetch_wall_ts = None

        def override_generic_page_get(
            self, operation, hash_values, host_indices, extra_info=None
        ) -> int:
            results = self.storage_backend.batch_get_v1(
                hash_values, host_indices, extra_info
            )
            count = 0
            for hit in results:
                if not hit or operation.is_terminated():
                    break
                count += 1
            return count

        def override_generic_page_set(
            self, hash_values, host_indices, extra_info=None
        ) -> bool:
            return self.storage_backend.batch_set(hash_values, None, extra_info)

        def wrapped_terminate_prefetch(self, operator):
            result = original_terminate_prefetch(self, operator)
            # This value may be a float if prefetch progress is interrupted mid-transfer.
            result = (int(result[0]), result[1])
            # operation.completed_tokens, operation.hash_value = result
            req_stats = request_stats_manager.get_req_stats(operator.request_id)
            req_stats.final_storage_hit_len = result[0]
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
        target.chunked_prefetch_operation = None
        target.__init__ = wrapped_init
        if original_reset is not None:
            target.reset = wrapped_reset
        for method_name in _STORAGE_WORKER_METHODS:
            setattr(target, method_name, _park_storage_worker)
        target.handle_backup_operation = handle_backup_operation
        target.handle_prefetch_operation = handle_prefetch_operation
        target.append_host_mem_release = wrapped_append_host_mem_release
        target._generic_page_get = override_generic_page_get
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

        def wrapped_init(self, *args, **kwargs):
            result = original_init(self, *args, **kwargs)
            _ensure_handoff_prefetch_buffer(self)
            return result

        target.sim_last_prefetch_wall_ts = None
        target.__init__ = wrapped_init
        target._storage_hit_query = _wrap_storage_hit_query(target._storage_hit_query)
        for method_name in _STORAGE_WORKER_METHODS:
            setattr(target, method_name, _park_storage_worker)
