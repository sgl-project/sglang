import time
from queue import Empty, Queue
from typing import Optional

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.hicache_storage import get_controller_storage
from sglang_simulator.simulation.sglang.parallel import iter_folded_parallel_layouts
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager


def _parked_storage_worker_thread(self, *args, **kwargs):
    # Deterministic simulation runs storage operations on the scheduler thread
    # via handle_{backup,prefetch}_operation. Park native worker threads until
    # stop so SGLang's worker-liveness check stays satisfied without racing.
    self.storage_stop_event.wait()


def _wait_for_shared_l3_frontier(controller) -> None:
    if (store := get_controller_storage(controller)) is not None:
        store.wait_for_offline_frontier()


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
        original_append_host_mem_release = target.append_host_mem_release
        original_start_loading = getattr(target, "start_loading", None)
        original_generate_storage_config = getattr(
            target, "_generate_storage_config", None
        )

        def wrapped_init(self, *args, **kwargs):
            self.sim_prefetch_buffer = Queue()
            self.sim_disk_write_free_at = 0.0
            self.sim_last_prefetch_wall_ts = None
            result = original_init(self, *args, **kwargs)
            if hasattr(self, "prefetch_hit_queue") and not hasattr(
                self, "prefetch_buffer"
            ):
                self.prefetch_buffer = Queue()
            return result

        def wrapped_append_host_mem_release(self, host_indices, *args, **kwargs):
            # A terminated prefetch may not have allocated host memory yet.
            if host_indices is None and not args and not kwargs:
                return
            return original_append_host_mem_release(self, host_indices, *args, **kwargs)

        def handle_backup_operation(self):
            if not self.enable_storage:
                return
            disk_write_bw = (
                C_HiCacheController.DISK_WRITE_BANDWIDTH_BYTES
                if C_HiCacheController.DISK_WRITE_BANDWIDTH_BYTES is not None
                else ConfigManager.get_platform_config().disk_write_bandwidth
            )
            while True:
                try:
                    operation = self.backup_queue.get(block=False)
                    if operation is None:
                        return

                    if not self.backup_skip or getattr(
                        operation, "pool_transfers", None
                    ):
                        if (store := get_controller_storage(self)) is not None:
                            with store.scheduled_write(
                                free_at=self.sim_disk_write_free_at,
                                bandwidth=disk_write_bw,
                            ) as schedule:
                                self._page_backup_or_log(operation)
                            self.sim_disk_write_free_at = schedule.free_at
                        else:
                            self._page_backup_or_log(operation)
                    self.ack_backup_queue.put(operation)

                except Empty:
                    return

        def _touch_prefetched_pages(self, operation) -> None:
            if (store := get_controller_storage(self)) is not None:
                completed_pages = int(operation.completed_tokens) // self.page_size
                store.touch_operation(operation, completed_pages)

        def _has_inflight_prefetch(self) -> bool:
            if not self.prefetch_queue.empty():
                return True
            if getattr(self, "chunked_prefetch_operation", None) is not None:
                return True
            hit_queue = getattr(self, "prefetch_hit_queue", None)
            if hit_queue is not None and not hit_queue.empty():
                return True
            prefetch_buffer = getattr(self, "prefetch_buffer", None)
            if prefetch_buffer is not None and not prefetch_buffer.empty():
                return True
            return not self.sim_prefetch_buffer.empty()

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
                if prev_wall is None:
                    self.sim_last_prefetch_wall_ts = now_wall
                    remain_dur = 0.0
                else:
                    remain_dur = max(0.0, now_wall - prev_wall)
                    self.sim_last_prefetch_wall_ts = now_wall
            else:
                # TODO: Overlap schedule
                remain_dur = StateManager.get_current_inference_dur()

            try:
                # Process all operations in the prefetch_queue: place those meeting
                # the prefetch criteria into the sim_prefetch_buffer, and release the
                # remaining operations along with any excess memory they have allocated.
                while not self.prefetch_queue.empty():
                    try:
                        operation = self.prefetch_queue.get(block=False)
                        if operation is None:
                            break

                        # Ignore terminated operation
                        if operation._terminated_flag:
                            if hasattr(self, "prefetch_revoke_queue"):
                                self.prefetch_revoke_queue.put(operation.request_id)
                            else:
                                self.append_host_mem_release(operation.host_indices)
                            continue

                        hash_value, storage_hit_count = self._storage_hit_query(
                            operation
                        )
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
                            if hasattr(self, "prefetch_hit_queue"):
                                # Allocate only the storage-hit range on the scheduler.
                                operation.storage_hit_count = storage_hit_count
                                self.prefetch_hit_queue.put(operation)
                                continue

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
                chunked_prefetch_operation = getattr(
                    self, "chunked_prefetch_operation", None
                )
                if chunked_prefetch_operation is not None and remain_dur > 0:
                    operation = chunked_prefetch_operation["operation"]
                    if operation._terminated_flag:
                        setattr(self, "chunked_prefetch_operation", None)
                        self.append_host_mem_release(
                            operation.host_indices[int(operation.completed_tokens) :]
                        )
                    else:
                        storage_hit_count = chunked_prefetch_operation[
                            "storage_hit_count"
                        ]
                        completed_tokens, prefetch_dur = (
                            C_HiCacheController.calc_prefetch_pages(
                                (storage_hit_count - operation.completed_tokens),
                                self.mem_pool_host.size_per_token,
                                remain_dur,
                                disk_read_bw,
                            )
                        )
                        if (
                            completed_tokens
                            < storage_hit_count - operation.completed_tokens
                        ):
                            operation.completed_tokens += completed_tokens
                            remain_dur = 0
                        else:
                            operation.completed_tokens = int(storage_hit_count)
                            _touch_prefetched_pages(self, operation)
                            operation.mark_terminate()
                            remain_dur -= prefetch_dur
                            setattr(self, "chunked_prefetch_operation", None)
                            # Release host memory after current operation is finished
                            self.append_host_mem_release(
                                operation.host_indices[storage_hit_count:]
                            )

                # Feed operations whose host pages were allocated by the scheduler
                # into the virtual-time transfer loop.
                prefetch_buffer = getattr(self, "prefetch_buffer", None)
                if prefetch_buffer is not None:
                    while not prefetch_buffer.empty():
                        try:
                            operation = prefetch_buffer.get(block=False)
                            if operation is not None:
                                self.sim_prefetch_buffer.put(operation)
                        except Empty:
                            break

                # handle operation in sim_prefetch_buffer
                while remain_dur > 0:
                    try:
                        operation = self.sim_prefetch_buffer.get(block=False)
                        if operation is None:
                            return

                        # Ignore terminated operation
                        if operation._terminated_flag:
                            self.append_host_mem_release(
                                operation.host_indices[
                                    int(operation.completed_tokens) :
                                ]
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
                            operation.completed_tokens = completed_tokens
                            setattr(
                                self,
                                "chunked_prefetch_operation",
                                {
                                    "operation": operation,
                                    "storage_hit_count": storage_hit_count,
                                },
                            )
                            remain_dur = 0
                        else:
                            operation.completed_tokens = int(
                                storage_hit_count // self.page_size * self.page_size
                            )
                            _touch_prefetched_pages(self, operation)
                            operation.mark_terminate()
                            remain_dur -= prefetch_dur

                    except Empty:
                        return
            finally:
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

        def wrapped_storage_hit_query(self, operator):
            _wait_for_shared_l3_frontier(self)
            result = original_storage_hit_query(self, operator)
            # hash_value, storage_query_count = result
            req_stats = request_stats_manager.get_req_stats(operator.request_id)
            req_stats.recv_storage_hit_len = result[1]
            return result

        def wrapped_generate_storage_config(
            self,
            model_name=None,
            storage_backend_extra_config=None,
            **kwargs,
        ):
            scheduler_cfg = ConfigManager.get_scheduler_config()
            server_args = getattr(scheduler_cfg, "server_info", None)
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
                            self,
                            model_name,
                            extra_copy,
                            **kwargs,
                        )
                    )
            primary = lane_configs[0]
            if len(lane_configs) > 1:
                primary._sim_folded_configs = tuple(lane_configs)
            return primary

        target.sim_disk_write_free_at = 0.0
        target.sim_last_prefetch_wall_ts = None
        target.__init__ = wrapped_init
        target.prefetch_thread_func = _parked_storage_worker_thread
        target.prefetch_io_aux_func = _parked_storage_worker_thread
        target.prefetch_sync_thread_func = _parked_storage_worker_thread
        target.backup_thread_func = _parked_storage_worker_thread
        target.handle_backup_operation = handle_backup_operation
        target.handle_prefetch_operation = handle_prefetch_operation
        target.append_host_mem_release = wrapped_append_host_mem_release
        target._generic_page_get = override_generic_page_get
        target._generic_page_set = override_generic_page_set
        target.terminate_prefetch = wrapped_terminate_prefetch
        target.storage_hit_query = wrapped_storage_hit_query
        target._storage_hit_query = wrapped_storage_hit_query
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
        # HybridCacheController overrides worker thread entrypoints such as
        # backup_thread_func; replace them explicitly so all storage operations
        # run deterministically on the scheduler thread.
        original_init = target.__init__
        original_storage_hit_query = target._storage_hit_query

        def wrapped_init(self, *args, **kwargs):
            result = original_init(self, *args, **kwargs)
            if hasattr(self, "prefetch_hit_queue") and not hasattr(
                self, "prefetch_buffer"
            ):
                self.prefetch_buffer = Queue()
            return result

        def wrapped_storage_hit_query(self, operator):
            _wait_for_shared_l3_frontier(self)
            result = original_storage_hit_query(self, operator)
            req_stats = request_stats_manager.get_req_stats(operator.request_id)
            req_stats.recv_storage_hit_len = result[1]
            return result

        target.sim_disk_write_free_at = 0.0
        target.sim_last_prefetch_wall_ts = None
        target.__init__ = wrapped_init
        target._storage_hit_query = wrapped_storage_hit_query
        target.prefetch_thread_func = _parked_storage_worker_thread
        target.prefetch_io_aux_func = _parked_storage_worker_thread
        target.backup_thread_func = _parked_storage_worker_thread
