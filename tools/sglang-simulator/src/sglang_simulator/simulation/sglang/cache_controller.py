import time
from collections import deque
from queue import Empty

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager


def _storage_page_bytes(pool):
    # V4's logical KV anchor has no payload. Paged and state pools expose
    # bytes per layer per page, even though the allocator uses token slots.
    if hasattr(pool, "slot_page_size"):
        return pool.item_bytes * pool.layer_num
    if hasattr(pool, "state_page_bytes"):
        return pool.state_page_bytes * pool.layer_num
    return pool.size_per_token * pool.page_size


def _prefetch_bytes(controller, operation):
    pages = len(operation.hash_value)
    total = pages * _storage_page_bytes(controller.storage_host_pool)
    for transfer in getattr(operation, "pool_transfers", None) or ():
        pool = controller.mem_pool_host.get_pool(transfer.name)
        # KV-derived pools read every KV page. Window/state pools use the
        # trailing keys aligned by allocate_storage_hit, possibly just one.
        count = (
            pages if transfer.indices_from_pool == "kv" else len(transfer.keys or ())
        )
        total += count * _storage_page_bytes(pool)
    return total


def _complete_prefetch(controller, operation):
    from sglang.srt.managers.cache_controller import PrefetchAck

    # Native transfer validates the KV-derived pools and reads each trailing
    # pool. Publish progress and sidecar ACKs before the terminal ACK, even
    # for cancelled reads, so the scheduler releases unused staging buffers.
    controller._page_transfer(operation)
    while not controller.prefetch_sync_queue.empty():
        ack = controller.prefetch_sync_queue.get_nowait()
        controller._reduce_prefetch_ack(ack)
        controller.ack_prefetch_queue.put(ack)
    controller.ack_prefetch_queue.put(
        PrefetchAck(rid=operation.request_id, operation=operation, completed_req=True)
    )


def _handle_prefetch_operation(self):
    if not self.enable_storage or self.prefetch_completion_sync_groups:
        return

    # Let the scheduler handle misses, threshold checks and buffer allocation.
    while not self.prefetch_queue.empty():
        operation = self.prefetch_queue.get_nowait()
        if operation is None:
            break
        self._on_prefetch_dequeue(operation)
        if operation.is_terminated():
            hashes, hits = [], 0
        else:
            hashes, hits = self._storage_hit_query(operation)
        hits = self._sync_prefetch_hit_query(operation, hits)
        operation.hash_value = hashes[: hits // self.page_size]
        operation.storage_hit_count = hits
        self.prefetch_hit_queue.put(operation)

    # Only the head owns the disk. Schedule the next read when it actually
    # becomes free, including when a timeout cancels a read mid-transfer.
    offline = Envs.simulation_mode() == "OFFLINE"
    now = StateManager.get_global_clock() if offline else time.monotonic()
    pending = self.sim_prefetch_buffer
    if not pending:
        self.sim_disk_free_at = now
    while not self.prefetch_buffer.empty():
        operation = self.prefetch_buffer.get_nowait()
        if operation is None:
            break
        bandwidth = ConfigManager.get_platform_config().disk_read_bandwidth
        duration = _prefetch_bytes(self, operation) / bandwidth if bandwidth else 0
        pending.append((now, duration, operation))

    while pending:
        queued, duration, operation = pending[0]
        ready = max(queued, self.sim_disk_free_at) + duration
        if ready > now and not operation.is_terminated():
            if offline:
                StateManager.set_pending_transfer_completion(
                    f"hicache:{operation.id}", ready
                )
            break
        pending.popleft()
        self.sim_disk_free_at = min(ready, now)
        if offline:
            StateManager.clear_pending_transfer_completion(f"hicache:{operation.id}")
        _complete_prefetch(self, operation)


class C_HiCacheController(BaseHook):
    HOOK_CLASS_NAME = "HiCacheController"
    HOOK_MODULE_NAME = "sglang.srt.managers.cache_controller"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_start_workers = getattr(target, "_start_storage_worker_threads", None)
        original_stop_workers = getattr(target, "_stop_storage_threads", None)
        original_start_loading = getattr(target, "start_loading", None)

        def start_workers(self):
            # Keep workers alive for SGLang's liveness checks. The simulator
            # must be the sole owner of the query, IO and sync queues. Keep
            # collectives off the scheduler thread when ranks have independent
            # clocks, including pipeline stages that handle prefetch tickets.
            self.sim_prefetch_buffer = deque()
            if not self.prefetch_completion_sync_groups:
                self.prefetch_thread_func = self.storage_stop_event.wait
                self.prefetch_io_aux_func = self.storage_stop_event.wait
                self.prefetch_sync_thread_func = self.storage_stop_event.wait
            self.backup_thread_func = self.storage_stop_event.wait
            original_start_workers(self)

        def stop_workers(self):
            original_stop_workers(self)
            # Reset and detach discard the queues. A stale wakeup at the
            # current clock would prevent an idle scheduler from advancing.
            pending = getattr(self, "sim_prefetch_buffer", None)
            if pending:
                _, _, operation = pending[0]
                StateManager.clear_pending_transfer_completion(
                    f"hicache:{operation.id}"
                )
                pending.clear()

        def handle_backup_operation(self):
            if not self.enable_storage:
                return
            while True:
                try:
                    operation = self.backup_queue.get_nowait()
                except Empty:
                    return
                if operation is None:
                    return
                if not self.backup_skip or getattr(operation, "pool_transfers", None):
                    # Hybrid controllers select rank-sharded sidecars even
                    # on ranks that skip the replicated main KV write.
                    self._page_backup(operation)
                self.ack_backup_queue.put(operation)

        def mock_page_get(self, operation, hash_values, host_indices, extra_info=None):
            # The simulated store persists keys only. Recheck them at read
            # time, since a successful existence query is not a transfer.
            return self.storage_backend.batch_exists(hash_values, extra_info)

        def mock_page_set(self, hash_values, host_indices, extra_info=None):
            return self.storage_backend.batch_set(hash_values, extra_info=extra_info)

        if original_start_workers is not None:
            target._start_storage_worker_threads = start_workers
        if original_stop_workers is not None:
            target._stop_storage_threads = stop_workers
        target.handle_backup_operation = handle_backup_operation
        target.handle_prefetch_operation = _handle_prefetch_operation
        target._generic_page_get = mock_page_get
        target._page_get_zero_copy = mock_page_get
        target._generic_page_set = mock_page_set
        target._page_set_zero_copy = mock_page_set
        _hook_storage_hit_query(target)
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


def _hook_storage_hit_query(target):
    original_storage_hit_query = target._storage_hit_query

    def wrapped_storage_hit_query(self, operator):
        result = original_storage_hit_query(self, operator)
        req_stats = request_stats_manager.get_req_stats(operator.request_id)
        req_stats.recv_storage_hit_len = result[1]
        return result

    target._storage_hit_query = wrapped_storage_hit_query


class C_HybridCacheController(BaseHook):
    HOOK_CLASS_NAME = "HybridCacheController"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        _hook_storage_hit_query(target)
