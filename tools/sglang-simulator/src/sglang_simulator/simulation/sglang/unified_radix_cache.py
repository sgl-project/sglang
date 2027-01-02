import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import Envs, StateManager
from sglang_simulator.simulation.sglang.cache_controller import (
    _intra_stage_hits_sync_groups,
    _record_req_storage_stat,
    resolve_multi_rank_prefetch_tokens,
)

_NO_POOL_VERDICT = 1 << 30


def _active_completion_sync_groups(cache, controller) -> list:
    groups = getattr(controller, "prefetch_completion_sync_groups", None)
    if not groups:
        return []
    if (
        getattr(cache, "pp_size", 1) > 1
        and getattr(cache, "host_memory_mode", "cache") == "buffer_only"
    ):
        return list(_intra_stage_hits_sync_groups(controller))
    return list(groups)


def _min_reduce_storage_votes(cache, controller, votes: torch.Tensor) -> None:
    ctrl_reduce = getattr(controller, "_all_reduce", None)
    if getattr(controller, "prefetch_completion_sync_groups", None) and callable(
        ctrl_reduce
    ):
        groups = _active_completion_sync_groups(cache, controller)
        if groups:
            ctrl_reduce(votes, torch.distributed.ReduceOp.MIN, groups)
        return
    cache._all_reduce_storage_drain(votes)


class C_UnifiedRadixCacheHook(BaseHook):
    """Drive Unified HiCache storage work from the simulator's logical clock."""

    HOOK_CLASS_NAME = "UnifiedRadixCache"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.unified_radix_cache"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_check_hicache_events = target.check_hicache_events
        original_drain_queues = getattr(
            target, "_drain_storage_control_queues_impl", None
        )
        original_handle_prefetch_result = getattr(
            target, "_handle_prefetch_result", None
        )
        original_start_wait = getattr(target, "_start_storage_prefetch_wait", None)
        original_wait_expired = getattr(target, "_storage_prefetch_wait_expired", None)

        def handle_pending_operations(controller):
            if controller is None:
                return
            backup_handler = getattr(controller, "handle_backup_operation", None)
            prefetch_handler = getattr(controller, "handle_prefetch_operation", None)
            if backup_handler is not None:
                backup_handler()
            if prefetch_handler is not None:
                prefetch_handler()

        def wrapped_check_hicache_events(self, *args, **kwargs):
            controller = getattr(self, "cache_controller", None)
            handle_pending_operations(controller)
            result = original_check_hicache_events(self, *args, **kwargs)
            # Unified allocates host pages while draining its scheduler-side
            # control queues. Process those newly admitted reads immediately.
            handle_pending_operations(controller)
            return result

        target.check_hicache_events = wrapped_check_hicache_events

        if original_drain_queues is not None:

            def wrapped_drain_storage_control_queues_impl(
                self,
                n_storage_hit=None,
                *args,
                **kwargs,
            ):
                controller = getattr(self, "cache_controller", None)
                if (
                    n_storage_hit
                    and controller is not None
                    and getattr(controller, "prefetch_completion_sync_groups", None)
                    and not (
                        getattr(self, "pp_size", 1) > 1
                        and getattr(self, "host_memory_mode", "cache") == "buffer_only"
                    )
                ):
                    hit_queue = controller.prefetch_hit_queue
                    if len(hit_queue.queue) < n_storage_hit:
                        handle_pending_operations(controller)
                    ops = list(hit_queue.queue)[:n_storage_hit]
                    sync_fn = getattr(controller, "_sync_prefetch_hit_query", None)
                    pp_size = getattr(self, "pp_size", 1)
                    if len(ops) == n_storage_hit:
                        if pp_size > 1 and callable(sync_fn):
                            for op in ops:
                                prev_hit = int(op.storage_hit_count)
                                agreed_tokens = (
                                    int(sync_fn(op, prev_hit))
                                    // self.page_size
                                    * self.page_size
                                )
                                full_hashes = (
                                    getattr(op, "all_hash_values", None)
                                    or op.hash_value
                                )
                                op.storage_hit_count = agreed_tokens
                                op.hash_value = full_hashes[
                                    : (agreed_tokens // self.page_size)
                                ]
                                if agreed_tokens != prev_hit:
                                    _record_req_storage_stat(
                                        op, "recv_storage_hit_len", agreed_tokens
                                    )
                        elif pp_size > 1 or not callable(sync_fn):
                            votes = torch.tensor(
                                [int(op.storage_hit_count) for op in ops],
                                dtype=torch.int64,
                                device="cpu",
                            )
                            _min_reduce_storage_votes(self, controller, votes)
                            for op, agreed in zip(ops, votes.tolist()):
                                agreed_tokens = (
                                    min(int(op.storage_hit_count), int(agreed))
                                    // self.page_size
                                    * self.page_size
                                )
                                if agreed_tokens < op.storage_hit_count:
                                    agreed_pages = agreed_tokens // self.page_size
                                    op.storage_hit_count = agreed_tokens
                                    op.hash_value = op.hash_value[:agreed_pages]
                                    query_hits = getattr(
                                        op, "query_pool_hit_pages", None
                                    )
                                    if query_hits:
                                        for pool_key, pages in list(query_hits.items()):
                                            if pages > agreed_pages:
                                                query_hits[pool_key] = agreed_pages
                                    _record_req_storage_stat(
                                        op, "recv_storage_hit_len", agreed_tokens
                                    )
                return original_drain_queues(self, n_storage_hit, *args, **kwargs)

            target._drain_storage_control_queues_impl = (
                wrapped_drain_storage_control_queues_impl
            )

        if original_handle_prefetch_result is not None:

            def wrapped_handle_prefetch_result(self, operation, *args, **kwargs):
                controller = getattr(self, "cache_controller", None)
                local_tokens = resolve_multi_rank_prefetch_tokens(controller, operation)
                if local_tokens is not None:
                    matched_ack = None
                    for ack in list(controller.ack_prefetch_queue.queue):
                        if ack is not None and ack.operation is operation:
                            matched_ack = ack
                    local_pool_hits = (
                        None if matched_ack is None else matched_ack.pool_hits
                    )
                    has_pool_hits = int(local_pool_hits is not None)
                    vote = torch.tensor(
                        [local_tokens, -has_pool_hits], dtype=torch.int64, device="cpu"
                    )
                    _min_reduce_storage_votes(self, controller, vote)
                    agreed_tokens = min(local_tokens, int(vote[0].item()))
                    any_has_pool_hits = int(vote[1].item()) < 0
                    operation.completed_tokens = agreed_tokens
                    full_kv_tokens = len(operation.hash_value) * self.page_size
                    if matched_ack is not None:
                        matched_ack.completed_tokens = agreed_tokens
                        if agreed_tokens < full_kv_tokens:
                            matched_ack.pool_hits = None
                    if agreed_tokens == full_kv_tokens and any_has_pool_hits:
                        schema_fn = getattr(controller, "_host_pool_schema", None)
                        ctrl_reduce = getattr(controller, "_all_reduce", None)
                        sync_groups = _active_completion_sync_groups(self, controller)
                        if (
                            callable(schema_fn)
                            and callable(ctrl_reduce)
                            and sync_groups
                        ):
                            names = [
                                n
                                for n in schema_fn(
                                    controller.prefetch_completion_sync_groups
                                )
                                if n != "kv"
                            ]
                            if names:
                                entry_map = getattr(
                                    getattr(controller, "mem_pool_host", None),
                                    "entry_map",
                                    None,
                                )
                                packed = torch.tensor(
                                    [
                                        int((local_pool_hits or {}).get(name, 0))
                                        if (
                                            (
                                                local_pool_hits is not None
                                                and name in local_pool_hits
                                            )
                                            or (
                                                entry_map is not None
                                                and name in entry_map
                                            )
                                        )
                                        else _NO_POOL_VERDICT
                                        for name in names
                                    ],
                                    dtype=torch.int64,
                                    device="cpu",
                                )
                                ctrl_reduce(
                                    packed, torch.distributed.ReduceOp.MIN, sync_groups
                                )
                                if local_pool_hits is not None:
                                    for name, pages in zip(names, packed.tolist()):
                                        if pages != _NO_POOL_VERDICT and (
                                            name in local_pool_hits
                                            or (
                                                entry_map is not None
                                                and name in entry_map
                                            )
                                        ):
                                            local_pool_hits[name] = int(pages)
                    if agreed_tokens < full_kv_tokens:
                        operation.pool_transfers_done = False
                        pool_res = getattr(operation, "pool_storage_result", None)
                        if pool_res is not None:
                            pool_res.extra_pool_hit_pages.clear()
                    elif (
                        matched_ack is not None
                        and matched_ack.pool_hits is not None
                        and not getattr(operation, "pool_transfers_done", True)
                    ):
                        operation.pool_storage_result.update_extra_pool_hit_pages(
                            matched_ack.pool_hits
                        )
                        operation.pool_transfers_done = True
                    _record_req_storage_stat(
                        operation, "final_storage_hit_len", agreed_tokens
                    )
                return original_handle_prefetch_result(self, operation, *args, **kwargs)

            target._handle_prefetch_result = wrapped_handle_prefetch_result

        if original_start_wait is not None and original_wait_expired is not None:

            def wrapped_start_storage_prefetch_wait(
                self, request, requested_tokens, *args, **kwargs
            ):
                already_waiting = request in self._storage_prefetch_wait
                result = original_start_wait(
                    self, request, requested_tokens, *args, **kwargs
                )
                if not already_waiting and Envs.simulation_mode() == "OFFLINE":
                    wait = self._storage_prefetch_wait.get(request)
                    if wait is not None and wait.timer.running:
                        wait.timer.started_at = StateManager.get_global_clock()
                return result

            def wrapped_storage_prefetch_wait_expired(self, request, *args, **kwargs):
                if Envs.simulation_mode() != "OFFLINE":
                    return original_wait_expired(self, request, *args, **kwargs)
                wait = self._storage_prefetch_wait.get(request)
                return wait is not None and (
                    wait.expired
                    or (
                        wait.timer.running
                        and (StateManager.get_global_clock() - wait.timer.started_at)
                        > wait.timeout_s
                    )
                )

            target._start_storage_prefetch_wait = wrapped_start_storage_prefetch_wait
            target._storage_prefetch_wait_expired = (
                wrapped_storage_prefetch_wait_expired
            )
