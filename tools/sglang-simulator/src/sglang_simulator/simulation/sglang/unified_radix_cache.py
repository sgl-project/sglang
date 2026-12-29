from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import Envs, StateManager


class C_UnifiedRadixCacheHook(BaseHook):
    """Drive Unified HiCache storage work from the simulator's logical clock."""

    HOOK_CLASS_NAME = "UnifiedRadixCache"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.unified_radix_cache"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_check_hicache_events = target.check_hicache_events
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
