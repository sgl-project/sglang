"""Runtime attach / detach of the HiCache (L3) storage backend.

``UnifiedRadixCache`` owns the tree; this component owns the lifecycle of the
storage backend behind it: validating the requested policies, applying the storage
runtime config, starting and stopping the controller's storage threads, and
cleaning up the bookkeeping a half-finished prefetch / backup leaves behind.

Keeping it beside the tree rather than inside it gives the three entry points --
startup, the admin API, and the atexit hook -- one implementation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from sglang.srt.mem_cache.buffer_mode.pipeline import validate_buffer_only_stack
from sglang.srt.mem_cache.hicache_storage import StorageBackendCloseError
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_STORAGE,
    StorageMetricsCollector,
    resolve_collector_class,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


def _publishes_kv_events(controller) -> bool:
    backend = controller.storage_backend
    return backend is not None and backend.publishes_kv_events


# Kept in sync with the server-args choices; validated here so an admin request
# carrying a bad policy is rejected before it can touch the controller.
_PREFETCH_POLICIES = ("best_effort", "wait_complete", "timeout")
_WRITE_POLICIES = ("write_back", "write_through", "write_through_selective")


class StorageAttachment:
    """Attach / detach the storage backend of one ``UnifiedRadixCache``."""

    def __init__(self, cache: UnifiedRadixCache):
        self._cache = cache

    # ---- Lifecycle entry points ----

    def attach(
        self,
        storage_backend: str,
        storage_backend_extra_config_json: Optional[str] = None,
        served_model_name: Optional[str] = None,
        hicache_storage_prefetch_policy: Optional[str] = None,
        hicache_write_policy: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Enable the storage backend at runtime.

        Starts the storage threads inside the cache controller and turns on the
        prefetch / backup paths. The caller must ensure there are no running or
        queued requests, so this cannot race the scheduler thread.
        """
        cache = self._cache

        # Validate first: a rejected request must have no side effects.
        invalid = self._validate_policies(
            hicache_storage_prefetch_policy, hicache_write_policy
        )
        if invalid is not None:
            return False, invalid
        if (
            hicache_write_policy == "write_back"
            and cache.host_memory_mode == "buffer_only"
        ):
            # Startup resolves write_back to write_through in buffer_only mode:
            # there is no host tier to write back to, so an eviction would only
            # queue a backup it then drops.
            return (
                False,
                "hicache_write_policy write_back is not supported with "
                "--hicache-host-memory-mode buffer_only: host memory is only a "
                "staging buffer. Use write_through.",
            )

        controller = cache.cache_controller
        if controller is None:
            return (
                False,
                "HiCache is not initialized (no cache controller); "
                "launch with --enable-hierarchical-cache to attach a backend.",
            )

        # Write-back can retain auxiliary host rows without FULL, or backed
        # descendants below an unbacked FULL ancestor. Those states are invalid
        # for write-through insertion and eviction. Check before changing any
        # policy, including on the same-backend update and re-attach paths.
        if (
            cache.is_write_back
            and cache.host_memory_mode != "buffer_only"
            and hicache_write_policy in ("write_through", "write_through_selective")
            and not cache.tree_core.is_write_through_compatible()
        ):
            return (
                False,
                "Cannot switch HiCache from write_back to write_through while "
                "the cache has host data without its FULL prefix. "
                "Flush the cache before changing the write policy.",
            )

        if cache.enable_storage:
            current_backend = controller.storage_backend_type
            if current_backend != storage_backend:
                return (
                    False,
                    f"HiCache storage backend is already enabled with backend "
                    f"'{current_backend}'. Cannot attach different backend "
                    f"'{storage_backend}'. Detach first.",
                )
            # Same backend: the request degenerates to a policy update.
            self._apply_policies(hicache_storage_prefetch_policy, hicache_write_policy)
            return (
                True,
                "HiCache storage backend already enabled with same backend; "
                "policies updated.",
            )

        logger.info(f"Attaching HiCache storage backend: {storage_backend}")
        try:
            (
                extra_config,
                prefetch_threshold,
                prefetch_timeout_base,
                prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys,
            ) = HybridCacheController.parse_storage_backend_extra_config(
                storage_backend_extra_config_json
            )
        except Exception as e:
            logger.exception(f"Failed to parse storage_backend_extra_config_json: {e}")
            return (
                False,
                f"Failed to parse storage_backend_extra_config_json "
                f"'{storage_backend_extra_config_json}': {e}",
            )

        original_policies = (
            cache.prefetch_stop_policy,
            controller.write_policy,
            cache.write_through_threshold,
            cache.is_write_back,
        )
        try:
            if cache.host_memory_mode == "buffer_only":
                validate_buffer_only_stack(
                    sidecar_pool_specs=cache.sidecar_pool_specs,
                    host_pool_group=cache.host_pool_group,
                    swa_component=cache.component_of(TREE_WINDOW),
                    further_window_components=tuple(
                        cache.components[ct] for ct in cache.window_slots()[1:]
                    ),
                    storage_prefetch_threshold=prefetch_threshold,
                )
            # New workers must see the requested policy from their first operation.
            self._apply_policies(hicache_storage_prefetch_policy, hicache_write_policy)
            controller.attach_storage_backend(
                storage_backend=storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=served_model_name,
                storage_backend_extra_config=extra_config,
                host_pools=controller.mem_pool_host.entries,
            )
        except Exception as e:
            (
                cache.prefetch_stop_policy,
                controller.write_policy,
                cache.write_through_threshold,
                cache.is_write_back,
            ) = original_policies
            logger.exception(
                f"Failed to attach storage backend '{storage_backend}': {e}"
            )
            return False, f"Failed to attach storage backend '{storage_backend}': {e}"

        if _publishes_kv_events(controller):
            # The KV event topic and router sources are fixed at scheduler start;
            # a failed rollback leaves it attached but silent (no launch-time reducer).
            (
                cache.prefetch_stop_policy,
                controller.write_policy,
                cache.write_through_threshold,
                cache.is_write_back,
            ) = original_policies
            rejected = (
                f"Storage backend '{storage_backend}' publishes KV events and "
                "must be configured when launching the worker"
            )
            try:
                controller.detach_storage_backend()
            except Exception as e:
                logger.exception("Failed to detach a rejected storage backend.")
                return False, (
                    f"{rejected}; detaching it failed ({e}), so it is still "
                    "attached. Retry the detach."
                )
            return False, f"{rejected}."

        self.apply_runtime_config(
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            prefetch_timeout_base=prefetch_timeout_base,
            prefetch_timeout_per_ki_token=prefetch_timeout_per_ki_token,
            hicache_storage_pass_prefix_keys=hicache_storage_pass_prefix_keys,
            enable_storage=True,
            enable_storage_metrics=cache._enable_metrics_flag,
            extra_metric_labels=cache.extra_metric_labels,
        )
        # Presence beliefs describe the previous backend; a retained positive
        # would skip that page's backup to the new one forever.
        cache.storage_existence_cache.clear()
        return True, "Attached HiCache storage backend successfully."

    def detach(self, *, shutdown: bool = False) -> tuple[bool, str]:
        """Disable the storage backend at runtime.

        A backend that publishes KV events is detached only at ``shutdown``:
        its residency stream lives as long as the worker.

        The caller must ensure there are no running or queued requests. Ordering
        matters and is the reason this is not just ``controller.detach()``:

        1. drain the control queues while the bookkeeping is still intact, so
           in-flight acks / releases can still be matched to their nodes --
           otherwise host pages and host locks leak;
        2. stop the storage threads;
        3. only then release whatever prefetch / backup is still tracked, since
           nothing can race the bookkeeping once the threads are gone;
        4. drain once more, because step 3 only *queues* the host pages -- this
           is what hands them back to the pool and its sidecars.
        """
        cache = self._cache
        controller = cache.cache_controller
        if controller is None:
            return False, "HiCache storage backend is not initialized."
        if not shutdown and cache.storage_kv_events_enabled:
            return False, (
                "The storage backend publishes KV events for the worker's "
                "lifetime; restart the worker to change or detach it."
            )

        close_error = None
        try:
            cache.drain_storage_control_queues_local()
            # Idempotent: ask the controller to clean up even when `enable_storage`
            # is already False, since that may be leftover state from an earlier
            # partial detach.
            controller.detach_storage_backend()
        except StorageBackendCloseError as exc:
            # Workers have stopped. Finish tree cleanup and leave the backend
            # handle in the controller for a retry; do not advertise active I/O.
            close_error = exc
            logger.exception("HiCache backend cleanup is pending")
        except Exception as e:
            logger.exception("Failed to detach storage backend.")
            # Never crash the server for an admin operation. The controller raises
            # while its threads are still alive, so leave `ongoing_*` untouched --
            # a retry must still be able to match their acks.
            return False, f"Failed to detach HiCache storage backend: {e}"

        try:
            self._release_pending_storage_ops()
            cache.drain_storage_control_queues_local()
        except Exception:
            logger.exception("Failed post-detach cleanup of storage bookkeeping.")

        cache.enable_storage = False
        cache.enable_storage_metrics = False
        if close_error is not None:
            return False, str(close_error)
        return True, "Detached HiCache storage backend successfully."

    def shutdown(self) -> None:
        """Best-effort auto-detach on process shutdown.

        Keeps startup and runtime behavior consistent: a backend attached either
        via CLI args or via the admin API is detached on exit.
        """
        try:
            if (
                self._cache.enable_storage
                or getattr(self._cache.cache_controller, "storage_backend", None)
                is not None
            ):
                self.detach(shutdown=True)
        except Exception:
            logger.exception("Failed to detach storage backend on process shutdown.")

    def clear(self) -> bool:
        """Drop everything the backend has stored, keeping it attached."""
        try:
            ok = self._cache.cache_controller.clear_storage_backend()
        except Exception as e:
            logger.error("Failed to clear hierarchical cache storage backend: %s", e)
            return False
        if ok:
            logger.info("Hierarchical cache storage backend cleared successfully!")
        return ok

    # ---- Runtime config ----

    def apply_runtime_config(
        self,
        *,
        storage_backend: Optional[str],
        prefetch_threshold: int,
        prefetch_timeout_base: float,
        prefetch_timeout_per_ki_token: float,
        hicache_storage_pass_prefix_keys: bool,
        enable_storage: bool,
        enable_storage_metrics: bool,
        extra_metric_labels: Optional[dict[str, str]],
    ) -> None:
        """Publish the storage knobs onto the tree; the single storage-enable point.

        Both startup and runtime attach funnel through here, so anything that must
        happen exactly when storage turns on belongs in this method.
        """
        cache = self._cache

        # Nodes already in the tree were built with hashing off. Fill them in as
        # storage turns on: a node hashed against an unhashed parent restarts the
        # page hash chain mid-sequence, so its L3 keys would cover only a suffix of
        # the prefix they claim to represent.
        if enable_storage and not cache.enable_storage:
            filled = cache.tree_core.backfill_missing_hash_values()
            if filled:
                logger.info(
                    "Hashed %d radix nodes that predate the storage backend.", filled
                )

        cache.enable_storage = enable_storage
        # Sharded storage needs a full page to choose and allocate its owner.
        cache.prefetch_threshold = (
            max(prefetch_threshold, cache.page_size)
            if enable_storage and cache._uses_sharded_storage()
            else prefetch_threshold
        )
        cache.prefetch_timeout_base = prefetch_timeout_base
        cache.prefetch_timeout_per_page = (
            cache.page_size / 1024 * prefetch_timeout_per_ki_token
        )
        cache.hicache_storage_pass_prefix_keys = hicache_storage_pass_prefix_keys
        cache.enable_storage_metrics = enable_storage_metrics

        if enable_storage_metrics:
            cache.storage_metrics_collector = self._resolve_metrics_collector(
                storage_backend, extra_metric_labels
            )
        else:
            cache.storage_metrics_collector = None

    def _resolve_metrics_collector(
        self,
        storage_backend: Optional[str],
        extra_metric_labels: Optional[dict[str, str]],
    ) -> Optional[StorageMetricsCollector]:
        """Build the storage metrics collector, or relabel the existing one.

        A collector is created once and kept across detach / re-attach: building a
        second one with the same labels would register duplicate metrics.
        """
        cache = self._cache
        controller = cache.cache_controller
        config = controller.storage_config
        attn_cp_rank, attn_cp_size = controller.get_attn_cp_rank_and_size()
        labels = {
            "storage_backend": storage_backend,
            "tp_rank": config.tp_rank,
            "dp_rank": config.dp_rank,
            "pp_rank": config.pp_rank,
            "pp_size": config.pp_size,
            "attn_cp_rank": attn_cp_rank,
            "attn_cp_size": attn_cp_size,
        }
        if extra_metric_labels:
            labels.update(extra_metric_labels)

        existing_collector = cache.storage_metrics_collector
        if existing_collector is None:
            storage_cls = resolve_collector_class(
                STAT_LOGGER_ROLE_STORAGE,
                StorageMetricsCollector,
            )
            return storage_cls(labels=labels)

        if set(existing_collector.labels.keys()) == set(labels.keys()):
            existing_collector.labels = labels
        else:
            logger.warning(
                "Storage metrics labels changed (%s -> %s). Keep existing labels to avoid duplicate metric registration.",
                sorted(existing_collector.labels.keys()),
                sorted(labels.keys()),
            )
        return existing_collector

    # ---- Internals ----

    @staticmethod
    def _validate_policies(
        hicache_storage_prefetch_policy: Optional[str],
        hicache_write_policy: Optional[str],
    ) -> Optional[str]:
        """The rejection reason for an invalid policy, or None when both are ok."""
        if (
            hicache_storage_prefetch_policy is not None
            and hicache_storage_prefetch_policy not in _PREFETCH_POLICIES
        ):
            return (
                f"Invalid hicache_storage_prefetch_policy: "
                f"{hicache_storage_prefetch_policy!r}. "
                f"Expected one of {list(_PREFETCH_POLICIES)}."
            )
        if (
            hicache_write_policy is not None
            and hicache_write_policy not in _WRITE_POLICIES
        ):
            return (
                f"Invalid hicache_write_policy: {hicache_write_policy!r}. "
                f"Expected one of {list(_WRITE_POLICIES)}."
            )
        return None

    def _apply_policies(
        self,
        hicache_storage_prefetch_policy: Optional[str],
        hicache_write_policy: Optional[str],
    ) -> None:
        cache = self._cache
        if hicache_storage_prefetch_policy is not None:
            cache.prefetch_stop_policy = hicache_storage_prefetch_policy
            logger.info(
                f"Set hicache_storage_prefetch_policy to "
                f"{hicache_storage_prefetch_policy}"
            )
        if hicache_write_policy is not None:
            cache.cache_controller.write_policy = hicache_write_policy
            cache.write_through_threshold = (
                1 if hicache_write_policy == "write_through" else 2
            )
            cache.is_write_back = hicache_write_policy == "write_back"
            logger.info(f"Set hicache_write_policy to {hicache_write_policy}")

    def _release_pending_storage_ops(self) -> None:
        """Release the host pages and locks that still-tracked ops hold.

        A safety net only: the scheduler refuses a detach unless `ongoing_prefetch`
        and `ongoing_backup` are already empty, so this normally finds nothing. It
        earns its keep on the atexit path, which has no such guard.

        Two deliberate departures from `_abandon_attempt`, which does the
        same bookkeeping while the storage threads are still running:

        * no cross-rank barrier -- at process exit the other ranks may already be
          gone, and a barrier there would hang;
        * only the completed prefix of a prefetch is freed. The prefetch IO thread
          owns ``host_indices[completed_tokens:]`` and frees it as it drains, so
          freeing the whole range here would double-free whatever it already
          returned. Leaking the tail of an interrupted prefetch is the safer
          failure of the two.
        """
        cache = self._cache
        controller = cache.cache_controller

        for handle in list(cache.ongoing_prefetch):
            info = cache.ongoing_prefetch[handle]
            try:
                cache.discard_storage_prefetch_accounting(handle)
                if info.host_indices is None:
                    # Host pages were never allocated for this operation.
                    cache.revoke_pending_prefetch(handle)
                    continue
                completed_tokens, _ = controller.terminate_prefetch(info.operation)
                cache._retire_ongoing_prefetch(
                    handle,
                    info.host_indices[:completed_tokens],
                    (
                        [x for xfers in info.comp_xfers.values() for x in xfers]
                        if info.operation.pool_transfers_done
                        else None
                    ),
                )
            except Exception:
                logger.exception("Failed to release pending prefetch %s", handle.rid)
                cache.ongoing_prefetch.pop(handle, None)

        for ack_id in list(cache.ongoing_backup):
            node_id, lock_params = cache.ongoing_backup.pop(ack_id)
            try:
                cache.dec_host_lock_ref(node_id, lock_params)
            except Exception:
                logger.exception("Failed to release host lock for backup op %s", ack_id)
        cache._backup_requested_tokens.clear()

        for handle in list(cache._storage_prefetch_hit_remaining_by_reqid):
            cache.discard_storage_prefetch_accounting(handle)
        cache.prefetch_loaded_tokens_by_reqid.clear()
        cache.prefetch_loaded_storage_start_by_reqid.clear()
        if cache._heals_storage_swa_gap:
            cache._storage_swa_gap_end_by_reqid.clear()
        cache.storage_prefetch_retries.clear()
        cache._storage_prefetch_wait.clear()
